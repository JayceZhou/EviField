"""Export paper-oriented optical-flow visualizations for evidential checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import torch
from torch import Tensor

from config import get_train_config
from data import build_stage_dataloaders
from evaluate import (
    DEFAULT_DATASETS_ROOT,
    _cast_tree_to_float32,
    _forward_univec_model,
    _move_batch_to_device,
    build_effective_valid_mask,
    build_eval_loader,
    load_checkpoint_model,
    resolve_device,
    resolve_iters_per_scale,
)
from uncertainty_quality_eval import _save_gray, _save_overlay, _save_rgb, _sanitize_sample_id

try:
    import numpy as np
    from PIL import Image
except ImportError:  # pragma: no cover
    np = None
    Image = None


EPS = 1e-12


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _frame_at(images: Any, index: int, frame_index: int) -> Tensor:
    if isinstance(images, Tensor):
        if images.ndim == 5:
            return images[index, frame_index].detach().cpu()
        if images.ndim == 4 and frame_index == 0:
            return images[index].detach().cpu()
    if isinstance(images, Sequence):
        _require(frame_index < len(images), f"Missing frame {frame_index} in batch images.")
        frame = images[frame_index]
        _require(isinstance(frame, Tensor), "Expected image sequence entries to be tensors.")
        return frame[index].detach().cpu()
    raise ValueError("Unsupported batch['images'] layout.")


def _flow_to_rgb(flow: Tensor, valid: Optional[Tensor] = None) -> Any:
    _require(np is not None and Image is not None, "NumPy and Pillow are required for visualization.")
    array = flow.detach().cpu().float().permute(1, 2, 0).numpy()
    u = array[..., 0]
    v = array[..., 1]
    mag = np.sqrt(u * u + v * v)
    finite = np.isfinite(mag)
    if valid is not None:
        finite &= valid.detach().cpu().bool().numpy()
    scale = float(np.percentile(mag[finite], 99.0)) if finite.any() else 1.0
    scale = max(scale, EPS)
    hue = (np.arctan2(v, u) / (2.0 * math.pi) + 1.0) % 1.0
    sat = np.ones_like(hue, dtype=np.float32)
    val = np.clip(mag / scale, 0.0, 1.0).astype(np.float32)
    rgb = _hsv_to_rgb(hue.astype(np.float32), sat, val)
    if valid is not None:
        rgb[~valid.detach().cpu().bool().numpy()] = 0.0
    return rgb


def _hsv_to_rgb(h: Any, s: Any, v: Any) -> Any:
    i = np.floor(h * 6.0).astype(np.int32)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i_mod = i % 6
    rgb = np.zeros(h.shape + (3,), dtype=np.float32)
    choices = (
        (v, t, p),
        (q, v, p),
        (p, v, t),
        (p, q, v),
        (t, p, v),
        (v, p, q),
    )
    for choice_index, channels in enumerate(choices):
        mask = i_mod == choice_index
        for channel_index, channel in enumerate(channels):
            rgb[..., channel_index][mask] = channel[mask]
    return np.clip(rgb, 0.0, 1.0)


def _save_flow(path: Path, flow: Tensor, valid: Optional[Tensor] = None) -> None:
    _require(Image is not None, "Pillow is required for visualization.")
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = _flow_to_rgb(flow, valid)
    Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB").save(path)


def _anisotropy_map(outputs: Mapping[str, Any]) -> Optional[Tensor]:
    niw = outputs.get("niw")
    if isinstance(niw, Mapping) and isinstance(niw.get("C_total"), Tensor):
        cov = niw["C_total"].float()
        c00 = cov[..., 0, 0]
        c01 = cov[..., 0, 1]
        c11 = cov[..., 1, 1]
    elif isinstance(outputs.get("total_cov"), Tensor):
        cov = outputs["total_cov"].float()
        c00 = cov[:, 0, 0]
        c01 = cov[:, 0, 1]
        c11 = cov[:, 1, 1]
    else:
        return None
    trace = c00 + c11
    disc = ((c00 - c11).square() + 4.0 * c01.square()).clamp_min(EPS).sqrt()
    eig_max = (0.5 * (trace + disc)).clamp_min(EPS)
    eig_min = (0.5 * (trace - disc)).clamp_min(EPS)
    return (eig_max / eig_min).unsqueeze(1)


def _build_loader(args: argparse.Namespace) -> tuple[Iterable[Mapping[str, Any]], str, int, str]:
    if args.dataset == "config_val":
        config = get_train_config(args.config)
        stage = next((candidate for candidate in config.stages if candidate.name == args.stage), None)
        _require(stage is not None, f"Stage '{args.stage}' not found in config '{args.config}'.")
        if args.batch_size is not None:
            stage = replace(stage, batch_size=args.batch_size)
        _, val_loader = build_stage_dataloaders(stage)
        _require(val_loader is not None, f"Stage '{args.stage}' has no val dataloader.")
        return val_loader, stage.task_type, stage.iters_per_scale, args.dataset
    loader = build_eval_loader(
        dataset_name=args.dataset,
        sintel_root=Path(args.sintel_root),
        kitti_root=Path(args.kitti_root),
        num_workers=args.num_workers,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    return loader, "optical_flow", resolve_iters_per_scale(checkpoint, args.iters_per_scale), args.dataset


def _sample_records(
    *,
    model: torch.nn.Module,
    dataloader: Iterable[Mapping[str, Any]],
    device: torch.device,
    task_type: str,
    iters_per_scale: int,
    use_evidential: bool,
    max_steps: Optional[int],
    max_flow: Optional[float],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for step_index, batch_cpu in enumerate(dataloader):
            if max_steps is not None and step_index >= max_steps:
                break
            batch = _move_batch_to_device(dict(batch_cpu), device)
            outputs = _cast_tree_to_float32(
                _forward_univec_model(
                    model,
                    images=batch["images"],
                    task_type=task_type,
                    iters_per_scale=iters_per_scale,
                    use_niw=use_evidential,
                )
            )
            pred = outputs["pred_field"].float()
            target = batch["target"].float()
            valid_mask = batch.get("valid_mask")
            valid_mask = valid_mask.float() if isinstance(valid_mask, Tensor) else None
            effective_valid = build_effective_valid_mask(
                pred,
                target,
                valid_mask,
                max_flow=max_flow,
                is_flow=task_type == "optical_flow",
            )
            error_map = torch.linalg.norm(pred - target, dim=1, keepdim=True)
            total_unc = outputs.get("total_unc")
            if isinstance(total_unc, Tensor):
                u_map = total_unc.float()
            else:
                u_map = torch.zeros_like(error_map)
            metas = batch_cpu.get("meta", [])
            for index in range(int(pred.shape[0])):
                mask = effective_valid[index, 0] > 0.5
                if not bool(mask.any().item()):
                    continue
                meta = metas[index] if index < len(metas) and isinstance(metas[index], Mapping) else {}
                sample_id = str(meta.get("sample_id", f"sample_{step_index:04d}_{index:02d}"))
                records.append(
                    {
                        "step_index": step_index,
                        "batch_index": index,
                        "sample_id": sample_id,
                        "sequence": str(meta.get("sequence", sample_id.split(":")[1] if ":" in sample_id else "")),
                        "dataset": str(meta.get("dataset", "")),
                        "epe": float(error_map[index, 0][mask].mean().item()),
                        "u_mean": float(u_map[index, 0][mask].mean().item()),
                    }
                )
    return records


def _select_records(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    _require(records, "No valid samples found for visualization.")
    selected: list[dict[str, Any]] = []
    used: set[str] = set()

    def add(tag: str, record: Optional[dict[str, Any]]) -> None:
        if record is None or record["sample_id"] in used or len(selected) >= count:
            return
        item = dict(record)
        item["tag"] = tag
        selected.append(item)
        used.add(record["sample_id"])

    epe_values = sorted(record["epe"] for record in records)
    median_epe = epe_values[len(epe_values) // 2]
    add("average_case", min(records, key=lambda row: abs(row["epe"] - median_epe)))
    add("high_error_high_unc", max(records, key=lambda row: row["epe"] * max(row["u_mean"], EPS)))
    high_error = sorted(records, key=lambda row: row["epe"], reverse=True)
    u_values = sorted(record["u_mean"] for record in records)
    u_median = u_values[len(u_values) // 2]
    add("high_error_low_unc", next((row for row in high_error if row["u_mean"] <= u_median), None))
    temple = [row for row in records if row["sequence"] == "temple_3" or "temple_3" in row["sample_id"]]
    add("temple_3_hard", max(temple, key=lambda row: row["epe"]) if temple else None)
    add("high_unc", max(records, key=lambda row: row["u_mean"]))
    for record in high_error:
        add("high_error", record)
        if len(selected) >= count:
            break
    return selected[:count]


def _save_selected(
    *,
    selected: Sequence[Mapping[str, Any]],
    model: torch.nn.Module,
    dataloader: Iterable[Mapping[str, Any]],
    device: torch.device,
    task_type: str,
    iters_per_scale: int,
    use_evidential: bool,
    max_steps: Optional[int],
    max_flow: Optional[float],
    output_dir: Path,
) -> list[dict[str, Any]]:
    wanted = {str(record["sample_id"]): record for record in selected}
    saved: list[dict[str, Any]] = []
    with torch.no_grad():
        for step_index, batch_cpu in enumerate(dataloader):
            if max_steps is not None and step_index >= max_steps:
                break
            metas = batch_cpu.get("meta", [])
            sample_ids = [
                str((metas[index] if index < len(metas) and isinstance(metas[index], Mapping) else {}).get("sample_id", f"sample_{step_index:04d}_{index:02d}"))
                for index in range(len(metas))
            ]
            if not any(sample_id in wanted for sample_id in sample_ids):
                continue
            batch = _move_batch_to_device(dict(batch_cpu), device)
            outputs = _cast_tree_to_float32(
                _forward_univec_model(
                    model,
                    images=batch["images"],
                    task_type=task_type,
                    iters_per_scale=iters_per_scale,
                    use_niw=use_evidential,
                )
            )
            pred = outputs["pred_field"].float()
            target = batch["target"].float()
            valid_mask = batch.get("valid_mask")
            valid_mask = valid_mask.float() if isinstance(valid_mask, Tensor) else None
            effective_valid = build_effective_valid_mask(
                pred,
                target,
                valid_mask,
                max_flow=max_flow,
                is_flow=task_type == "optical_flow",
            )
            error_map = torch.linalg.norm(pred - target, dim=1, keepdim=True).detach().cpu()
            anisotropy = _anisotropy_map(outputs)
            if isinstance(anisotropy, Tensor):
                anisotropy = anisotropy.detach().cpu()
            for index, sample_id in enumerate(sample_ids):
                record = wanted.get(sample_id)
                if record is None:
                    continue
                sample_name = f"{record['tag']}_{_sanitize_sample_id(sample_id)}"
                prefix = output_dir / sample_name
                mask = (effective_valid[index, 0] > 0.5).detach().cpu()
                _save_rgb(prefix.with_name(prefix.name + "_frame1.png"), _frame_at(batch_cpu["images"], index, 0))
                _save_rgb(prefix.with_name(prefix.name + "_frame2.png"), _frame_at(batch_cpu["images"], index, 1))
                _save_flow(prefix.with_name(prefix.name + "_pred_flow.png"), pred[index].detach().cpu(), mask)
                _save_flow(prefix.with_name(prefix.name + "_gt_flow.png"), target[index].detach().cpu(), mask)
                _save_gray(prefix.with_name(prefix.name + "_epe.png"), error_map[index, 0].masked_fill(~mask, 0.0))
                for key, suffix in (
                    ("aleatoric_unc", "U_ale"),
                    ("epistemic_unc", "U_epi"),
                    ("total_unc", "U_total"),
                ):
                    tensor = outputs.get(key)
                    if isinstance(tensor, Tensor):
                        value = tensor[index, 0].detach().cpu().masked_fill(~mask, 0.0)
                        _save_gray(prefix.with_name(prefix.name + f"_{suffix}.png"), value)
                        if key == "total_unc":
                            _save_overlay(
                                prefix.with_name(prefix.name + "_U_total_overlay.png"),
                                _frame_at(batch_cpu["images"], index, 0),
                                value,
                            )
                if isinstance(anisotropy, Tensor):
                    _save_gray(
                        prefix.with_name(prefix.name + "_anisotropy.png"),
                        anisotropy[index, 0].masked_fill(~mask, 0.0),
                    )
                saved_record = dict(record)
                saved_record["prefix"] = str(prefix)
                saved.append(saved_record)
            if len(saved) >= len(selected):
                break
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export optical-flow paper visualization panels.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="optical_flow_standard_smix_niw_lr5e5")
    parser.add_argument("--stage", default="S+Mix")
    parser.add_argument("--dataset", default="config_val", choices=["config_val", "sintel_clean", "sintel_final", "kitti"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--evidential-mode", choices=["none", "nig", "niw", "mvder"], default="niw")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-flow", type=float, default=400.0)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--iters-per-scale", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sintel-root", default=str(DEFAULT_DATASETS_ROOT / "Sintel"))
    parser.add_argument("--kitti-root", default=str(DEFAULT_DATASETS_ROOT / "KITTI"))
    parser.add_argument("--output-dir", default="outputs/paper_core_flow_visualizations/a0_step12000")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, _ = load_checkpoint_model(Path(args.checkpoint), device)
    model.evidential_mode = args.evidential_mode
    model.eval()
    use_evidential = args.evidential_mode != "none"
    max_flow = args.max_flow if args.max_flow is not None and args.max_flow > 0 else None

    dataloader, task_type, iters_per_scale, dataset_label = _build_loader(args)
    records = _sample_records(
        model=model,
        dataloader=dataloader,
        device=device,
        task_type=task_type,
        iters_per_scale=iters_per_scale,
        use_evidential=use_evidential,
        max_steps=args.max_steps,
        max_flow=max_flow,
    )
    selected = _select_records(records, args.samples)

    dataloader, task_type, iters_per_scale, _ = _build_loader(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = _save_selected(
        selected=selected,
        model=model,
        dataloader=dataloader,
        device=device,
        task_type=task_type,
        iters_per_scale=iters_per_scale,
        use_evidential=use_evidential,
        max_steps=args.max_steps,
        max_flow=max_flow,
        output_dir=output_dir,
    )
    payload = {
        "checkpoint": args.checkpoint,
        "dataset": dataset_label,
        "evidential_mode": args.evidential_mode,
        "max_steps": args.max_steps,
        "max_flow": max_flow,
        "output_dir": str(output_dir),
        "selected": saved,
    }
    (output_dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

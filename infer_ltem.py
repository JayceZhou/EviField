"""Inference and visualization entrypoint for EviField LTEM checkpoints."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch import Tensor

from config import StageConfig, get_train_config
from data import build_stage_dataloaders
from ltem_color import vector_field_to_domain_color
from evaluate import (
    _autocast_context,
    compute_uncertainty_metrics,
    load_checkpoint_model,
    resolve_device,
    resolve_iters_per_scale,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _resolve_stage(config_name: str, stage_name: Optional[str]) -> StageConfig:
    config = get_train_config(config_name)
    if stage_name is None:
        return config.stages[-1]
    for stage in config.stages:
        if stage.name == stage_name:
            return stage
    raise ValueError(f"Stage '{stage_name}' not found in config '{config_name}'.")


def _compute_epe(prediction: Tensor, target: Tensor, valid_mask: Tensor) -> Dict[str, float]:
    prediction = prediction.float()
    target = target.float()
    valid_mask = valid_mask.float()
    epe_map = torch.linalg.norm(prediction - target, dim=1)
    valid = valid_mask[:, 0] > 0.5
    valid_count = int(valid.sum().item())
    if valid_count == 0:
        return {"epe_sum": 0.0, "valid_count": 0.0}
    return {
        "epe_sum": float(epe_map[valid].sum().item()),
        "valid_count": float(valid_count),
    }


def _save_input_triplets(save_dir: Path, sample: Dict[str, Any]) -> None:
    try:
        import numpy as np
        from PIL import Image
    except ImportError:  # pragma: no cover - optional dependency
        return

    save_dir.mkdir(parents=True, exist_ok=True)
    image_names = ("under", "focus", "over")
    sample_id = _sanitize_sample_id(str(sample["meta"].get("sample_id", "sample")))
    for image_index, image_name in enumerate(image_names):
        image = sample["images"][image_index].detach().cpu().float().clamp(0.0, 1.0)
        if image.shape[0] == 1:
            array = (image[0].numpy() * 255.0).clip(0.0, 255.0).astype(np.uint8)
            Image.fromarray(array, mode="L").save(save_dir / f"{sample_id}_{image_name}.png")
        else:
            array = (image.permute(1, 2, 0).numpy() * 255.0).clip(0.0, 255.0).astype(np.uint8)
            Image.fromarray(array).save(save_dir / f"{sample_id}_{image_name}.png")


def _sanitize_sample_id(sample_id: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in sample_id)


def _save_heatmap_png(path: Path, tensor: Tensor, valid_mask: Optional[Tensor]) -> None:
    try:
        import numpy as np
        from PIL import Image
    except ImportError:  # pragma: no cover - optional dependency
        return

    array = tensor.detach().cpu().float().numpy()
    if valid_mask is not None:
        mask = (valid_mask.detach().cpu().float().numpy() > 0.5).astype(np.float32)
        array = array * mask
    min_value = float(array.min())
    max_value = float(array.max())
    if max_value > min_value:
        normalized = (array - min_value) / (max_value - min_value)
    else:
        normalized = np.zeros_like(array)
    Image.fromarray((255.0 * normalized).clip(0.0, 255.0).astype(np.uint8)).save(path)


def _append_valid_values(buffers: Dict[str, List[Tensor]], key: str, value: Tensor) -> None:
    finite = value.detach().cpu().float().flatten()
    finite = finite[torch.isfinite(finite)]
    if finite.numel() > 0:
        buffers.setdefault(key, []).append(finite)


def _summarize_buffer(buffers: Dict[str, List[Tensor]], key: str) -> Dict[str, float]:
    chunks = buffers.get(key, [])
    if not chunks:
        return {}
    values = torch.cat(chunks).float()
    if values.numel() == 0:
        return {}
    return {
        f"{key}_mean": float(values.mean().item()),
        f"{key}_p95": float(torch.quantile(values, 0.95).item()),
        f"{key}_p99": float(torch.quantile(values, 0.99).item()),
        f"{key}_max": float(values.max().item()),
    }


def _extract_sample_artifact(batch: Dict[str, Any], outputs: Dict[str, Any], index: int) -> Dict[str, Any]:
    metas = batch.get("meta", [])
    meta = metas[index] if index < len(metas) and isinstance(metas[index], dict) else {}
    sample: Dict[str, Any] = {
        "meta": dict(meta),
        "images": [image[index].detach().cpu() for image in batch["images"]],
        "target": batch["target"][index].detach().cpu(),
        "valid_mask": batch["valid_mask"][index].detach().cpu(),
        "pred_field": outputs["pred_field"][index].detach().cpu(),
    }
    for key in (
        "niw_params",
        "aleatoric_unc",
        "epistemic_unc",
        "total_unc",
        "aleatoric_cov",
        "epistemic_cov",
        "total_cov",
    ):
        value = outputs.get(key)
        if isinstance(value, Tensor):
            sample[key] = value[index].detach().cpu()
    return sample


def _update_sample_pool(
    pool: List[Dict[str, Any]],
    sample: Dict[str, Any],
    seen_count: int,
    sample_count: int,
    rng: random.Random,
) -> None:
    if sample_count <= 0:
        return
    if len(pool) < sample_count:
        pool.append(sample)
        return
    replacement_index = rng.randint(0, seen_count - 1)
    if replacement_index < sample_count:
        pool[replacement_index] = sample


def _save_ltem_prediction_artifacts(
    save_dir: Path,
    sample: Dict[str, Any],
    save_heatmaps: bool,
    save_inputs: bool,
) -> None:
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("NumPy and Pillow are required to save LTEM prediction artifacts.") from exc

    save_dir.mkdir(parents=True, exist_ok=True)
    sample_id = _sanitize_sample_id(str(sample["meta"].get("sample_id", "sample")))
    payload: Dict[str, Any] = {
        "pred_field": sample["pred_field"].numpy(),
        "target": sample["target"].numpy(),
        "valid_mask": sample["valid_mask"].numpy(),
    }
    for key in (
        "niw_params",
        "aleatoric_unc",
        "epistemic_unc",
        "total_unc",
        "aleatoric_cov",
        "epistemic_cov",
        "total_cov",
    ):
        if key in sample and isinstance(sample[key], Tensor):
            payload[key] = sample[key].numpy()
    np.savez_compressed(save_dir / f"{sample_id}.npz", **payload)
    (save_dir / f"{sample_id}.json").write_text(json.dumps(sample["meta"], indent=2, ensure_ascii=True))

    pred_domain = vector_field_to_domain_color(sample["pred_field"], sample["valid_mask"]).numpy()
    target_domain = vector_field_to_domain_color(sample["target"], sample["valid_mask"]).numpy()
    Image.fromarray((pred_domain.transpose(1, 2, 0) * 255.0).clip(0.0, 255.0).astype(np.uint8)).save(
        save_dir / f"{sample_id}_pred_domain.png"
    )
    Image.fromarray((target_domain.transpose(1, 2, 0) * 255.0).clip(0.0, 255.0).astype(np.uint8)).save(
        save_dir / f"{sample_id}_target_domain.png"
    )

    if save_heatmaps:
        error_map = torch.linalg.norm(sample["pred_field"].float() - sample["target"].float(), dim=0)
        _save_heatmap_png(save_dir / f"{sample_id}_error.png", error_map, sample["valid_mask"][0])
        for key in ("aleatoric_unc", "epistemic_unc", "total_unc"):
            tensor = sample.get(key)
            if isinstance(tensor, Tensor):
                _save_heatmap_png(save_dir / f"{sample_id}_{key}.png", tensor[0], sample["valid_mask"][0])
        total_unc = sample.get("total_unc")
        if isinstance(total_unc, Tensor):
            uncertainty = total_unc[0].detach().cpu().float().numpy()
            valid = (sample["valid_mask"][0].detach().cpu().float().numpy() > 0.5).astype(np.float32)
            if valid.max() > 0.0:
                masked = uncertainty * valid
                scale = float(masked.max() - masked.min())
                if scale > 0.0:
                    alpha = ((masked - masked.min()) / scale * valid)[..., None]
                    pred_rgb = pred_domain.transpose(1, 2, 0)
                    red = np.zeros_like(pred_rgb)
                    red[..., 0] = 1.0
                    overlay = pred_rgb * (1.0 - 0.45 * alpha) + red * (0.45 * alpha)
                    Image.fromarray((overlay * 255.0).clip(0.0, 255.0).astype(np.uint8)).save(
                        save_dir / f"{sample_id}_uncertainty_overlay.png"
                    )

    if save_inputs:
        _save_input_triplets(save_dir, sample)


@torch.no_grad()
def infer_ltem(
    checkpoint_path: Path,
    config_name: str,
    stage_name: Optional[str],
    split: str,
    device: torch.device,
    amp: bool,
    save_dir: Path,
    iters_per_scale_override: Optional[int],
    save_heatmaps: bool,
    save_inputs: bool,
    num_visualizations: int,
    random_seed: Optional[int],
    max_steps: Optional[int],
) -> Dict[str, Any]:
    _require(split in {"train", "val"}, f"Unsupported split '{split}'. Expected 'train' or 'val'.")
    model, checkpoint = load_checkpoint_model(checkpoint_path, device)
    checkpoint_config = checkpoint.get("config")
    checkpoint_runtime = checkpoint_config.get("runtime", {}) if isinstance(checkpoint_config, dict) else {}
    use_niw = bool(checkpoint_runtime.get("use_niw", False)) if isinstance(checkpoint_runtime, dict) else False
    iters_per_scale = resolve_iters_per_scale(checkpoint, iters_per_scale_override)
    stage = _resolve_stage(config_name, stage_name)
    train_loader, val_loader = build_stage_dataloaders(stage)
    dataloader = train_loader if split == "train" else val_loader
    _require(dataloader is not None, f"Split '{split}' is not available for stage '{stage.name}'.")

    totals = {
        "epe_sum": 0.0,
        "valid_count": 0.0,
        "aleatoric_sum": 0.0,
        "epistemic_sum": 0.0,
        "total_unc_sum": 0.0,
    }
    num_samples = 0
    uncertainty_available = False
    seen_samples = 0
    rng = random.Random(random_seed)
    sampled_examples: List[Dict[str, Any]] = []
    stat_buffers: Dict[str, List[Tensor]] = {}
    nonfinite_count = 0
    nu_floor = float(checkpoint_runtime.get("niw_nu_min", 3.10)) if isinstance(checkpoint_runtime, dict) else 3.10

    sample_save_dir = save_dir / split
    for step_index, batch in enumerate(dataloader):
        if max_steps is not None and step_index >= max_steps:
            break
        images = [image.to(device) for image in batch["images"]]
        target = batch["target"].to(device)
        valid_mask = batch["valid_mask"].to(device)

        with _autocast_context(device, enabled=amp):
            outputs = model(images, task_type="ltem", iters_per_scale=iters_per_scale, use_niw=use_niw)

        epe_metrics = _compute_epe(outputs["pred_field"], target, valid_mask)
        totals["epe_sum"] += epe_metrics["epe_sum"]
        totals["valid_count"] += epe_metrics["valid_count"]

        uncertainty_metrics = compute_uncertainty_metrics(outputs, valid_mask)
        if uncertainty_metrics["available"] > 0.0:
            uncertainty_available = True
        totals["aleatoric_sum"] += uncertainty_metrics["aleatoric_sum"]
        totals["epistemic_sum"] += uncertainty_metrics["epistemic_sum"]
        totals["total_unc_sum"] += uncertainty_metrics["total_unc_sum"]
        valid = valid_mask[:, 0] > 0.5
        pred = outputs["pred_field"].float()
        target_float = target.float()
        error = pred - target_float
        epe_map = torch.linalg.norm(error, dim=1)
        mae_map = error.abs().mean(dim=1)
        _append_valid_values(stat_buffers, "epe", epe_map[valid])
        _append_valid_values(stat_buffers, "mae", mae_map[valid])
        for output_key, stat_key in (
            ("aleatoric_unc", "aleatoric_unc"),
            ("epistemic_unc", "epistemic_unc"),
            ("total_unc", "total_unc"),
        ):
            value = outputs.get(output_key)
            if isinstance(value, Tensor):
                _append_valid_values(stat_buffers, stat_key, value[:, 0][valid])
                nonfinite_count += int((~torch.isfinite(value[:, 0][valid])).sum().item())
        niw_outputs = outputs.get("niw")
        if isinstance(niw_outputs, dict):
            nu = niw_outputs.get("nu")
            L = niw_outputs.get("L")
            total_cov = niw_outputs.get("C_total")
            if isinstance(nu, Tensor):
                nu_valid = nu[:, 0][valid]
                _append_valid_values(stat_buffers, "nu", nu_valid)
                _append_valid_values(stat_buffers, "nu_floor_hit", (nu_valid <= (nu_floor + 1e-3)).float())
                nonfinite_count += int((~torch.isfinite(nu_valid)).sum().item())
            if isinstance(L, Tensor):
                _append_valid_values(stat_buffers, "L11", L[..., 0, 0][valid])
                _append_valid_values(stat_buffers, "L22", L[..., 1, 1][valid])
            if isinstance(total_cov, Tensor):
                eigvals = torch.linalg.eigvalsh(total_cov.float()).clamp_min(1e-8)
                cond = eigvals[..., -1] / eigvals[..., 0]
                _append_valid_values(stat_buffers, "condition_number", cond[valid])
                nonfinite_count += int((~torch.isfinite(cond[valid])).sum().item())
        num_samples += int(target.shape[0])
        batch_cpu = {
            "images": [image.detach().cpu() for image in batch["images"]],
            "target": batch["target"].detach().cpu(),
            "valid_mask": batch["valid_mask"].detach().cpu(),
            "meta": batch.get("meta", []),
        }
        outputs_cpu = {
            key: value.detach().cpu() if isinstance(value, Tensor) else value
            for key, value in outputs.items()
        }
        batch_size = batch_cpu["target"].shape[0]
        for sample_index in range(batch_size):
            seen_samples += 1
            sample = _extract_sample_artifact(batch_cpu, outputs_cpu, sample_index)
            _update_sample_pool(sampled_examples, sample, seen_samples, num_visualizations, rng)

    valid_count = max(totals["valid_count"], 1.0)
    sample_save_dir.mkdir(parents=True, exist_ok=True)
    selected_sample_ids: List[str] = []
    for sample in sampled_examples:
        _save_ltem_prediction_artifacts(sample_save_dir, sample, save_heatmaps, save_inputs)
        selected_sample_ids.append(str(sample["meta"].get("sample_id", "sample")))

    results: Dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "config": config_name,
        "stage": stage.name,
        "split": split,
        "device": str(device),
        "iters_per_scale": iters_per_scale,
        "max_steps": max_steps,
        "samples": num_samples,
        "valid_pixels": int(totals["valid_count"]),
        "epe": totals["epe_sum"] / valid_count,
        "output_dir": str(sample_save_dir),
        "num_visualizations": len(sampled_examples),
        "visualized_samples": selected_sample_ids,
    }
    if uncertainty_available:
        results["aleatoric_unc_mean"] = totals["aleatoric_sum"] / valid_count
        results["epistemic_unc_mean"] = totals["epistemic_sum"] / valid_count
        results["total_unc_mean"] = totals["total_unc_sum"] / valid_count
    results.update(_summarize_buffer(stat_buffers, "epe"))
    results.update(_summarize_buffer(stat_buffers, "mae"))
    results.update(_summarize_buffer(stat_buffers, "aleatoric_unc"))
    results.update(_summarize_buffer(stat_buffers, "epistemic_unc"))
    results.update(_summarize_buffer(stat_buffers, "total_unc"))
    results.update(_summarize_buffer(stat_buffers, "nu"))
    results.update(_summarize_buffer(stat_buffers, "L11"))
    results.update(_summarize_buffer(stat_buffers, "L22"))
    results.update(_summarize_buffer(stat_buffers, "condition_number"))
    floor_summary = _summarize_buffer(stat_buffers, "nu_floor_hit")
    if "nu_floor_hit_mean" in floor_summary:
        results["nu_floor_hit_ratio"] = floor_summary["nu_floor_hit_mean"]
    results["nonfinite_count"] = int(nonfinite_count)
    results["nan_inf_detected"] = bool(nonfinite_count > 0)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LTEM inference and save magnetic-domain visualizations.")
    parser.add_argument("--checkpoint", required=True, help="Path to the LTEM checkpoint, e.g. best.pt.")
    parser.add_argument("--config", default="ltem", help="Training config name used to build the LTEM dataloader.")
    parser.add_argument("--stage", default=None, help="Optional stage name override. Defaults to the last stage.")
    parser.add_argument("--split", default="val", choices=["train", "val"], help="Dataset split to run inference on.")
    parser.add_argument("--device", default=None, help="Torch device, e.g. cpu or cuda.")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA autocast during inference.")
    parser.add_argument(
        "--iters-per-scale",
        type=int,
        default=None,
        help="Optional override for model refinement iterations per decoder scale.",
    )
    parser.add_argument(
        "--save-dir",
        default="outputs/univec_edl_ltem/predictions",
        help="Directory to save LTEM prediction artifacts.",
    )
    parser.add_argument("--save-heatmaps", action="store_true", help="Save uncertainty heatmaps as PNG files.")
    parser.add_argument(
        "--num-visualizations",
        type=int,
        default=3,
        help="Randomly save this many LTEM samples as GT/prediction visualizations.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for visualization sampling.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional number of dataloader batches to evaluate for a bounded LTEM formal run.",
    )
    parser.add_argument(
        "--save-inputs",
        action="store_true",
        help="Also save the U/I/O input images for the sampled visualizations.",
    )
    parser.add_argument(
        "--no-save-inputs",
        action="store_true",
        help="Disable saving the U/I/O input images next to the predictions.",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON only.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    _require(checkpoint_path.exists(), f"Checkpoint not found: {checkpoint_path}")
    device = resolve_device(args.device)

    results = infer_ltem(
        checkpoint_path=checkpoint_path,
        config_name=args.config,
        stage_name=args.stage,
        split=args.split,
        device=device,
        amp=args.amp,
        save_dir=Path(args.save_dir),
        iters_per_scale_override=args.iters_per_scale,
        save_heatmaps=args.save_heatmaps,
        save_inputs=args.save_inputs and not args.no_save_inputs,
        num_visualizations=args.num_visualizations,
        random_seed=args.seed,
        max_steps=args.max_steps,
    )

    if args.json:
        print(json.dumps(results, indent=2))
        return

    print(
        f"checkpoint={results['checkpoint']} split={results['split']} stage={results['stage']} "
        f"device={results['device']} iters_per_scale={results['iters_per_scale']}"
    )
    print(
        f"samples={results['samples']} valid_pixels={results['valid_pixels']} "
        f"epe={results['epe']:.6f}"
    )
    if "total_unc_mean" in results:
        print(
            f"aleatoric={results['aleatoric_unc_mean']:.6f} "
            f"epistemic={results['epistemic_unc_mean']:.6f} "
            f"total_unc={results['total_unc_mean']:.6f}"
        )
    print(
        f"output_dir={results['output_dir']} num_visualizations={results['num_visualizations']} "
        f"visualized_samples={results['visualized_samples']}"
    )


if __name__ == "__main__":
    main()

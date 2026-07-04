"""NIW parameter tail diagnostics for high-uncertainty pixels."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import torch
from torch import Tensor

from config import get_train_config
from data import build_stage_dataloaders
from evaluate import (
    _cast_tree_to_float32,
    _forward_univec_model,
    _move_batch_to_device,
    build_effective_valid_mask,
    load_checkpoint_model,
    resolve_device,
)
from uncertainty_quality_eval import _save_gray, _save_overlay, _save_rgb, _sanitize_sample_id


DEFAULT_OUTPUT_DIR = Path("outputs/uncertainty_eval_viz/smix_niw_only_10k_tail_diagnosis")
TOP_FRACTIONS = (0.01, 0.005, 0.001)
EPS = 1e-12
STAT_KEYS = (
    "error",
    "flow_mag",
    "U_total",
    "U_ale",
    "U_epi",
    "kappa",
    "nu",
    "nu_minus_3",
    "L11",
    "L22",
    "L21",
    "trace_C_total",
    "det_C_total",
    "condition_number_C_total",
    "anisotropy_ratio_C_total",
    "uv_cov_total",
    "abs_uv_cov_total",
    "corr_uv_total",
    "ale_ratio",
    "epi_ratio",
    "boundary_proxy",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _format_fraction(fraction: float) -> str:
    percent = fraction * 100.0
    if percent >= 1.0:
        return f"top_{percent:.0f}pct"
    return f"top_{percent:.1f}pct".replace(".", "p")


def _sample_indices(count: int, cap: int, generator: torch.Generator) -> Tensor:
    if cap <= 0 or count <= cap:
        return torch.arange(count, dtype=torch.long)
    return torch.randperm(count, generator=generator)[:cap]


def _map_to_valid(values: Tensor, valid: Tensor) -> Tensor:
    return values[valid]


def _gradient_proxy(x: Tensor) -> Tensor:
    dx = torch.zeros_like(x[:, :1])
    dy = torch.zeros_like(x[:, :1])
    dx[..., :, 1:] = (x[..., :, 1:] - x[..., :, :-1]).abs().mean(dim=1, keepdim=True)
    dy[..., 1:, :] = (x[..., 1:, :] - x[..., :-1, :]).abs().mean(dim=1, keepdim=True)
    return dx + dy


class TailBucket:
    def __init__(
        self,
        sample_cap: int,
        generator: torch.Generator,
        *,
        nu_floor_delta: float,
        nu_floor_hit_margin: float,
    ) -> None:
        self.sample_cap = int(sample_cap)
        self.generator = generator
        self.nu_floor_delta = float(nu_floor_delta)
        self.nu_floor_hit_margin = float(nu_floor_hit_margin)
        self.count = 0
        self.nu_floor_hits = 0
        self.sums: Dict[str, float] = {key: 0.0 for key in STAT_KEYS}
        self.maxima: Dict[str, float] = {key: float("-inf") for key in STAT_KEYS}
        self.samples: Dict[str, list[Tensor]] = {key: [] for key in STAT_KEYS}
        self.dataset_counts: defaultdict[str, int] = defaultdict(int)
        self.sequence_counts: defaultdict[str, int] = defaultdict(int)
        self.sample_counts: defaultdict[str, int] = defaultdict(int)
        self.sample_max_u: defaultdict[str, float] = defaultdict(float)

    def update(
        self,
        values: Mapping[str, Tensor],
        sample_ids: Tensor,
        sample_meta: Sequence[Mapping[str, Any]],
    ) -> None:
        count = int(values["U_total"].numel())
        if count == 0:
            return
        self.count += count
        self.nu_floor_hits += int(
            (values["nu_minus_3"].detach().float() <= self.nu_floor_delta + self.nu_floor_hit_margin).sum().item()
        )
        for key in STAT_KEYS:
            tensor = values[key].detach().float()
            self.sums[key] += float(tensor.sum().item())
            self.maxima[key] = max(self.maxima[key], float(tensor.max().item()))

        unique_ids, unique_counts = torch.unique(sample_ids.detach().cpu(), return_counts=True)
        for sample_index, pixel_count in zip(unique_ids.tolist(), unique_counts.tolist()):
            meta = sample_meta[int(sample_index)] if int(sample_index) < len(sample_meta) else {}
            dataset = str(meta.get("dataset", "unknown")) if isinstance(meta, Mapping) else "unknown"
            sample_id = str(meta.get("sample_id", f"sample_{sample_index}")) if isinstance(meta, Mapping) else f"sample_{sample_index}"
            parts = sample_id.split(":")
            sequence = str(meta.get("sequence", parts[1] if len(parts) >= 3 else sample_id)) if isinstance(meta, Mapping) else sample_id
            self.dataset_counts[dataset] += int(pixel_count)
            self.sequence_counts[sequence] += int(pixel_count)
            self.sample_counts[sample_id] += int(pixel_count)
            local_u = values["U_total"][sample_ids == int(sample_index)]
            if local_u.numel() > 0:
                self.sample_max_u[sample_id] = max(self.sample_max_u[sample_id], float(local_u.max().item()))

        per_update_cap = max(1, min(self.sample_cap, 30_000))
        indices = _sample_indices(count, per_update_cap, self.generator)
        for key in STAT_KEYS:
            self.samples[key].append(values[key].detach().float().cpu()[indices])

    def finalize(self) -> Dict[str, Any]:
        if self.count <= 0:
            return {"pixel_count": 0}

        rows: Dict[str, Any] = {
            "pixel_count": int(self.count),
            "nu_floor_delta": self.nu_floor_delta,
            "nu_floor_hit_margin": self.nu_floor_hit_margin,
            "nu_floor_hit_rate": self.nu_floor_hits / self.count,
        }
        for key in STAT_KEYS:
            sample = torch.cat(self.samples[key]) if self.samples[key] else torch.empty(0)
            if self.sample_cap > 0 and sample.numel() > self.sample_cap:
                sample = sample[_sample_indices(int(sample.numel()), self.sample_cap, self.generator)]
            rows[f"{key}_mean"] = self.sums[key] / self.count
            rows[f"{key}_max"] = self.maxima[key]
            if sample.numel() > 0:
                quantiles = torch.quantile(sample.float(), torch.tensor([0.01, 0.50, 0.90, 0.99]))
                rows[f"{key}_p1"] = float(quantiles[0].item())
                rows[f"{key}_p50"] = float(quantiles[1].item())
                rows[f"{key}_p90"] = float(quantiles[2].item())
                rows[f"{key}_p99"] = float(quantiles[3].item())

        rows["dataset_distribution"] = dict(sorted(self.dataset_counts.items()))
        rows["sequence_distribution"] = dict(
            sorted(self.sequence_counts.items(), key=lambda item: item[1], reverse=True)[:50]
        )
        rows["top_sample_examples"] = sorted(
            (
                {
                    "sample_id": sample_id,
                    "selected_pixels": count,
                    "max_U_total": self.sample_max_u.get(sample_id, 0.0),
                }
                for sample_id, count in self.sample_counts.items()
            ),
            key=lambda row: (row["selected_pixels"], row["max_U_total"]),
            reverse=True,
        )[:20]
        return rows


def _reference_image(images: Any) -> Tensor:
    if isinstance(images, Tensor):
        return images[:, 0].float() if images.ndim == 5 else images.float()
    if isinstance(images, Sequence) and images:
        first = images[0]
        _require(isinstance(first, Tensor), "Expected first image entry to be a tensor.")
        return first.float()
    raise ValueError("Could not resolve reference image from batch['images'].")


def _extract_maps(outputs: Mapping[str, Any], pred: Tensor, target: Tensor, images: Any) -> Dict[str, Tensor]:
    niw = outputs.get("niw")
    _require(isinstance(niw, Mapping), "Checkpoint did not produce NIW dictionary.")
    c_total = niw["C_total"].float()
    l_matrix = niw["L"].float()
    c00 = c_total[..., 0, 0]
    c01 = c_total[..., 0, 1]
    c11 = c_total[..., 1, 1]
    trace = c00 + c11
    det = (c00 * c11 - c01.square()).clamp_min(EPS)
    disc = ((c00 - c11).square() + 4.0 * c01.square()).clamp_min(EPS).sqrt()
    eig_max = (0.5 * (trace + disc)).clamp_min(EPS)
    eig_min = (0.5 * (trace - disc)).clamp_min(EPS)
    cond = eig_max / eig_min
    corr_uv = c01 / (c00.clamp_min(EPS).sqrt() * c11.clamp_min(EPS).sqrt()).clamp_min(EPS)

    ref_image = _reference_image(images)
    image_grad = _gradient_proxy(ref_image)
    pred_grad = _gradient_proxy(pred.float())
    return {
        "error": torch.linalg.norm(pred - target, dim=1, keepdim=True),
        "flow_mag": torch.linalg.norm(target, dim=1, keepdim=True),
        "U_total": outputs["total_unc"].float(),
        "U_ale": outputs["aleatoric_unc"].float(),
        "U_epi": outputs["epistemic_unc"].float(),
        "kappa": niw["kappa"].float(),
        "nu": niw["nu"].float(),
        "nu_minus_3": (niw["nu"].float() - 3.0).clamp_min(0.0),
        "L11": l_matrix[..., 0, 0].unsqueeze(1),
        "L22": l_matrix[..., 1, 1].unsqueeze(1),
        "L21": l_matrix[..., 1, 0].unsqueeze(1),
        "trace_C_total": trace.unsqueeze(1),
        "det_C_total": det.unsqueeze(1),
        "condition_number_C_total": cond.unsqueeze(1),
        "anisotropy_ratio_C_total": cond.unsqueeze(1),
        "uv_cov_total": c01.unsqueeze(1),
        "abs_uv_cov_total": c01.abs().unsqueeze(1),
        "corr_uv_total": corr_uv.clamp(-1.0, 1.0).unsqueeze(1),
        "ale_ratio": outputs["aleatoric_unc"].float() / outputs["total_unc"].float().clamp_min(EPS),
        "epi_ratio": outputs["epistemic_unc"].float() / outputs["total_unc"].float().clamp_min(EPS),
        "boundary_proxy": image_grad + pred_grad,
    }


def _forward_batch(
    *,
    model: torch.nn.Module,
    batch_cpu: Mapping[str, Any],
    device: torch.device,
    task_type: str,
    iters_per_scale: int,
    max_flow: Optional[float],
) -> tuple[Dict[str, Tensor], Tensor, Tensor, Tensor]:
    batch = _move_batch_to_device(dict(batch_cpu), device)
    outputs = _forward_univec_model(
        model,
        images=batch["images"],
        task_type=task_type,
        iters_per_scale=iters_per_scale,
        use_niw=True,
    )
    outputs = _cast_tree_to_float32(outputs)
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
    maps = _extract_maps(outputs, pred, target, batch["images"])
    finite = effective_valid > 0.5
    for value in maps.values():
        finite = finite & torch.isfinite(value)
    batch_size, _, height, width = effective_valid.shape
    sample_ids = torch.arange(batch_size, device=device, dtype=torch.long).view(batch_size, 1, 1, 1)
    sample_ids = sample_ids.expand(batch_size, 1, height, width)
    return maps, finite, sample_ids, _reference_image(batch["images"]).detach().cpu()


def _collect_threshold_sample(
    *,
    model: torch.nn.Module,
    dataloader: Iterable[Mapping[str, Any]],
    device: torch.device,
    task_type: str,
    iters_per_scale: int,
    max_steps: Optional[int],
    max_flow: Optional[float],
    max_sample_pixels: int,
    nu_floor_delta: float,
    nu_floor_hit_margin: float,
    seed: int,
) -> tuple[int, Tensor, TailBucket]:
    generator = torch.Generator().manual_seed(seed)
    samples: list[Tensor] = []
    random_bucket = TailBucket(
        max_sample_pixels,
        generator,
        nu_floor_delta=nu_floor_delta,
        nu_floor_hit_margin=nu_floor_hit_margin,
    )
    total_valid = 0
    per_step_cap = max(1, int(math.ceil(max_sample_pixels / max(max_steps or 1, 1)))) if max_sample_pixels > 0 else 0
    with torch.no_grad():
        for step_index, batch_cpu in enumerate(dataloader):
            if max_steps is not None and step_index >= max_steps:
                break
            maps, finite, sample_ids, _ = _forward_batch(
                model=model,
                batch_cpu=batch_cpu,
                device=device,
                task_type=task_type,
                iters_per_scale=iters_per_scale,
                max_flow=max_flow,
            )
            u_valid = _map_to_valid(maps["U_total"], finite)
            count = int(u_valid.numel())
            if count == 0:
                continue
            total_valid += count
            idx_cpu = _sample_indices(count, per_step_cap, generator)
            idx = idx_cpu.to(device)
            samples.append(u_valid.detach().float().cpu()[idx_cpu])
            values = {key: _map_to_valid(maps[key], finite)[idx] for key in STAT_KEYS}
            random_bucket.update(
                values,
                sample_ids=_map_to_valid(sample_ids, finite)[idx],
                sample_meta=batch_cpu.get("meta", []) if isinstance(batch_cpu.get("meta", []), Sequence) else [],
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
    _require(total_valid > 0, "No valid pixels found.")
    sample = torch.cat(samples) if samples else torch.empty(0)
    _require(sample.numel() > 0, "No sampled U pixels found.")
    return total_valid, sample, random_bucket


def _save_examples(
    *,
    output_dir: Path,
    batch_cpu: Mapping[str, Any],
    maps: Mapping[str, Tensor],
    finite: Tensor,
    ref_images: Tensor,
    threshold: float,
    group_name: str,
    remaining: int,
) -> int:
    if remaining <= 0:
        return 0
    metas = batch_cpu.get("meta", [])
    saved = 0
    finite_cpu = finite.detach().cpu()
    u_cpu = maps["U_total"].detach().cpu()
    for index in range(ref_images.shape[0]):
        if saved >= remaining:
            break
        mask = (u_cpu[index : index + 1] >= threshold) & finite_cpu[index : index + 1]
        if not bool(mask.any().item()):
            continue
        meta = metas[index] if index < len(metas) and isinstance(metas[index], Mapping) else {}
        sample_id = _sanitize_sample_id(str(meta.get("sample_id", f"sample_{index:06d}")))
        prefix = output_dir / f"{group_name}_{sample_id}"
        valid = finite_cpu[index, 0]
        _save_rgb(prefix.with_name(prefix.name + "_reference.png"), ref_images[index])
        for key in ("error", "U_total", "U_ale", "U_epi", "flow_mag", "condition_number_C_total", "boundary_proxy"):
            _save_gray(prefix.with_name(prefix.name + f"_{key}.png"), maps[key][index, 0].detach().cpu().masked_fill(~valid, 0.0))
        _save_overlay(prefix.with_name(prefix.name + "_mask_overlay.png"), ref_images[index], mask[0, 0].float())
        saved += 1
    return saved


def run_analysis(args: argparse.Namespace) -> Dict[str, Any]:
    device = resolve_device(args.device)
    config = get_train_config(args.config)
    stage = next((candidate for candidate in config.stages if candidate.name == args.stage), None)
    _require(stage is not None, f"Stage '{args.stage}' not found in config '{args.config}'.")
    if args.batch_size is not None:
        _require(args.batch_size > 0, f"--batch-size must be positive, got {args.batch_size}.")
        stage = replace(stage, batch_size=args.batch_size)
    checkpoint = Path(args.checkpoint)
    _require(checkpoint.exists(), f"Checkpoint not found: {checkpoint}")

    model, _ = load_checkpoint_model(checkpoint, device)
    model.evidential_mode = args.evidential_mode
    model.eval()
    nu_min = float(getattr(model, "niw_nu_min", 3.01))
    nu_floor_delta = max(0.0, nu_min - 3.0)
    max_flow = args.max_flow if args.max_flow is not None and args.max_flow > 0 else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, val_loader = build_stage_dataloaders(stage)
    dataloader = val_loader if args.split == "val" else build_stage_dataloaders(stage)[0]
    total_valid, u_sample, random_bucket = _collect_threshold_sample(
        model=model,
        dataloader=dataloader,
        device=device,
        task_type=stage.task_type,
        iters_per_scale=stage.iters_per_scale,
        max_steps=args.max_steps,
        max_flow=max_flow,
        max_sample_pixels=args.max_sample_pixels,
        nu_floor_delta=nu_floor_delta,
        nu_floor_hit_margin=args.nu_floor_hit_margin,
        seed=args.seed,
    )
    thresholds = {
        _format_fraction(fraction): float(torch.quantile(u_sample.float(), 1.0 - fraction).item())
        for fraction in TOP_FRACTIONS
    }
    thresholds["bottom_50pct"] = float(torch.quantile(u_sample.float(), 0.50).item())

    generator = torch.Generator().manual_seed(args.seed + 19)
    buckets = {
        _format_fraction(fraction): TailBucket(
            args.group_sample_cap,
            generator,
            nu_floor_delta=nu_floor_delta,
            nu_floor_hit_margin=args.nu_floor_hit_margin,
        )
        for fraction in TOP_FRACTIONS
    }
    buckets["bottom_50pct"] = TailBucket(
        args.group_sample_cap,
        generator,
        nu_floor_delta=nu_floor_delta,
        nu_floor_hit_margin=args.nu_floor_hit_margin,
    )
    saved_top1 = 0
    saved_top01 = 0
    _, val_loader = build_stage_dataloaders(stage)
    dataloader = val_loader if args.split == "val" else build_stage_dataloaders(stage)[0]
    with torch.no_grad():
        for step_index, batch_cpu in enumerate(dataloader):
            if args.max_steps is not None and step_index >= args.max_steps:
                break
            maps, finite, sample_ids, ref_images = _forward_batch(
                model=model,
                batch_cpu=batch_cpu,
                device=device,
                task_type=stage.task_type,
                iters_per_scale=stage.iters_per_scale,
                max_flow=max_flow,
            )
            sample_meta = batch_cpu.get("meta", []) if isinstance(batch_cpu.get("meta", []), Sequence) else []
            u_valid = _map_to_valid(maps["U_total"], finite)
            sample_ids_valid = _map_to_valid(sample_ids, finite)
            flat_values = {key: _map_to_valid(maps[key], finite) for key in STAT_KEYS}
            for name, threshold in thresholds.items():
                selected = u_valid <= threshold if name == "bottom_50pct" else u_valid >= threshold
                if bool(selected.any().item()):
                    buckets[name].update(
                        {key: value[selected] for key, value in flat_values.items()},
                        sample_ids=sample_ids_valid[selected],
                        sample_meta=sample_meta,
                    )
            if saved_top1 < args.viz_samples:
                saved_top1 += _save_examples(
                    output_dir=output_dir,
                    batch_cpu=batch_cpu,
                    maps=maps,
                    finite=finite,
                    ref_images=ref_images,
                    threshold=thresholds["top_1pct"],
                    group_name="top1pct",
                    remaining=args.viz_samples - saved_top1,
                )
            if saved_top01 < args.viz_samples:
                saved_top01 += _save_examples(
                    output_dir=output_dir,
                    batch_cpu=batch_cpu,
                    maps=maps,
                    finite=finite,
                    ref_images=ref_images,
                    threshold=thresholds["top_0p1pct"],
                    group_name="top0p1pct",
                    remaining=args.viz_samples - saved_top01,
                )
            if device.type == "cuda":
                torch.cuda.empty_cache()

    results = {name: bucket.finalize() for name, bucket in buckets.items()}
    results["random_valid"] = random_bucket.finalize()
    payload = {
        "checkpoint": str(checkpoint),
        "config": args.config,
        "stage": args.stage,
        "split": args.split,
        "max_steps": args.max_steps,
        "max_flow": max_flow,
        "evidential_mode": args.evidential_mode,
        "niw_nu_min": nu_min,
        "nu_floor_delta": nu_floor_delta,
        "nu_floor_hit_margin": args.nu_floor_hit_margin,
        "valid_pixels": int(total_valid),
        "threshold_source": "random_sample_quantile",
        "threshold_sample_pixels": int(u_sample.numel()),
        "thresholds": thresholds,
        "results": results,
        "visualizations": str(output_dir),
    }
    (output_dir / "tail_diagnosis_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def print_summary(payload: Mapping[str, Any]) -> None:
    print(f"summary_json={Path(payload['visualizations']) / 'tail_diagnosis_summary.json'}")
    print(f"visualizations={payload['visualizations']}")
    columns = [
        "group",
        "pixel_count",
        "error_mean",
        "flow_mag_mean",
        "U_total_mean",
        "nu_mean",
        "nu_floor_hit_rate",
        "nu_minus_3_mean",
        "nu_minus_3_p1",
        "nu_minus_3_p50",
        "nu_minus_3_p99",
        "L11_mean",
        "L11_p99",
        "L22_mean",
        "L22_p99",
        "L21_p99",
        "condition_number_C_total_mean",
        "condition_number_C_total_p99",
        "ale_ratio_mean",
    ]
    print("\t".join(columns))
    for name, row in payload["results"].items():
        print("\t".join(str(row.get(col, name if col == "group" else "")) for col in columns))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose NIW parameter tails for top-U pixels.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="optical_flow_standard")
    parser.add_argument("--stage", default="S+Mix")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--device", default=None)
    parser.add_argument("--evidential-mode", choices=["niw", "mvder"], default="niw")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-flow", type=float, default=400.0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-sample-pixels", type=int, default=5_000_000)
    parser.add_argument("--group-sample-cap", type=int, default=200_000)
    parser.add_argument("--viz-samples", type=int, default=8)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--nu-floor-hit-margin", type=float, default=1e-4)
    parser.add_argument("--json-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = run_analysis(args)
    if args.json_only:
        print(json.dumps(payload, indent=2))
    else:
        print_summary(payload)


if __name__ == "__main__":
    main()

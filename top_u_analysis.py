"""Top-uncertainty pixel analysis for evidential vector-field checkpoints."""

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


DEFAULT_OUTPUT_DIR = Path("outputs/uncertainty_eval_viz/smix_niw_only_10k_top_u")
TOP_FRACTIONS = (0.01, 0.005, 0.001)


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


def _downsample_1d(values: Tensor, cap: int, generator: torch.Generator) -> Tensor:
    if cap <= 0 or values.numel() <= cap:
        return values
    indices = _sample_indices(int(values.numel()), int(cap), generator)
    return values[indices]


class StatBucket:
    def __init__(self, sample_cap: int, generator: torch.Generator) -> None:
        self.sample_cap = int(sample_cap)
        self.generator = generator
        self.count = 0
        self.error_sum = 0.0
        self.flow_sum = 0.0
        self.pred_sum = 0.0
        self.u_sum = 0.0
        self.u_ale_sum = 0.0
        self.u_epi_sum = 0.0
        self.error_samples: list[Tensor] = []
        self.flow_samples: list[Tensor] = []
        self.u_samples: list[Tensor] = []
        self.dataset_counts: defaultdict[str, int] = defaultdict(int)
        self.sample_counts: defaultdict[str, int] = defaultdict(int)
        self.sample_max_u: defaultdict[str, float] = defaultdict(float)

    def update(
        self,
        *,
        error: Tensor,
        flow_mag: Tensor,
        pred_mag: Tensor,
        u_total: Tensor,
        u_ale: Tensor,
        u_epi: Tensor,
        sample_ids: Tensor,
        sample_meta: Sequence[Mapping[str, Any]],
    ) -> None:
        count = int(error.numel())
        if count == 0:
            return
        self.count += count
        self.error_sum += float(error.sum().item())
        self.flow_sum += float(flow_mag.sum().item())
        self.pred_sum += float(pred_mag.sum().item())
        self.u_sum += float(u_total.sum().item())
        self.u_ale_sum += float(u_ale.sum().item())
        self.u_epi_sum += float(u_epi.sum().item())

        unique_ids, unique_counts = torch.unique(sample_ids.cpu(), return_counts=True)
        for sample_index, pixel_count in zip(unique_ids.tolist(), unique_counts.tolist()):
            meta = sample_meta[int(sample_index)] if int(sample_index) < len(sample_meta) else {}
            dataset = str(meta.get("dataset", "unknown")) if isinstance(meta, Mapping) else "unknown"
            sample_id = str(meta.get("sample_id", f"sample_{sample_index}")) if isinstance(meta, Mapping) else f"sample_{sample_index}"
            self.dataset_counts[dataset] += int(pixel_count)
            self.sample_counts[sample_id] += int(pixel_count)
            local_u = u_total[sample_ids == int(sample_index)]
            if local_u.numel() > 0:
                self.sample_max_u[sample_id] = max(self.sample_max_u[sample_id], float(local_u.max().item()))

        # Keep per-update samples small; finalize() enforces a global cap again.
        per_update_cap = max(1, min(self.sample_cap, 50_000))
        indices = _sample_indices(count, per_update_cap, self.generator)
        self.error_samples.append(error.detach().float().cpu()[indices])
        self.flow_samples.append(flow_mag.detach().float().cpu()[indices])
        self.u_samples.append(u_total.detach().float().cpu()[indices])

    def finalize(self) -> Dict[str, Any]:
        if self.count <= 0:
            return {
                "pixel_count": 0,
                "mean_epe": float("nan"),
                "median_epe": float("nan"),
                "p90_epe": float("nan"),
                "p99_epe": float("nan"),
                "mean_flow_magnitude": float("nan"),
                "median_flow_magnitude": float("nan"),
                "p90_flow_magnitude": float("nan"),
                "mean_pred_magnitude": float("nan"),
                "mean_U_total": float("nan"),
                "median_U_total": float("nan"),
                "mean_U_ale": float("nan"),
                "mean_U_epi": float("nan"),
                "dataset_distribution": {},
                "top_sample_examples": [],
            }
        error_samples = torch.cat(self.error_samples) if self.error_samples else torch.empty(0)
        flow_samples = torch.cat(self.flow_samples) if self.flow_samples else torch.empty(0)
        u_samples = torch.cat(self.u_samples) if self.u_samples else torch.empty(0)
        error_samples = _downsample_1d(error_samples, self.sample_cap, self.generator)
        flow_samples = _downsample_1d(flow_samples, self.sample_cap, self.generator)
        u_samples = _downsample_1d(u_samples, self.sample_cap, self.generator)

        def quantile(values: Tensor, q: float) -> float:
            if values.numel() == 0:
                return float("nan")
            return float(torch.quantile(values.float(), q).item())

        top_examples = sorted(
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
        )[:10]
        return {
            "pixel_count": int(self.count),
            "mean_epe": self.error_sum / self.count,
            "median_epe": quantile(error_samples, 0.50),
            "p90_epe": quantile(error_samples, 0.90),
            "p99_epe": quantile(error_samples, 0.99),
            "mean_flow_magnitude": self.flow_sum / self.count,
            "median_flow_magnitude": quantile(flow_samples, 0.50),
            "p90_flow_magnitude": quantile(flow_samples, 0.90),
            "mean_pred_magnitude": self.pred_sum / self.count,
            "mean_U_total": self.u_sum / self.count,
            "median_U_total": quantile(u_samples, 0.50),
            "mean_U_ale": self.u_ale_sum / self.count,
            "mean_U_epi": self.u_epi_sum / self.count,
            "dataset_distribution": dict(sorted(self.dataset_counts.items())),
            "top_sample_examples": top_examples,
        }


def _flatten_valid(
    *,
    pred: Tensor,
    target: Tensor,
    outputs: Mapping[str, Any],
    effective_valid: Tensor,
) -> Dict[str, Tensor]:
    error_map = torch.linalg.norm(pred - target, dim=1, keepdim=True)
    flow_mag_map = torch.linalg.norm(target, dim=1, keepdim=True)
    pred_mag_map = torch.linalg.norm(pred, dim=1, keepdim=True)
    u_total = outputs["total_unc"].float()
    u_ale = outputs["aleatoric_unc"].float() if isinstance(outputs.get("aleatoric_unc"), Tensor) else torch.zeros_like(u_total)
    u_epi = outputs["epistemic_unc"].float() if isinstance(outputs.get("epistemic_unc"), Tensor) else torch.zeros_like(u_total)
    finite = (
        torch.isfinite(error_map)
        & torch.isfinite(flow_mag_map)
        & torch.isfinite(pred_mag_map)
        & torch.isfinite(u_total)
        & torch.isfinite(u_ale)
        & torch.isfinite(u_epi)
        & (effective_valid > 0.5)
    )
    batch_size, _, height, width = u_total.shape
    sample_grid = torch.arange(batch_size, device=u_total.device, dtype=torch.long).view(batch_size, 1, 1, 1)
    sample_grid = sample_grid.expand(batch_size, 1, height, width)
    return {
        "error": error_map[finite],
        "flow_mag": flow_mag_map[finite],
        "pred_mag": pred_mag_map[finite],
        "u_total": u_total[finite],
        "u_ale": u_ale[finite],
        "u_epi": u_epi[finite],
        "sample_ids": sample_grid[finite],
        "finite_mask": finite,
        "error_map": error_map,
        "flow_mag_map": flow_mag_map,
        "u_total_map": u_total,
        "u_ale_map": u_ale,
        "u_epi_map": u_epi,
    }


def _forward_batch(
    *,
    model: torch.nn.Module,
    batch_cpu: Mapping[str, Any],
    device: torch.device,
    task_type: str,
    iters_per_scale: int,
    max_flow: Optional[float],
) -> tuple[Mapping[str, Any], Dict[str, Tensor]]:
    batch = _move_batch_to_device(dict(batch_cpu), device)
    outputs = _forward_univec_model(
        model,
        images=batch["images"],
        task_type=task_type,
        iters_per_scale=iters_per_scale,
        use_niw=True,
    )
    outputs = _cast_tree_to_float32(outputs)
    _require(isinstance(outputs.get("total_unc"), Tensor), "Checkpoint did not produce total_unc.")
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
    flat = _flatten_valid(pred=pred, target=target, outputs=outputs, effective_valid=effective_valid)
    flat["effective_valid"] = effective_valid
    return outputs, flat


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
    seed: int,
) -> tuple[int, Tensor, StatBucket]:
    generator = torch.Generator().manual_seed(seed)
    sampled_u: list[Tensor] = []
    random_bucket = StatBucket(sample_cap=max_sample_pixels, generator=generator)
    total_valid = 0
    per_step_cap = max(1, int(math.ceil(max_sample_pixels / max(max_steps or 1, 1)))) if max_sample_pixels > 0 else 0
    with torch.no_grad():
        for step_index, batch_cpu in enumerate(dataloader):
            if max_steps is not None and step_index >= max_steps:
                break
            outputs, flat = _forward_batch(
                model=model,
                batch_cpu=batch_cpu,
                device=device,
                task_type=task_type,
                iters_per_scale=iters_per_scale,
                max_flow=max_flow,
            )
            count = int(flat["u_total"].numel())
            if count == 0:
                continue
            total_valid += count
            indices_cpu = _sample_indices(count, per_step_cap, generator)
            indices = indices_cpu.to(flat["u_total"].device)
            sampled_u.append(flat["u_total"].detach().float().cpu()[indices_cpu])
            metas = batch_cpu.get("meta", [])
            random_bucket.update(
                error=flat["error"][indices],
                flow_mag=flat["flow_mag"][indices],
                pred_mag=flat["pred_mag"][indices],
                u_total=flat["u_total"][indices],
                u_ale=flat["u_ale"][indices],
                u_epi=flat["u_epi"][indices],
                sample_ids=flat["sample_ids"][indices],
                sample_meta=metas if isinstance(metas, Sequence) else [],
            )
            del outputs
            if device.type == "cuda":
                torch.cuda.empty_cache()
    _require(total_valid > 0, "No valid pixels found.")
    u_sample = torch.cat(sampled_u) if sampled_u else torch.empty(0)
    _require(u_sample.numel() > 0, "No sampled uncertainty pixels found.")
    if max_sample_pixels > 0 and u_sample.numel() > max_sample_pixels:
        indices = torch.randperm(u_sample.numel(), generator=generator)[:max_sample_pixels]
        u_sample = u_sample[indices]
    return total_valid, u_sample, random_bucket


def _save_top_u_visualizations(
    *,
    output_dir: Path,
    batch_cpu: Mapping[str, Any],
    flat: Mapping[str, Tensor],
    top_threshold: float,
    remaining: int,
) -> int:
    if remaining <= 0:
        return 0
    metas = batch_cpu.get("meta", [])
    ref_images = batch_cpu["images"][0].detach().cpu()
    valid = flat["effective_valid"].detach().cpu() > 0.5
    error = flat["error_map"].detach().cpu()
    flow_mag = flat["flow_mag_map"].detach().cpu()
    u_total = flat["u_total_map"].detach().cpu()
    u_ale = flat["u_ale_map"].detach().cpu()
    u_epi = flat["u_epi_map"].detach().cpu()
    saved = 0
    for index in range(int(ref_images.shape[0])):
        if saved >= remaining:
            break
        top_mask = (u_total[index : index + 1] >= top_threshold) & valid[index : index + 1]
        if not bool(top_mask.any().item()):
            continue
        meta = metas[index] if index < len(metas) and isinstance(metas[index], Mapping) else {}
        sample_id = _sanitize_sample_id(str(meta.get("sample_id", f"sample_{index:06d}")))
        prefix = output_dir / sample_id
        mask = valid[index, 0]
        _save_rgb(prefix.with_name(prefix.name + "_reference.png"), ref_images[index])
        _save_gray(prefix.with_name(prefix.name + "_epe.png"), error[index, 0].masked_fill(~mask, 0.0))
        _save_gray(prefix.with_name(prefix.name + "_U_total.png"), u_total[index, 0].masked_fill(~mask, 0.0))
        _save_gray(prefix.with_name(prefix.name + "_U_ale.png"), u_ale[index, 0].masked_fill(~mask, 0.0))
        _save_gray(prefix.with_name(prefix.name + "_U_epi.png"), u_epi[index, 0].masked_fill(~mask, 0.0))
        _save_gray(prefix.with_name(prefix.name + "_flow_mag.png"), flow_mag[index, 0].masked_fill(~mask, 0.0))
        _save_overlay(prefix.with_name(prefix.name + "_top1pct_U_overlay.png"), ref_images[index], top_mask[0, 0].float())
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
    _, val_loader = build_stage_dataloaders(stage)
    dataloader = val_loader if args.split == "val" else build_stage_dataloaders(stage)[0]
    _require(dataloader is not None, f"Stage '{args.stage}' does not define split '{args.split}'.")
    checkpoint = Path(args.checkpoint)
    _require(checkpoint.exists(), f"Checkpoint not found: {checkpoint}")

    model, _ = load_checkpoint_model(checkpoint, device)
    _require(args.evidential_mode in {"nig", "niw", "mvder"}, f"Unsupported evidential_mode='{args.evidential_mode}'.")
    model.evidential_mode = args.evidential_mode
    model.eval()
    max_flow = args.max_flow if args.max_flow is not None and args.max_flow > 0 else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_valid, u_sample, random_bucket = _collect_threshold_sample(
        model=model,
        dataloader=dataloader,
        device=device,
        task_type=stage.task_type,
        iters_per_scale=stage.iters_per_scale,
        max_steps=args.max_steps,
        max_flow=max_flow,
        max_sample_pixels=args.max_sample_pixels,
        seed=args.seed,
    )
    thresholds = {
        _format_fraction(fraction): float(torch.quantile(u_sample.float(), 1.0 - fraction).item())
        for fraction in TOP_FRACTIONS
    }
    thresholds["bottom_50pct"] = float(torch.quantile(u_sample.float(), 0.50).item())

    generator = torch.Generator().manual_seed(args.seed + 17)
    buckets = {
        _format_fraction(fraction): StatBucket(args.group_sample_cap, generator)
        for fraction in TOP_FRACTIONS
    }
    buckets["bottom_50pct"] = StatBucket(args.group_sample_cap, generator)
    saved_viz = 0
    _, val_loader = build_stage_dataloaders(stage)
    dataloader = val_loader if args.split == "val" else build_stage_dataloaders(stage)[0]
    with torch.no_grad():
        for step_index, batch_cpu in enumerate(dataloader):
            if args.max_steps is not None and step_index >= args.max_steps:
                break
            outputs, flat = _forward_batch(
                model=model,
                batch_cpu=batch_cpu,
                device=device,
                task_type=stage.task_type,
                iters_per_scale=stage.iters_per_scale,
                max_flow=max_flow,
            )
            metas = batch_cpu.get("meta", [])
            sample_meta = metas if isinstance(metas, Sequence) else []
            for name, threshold in thresholds.items():
                if name == "bottom_50pct":
                    selected = flat["u_total"] <= threshold
                else:
                    selected = flat["u_total"] >= threshold
                if not bool(selected.any().item()):
                    continue
                buckets[name].update(
                    error=flat["error"][selected],
                    flow_mag=flat["flow_mag"][selected],
                    pred_mag=flat["pred_mag"][selected],
                    u_total=flat["u_total"][selected],
                    u_ale=flat["u_ale"][selected],
                    u_epi=flat["u_epi"][selected],
                    sample_ids=flat["sample_ids"][selected],
                    sample_meta=sample_meta,
                )
            if saved_viz < args.viz_samples:
                saved_viz += _save_top_u_visualizations(
                    output_dir=output_dir,
                    batch_cpu=batch_cpu,
                    flat=flat,
                    top_threshold=thresholds["top_1pct"],
                    remaining=args.viz_samples - saved_viz,
                )
            del outputs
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
        "valid_pixels": int(total_valid),
        "threshold_source": "random_sample_quantile",
        "threshold_sample_pixels": int(u_sample.numel()),
        "thresholds": thresholds,
        "results": results,
        "visualizations": str(output_dir),
    }
    (output_dir / "top_u_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def print_summary(payload: Mapping[str, Any]) -> None:
    print(f"summary_json={Path(payload['visualizations']) / 'top_u_summary.json'}")
    print(f"visualizations={payload['visualizations']}")
    print("group\tpixel_count\tmean_epe\tmedian_epe\tp90_epe\tp99_epe\tmean_flow\tp90_flow\tmean_U\tmedian_U\tmean_U_ale\tmean_U_epi")
    for name, row in payload["results"].items():
        print(
            "\t".join(
                [
                    name,
                    str(int(row["pixel_count"])),
                    f"{row['mean_epe']:.6f}",
                    f"{row['median_epe']:.6f}",
                    f"{row['p90_epe']:.6f}",
                    f"{row['p99_epe']:.6f}",
                    f"{row['mean_flow_magnitude']:.6f}",
                    f"{row['p90_flow_magnitude']:.6f}",
                    f"{row['mean_U_total']:.6f}",
                    f"{row['median_U_total']:.6f}",
                    f"{row['mean_U_ale']:.6f}",
                    f"{row['mean_U_epi']:.6f}",
                ]
            )
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze whether top-U evidential pixels correspond to high-error regions.")
    parser.add_argument("--checkpoint", required=True, help="Evidential checkpoint to evaluate.")
    parser.add_argument("--config", default="optical_flow_standard", help="Named training config.")
    parser.add_argument("--stage", default="S+Mix", help="Stage to evaluate.")
    parser.add_argument("--split", choices=["train", "val"], default="val", help="Split to evaluate.")
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda or cpu.")
    parser.add_argument("--evidential-mode", choices=["nig", "niw", "mvder"], default="niw", help="Evidential head to evaluate.")
    parser.add_argument("--max-steps", type=int, default=100, help="Number of dataloader batches to evaluate.")
    parser.add_argument("--max-flow", type=float, default=400.0, help="Max optical-flow magnitude for valid masking.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override stage batch size for analysis only.")
    parser.add_argument("--max-sample-pixels", type=int, default=5_000_000, help="Pixels sampled to estimate U thresholds.")
    parser.add_argument("--group-sample-cap", type=int, default=1_000_000, help="Per-group sample cap for quantile stats.")
    parser.add_argument("--viz-samples", type=int, default=8, help="Number of top-U samples to visualize.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for pixel sampling.")
    parser.add_argument("--json-only", action="store_true", help="Only print JSON payload.")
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

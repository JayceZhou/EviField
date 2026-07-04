"""Uncertainty-quality evaluation for EviField evidential checkpoints.

This script compares pixel-wise vector error against total NIW uncertainty.
It is intentionally separate from evaluate.py so the training/evaluation path
stays unchanged while uncertainty diagnostics are still easy to run.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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
from evidential import niw_risk_score_map

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional dependency
    Image = None


DEFAULT_COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
DEFAULT_OUTPUT_DIR = Path("outputs/uncertainty_eval_viz")
EPS = 1e-12


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _parse_group(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--group must use NAME=/path/to/checkpoint.pt")
    name, path = value.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name:
        raise argparse.ArgumentTypeError("group name cannot be empty")
    if not path:
        raise argparse.ArgumentTypeError("checkpoint path cannot be empty")
    return name, Path(path)


def _sanitize_sample_id(sample_id: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in sample_id)


def _pearson_corr(x: Tensor, y: Tensor) -> float:
    if x.numel() < 2:
        return float("nan")
    x = x.double()
    y = y.double()
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt((x.square().sum() * y.square().sum()).clamp_min(EPS))
    return float((x * y).sum().div(denom).item())


def _rank_1d(x: Tensor) -> Tensor:
    # Average-tie ranks are unnecessary for continuous uncertainty/error maps.
    order = torch.argsort(x, stable=True)
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(x.numel(), dtype=torch.float64)
    return ranks


def spearman_corr(x: Tensor, y: Tensor) -> float:
    if x.numel() < 2:
        return float("nan")
    return _pearson_corr(_rank_1d(x), _rank_1d(y))


def binned_error_by_uncertainty(error: Tensor, uncertainty: Tensor, num_bins: int) -> List[Dict[str, float]]:
    _require(num_bins > 0, f"num_bins must be positive, got {num_bins}.")
    if error.numel() == 0:
        return []
    order = torch.argsort(uncertainty)
    chunks = torch.tensor_split(order, min(num_bins, max(int(order.numel()), 1)))
    rows: List[Dict[str, float]] = []
    for bin_id, chunk in enumerate(chunks):
        if chunk.numel() == 0:
            continue
        u_values = uncertainty[chunk]
        e_values = error[chunk]
        rows.append(
            {
                "bin_id": float(bin_id),
                "U_mean": float(u_values.mean().item()),
                "error_mean": float(e_values.mean().item()),
                "error_median": float(torch.quantile(e_values.float(), 0.50).item()),
                "pixel_count": float(chunk.numel()),
                "pixel_ratio": float(chunk.numel() / max(int(error.numel()), 1)),
            }
        )
    return rows


def risk_coverage_curve(
    error: Tensor,
    uncertainty: Tensor,
    coverages: Sequence[float],
) -> Tuple[Dict[str, float], Dict[str, float], float]:
    if error.numel() == 0:
        empty = {f"{coverage:.2f}": float("nan") for coverage in coverages}
        return empty, dict(empty), float("nan")
    uncertainty_order = torch.argsort(uncertainty)
    oracle_order = torch.argsort(error)
    uncertainty_sorted_error = error[uncertainty_order]
    oracle_sorted_error = error[oracle_order]
    uncertainty_risk: Dict[str, float] = {}
    oracle_risk: Dict[str, float] = {}
    diffs: List[float] = []
    total = int(error.numel())
    for coverage in coverages:
        coverage = float(coverage)
        _require(0.0 < coverage <= 1.0, f"coverage must be in (0, 1], got {coverage}.")
        keep = max(1, int(math.ceil(total * coverage)))
        key = f"{coverage:.2f}"
        unc_value = float(uncertainty_sorted_error[:keep].mean().item())
        oracle_value = float(oracle_sorted_error[:keep].mean().item())
        uncertainty_risk[key] = unc_value
        oracle_risk[key] = oracle_value
        diffs.append(max(unc_value - oracle_value, 0.0))
    ause = float(sum(diffs) / max(len(diffs), 1))
    return uncertainty_risk, oracle_risk, ause


def uncertainty_distribution(error: Tensor, uncertainty: Tensor, exact_u_mean: float, exact_u_max: float) -> Dict[str, float]:
    if uncertainty.numel() == 0:
        return {
            "U_total_mean": exact_u_mean,
            "U_total_p50": float("nan"),
            "U_total_p90": float("nan"),
            "U_total_p95": float("nan"),
            "U_total_p99": float("nan"),
            "U_total_max": exact_u_max,
        }
    quantiles = torch.quantile(uncertainty.float(), torch.tensor([0.50, 0.90, 0.95, 0.99]))
    return {
        "U_total_mean": exact_u_mean,
        "U_total_p50": float(quantiles[0].item()),
        "U_total_p90": float(quantiles[1].item()),
        "U_total_p95": float(quantiles[2].item()),
        "U_total_p99": float(quantiles[3].item()),
        "U_total_max": exact_u_max,
    }


def _uncertainty_only_distribution(
    values: Tensor,
    *,
    exact_mean: float,
    exact_max: float,
    prefix: str,
) -> Dict[str, float]:
    if values.numel() == 0:
        return {
            f"{prefix}_mean": exact_mean,
            f"{prefix}_p50": float("nan"),
            f"{prefix}_p90": float("nan"),
            f"{prefix}_p95": float("nan"),
            f"{prefix}_p99": float("nan"),
            f"{prefix}_max": exact_max,
        }
    quantiles = torch.quantile(values.float(), torch.tensor([0.50, 0.90, 0.95, 0.99]))
    return {
        f"{prefix}_mean": exact_mean,
        f"{prefix}_p50": float(quantiles[0].item()),
        f"{prefix}_p90": float(quantiles[1].item()),
        f"{prefix}_p95": float(quantiles[2].item()),
        f"{prefix}_p99": float(quantiles[3].item()),
        f"{prefix}_max": exact_max,
    }


def _normalize_array(array: Any) -> Any:
    _require(np is not None, "NumPy is required for visualization.")
    array = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros_like(array, dtype=np.float32)
    finite_values = array[finite]
    low = float(finite_values.min())
    high = float(finite_values.max())
    if high <= low:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((array - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _save_gray(path: Path, array: Any) -> None:
    _require(np is not None and Image is not None, "NumPy and Pillow are required for visualization.")
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = _normalize_array(array)
    Image.fromarray((normalized * 255.0).astype(np.uint8), mode="L").save(path)


def _save_rgb(path: Path, image: Tensor) -> None:
    _require(np is not None and Image is not None, "NumPy and Pillow are required for visualization.")
    path.parent.mkdir(parents=True, exist_ok=True)
    array = image.detach().cpu().float()
    if array.shape[0] == 1:
        array = array.repeat(3, 1, 1)
    array = array[:3].permute(1, 2, 0).numpy()
    array = _normalize_array(array)
    Image.fromarray((array * 255.0).astype(np.uint8), mode="RGB").save(path)


def _save_overlay(path: Path, image: Tensor, heat: Tensor, alpha: float = 0.55) -> None:
    _require(np is not None and Image is not None, "NumPy and Pillow are required for visualization.")
    path.parent.mkdir(parents=True, exist_ok=True)
    image_array = image.detach().cpu().float()
    if image_array.shape[0] == 1:
        image_array = image_array.repeat(3, 1, 1)
    image_array = image_array[:3].permute(1, 2, 0).numpy()
    image_array = _normalize_array(image_array)
    heat_array = _normalize_array(heat.detach().cpu().float().numpy())
    overlay = image_array.copy()
    overlay[..., 0] = (1.0 - alpha) * overlay[..., 0] + alpha * heat_array
    overlay[..., 1] = (1.0 - alpha) * overlay[..., 1]
    overlay[..., 2] = (1.0 - alpha) * overlay[..., 2]
    Image.fromarray((np.clip(overlay, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(path)


def _save_visualizations(
    *,
    output_dir: Path,
    group_name: str,
    batch: Mapping[str, Any],
    outputs: Mapping[str, Any],
    error_map: Tensor,
    valid_mask: Tensor,
    remaining: int,
) -> int:
    if remaining <= 0:
        return 0
    group_dir = output_dir / group_name
    metas = batch.get("meta", [])
    ref_images = batch["images"][0].detach().cpu()
    total_unc = outputs["total_unc"].detach().cpu()
    aleatoric_unc = outputs.get("aleatoric_unc")
    epistemic_unc = outputs.get("epistemic_unc")
    if isinstance(aleatoric_unc, Tensor):
        aleatoric_unc = aleatoric_unc.detach().cpu()
    if isinstance(epistemic_unc, Tensor):
        epistemic_unc = epistemic_unc.detach().cpu()
    error_cpu = error_map.detach().cpu()
    valid_cpu = valid_mask.detach().cpu()
    saved = 0
    for index in range(min(int(ref_images.shape[0]), remaining)):
        meta = metas[index] if index < len(metas) and isinstance(metas[index], Mapping) else {}
        sample_id = _sanitize_sample_id(str(meta.get("sample_id", f"sample_{index:06d}")))
        prefix = group_dir / sample_id
        mask = valid_cpu[index, 0] > 0.5
        error = error_cpu[index, 0].masked_fill(~mask, 0.0)
        uncertainty = total_unc[index, 0].masked_fill(~mask, 0.0)
        _save_rgb(prefix.with_name(prefix.name + "_reference.png"), ref_images[index])
        _save_gray(prefix.with_name(prefix.name + "_epe.png"), error)
        _save_gray(prefix.with_name(prefix.name + "_U_total.png"), uncertainty)
        _save_overlay(prefix.with_name(prefix.name + "_U_total_overlay.png"), ref_images[index], uncertainty)
        if isinstance(aleatoric_unc, Tensor):
            _save_gray(prefix.with_name(prefix.name + "_U_ale.png"), aleatoric_unc[index, 0].masked_fill(~mask, 0.0))
        if isinstance(epistemic_unc, Tensor):
            _save_gray(prefix.with_name(prefix.name + "_U_epi.png"), epistemic_unc[index, 0].masked_fill(~mask, 0.0))
        saved += 1
    return saved


def _sample_pixels(
    error: Tensor,
    uncertainty: Tensor,
    max_samples: int,
    generator: torch.Generator,
) -> Tuple[Tensor, Tensor]:
    error_cpu = error.detach().float().cpu()
    uncertainty_cpu = uncertainty.detach().float().cpu()
    if max_samples <= 0 or error_cpu.numel() <= max_samples:
        return error_cpu, uncertainty_cpu
    indices = torch.randperm(error_cpu.numel(), generator=generator)[:max_samples]
    return error_cpu[indices], uncertainty_cpu[indices]


def _sample_aligned_tensors(
    tensors: Sequence[Tensor],
    max_samples: int,
    generator: torch.Generator,
) -> List[Tensor]:
    cpu_tensors = [tensor.detach().float().cpu() for tensor in tensors]
    if not cpu_tensors:
        return []
    count = int(cpu_tensors[0].numel())
    if max_samples <= 0 or count <= max_samples:
        return cpu_tensors
    indices = torch.randperm(count, generator=generator)[:max_samples]
    return [tensor[indices] for tensor in cpu_tensors]


def evaluate_group(
    *,
    name: str,
    checkpoint: Path,
    dataloader: Iterable[Mapping[str, Any]],
    device: torch.device,
    task_type: str,
    iters_per_scale: int,
    evidential_mode: str,
    max_steps: Optional[int],
    max_flow: Optional[float],
    max_sample_pixels: int,
    num_bins: int,
    coverages: Sequence[float],
    output_dir: Path,
    viz_samples: int,
    seed: int,
    risk_score_mode: str,
) -> Dict[str, Any]:
    _require(checkpoint.exists(), f"Checkpoint not found for group '{name}': {checkpoint}")
    model, _ = load_checkpoint_model(checkpoint, device)
    _require(evidential_mode in {"nig", "niw", "mvder"}, f"Unsupported evidential_mode='{evidential_mode}'.")
    model.evidential_mode = evidential_mode
    model.eval()

    generator = torch.Generator().manual_seed(seed)
    sample_cap_per_step = 0
    if max_sample_pixels > 0:
        denominator = max_steps if max_steps is not None and max_steps > 0 else 1
        sample_cap_per_step = max(1, int(math.ceil(max_sample_pixels / denominator)))

    sampled_errors: List[Tensor] = []
    sampled_uncertainties: List[Tensor] = []
    sampled_aleatoric: List[Tensor] = []
    sampled_epistemic: List[Tensor] = []
    exact_error_sum = 0.0
    exact_uncertainty_sum = 0.0
    exact_aleatoric_sum = 0.0
    exact_epistemic_sum = 0.0
    exact_valid_count = 0.0
    exact_uncertainty_max = 0.0
    exact_aleatoric_max = 0.0
    exact_epistemic_max = 0.0
    saved_viz = 0

    with torch.no_grad():
        for step_index, batch_cpu in enumerate(dataloader):
            if max_steps is not None and step_index >= max_steps:
                break
            batch = _move_batch_to_device(dict(batch_cpu), device)
            outputs = _forward_univec_model(
                model,
                images=batch["images"],
                task_type=task_type,
                iters_per_scale=iters_per_scale,
                use_niw=True,
            )
            outputs = _cast_tree_to_float32(outputs)
            _require(isinstance(outputs.get("total_unc"), Tensor), f"Group '{name}' did not produce total_unc.")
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
            if isinstance(outputs.get("niw"), Mapping):
                uncertainty_map = niw_risk_score_map(outputs, risk_score_mode).float()
            else:
                _require(risk_score_mode == "trace", "abs_uv/crp risk modes require NIW outputs.")
                uncertainty_map = outputs["total_unc"].float()
            aleatoric_map = outputs.get("aleatoric_unc")
            epistemic_map = outputs.get("epistemic_unc")
            if not isinstance(aleatoric_map, Tensor):
                aleatoric_map = torch.zeros_like(uncertainty_map)
            else:
                aleatoric_map = aleatoric_map.float()
            if not isinstance(epistemic_map, Tensor):
                epistemic_map = torch.zeros_like(uncertainty_map)
            else:
                epistemic_map = epistemic_map.float()
            finite_mask = (
                torch.isfinite(error_map)
                & torch.isfinite(uncertainty_map)
                & torch.isfinite(aleatoric_map)
                & torch.isfinite(epistemic_map)
                & (effective_valid > 0.5)
            )
            if not bool(finite_mask.any().item()):
                continue

            valid_errors = error_map[finite_mask]
            valid_uncertainties = uncertainty_map[finite_mask]
            valid_aleatoric = aleatoric_map[finite_mask]
            valid_epistemic = epistemic_map[finite_mask]
            exact_error_sum += float(valid_errors.sum().item())
            exact_uncertainty_sum += float(valid_uncertainties.sum().item())
            exact_aleatoric_sum += float(valid_aleatoric.sum().item())
            exact_epistemic_sum += float(valid_epistemic.sum().item())
            exact_valid_count += float(valid_errors.numel())
            exact_uncertainty_max = max(exact_uncertainty_max, float(valid_uncertainties.max().item()))
            exact_aleatoric_max = max(exact_aleatoric_max, float(valid_aleatoric.max().item()))
            exact_epistemic_max = max(exact_epistemic_max, float(valid_epistemic.max().item()))

            sampled_error, sampled_uncertainty, sampled_ale, sampled_epi = _sample_aligned_tensors(
                [valid_errors, valid_uncertainties, valid_aleatoric, valid_epistemic],
                sample_cap_per_step,
                generator,
            )
            sampled_errors.append(sampled_error)
            sampled_uncertainties.append(sampled_uncertainty)
            sampled_aleatoric.append(sampled_ale)
            sampled_epistemic.append(sampled_epi)

            if saved_viz < viz_samples:
                viz_outputs = dict(outputs)
                viz_outputs["total_unc"] = uncertainty_map
                saved_viz += _save_visualizations(
                    output_dir=output_dir,
                    group_name=name,
                    batch=batch_cpu,
                    outputs=viz_outputs,
                    error_map=error_map,
                    valid_mask=effective_valid,
                    remaining=viz_samples - saved_viz,
                )

    _require(exact_valid_count > 0.0, f"No valid pixels evaluated for group '{name}'.")
    errors = torch.cat(sampled_errors) if sampled_errors else torch.empty(0)
    uncertainties = torch.cat(sampled_uncertainties) if sampled_uncertainties else torch.empty(0)
    aleatoric_values = torch.cat(sampled_aleatoric) if sampled_aleatoric else torch.empty(0)
    epistemic_values = torch.cat(sampled_epistemic) if sampled_epistemic else torch.empty(0)
    if max_sample_pixels > 0 and errors.numel() > max_sample_pixels:
        indices = torch.randperm(errors.numel(), generator=generator)[:max_sample_pixels]
        errors = errors[indices]
        uncertainties = uncertainties[indices]
        aleatoric_values = aleatoric_values[indices]
        epistemic_values = epistemic_values[indices]

    val_epe = exact_error_sum / exact_valid_count
    exact_u_mean = exact_uncertainty_sum / exact_valid_count
    exact_ale_mean = exact_aleatoric_sum / exact_valid_count
    exact_epi_mean = exact_epistemic_sum / exact_valid_count
    pearson = _pearson_corr(errors, uncertainties)
    spearman = spearman_corr(errors, uncertainties)
    binned = binned_error_by_uncertainty(errors, uncertainties, num_bins=num_bins)
    risk, oracle_risk, ause = risk_coverage_curve(errors, uncertainties, coverages)
    distribution = uncertainty_distribution(errors, uncertainties, exact_u_mean, exact_uncertainty_max)
    aleatoric_distribution = _uncertainty_only_distribution(
        aleatoric_values,
        exact_mean=exact_ale_mean,
        exact_max=exact_aleatoric_max,
        prefix="U_ale",
    )
    epistemic_distribution = _uncertainty_only_distribution(
        epistemic_values,
        exact_mean=exact_epi_mean,
        exact_max=exact_epistemic_max,
        prefix="U_epi",
    )
    return {
        "group": name,
        "checkpoint": str(checkpoint),
        "risk_score_mode": risk_score_mode,
        "samples": int(errors.numel()),
        "valid_pixels_exact": exact_valid_count,
        "val_epe": val_epe,
        "spearman_error_U": spearman,
        "pearson_error_U": pearson,
        "risk_coverage": risk,
        "oracle_risk_coverage": oracle_risk,
        "ause": ause,
        "binned_epe_vs_uncertainty": binned,
        "uncertainty_distribution": distribution,
        "aleatoric_distribution": aleatoric_distribution,
        "epistemic_distribution": epistemic_distribution,
        "viz_dir": str(output_dir / name),
    }


def _format_float(value: Any, digits: int = 6) -> str:
    if not isinstance(value, (float, int)) or not math.isfinite(float(value)):
        return "nan"
    return f"{float(value):.{digits}f}"


def print_summary(results: Sequence[Mapping[str, Any]]) -> None:
    headers = [
        "group",
        "val_epe",
        "spearman_error_U",
        "pearson_error_U",
        "risk_epe@100",
        "risk_epe@80",
        "risk_epe@50",
        "risk_epe@20",
        "U_mean",
        "U_p95",
        "U_p99",
        "U_max",
    ]
    print("\t".join(headers))
    for result in results:
        risk = result["risk_coverage"]
        dist = result["uncertainty_distribution"]
        row = [
            str(result["group"]),
            _format_float(result["val_epe"]),
            _format_float(result["spearman_error_U"]),
            _format_float(result["pearson_error_U"]),
            _format_float(risk.get("1.00")),
            _format_float(risk.get("0.80")),
            _format_float(risk.get("0.50")),
            _format_float(risk.get("0.20")),
            _format_float(dist.get("U_total_mean")),
            _format_float(dist.get("U_total_p95")),
            _format_float(dist.get("U_total_p99")),
            _format_float(dist.get("U_total_max")),
        ]
        print("\t".join(row))

    for result in results:
        print(f"\n[binned] group={result['group']}")
        print("bin_id\tU_mean\terror_mean\terror_median\tpixel_ratio\tpixel_count")
        for row in result["binned_epe_vs_uncertainty"]:
            print(
                "\t".join(
                    [
                        str(int(row["bin_id"])),
                        _format_float(row["U_mean"]),
                        _format_float(row["error_mean"]),
                        _format_float(row.get("error_median")),
                        _format_float(row.get("pixel_ratio")),
                        str(int(row["pixel_count"])),
                    ]
                )
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate uncertainty quality for NIW checkpoints.")
    parser.add_argument("--config", default="optical_flow_standard", help="Named training config.")
    parser.add_argument("--stage", default="C", help="Stage to evaluate, e.g. C, T, S+Mix.")
    parser.add_argument("--split", choices=["train", "val"], default="val", help="Split to evaluate.")
    parser.add_argument(
        "--group",
        action="append",
        type=_parse_group,
        required=True,
        help="Group spec NAME=/path/to/checkpoint.pt. Repeat for comparisons.",
    )
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda or cpu.")
    parser.add_argument("--evidential-mode", choices=["nig", "niw", "mvder"], default="niw", help="Evidential head to evaluate.")
    parser.add_argument("--risk-score-mode", choices=["trace", "abs_uv", "crp"], default="trace", help="Scalar risk score used for Spearman/AUSE/risk metrics.")
    parser.add_argument("--max-steps", type=int, default=20, help="Number of dataloader batches to evaluate.")
    parser.add_argument("--max-flow", type=float, default=400.0, help="Max optical-flow magnitude for valid masking.")
    parser.add_argument(
        "--max-sample-pixels",
        type=int,
        default=5_000_000,
        help="Max valid pixels sampled for rank/bin/risk metrics. Use 0 to keep all evaluated pixels.",
    )
    parser.add_argument("--bins", type=int, default=10, help="Number of equal-count uncertainty bins.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override stage batch size for evaluation only.")
    parser.add_argument("--viz-samples", type=int, default=3, help="Number of samples to visualize per group.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for JSON and visualization outputs.")
    parser.add_argument("--seed", type=int, default=123, help="Deterministic pixel-sampling seed.")
    parser.add_argument("--json-only", action="store_true", help="Only print JSON payload.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    config = get_train_config(args.config)
    stage = next((candidate for candidate in config.stages if candidate.name == args.stage), None)
    _require(stage is not None, f"Stage '{args.stage}' not found in config '{args.config}'.")
    if args.batch_size is not None:
        _require(args.batch_size > 0, f"--batch-size must be positive, got {args.batch_size}.")
        stage = replace(stage, batch_size=args.batch_size)
    train_loader, val_loader = build_stage_dataloaders(stage)
    dataloader = train_loader if args.split == "train" else val_loader
    _require(dataloader is not None, f"Stage '{args.stage}' does not define split '{args.split}'.")
    max_flow = args.max_flow if args.max_flow is not None and args.max_flow > 0 else None

    results = []
    for name, checkpoint in args.group:
        # Rebuild the deterministic dataloader for each group so every group sees the same batches.
        torch.manual_seed(args.seed)
        train_loader, val_loader = build_stage_dataloaders(stage)
        group_loader = train_loader if args.split == "train" else val_loader
        _require(group_loader is not None, f"Stage '{args.stage}' does not define split '{args.split}'.")
        results.append(
            evaluate_group(
                name=name,
                checkpoint=checkpoint,
                dataloader=group_loader,
                device=device,
                task_type=stage.task_type,
                iters_per_scale=stage.iters_per_scale,
                evidential_mode=args.evidential_mode,
                max_steps=args.max_steps,
                max_flow=max_flow,
                max_sample_pixels=args.max_sample_pixels,
                num_bins=args.bins,
                coverages=DEFAULT_COVERAGES,
                output_dir=output_dir,
                viz_samples=args.viz_samples,
                seed=args.seed,
                risk_score_mode=args.risk_score_mode,
            )
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "config": args.config,
        "stage": args.stage,
        "split": args.split,
        "max_steps": args.max_steps,
        "max_flow": max_flow,
        "evidential_mode": args.evidential_mode,
        "risk_score_mode": args.risk_score_mode,
        "max_sample_pixels": args.max_sample_pixels,
        "output_dir": str(output_dir),
        "results": results,
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.json_only:
        print(json.dumps(payload, indent=2))
    else:
        print_summary(results)
        print(f"\nsummary_json={output_dir / 'summary.json'}")
        print(f"visualizations={output_dir}")


if __name__ == "__main__":
    main()

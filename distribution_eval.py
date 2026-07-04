"""Distribution-quality evaluation for dense evidential vector-field checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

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
    resolve_iters_per_scale,
)
from evidential import gaussian_nll_2d, nig_student_t_nll_diag_2d, niw_student_t_nll_2d

try:
    from scipy.stats import chi2, f as fisher_f
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("distribution_eval.py requires scipy for credible-region thresholds.") from exc


EPS = 1e-6
DEFAULT_COVERAGES = (0.50, 0.80, 0.90, 0.95)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _stage_loader(config_name: str, stage_name: str, split: str, batch_size: int | None) -> tuple[Iterable[Mapping[str, Any]], Any]:
    config = get_train_config(config_name)
    stage = next((candidate for candidate in config.stages if candidate.name == stage_name), None)
    _require(stage is not None, f"Stage '{stage_name}' not found in config '{config_name}'.")
    if batch_size is not None:
        _require(batch_size > 0, f"batch_size must be positive, got {batch_size}.")
        stage = replace(stage, batch_size=batch_size)
    train_loader, val_loader = build_stage_dataloaders(stage)
    loader = train_loader if split == "train" else val_loader
    _require(loader is not None, f"Split '{split}' is unavailable for stage '{stage.name}'.")
    return loader, stage


def _sample_indices(count: int, cap: int, generator: torch.Generator) -> Tensor:
    if cap <= 0 or count <= cap:
        return torch.arange(count, dtype=torch.long)
    return torch.randperm(count, generator=generator)[:cap]


def _safe_logdet_2x2(matrix: Tensor) -> Tensor:
    sign, logabsdet = torch.linalg.slogdet(matrix)
    return torch.where(sign > 0.0, logabsdet, torch.full_like(logabsdet, math.log(EPS)))


def _niw_exact_nll_and_sample_stats(
    *,
    niw: Mapping[str, Tensor],
    target: Tensor,
    valid: Tensor,
    sample_indices: Tensor,
    coverages: Sequence[float],
) -> tuple[Tensor, dict[str, Tensor]]:
    nll_map, _ = niw_student_t_nll_2d(
        niw["mean"],
        niw["kappa"],
        niw["nu"],
        niw["Psi"],
        target,
        valid_mask=None,
        eps=EPS,
    )

    valid_flat = valid[:, 0].reshape(-1)
    sampled = sample_indices.to(device=target.device)
    mean = niw["mean"].float()
    residual = (target.float() - mean).permute(0, 2, 3, 1).reshape(-1, 2)[valid_flat][sampled]
    kappa = niw["kappa"].float().reshape(-1)[valid_flat][sampled].clamp_min(EPS)
    nu = niw["nu"].float().reshape(-1)[valid_flat][sampled].clamp_min(3.0 + EPS)
    psi = niw["Psi"].float().reshape(-1, 2, 2)[valid_flat][sampled]

    dof = (nu - 1.0).clamp_min(2.0 + EPS)
    scale = ((kappa + 1.0) / (kappa * dof)).clamp_min(EPS)
    scale_matrix = scale[:, None, None] * psi
    eye = torch.eye(2, device=target.device, dtype=scale_matrix.dtype).view(1, 2, 2)
    scale_matrix = scale_matrix + EPS * eye
    solved = torch.linalg.solve(scale_matrix, residual.unsqueeze(-1)).squeeze(-1)
    mahalanobis = (residual * solved).sum(dim=1).clamp_min(0.0)
    logdet_scale = _safe_logdet_2x2(scale_matrix)
    sqrt_det_scale = torch.exp(0.5 * logdet_scale).clamp_min(0.0)

    dof_cpu = dof.detach().cpu().numpy()
    stats: dict[str, Tensor] = {"mahalanobis": mahalanobis.detach()}
    for level in coverages:
        threshold_np = 2.0 * fisher_f.ppf(float(level), 2.0, dof_cpu)
        threshold = torch.as_tensor(threshold_np, device=target.device, dtype=mahalanobis.dtype)
        threshold = torch.nan_to_num(threshold, nan=float("inf"), posinf=float("inf"), neginf=0.0).clamp_min(0.0)
        stats[f"cover_{int(round(100 * level))}"] = (mahalanobis <= threshold).float().detach()
        stats[f"area_{int(round(100 * level))}"] = (math.pi * threshold * sqrt_det_scale).detach()
    return nll_map, stats


def _nig_exact_nll_and_sample_stats(
    *,
    nig: Mapping[str, Tensor],
    target: Tensor,
    valid: Tensor,
    sample_indices: Tensor,
    coverages: Sequence[float],
) -> tuple[Tensor, dict[str, Tensor]]:
    nll_map, _ = nig_student_t_nll_diag_2d(
        nig["mean"],
        nig["v"],
        nig["alpha"],
        nig["beta"],
        target,
        valid_mask=None,
        eps=EPS,
    )
    valid_flat = valid[:, 0].reshape(-1)
    sampled = sample_indices.to(device=target.device)
    residual = (target.float() - nig["mean"].float()).permute(0, 2, 3, 1).reshape(-1, 2)[valid_flat][sampled]
    diag_total = nig["diag_total"].float().permute(0, 2, 3, 1).reshape(-1, 2)[valid_flat][sampled].clamp_min(EPS)
    mahalanobis = (residual.square() / diag_total).sum(dim=1).clamp_min(0.0)
    sqrt_det_cov = torch.sqrt(diag_total[:, 0] * diag_total[:, 1]).clamp_min(0.0)

    stats: dict[str, Tensor] = {"mahalanobis": mahalanobis.detach()}
    for level in coverages:
        threshold = float(chi2.ppf(float(level), df=2))
        threshold_tensor = torch.full_like(mahalanobis, threshold)
        stats[f"cover_{int(round(100 * level))}"] = (mahalanobis <= threshold_tensor).float().detach()
        stats[f"area_{int(round(100 * level))}"] = (math.pi * threshold_tensor * sqrt_det_cov).detach()
    return nll_map, stats


def _gaussian_exact_nll_and_sample_stats(
    *,
    gaussian: Mapping[str, Tensor],
    target: Tensor,
    valid: Tensor,
    sample_indices: Tensor,
    coverages: Sequence[float],
) -> tuple[Tensor, dict[str, Tensor]]:
    nll_map, _ = gaussian_nll_2d(
        gaussian["mean"],
        gaussian["covariance"],
        target,
        valid_mask=None,
        eps=EPS,
    )
    valid_flat = valid[:, 0].reshape(-1)
    sampled = sample_indices.to(device=target.device)
    residual = (target.float() - gaussian["mean"].float()).permute(0, 2, 3, 1).reshape(-1, 2)[valid_flat][sampled]
    covariance = gaussian["covariance"].float().reshape(-1, 2, 2)[valid_flat][sampled]
    eye = torch.eye(2, device=target.device, dtype=covariance.dtype).view(1, 2, 2)
    covariance = covariance + EPS * eye
    solved = torch.linalg.solve(covariance, residual.unsqueeze(-1)).squeeze(-1)
    mahalanobis = (residual * solved).sum(dim=1).clamp_min(0.0)
    logdet_cov = _safe_logdet_2x2(covariance)
    sqrt_det_cov = torch.exp(0.5 * logdet_cov).clamp_min(0.0)

    stats: dict[str, Tensor] = {"mahalanobis": mahalanobis.detach()}
    for level in coverages:
        threshold = float(chi2.ppf(float(level), df=2))
        threshold_tensor = torch.full_like(mahalanobis, threshold)
        stats[f"cover_{int(round(100 * level))}"] = (mahalanobis <= threshold_tensor).float().detach()
        stats[f"area_{int(round(100 * level))}"] = (math.pi * threshold_tensor * sqrt_det_cov).detach()
    return nll_map, stats


def _parse_run(spec: str) -> dict[str, str]:
    parts = spec.split("|")
    _require(
        len(parts) == 6,
        "--run must have format name|task|evidential_mode|config|stage|checkpoint",
    )
    name, task, mode, config, stage, checkpoint = parts
    _require(task in {"optical_flow", "ltem"}, f"Unsupported task '{task}'.")
    _require(mode in {"nig", "niw", "mvder", "gaussian"}, f"Unsupported evidential_mode '{mode}'.")
    return {
        "name": name,
        "task": task,
        "evidential_mode": mode,
        "config": config,
        "stage": stage,
        "checkpoint": checkpoint,
    }


def evaluate_run(
    run: Mapping[str, str],
    *,
    device: torch.device,
    split: str,
    max_steps: int | None,
    max_flow: float | None,
    batch_size: int | None,
    max_sample_pixels: int,
    coverages: Sequence[float],
    seed: int,
) -> dict[str, Any]:
    checkpoint = Path(run["checkpoint"])
    _require(checkpoint.exists(), f"Checkpoint not found: {checkpoint}")
    model, payload = load_checkpoint_model(checkpoint, device)
    model.evidential_mode = run["evidential_mode"]
    model.eval()
    dataloader, stage = _stage_loader(run["config"], run["stage"], split, batch_size)
    iters_per_scale = resolve_iters_per_scale(payload, None) or stage.iters_per_scale

    generator = torch.Generator().manual_seed(seed)
    denominator = max_steps if max_steps is not None and max_steps > 0 else 1
    sample_cap_per_step = max(1, int(math.ceil(max_sample_pixels / denominator))) if max_sample_pixels > 0 else 0

    valid_count_total = 0.0
    sampled_count_total = 0
    nll_sum = 0.0
    epe_sum = 0.0
    mae_sum = 0.0
    nonfinite_count = 0
    cover_sums = {level: 0.0 for level in coverages}
    area_sums = {level: 0.0 for level in coverages}

    with torch.no_grad():
        for step_index, batch_cpu in enumerate(dataloader):
            if max_steps is not None and step_index >= max_steps:
                break
            batch = _move_batch_to_device(dict(batch_cpu), device)
            outputs = _forward_univec_model(
                model,
                images=batch["images"],
                task_type=stage.task_type,
                iters_per_scale=iters_per_scale,
                use_niw=True,
            )
            outputs = _cast_tree_to_float32(outputs)
            pred = outputs["pred_field"].float()
            target = batch["target"].float()
            valid_mask = batch.get("valid_mask")
            valid_mask = valid_mask.float() if isinstance(valid_mask, Tensor) else None
            valid = build_effective_valid_mask(
                pred,
                target,
                valid_mask,
                max_flow=max_flow,
                is_flow=stage.task_type == "optical_flow",
            )
            finite = (valid > 0.5) & torch.isfinite(pred).all(dim=1, keepdim=True) & torch.isfinite(target).all(dim=1, keepdim=True)
            if not bool(finite.any().item()):
                continue
            valid_flat = finite[:, 0].reshape(-1)
            count = int(valid_flat.sum().item())
            sample_indices = _sample_indices(count, sample_cap_per_step, generator)

            if run["evidential_mode"] == "nig":
                nig = outputs.get("nig")
                _require(isinstance(nig, Mapping), f"{run['name']} did not produce NIG outputs.")
                nll_map, sampled = _nig_exact_nll_and_sample_stats(
                    nig=nig,
                    target=target,
                    valid=finite,
                    sample_indices=sample_indices,
                    coverages=coverages,
                )
                coverage_family = "diagonal covariance chi-square ellipse (NIG approximation)"
            elif run["evidential_mode"] == "gaussian":
                gaussian = outputs.get("gaussian")
                _require(isinstance(gaussian, Mapping), f"{run['name']} did not produce Gaussian outputs.")
                nll_map, sampled = _gaussian_exact_nll_and_sample_stats(
                    gaussian=gaussian,
                    target=target,
                    valid=finite,
                    sample_indices=sample_indices,
                    coverages=coverages,
                )
                coverage_family = "Gaussian covariance ellipse with chi-square threshold"
            else:
                niw = outputs.get("niw")
                _require(isinstance(niw, Mapping), f"{run['name']} did not produce NIW outputs.")
                nll_map, sampled = _niw_exact_nll_and_sample_stats(
                    niw=niw,
                    target=target,
                    valid=finite,
                    sample_indices=sample_indices,
                    coverages=coverages,
                )
                coverage_family = "Student-t scale ellipse with F threshold"

            nll_valid = nll_map[finite]
            error = torch.linalg.norm(pred - target, dim=1, keepdim=True)[finite]
            mae = (pred - target).abs().mean(dim=1, keepdim=True)[finite]
            nll_sum += float(nll_valid.sum().item())
            epe_sum += float(error.sum().item())
            mae_sum += float(mae.sum().item())
            valid_count_total += float(count)
            sample_count = int(sample_indices.numel())
            sampled_count_total += sample_count
            nonfinite_count += int((~torch.isfinite(pred)).sum().item())

            for level in coverages:
                key = int(round(100 * level))
                cover_sums[level] += float(sampled[f"cover_{key}"].sum().item())
                area_sums[level] += float(sampled[f"area_{key}"].sum().item())

            if device.type == "cuda":
                torch.cuda.empty_cache()

    _require(valid_count_total > 0.0, f"No valid pixels evaluated for {run['name']}.")
    _require(sampled_count_total > 0, f"No sampled pixels evaluated for {run['name']}.")
    result: dict[str, Any] = {
        "name": run["name"],
        "task": run["task"],
        "evidential_mode": run["evidential_mode"],
        "config": run["config"],
        "stage": run["stage"],
        "split": split,
        "checkpoint": str(checkpoint),
        "nll": nll_sum / valid_count_total,
        "epe": epe_sum / valid_count_total,
        "mae": mae_sum / valid_count_total,
        "valid_pixels": int(valid_count_total),
        "sampled_pixels": int(sampled_count_total),
        "nonfinite_count": int(nonfinite_count),
        "coverage_family": coverage_family,
    }
    ece_terms = []
    for level in coverages:
        key = int(round(100 * level))
        coverage_value = cover_sums[level] / float(sampled_count_total)
        area_value = area_sums[level] / float(sampled_count_total)
        result[f"coverage_{key}"] = coverage_value
        result[f"coverage_error_{key}"] = coverage_value - float(level)
        result[f"mean_ellipse_area_{key}"] = area_value
        ece_terms.append(abs(coverage_value - float(level)))
    result["coverage_ece"] = sum(ece_terms) / max(len(ece_terms), 1)
    result["mean_ellipse_area"] = result.get("mean_ellipse_area_90", result[f"mean_ellipse_area_{int(round(100 * coverages[-1]))}"])
    return result


def _format_float(value: Any) -> str:
    if not isinstance(value, (float, int)):
        return str(value)
    value = float(value)
    if abs(value) >= 1e4 or (abs(value) > 0 and abs(value) < 1e-3):
        return f"{value:.6g}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def write_summary(path: Path, rows: Sequence[Mapping[str, Any]], coverages: Sequence[float]) -> None:
    cov_cols = [f"coverage_{int(round(100 * level))}" for level in coverages]
    area_cols = [f"mean_ellipse_area_{int(round(100 * level))}" for level in coverages]
    columns = ["name", "task", "evidential_mode", "nll", "epe", "mae", *cov_cols, "coverage_ece", *area_cols, "valid_pixels", "sampled_pixels", "coverage_family"]
    lines = ["# Distribution Evaluation", "", "| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(_format_float(row.get(column, "")) for column in columns) + " |")
    lines.append("")
    lines.append("NLL is averaged over all valid evaluated pixels. Coverage and ellipse area are estimated on the sampled valid pixels listed per row.")
    lines.append("NIW/MvDER rows use Student-t scale ellipses with F-distribution thresholds. NIG rows use a diagonal covariance chi-square ellipse approximation because the predictive distribution factorizes by component.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NLL and credible ellipse coverage for evidential vector-field checkpoints.")
    parser.add_argument("--run", action="append", required=True, help="Format: name|task|evidential_mode|config|stage|checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-flow", type=float, default=400.0)
    parser.add_argument("--max-sample-pixels", type=int, default=5_000_000)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--coverages", default="0.50,0.80,0.90,0.95")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    coverages = tuple(float(item) for item in args.coverages.split(",") if item.strip())
    _require(all(0.0 < level < 1.0 for level in coverages), f"Invalid coverages: {coverages}")
    runs = [_parse_run(spec) for spec in args.run]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    rows = [
        evaluate_run(
            run,
            device=device,
            split=args.split,
            max_steps=args.max_steps,
            max_flow=args.max_flow,
            batch_size=args.batch_size,
            max_sample_pixels=args.max_sample_pixels,
            coverages=coverages,
            seed=args.seed,
        )
        for run in runs
    ]

    coverage_keys = [int(round(100 * level)) for level in coverages]
    columns = [
        "name",
        "task",
        "evidential_mode",
        "config",
        "stage",
        "split",
        "checkpoint",
        "nll",
        "epe",
        "mae",
        *[f"coverage_{key}" for key in coverage_keys],
        *[f"coverage_error_{key}" for key in coverage_keys],
        "coverage_ece",
        "mean_ellipse_area",
        *[f"mean_ellipse_area_{key}" for key in coverage_keys],
        "valid_pixels",
        "sampled_pixels",
        "nonfinite_count",
        "coverage_family",
    ]
    _write_csv(output_dir / "metrics.csv", rows, columns)
    (output_dir / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_summary(output_dir / "summary.md", rows, coverages)
    print(f"[done] wrote {output_dir}")


if __name__ == "__main__":
    main()

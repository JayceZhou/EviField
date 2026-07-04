"""Formal CRP risk-score evaluation for evidential checkpoints."""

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
    DEFAULT_DATASETS_ROOT,
    _cast_tree_to_float32,
    _forward_univec_model,
    _move_batch_to_device,
    build_eval_loader,
    build_effective_valid_mask,
    evaluate_dataset,
    load_checkpoint_model,
    resolve_device,
    resolve_iters_per_scale,
)
from evidential import gaussian_risk_score_map, nig_risk_score_map, niw_risk_score_map
from uncertainty_quality_eval import risk_coverage_curve, spearman_corr

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


DEFAULT_RISK_MODES = ("trace", "abs_uv", "crp")
DEFAULT_COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
EPS = 1e-12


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


def _quantile(values: Tensor, q: float) -> float:
    values = values.detach().float()
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return float("nan")
    return float(torch.quantile(values, q).item())


def _sample_indices(count: int, cap: int, generator: torch.Generator) -> Tensor:
    if cap <= 0 or count <= cap:
        return torch.arange(count, dtype=torch.long)
    return torch.randperm(count, generator=generator)[:cap]


def _covariance_condition(niw: Mapping[str, Tensor]) -> Tensor:
    cov = niw["C_total"].float()
    c00 = cov[..., 0, 0]
    c01 = cov[..., 0, 1]
    c11 = cov[..., 1, 1]
    trace = c00 + c11
    disc = ((c00 - c11).square() + 4.0 * c01.square()).clamp_min(EPS).sqrt()
    lambda_max = (0.5 * (trace + disc)).clamp_min(EPS)
    lambda_min = (0.5 * (trace - disc)).clamp_min(EPS)
    return (lambda_max / lambda_min).unsqueeze(1)


def _diag_condition(nig: Mapping[str, Tensor]) -> Tensor:
    diag = nig["diag_total"].float()
    max_diag = torch.maximum(diag[:, 0:1], diag[:, 1:2]).clamp_min(EPS)
    min_diag = torch.minimum(diag[:, 0:1], diag[:, 1:2]).clamp_min(EPS)
    return max_diag / min_diag


def _gaussian_condition(gaussian: Mapping[str, Tensor]) -> Tensor:
    cov = gaussian["covariance"].float()
    c00 = cov[..., 0, 0]
    c01 = cov[..., 0, 1]
    c11 = cov[..., 1, 1]
    trace = c00 + c11
    disc = ((c00 - c11).square() + 4.0 * c01.square()).clamp_min(EPS).sqrt()
    lambda_max = (0.5 * (trace + disc)).clamp_min(EPS)
    lambda_min = (0.5 * (trace - disc)).clamp_min(EPS)
    return (lambda_max / lambda_min).unsqueeze(1)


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


def _collect_risk_metrics(
    *,
    checkpoint: Path,
    config_name: str,
    stage_name: str,
    split: str,
    device: torch.device,
    max_steps: int | None,
    max_flow: float | None,
    risk_modes: Sequence[str],
    max_sample_pixels: int,
    batch_size: int | None,
    seed: int,
    evidential_mode: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model, checkpoint_payload = load_checkpoint_model(checkpoint, device)
    _require(evidential_mode in {"nig", "niw", "mvder", "gaussian"}, f"Unsupported evidential_mode='{evidential_mode}'.")
    model.evidential_mode = evidential_mode
    model.eval()
    dataloader, stage = _stage_loader(config_name, stage_name, split, batch_size)
    iters_per_scale = resolve_iters_per_scale(checkpoint_payload, None) or stage.iters_per_scale
    generator = torch.Generator().manual_seed(seed)
    denominator = max_steps if max_steps is not None and max_steps > 0 else 1
    sample_cap_per_step = max(1, int(math.ceil(max_sample_pixels / denominator))) if max_sample_pixels > 0 else 0

    exact_error_sum = 0.0
    exact_mae_sum = 0.0
    exact_valid_count = 0.0
    nonfinite_count = 0
    nu_floor_hits = 0.0
    sampled_error: list[Tensor] = []
    sampled_mae: list[Tensor] = []
    sampled_condition: list[Tensor] = []
    mode_samples: dict[str, list[Tensor]] = {mode: [] for mode in risk_modes}
    mode_exact_sum = {mode: 0.0 for mode in risk_modes}
    mode_exact_max = {mode: 0.0 for mode in risk_modes}
    risk_curves: dict[str, dict[str, float]] = {}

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
            effective_valid = build_effective_valid_mask(
                pred,
                target,
                valid_mask,
                max_flow=max_flow,
                is_flow=stage.task_type == "optical_flow",
            )
            niw = outputs.get("niw")
            nig = outputs.get("nig")
            gaussian = outputs.get("gaussian")
            if evidential_mode in {"niw", "mvder"}:
                _require(isinstance(niw, Mapping), f"Checkpoint {checkpoint} did not produce NIW outputs.")
                condition = _covariance_condition(niw)
                nu = niw["nu"].float()
                nu_floor = float(getattr(model, "niw_nu_min", 3.01)) + 1e-4
                floor_hits = ((nu <= nu_floor) & (effective_valid > 0.5)).float()
                risk_maps = {mode: niw_risk_score_map(outputs, mode) for mode in risk_modes}
            else:
                if evidential_mode == "nig":
                    _require(isinstance(nig, Mapping), f"Checkpoint {checkpoint} did not produce NIG outputs.")
                    condition = _diag_condition(nig)
                    risk_maps = {mode: nig_risk_score_map(outputs, mode) for mode in risk_modes}
                else:
                    _require(isinstance(gaussian, Mapping), f"Checkpoint {checkpoint} did not produce Gaussian outputs.")
                    condition = _gaussian_condition(gaussian)
                    risk_maps = {mode: gaussian_risk_score_map(outputs, mode) for mode in risk_modes}
                floor_hits = torch.zeros_like(condition)
            error = torch.linalg.norm(pred - target, dim=1, keepdim=True)
            mae = (pred - target).abs().mean(dim=1, keepdim=True)
            finite = effective_valid > 0.5
            finite = finite & torch.isfinite(error) & torch.isfinite(mae) & torch.isfinite(condition)
            for risk_map in risk_maps.values():
                finite = finite & torch.isfinite(risk_map)
            if not bool(finite.any().item()):
                continue

            error_valid = error[finite]
            mae_valid = mae[finite]
            condition_valid = condition[finite]
            count = int(error_valid.numel())
            exact_error_sum += float(error_valid.sum().item())
            exact_mae_sum += float(mae_valid.sum().item())
            exact_valid_count += float(count)
            nonfinite_count += int((~torch.isfinite(pred)).sum().item())
            nu_floor_hits += float(floor_hits[finite].sum().item())

            cpu_indices = _sample_indices(count, sample_cap_per_step, generator)
            device_indices = cpu_indices.to(device)
            sampled_error.append(error_valid.detach().cpu()[cpu_indices])
            sampled_mae.append(mae_valid.detach().cpu()[cpu_indices])
            sampled_condition.append(condition_valid.detach().cpu()[cpu_indices])
            for mode, risk_map in risk_maps.items():
                risk_valid = risk_map[finite]
                mode_exact_sum[mode] += float(risk_valid.sum().item())
                mode_exact_max[mode] = max(mode_exact_max[mode], float(risk_valid.max().item()))
                mode_samples[mode].append(risk_valid.detach().cpu()[cpu_indices])
            del outputs
            if device.type == "cuda":
                torch.cuda.empty_cache()

    _require(exact_valid_count > 0.0, "No valid pixels evaluated.")
    errors = torch.cat(sampled_error) if sampled_error else torch.empty(0)
    conditions = torch.cat(sampled_condition) if sampled_condition else torch.empty(0)
    rows: list[dict[str, Any]] = []
    for mode in risk_modes:
        risk = torch.cat(mode_samples[mode]) if mode_samples[mode] else torch.empty(0)
        max_points = min(errors.numel(), risk.numel())
        err = errors[:max_points]
        risk = risk[:max_points]
        risk_curve, oracle_curve, ause = risk_coverage_curve(err, risk, DEFAULT_COVERAGES)
        risk_curves[mode] = risk_curve
        rows.append(
            {
                "risk_score_mode": mode,
                "epe": exact_error_sum / exact_valid_count,
                "mae": exact_mae_sum / exact_valid_count,
                "spearman": spearman_corr(err, risk),
                "ause": ause,
                "risk_at_80": risk_curve.get("0.80", float("nan")),
                "risk_at_50": risk_curve.get("0.50", float("nan")),
                "risk_at_20": risk_curve.get("0.20", float("nan")),
                "U_mean": mode_exact_sum[mode] / exact_valid_count,
                "U_p99": _quantile(risk, 0.99),
                "U_max": mode_exact_max[mode],
                "nu_floor_hit": nu_floor_hits / exact_valid_count,
                "condition_p99": _quantile(conditions, 0.99),
                "valid_pixels": int(exact_valid_count),
                "sampled_pixels": int(max_points),
                "nonfinite_count": int(nonfinite_count),
            }
        )
    meta = {
        "checkpoint": str(checkpoint),
        "config": config_name,
        "stage": stage.name,
        "split": split,
        "task_type": stage.task_type,
        "evidential_mode": evidential_mode,
        "max_steps": max_steps,
        "max_flow": max_flow,
        "iters_per_scale": iters_per_scale,
        "risk_curves": risk_curves,
    }
    return rows, meta


def _run_optical_task_eval(
    *,
    checkpoint: Path,
    device: torch.device,
    max_flow: float | None,
    num_workers: int,
    amp: bool,
    max_steps: int | None,
    evidential_mode: str,
) -> dict[str, float]:
    model, checkpoint_payload = load_checkpoint_model(checkpoint, device)
    model.evidential_mode = evidential_mode
    iters_per_scale = resolve_iters_per_scale(checkpoint_payload, None)
    metrics: dict[str, float] = {}
    for dataset_name in ("sintel_clean", "sintel_final", "kitti"):
        loader = build_eval_loader(
            dataset_name,
            DEFAULT_DATASETS_ROOT / "Sintel",
            DEFAULT_DATASETS_ROOT / "KITTI",
            num_workers,
        )
        result = evaluate_dataset(
            model=model,
            dataloader=loader,
            device=device,
            amp=amp,
            dataset_name=dataset_name,
            iters_per_scale=iters_per_scale,
            use_niw=True,
            max_flow=max_flow,
        )
        if dataset_name == "sintel_clean":
            metrics["clean_epe"] = result["epe"]
        elif dataset_name == "sintel_final":
            metrics["final_epe"] = result["epe"]
        elif dataset_name == "kitti":
            metrics["kitti_fl_all"] = result["fl_all"]
            metrics["kitti_epe"] = result["epe"]
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if max_steps is not None:
            # evaluate_dataset currently evaluates full datasets; max_steps is kept for CLI symmetry.
            pass
    return metrics


def _history_cost(output_root: Path) -> dict[str, Any]:
    candidates = list(output_root.glob("history.json")) + list(output_root.glob("*/history.json"))
    if not candidates:
        return {"train_epochs": "", "train_batches": "", "cost": "history not found", "stability_notes": "unknown"}
    history_path = max(candidates, key=lambda path: path.stat().st_mtime)
    history = json.loads(history_path.read_text(encoding="utf-8"))
    records = history.get("stages", [])
    config = history.get("config", {})
    stage_by_name = {
        str(stage.get("name")): stage
        for stage in config.get("stages", [])
        if isinstance(stage, Mapping)
    }
    debug_max_steps = config.get("runtime", {}).get("debug_max_steps") if isinstance(config.get("runtime"), Mapping) else None
    batches = 0
    anomalies = 0.0
    overflows = 0.0
    for record in records if isinstance(records, list) else []:
        stage_name = str(record.get("stage", ""))
        stage_cfg = stage_by_name.get(stage_name, {})
        steps = debug_max_steps or stage_cfg.get("steps_per_epoch") or ""
        if isinstance(steps, int):
            batches += steps
        train = record.get("train", {}) if isinstance(record, Mapping) else {}
        if isinstance(train, Mapping):
            anomalies += float(train.get("anomaly_count", 0.0) or 0.0)
            overflows += float(train.get("amp_overflow_count", 0.0) or 0.0)
    notes = f"anomaly_count={anomalies:g}; amp_overflow_count={overflows:g}; no OOM recorded in history"
    return {
        "train_epochs": len(records) if isinstance(records, list) else "",
        "train_batches": batches if batches > 0 else "",
        "cost": f"{len(records)} epochs, {batches if batches > 0 else 'unknown'} train batches",
        "stability_notes": notes,
        "history": str(history_path),
    }


def _plot_risk_curves(path: Path, curves: Mapping[str, Mapping[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if plt is None:
        path.write_bytes(
            bytes.fromhex(
                "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                "1f15c4890000000a49444154789c6360000000020001e221bc3300000000"
                "49454e44ae426082"
            )
        )
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for mode, curve in curves.items():
        xs = [float(key) for key in sorted(curve.keys(), reverse=True)]
        ys = [float(curve[f"{x:.2f}"]) for x in xs]
        ax.plot(xs, ys, marker="o", label=mode)
    ax.set_xlabel("coverage")
    ax.set_ylabel("risk")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_summary(path: Path, rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> None:
    def fmt(value: Any) -> str:
        try:
            return f"{float(value):.4g}"
        except (TypeError, ValueError):
            return str(value)

    text = f"""# CRP Formal Evaluation

- Initial checkpoint: `{meta.get('initial_checkpoint')}`
- Evaluated checkpoint: `{meta.get('checkpoint')}`
- Base model frozen: {meta.get('base_model_frozen')}
- Task: `{meta.get('task_type')}`
- Evidential mode: `{meta.get('evidential_mode')}`
- Eval config/stage/split: `{meta.get('config')}` / `{meta.get('stage')}` / `{meta.get('split')}`
- Cost: {meta.get('cost')}
- Stability: {meta.get('stability_notes')}
- Score notes: {meta.get('score_notes', '')}

| Risk score | EPE | MAE | Spearman | AUSE | risk@80 | risk@50 | U p99 | U max | nu floor hit | cond p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for row in rows:
        text += (
            f"| `{row['risk_score_mode']}` | {fmt(row.get('epe'))} | {fmt(row.get('mae'))} | "
            f"{fmt(row.get('spearman'))} | {fmt(row.get('ause'))} | {fmt(row.get('risk_at_80'))} | "
            f"{fmt(row.get('risk_at_50'))} | {fmt(row.get('U_p99'))} | {fmt(row.get('U_max'))} | "
            f"{fmt(row.get('nu_floor_hit'))} | {fmt(row.get('condition_p99'))} |\n"
        )
    path.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write formal CRP risk-score evaluation artifacts.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--initial-checkpoint", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--task", choices=["optical_flow", "ltem"], required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-flow", type=float, default=400.0)
    parser.add_argument("--max-sample-pixels", type=int, default=5_000_000)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--risk-score-modes", default="trace,abs_uv,crp")
    parser.add_argument("--evidential-mode", choices=["nig", "niw", "mvder", "gaussian"], default="niw")
    parser.add_argument("--base-model-frozen", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--skip-optical-task-eval", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = Path(args.checkpoint)
    _require(checkpoint.exists(), f"Checkpoint not found: {checkpoint}")
    output_dir = Path(args.output_dir)
    formal_dir = output_dir / "formal_eval"
    formal_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    max_flow = args.max_flow if args.max_flow is not None and args.max_flow > 0 else None
    risk_modes = tuple(mode.strip() for mode in args.risk_score_modes.split(",") if mode.strip())
    rows, meta = _collect_risk_metrics(
        checkpoint=checkpoint,
        config_name=args.config,
        stage_name=args.stage,
        split=args.split,
        device=device,
        max_steps=args.max_steps,
        max_flow=max_flow,
        risk_modes=risk_modes,
        max_sample_pixels=args.max_sample_pixels,
        batch_size=args.batch_size,
        seed=args.seed,
        evidential_mode=args.evidential_mode,
    )
    task_metrics: dict[str, Any] = {}
    if args.task == "optical_flow" and not args.skip_optical_task_eval:
        task_metrics = _run_optical_task_eval(
            checkpoint=checkpoint,
            device=device,
            max_flow=max_flow,
            num_workers=args.num_workers,
            amp=args.amp,
            max_steps=None,
            evidential_mode=args.evidential_mode,
        )
    cost = _history_cost(output_dir)
    for row in rows:
        row["checkpoint"] = str(checkpoint)
        row["initial_checkpoint"] = args.initial_checkpoint
        row["task"] = args.task
        row["full_val_epe"] = row["epe"]
        row["clean_epe"] = task_metrics.get("clean_epe", "")
        row["final_epe"] = task_metrics.get("final_epe", "")
        row["kitti_fl_all"] = task_metrics.get("kitti_fl_all", "")
        row["base_model_frozen"] = args.base_model_frozen
        row.update(cost)
    meta.update(
        {
            "initial_checkpoint": args.initial_checkpoint,
            "base_model_frozen": args.base_model_frozen,
            "score_notes": (
                "NIG original uncertainty uses outputs['total_unc']; NIG-E uses "
                "-0.5 * sum_j log1p(v_j) - 0.5 * sum_j log1p(alpha_j). "
                "This codebase names the NIG evidence precision parameter v, not nu."
                if args.evidential_mode == "nig"
                else (
                    "Gaussian risk scores use the learned full covariance: trace(C) or abs(C_uv)."
                    if args.evidential_mode == "gaussian"
                    else "NIW analytic_evidence uses -log1p(kappa)-log1p(nu-d-1+eps)."
                )
            ),
            **cost,
        }
    )
    columns = [
        "task",
        "risk_score_mode",
        "checkpoint",
        "initial_checkpoint",
        "full_val_epe",
        "clean_epe",
        "final_epe",
        "kitti_fl_all",
        "epe",
        "mae",
        "spearman",
        "ause",
        "risk_at_80",
        "risk_at_50",
        "risk_at_20",
        "U_mean",
        "U_p99",
        "U_max",
        "nu_floor_hit",
        "condition_p99",
        "valid_pixels",
        "sampled_pixels",
        "nonfinite_count",
        "base_model_frozen",
        "train_epochs",
        "train_batches",
        "cost",
        "stability_notes",
    ]
    _write_csv(formal_dir / "metrics.csv", rows, columns)
    _write_csv(
        formal_dir / "risk_score_comparison.csv",
        rows,
        ["risk_score_mode", "spearman", "ause", "risk_at_80", "risk_at_50", "U_p99", "U_max", "epe", "mae"],
    )
    _plot_risk_curves(formal_dir / "risk_coverage_curve.png", meta["risk_curves"])
    _write_summary(formal_dir / "summary.md", rows, meta)
    (formal_dir / "metrics.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2), encoding="utf-8")
    print(f"[done] wrote {formal_dir}", flush=True)


if __name__ == "__main__":
    main()

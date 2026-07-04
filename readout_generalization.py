"""Cross-domain risk-readout generalization for frozen dense NIW checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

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
from evidential import niw_covariance_risk_features, niw_risk_score_map
from uncertainty_quality_eval import risk_coverage_curve, spearman_corr


DEFAULT_COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
EPS = 1e-6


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


def _sample_indices(count: int, cap: int, generator: torch.Generator) -> Tensor:
    if cap <= 0 or count <= cap:
        return torch.arange(count, dtype=torch.long)
    return torch.randperm(count, generator=generator)[:cap]


def _feature_dim(feature_set: str) -> int:
    normalized = feature_set.lower().replace("-", "_")
    dims = {
        "covariance": 10,
        "full": 10,
        "no_coupling": 7,
        "strict_no_coupling": 7,
        "evidence_only": 2,
        "evidence_trace": 3,
        "monotonic_evidence": 2,
    }
    _require(normalized in dims, f"Unsupported feature_set='{feature_set}'.")
    return dims[normalized]


class PixelRiskReadout(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )

    def forward(self, features: Tensor) -> Tensor:
        score = self.net(features).squeeze(-1)
        return torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)


def _collect_optical_samples(
    *,
    model: nn.Module,
    dataset_name: str,
    feature_set: str,
    device: torch.device,
    sintel_root: Path,
    kitti_root: Path,
    num_workers: int,
    iters_per_scale: int,
    max_steps: int | None,
    max_flow: float | None,
    max_pixels: int,
    seed: int,
) -> dict[str, Tensor | float | int]:
    loader = build_eval_loader(dataset_name, sintel_root, kitti_root, num_workers)
    generator = torch.Generator().manual_seed(seed)
    denominator = max_steps if max_steps is not None and max_steps > 0 else len(loader)
    sample_cap_per_step = max(1, int(math.ceil(max_pixels / max(denominator, 1)))) if max_pixels > 0 else 0

    sampled_features: list[Tensor] = []
    sampled_errors: list[Tensor] = []
    sampled_scores: dict[str, list[Tensor]] = {
        "analytic_evidence": [],
        "trace": [],
        "abs_uv": [],
    }
    exact_error_sum = 0.0
    exact_valid_count = 0.0
    nonfinite_count = 0

    with torch.no_grad():
        for step_index, batch_cpu in enumerate(loader):
            if max_steps is not None and step_index >= max_steps:
                break
            batch = _move_batch_to_device(dict(batch_cpu), device)
            outputs = _forward_univec_model(
                model,
                images=batch["images"],
                task_type="optical_flow",
                iters_per_scale=iters_per_scale,
                use_niw=True,
            )
            outputs = _cast_tree_to_float32(outputs)
            niw = outputs.get("niw")
            _require(isinstance(niw, Mapping), "Frozen checkpoint did not produce NIW outputs.")
            pred = outputs["pred_field"].float()
            target = batch["target"].float()
            valid_mask = batch.get("valid_mask")
            valid_mask = valid_mask.float() if isinstance(valid_mask, Tensor) else None
            valid = build_effective_valid_mask(
                pred,
                target,
                valid_mask,
                max_flow=max_flow,
                is_flow=True,
            )
            error = torch.linalg.norm(pred - target, dim=1, keepdim=True)
            finite = (valid > 0.5) & torch.isfinite(error)
            if not bool(finite.any().item()):
                continue

            feature_map = niw_covariance_risk_features(niw, feature_set=feature_set)
            risk_maps = {
                "analytic_evidence": niw_risk_score_map(outputs, "analytic_evidence"),
                "trace": niw_risk_score_map(outputs, "trace"),
                "abs_uv": niw_risk_score_map(outputs, "abs_uv"),
            }
            for score_map in risk_maps.values():
                finite = finite & torch.isfinite(score_map)
            finite = finite & torch.isfinite(feature_map).all(dim=1, keepdim=True)
            if not bool(finite.any().item()):
                continue

            valid_flat = finite[:, 0].reshape(-1)
            features_valid = feature_map.permute(0, 2, 3, 1).reshape(-1, feature_map.shape[1])[valid_flat]
            errors_valid = error.reshape(-1)[valid_flat]
            count = int(errors_valid.numel())
            exact_error_sum += float(errors_valid.sum().item())
            exact_valid_count += float(count)
            nonfinite_count += int((~torch.isfinite(pred)).sum().item())

            sample = _sample_indices(count, sample_cap_per_step, generator).to(device)
            sampled_features.append(features_valid[sample].detach().cpu())
            sampled_errors.append(errors_valid[sample].detach().cpu())
            for mode, score_map in risk_maps.items():
                score_valid = score_map.reshape(-1)[valid_flat]
                sampled_scores[mode].append(score_valid[sample].detach().cpu())
            if device.type == "cuda":
                torch.cuda.empty_cache()

    _require(exact_valid_count > 0.0, f"No valid optical pixels collected for {dataset_name}.")
    features = torch.cat(sampled_features) if sampled_features else torch.empty(0, _feature_dim(feature_set))
    errors = torch.cat(sampled_errors) if sampled_errors else torch.empty(0)
    scores = {mode: torch.cat(chunks) if chunks else torch.empty(0) for mode, chunks in sampled_scores.items()}
    return {
        "features": features,
        "errors": errors,
        "scores": scores,
        "epe": exact_error_sum / exact_valid_count,
        "valid_pixels": int(exact_valid_count),
        "sampled_pixels": int(errors.numel()),
        "nonfinite_count": int(nonfinite_count),
    }


def _train_readout(
    *,
    features: Tensor,
    errors: Tensor,
    hidden_dim: int,
    train_steps: int,
    batch_size: int,
    pair_count: int,
    margin: float,
    temperature: float,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[PixelRiskReadout, list[dict[str, float]]]:
    _require(features.ndim == 2 and errors.ndim == 1, "features/errors shape mismatch.")
    _require(features.shape[0] == errors.shape[0], "features/errors sample count mismatch.")
    _require(features.shape[0] >= 2, "Need at least two training pixels.")
    readout = PixelRiskReadout(features.shape[1], hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(readout.parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator(device=device).manual_seed(seed)
    train_features = features.to(device=device, dtype=torch.float32)
    train_errors = errors.to(device=device, dtype=torch.float32)
    history: list[dict[str, float]] = []

    for step in range(train_steps):
        count = int(train_features.shape[0])
        batch_indices = torch.randint(0, count, (min(batch_size, count),), generator=generator, device=device)
        batch_features = train_features[batch_indices]
        batch_errors = train_errors[batch_indices]
        scores = readout(batch_features)
        local_count = int(scores.numel())
        pair_i = torch.randint(0, local_count, (pair_count,), generator=generator, device=device)
        pair_j = torch.randint(0, local_count, (pair_count,), generator=generator, device=device)
        diff = batch_errors[pair_i] - batch_errors[pair_j]
        keep = diff.abs() >= margin
        if not bool(keep.any().item()):
            continue
        sign = diff[keep].sign()
        score_diff = scores[pair_i[keep]] - scores[pair_j[keep]]
        loss = F.softplus(-sign * score_diff / max(float(temperature), EPS)).mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(readout.parameters(), 1.0)
        optimizer.step()

        if step == 0 or (step + 1) % max(train_steps // 10, 1) == 0:
            history.append({"step": float(step + 1), "rank_loss": float(loss.detach().cpu().item()), "kept_pairs": float(keep.sum().item())})
    return readout, history


def _risk_row(
    *,
    dataset: str,
    readout: str,
    epe: float,
    errors: Tensor,
    scores: Tensor,
    valid_pixels: int,
    sampled_pixels: int,
    nonfinite_count: int,
) -> dict[str, Any]:
    max_points = min(int(errors.numel()), int(scores.numel()))
    err = errors[:max_points].float()
    score = scores[:max_points].float()
    risk_curve, _oracle, ause = risk_coverage_curve(err, score, DEFAULT_COVERAGES)
    return {
        "dataset": dataset,
        "readout": readout,
        "epe": epe,
        "spearman": spearman_corr(err, score),
        "ause": ause,
        "risk_at_80": risk_curve.get("0.80", float("nan")),
        "risk_at_50": risk_curve.get("0.50", float("nan")),
        "score_p99": float(torch.quantile(score[torch.isfinite(score)].float(), 0.99).item()) if torch.isfinite(score).any() else float("nan"),
        "score_max": float(score[torch.isfinite(score)].max().item()) if torch.isfinite(score).any() else float("nan"),
        "valid_pixels": valid_pixels,
        "sampled_pixels": sampled_pixels,
        "nonfinite_count": nonfinite_count,
    }


def _format_float(value: Any) -> str:
    if not isinstance(value, (float, int)):
        return str(value)
    value = float(value)
    if abs(value) >= 1e4 or (abs(value) > 0.0 and abs(value) < 1e-3):
        return f"{value:.6g}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _write_summary(path: Path, rows: Sequence[Mapping[str, Any]], train_history: Sequence[Mapping[str, float]], args: argparse.Namespace) -> None:
    columns = ["dataset", "readout", "epe", "spearman", "ause", "risk_at_80", "risk_at_50", "score_p99", "score_max", "sampled_pixels"]
    lines = [
        "# Readout Generalization",
        "",
        f"- frozen checkpoint: `{args.checkpoint}`",
        f"- train dataset: `{args.train_dataset}`",
        f"- eval datasets: `{','.join(args.eval_datasets)}`",
        f"- feature set: `{args.feature_set}`",
        f"- trained readout: MLP head only, model frozen",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_format_float(row.get(column, "")) for column in columns) + " |")
    lines.append("")
    if train_history:
        last = train_history[-1]
        lines.append(f"Final train rank loss: {_format_float(last.get('rank_loss'))} at step {_format_float(last.get('step'))}.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a frozen-model risk readout on one optical domain and evaluate on held-out domains.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--evidential-mode", choices=["niw", "mvder"], default="niw")
    parser.add_argument("--feature-set", default="evidence_trace")
    parser.add_argument("--train-dataset", default="sintel_clean")
    parser.add_argument("--eval-datasets", default="sintel_clean,sintel_final,kitti")
    parser.add_argument("--sintel-root", type=Path, default=DEFAULT_DATASETS_ROOT / "Sintel")
    parser.add_argument("--kitti-root", type=Path, default=DEFAULT_DATASETS_ROOT / "KITTI")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--max-eval-steps", type=int, default=None)
    parser.add_argument("--max-flow", type=float, default=400.0)
    parser.add_argument("--max-train-pixels", type=int, default=2_000_000)
    parser.add_argument("--max-eval-pixels", type=int, default=5_000_000)
    parser.add_argument("--train-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--pair-count", type=int, default=4096)
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.eval_datasets = tuple(item.strip() for item in args.eval_datasets.split(",") if item.strip())

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    model, checkpoint_payload = load_checkpoint_model(Path(args.checkpoint), device)
    model.evidential_mode = args.evidential_mode
    model.eval()
    iters_per_scale = resolve_iters_per_scale(checkpoint_payload, None) or 4

    train_data = _collect_optical_samples(
        model=model,
        dataset_name=args.train_dataset,
        feature_set=args.feature_set,
        device=device,
        sintel_root=args.sintel_root,
        kitti_root=args.kitti_root,
        num_workers=args.num_workers,
        iters_per_scale=iters_per_scale,
        max_steps=args.max_train_steps,
        max_flow=args.max_flow,
        max_pixels=args.max_train_pixels,
        seed=args.seed,
    )
    readout, history = _train_readout(
        features=train_data["features"],
        errors=train_data["errors"],
        hidden_dim=args.hidden_dim,
        train_steps=args.train_steps,
        batch_size=args.batch_size,
        pair_count=args.pair_count,
        margin=args.margin,
        temperature=args.temperature,
        lr=args.lr,
        seed=args.seed,
        device=device,
    )
    torch.save(
        {
            "state_dict": readout.state_dict(),
            "feature_set": args.feature_set,
            "checkpoint": args.checkpoint,
            "train_dataset": args.train_dataset,
            "history": history,
        },
        output_dir / "readout.pt",
    )

    rows: list[dict[str, Any]] = []
    for dataset_name in args.eval_datasets:
        eval_data = _collect_optical_samples(
            model=model,
            dataset_name=dataset_name,
            feature_set=args.feature_set,
            device=device,
            sintel_root=args.sintel_root,
            kitti_root=args.kitti_root,
            num_workers=args.num_workers,
            iters_per_scale=iters_per_scale,
            max_steps=args.max_eval_steps,
            max_flow=args.max_flow,
            max_pixels=args.max_eval_pixels,
            seed=args.seed + 17,
        )
        features = eval_data["features"].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            learned_scores = readout(features).detach().cpu()
        errors = eval_data["errors"]
        rows.append(
            _risk_row(
                dataset=dataset_name,
                readout=f"learned_{args.feature_set}",
                epe=float(eval_data["epe"]),
                errors=errors,
                scores=learned_scores,
                valid_pixels=int(eval_data["valid_pixels"]),
                sampled_pixels=int(eval_data["sampled_pixels"]),
                nonfinite_count=int(eval_data["nonfinite_count"]),
            )
        )
        scores = eval_data["scores"]
        _require(isinstance(scores, Mapping), "Internal error: expected score mapping.")
        for mode in ("analytic_evidence", "trace", "abs_uv"):
            rows.append(
                _risk_row(
                    dataset=dataset_name,
                    readout=mode,
                    epe=float(eval_data["epe"]),
                    errors=errors,
                    scores=scores[mode],
                    valid_pixels=int(eval_data["valid_pixels"]),
                    sampled_pixels=int(eval_data["sampled_pixels"]),
                    nonfinite_count=int(eval_data["nonfinite_count"]),
                )
            )

    columns = [
        "dataset",
        "readout",
        "epe",
        "spearman",
        "ause",
        "risk_at_80",
        "risk_at_50",
        "score_p99",
        "score_max",
        "valid_pixels",
        "sampled_pixels",
        "nonfinite_count",
    ]
    _write_csv(output_dir / "metrics.csv", rows, columns)
    (output_dir / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    _write_summary(output_dir / "summary.md", rows, history, args)
    print(f"[done] wrote {output_dir}")


if __name__ == "__main__":
    main()

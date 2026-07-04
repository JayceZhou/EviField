"""Scene-held-out LTEM risk-readout generalization for frozen dense NIW checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn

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
from evidential import niw_covariance_risk_features, niw_risk_score_map
from readout_generalization import _risk_row, _train_readout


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


def _scene_from_meta(meta: Mapping[str, Any], fallback: str) -> str:
    if "scene" in meta:
        return str(meta["scene"])
    sample_id = str(meta.get("sample_id", fallback))
    parts = sample_id.split(":")
    return parts[1] if len(parts) >= 3 else sample_id


def _scene_split(scene: str, train_fraction: float) -> str:
    _require(0.0 < train_fraction < 1.0, f"train_fraction must be in (0, 1), got {train_fraction}.")
    digest = hashlib.sha1(scene.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / float(0xFFFFFFFF)
    return "train_scenes" if bucket < train_fraction else "heldout_scenes"


class SplitAccumulator:
    def __init__(self) -> None:
        self.features: list[Tensor] = []
        self.errors: list[Tensor] = []
        self.scores: dict[str, list[Tensor]] = {
            "analytic_evidence": [],
            "trace": [],
            "abs_uv": [],
        }
        self.error_sum = 0.0
        self.valid_count = 0
        self.nonfinite_count = 0
        self.scenes: set[str] = set()
        self.samples = 0

    def update(
        self,
        *,
        scene: str,
        features: Tensor,
        errors: Tensor,
        scores: Mapping[str, Tensor],
        sample_indices: Tensor,
        nonfinite_count: int,
    ) -> None:
        count = int(errors.numel())
        if count <= 0:
            return
        self.scenes.add(scene)
        self.samples += 1
        self.error_sum += float(errors.sum().item())
        self.valid_count += count
        self.nonfinite_count += int(nonfinite_count)
        self.features.append(features[sample_indices].detach().cpu())
        self.errors.append(errors[sample_indices].detach().cpu())
        for mode, score in scores.items():
            self.scores[mode].append(score[sample_indices].detach().cpu())

    def finalize(self) -> dict[str, Any]:
        _require(self.valid_count > 0, "Cannot finalize empty LTEM split accumulator.")
        return {
            "features": torch.cat(self.features) if self.features else torch.empty(0, 3),
            "errors": torch.cat(self.errors) if self.errors else torch.empty(0),
            "scores": {mode: torch.cat(chunks) if chunks else torch.empty(0) for mode, chunks in self.scores.items()},
            "epe": self.error_sum / float(self.valid_count),
            "valid_pixels": self.valid_count,
            "sampled_pixels": int(sum(chunk.numel() for chunk in self.errors)),
            "nonfinite_count": self.nonfinite_count,
            "scene_count": len(self.scenes),
            "sample_count": self.samples,
        }


def _stage_loader(config_name: str, stage_name: str, split: str, batch_size: int | None) -> tuple[Any, Any]:
    config = get_train_config(config_name)
    stage = next((candidate for candidate in config.stages if candidate.name == stage_name), None)
    _require(stage is not None, f"Stage '{stage_name}' not found in config '{config_name}'.")
    if batch_size is not None:
        stage = replace(stage, batch_size=batch_size)
    train_loader, val_loader = build_stage_dataloaders(stage)
    loader = train_loader if split == "train" else val_loader
    _require(loader is not None, f"Split '{split}' is unavailable for stage '{stage_name}'.")
    return loader, stage


def _collect_ltem_scene_splits(
    *,
    model: nn.Module,
    dataloader: Any,
    task_type: str,
    iters_per_scale: int,
    feature_set: str,
    device: torch.device,
    max_steps: int | None,
    pixels_per_sample: int,
    train_fraction: float,
    seed: int,
) -> dict[str, dict[str, Any]]:
    generator = torch.Generator().manual_seed(seed)
    accumulators = {
        "train_scenes": SplitAccumulator(),
        "heldout_scenes": SplitAccumulator(),
    }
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
            niw = outputs.get("niw")
            _require(isinstance(niw, Mapping), "Frozen LTEM checkpoint did not produce NIW outputs.")
            pred = outputs["pred_field"].float()
            target = batch["target"].float()
            valid_mask = batch.get("valid_mask")
            valid_mask = valid_mask.float() if isinstance(valid_mask, Tensor) else None
            valid = build_effective_valid_mask(
                pred,
                target,
                valid_mask,
                max_flow=None,
                is_flow=False,
            )
            error = torch.linalg.norm(pred - target, dim=1, keepdim=True)
            feature_map = niw_covariance_risk_features(niw, feature_set=feature_set)
            risk_maps = {
                "analytic_evidence": niw_risk_score_map(outputs, "analytic_evidence"),
                "trace": niw_risk_score_map(outputs, "trace"),
                "abs_uv": niw_risk_score_map(outputs, "abs_uv"),
            }
            finite = (valid > 0.5) & torch.isfinite(error) & torch.isfinite(feature_map).all(dim=1, keepdim=True)
            for score_map in risk_maps.values():
                finite = finite & torch.isfinite(score_map)
            metas = batch_cpu.get("meta")
            _require(isinstance(metas, Sequence), "LTEM batch must contain meta sequence.")

            for batch_index, meta in enumerate(metas):
                _require(isinstance(meta, Mapping), "LTEM batch meta entries must be mappings.")
                scene = _scene_from_meta(meta, fallback=f"batch{step_index:06d}_{batch_index:03d}")
                split = _scene_split(scene, train_fraction)
                valid_flat = finite[batch_index, 0].reshape(-1)
                if not bool(valid_flat.any().item()):
                    continue
                sample_features = feature_map[batch_index].permute(1, 2, 0).reshape(-1, feature_map.shape[1])[valid_flat]
                sample_errors = error[batch_index, 0].reshape(-1)[valid_flat]
                sample_scores = {
                    mode: score_map[batch_index, 0].reshape(-1)[valid_flat]
                    for mode, score_map in risk_maps.items()
                }
                sample_indices = _sample_indices(int(sample_errors.numel()), pixels_per_sample, generator).to(device)
                accumulators[split].update(
                    scene=scene,
                    features=sample_features,
                    errors=sample_errors,
                    scores=sample_scores,
                    sample_indices=sample_indices,
                    nonfinite_count=int((~torch.isfinite(pred[batch_index])).sum().item()),
                )
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return {name: accumulator.finalize() for name, accumulator in accumulators.items()}


def _format_float(value: Any) -> str:
    if not isinstance(value, (float, int)):
        return str(value)
    value = float(value)
    if abs(value) >= 1e4 or (abs(value) > 0.0 and abs(value) < 1e-3):
        return f"{value:.6g}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _write_summary(path: Path, rows: Sequence[Mapping[str, Any]], history: Sequence[Mapping[str, float]], args: argparse.Namespace, split_meta: Mapping[str, Mapping[str, Any]]) -> None:
    columns = ["split", "readout", "epe", "spearman", "ause", "risk_at_80", "risk_at_50", "score_p99", "score_max", "scene_count", "sample_count", "sampled_pixels"]
    lines = [
        "# LTEM Scene Readout Generalization",
        "",
        f"- frozen checkpoint: `{args.checkpoint}`",
        f"- config/stage/split: `{args.config}` / `{args.stage}` / `{args.split}`",
        f"- feature set: `{args.feature_set}`",
        f"- scene split: stable SHA1 hash, train fraction `{args.train_scene_fraction}`",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_format_float(row.get(column, "")) for column in columns) + " |")
    lines.append("")
    for split_name, meta in split_meta.items():
        lines.append(f"- {split_name}: {meta['scene_count']} scenes, {meta['sample_count']} samples, {meta['sampled_pixels']} sampled pixels.")
    if history:
        last = history[-1]
        lines.append(f"- final train rank loss: {_format_float(last.get('rank_loss'))} at step {_format_float(last.get('step'))}.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an LTEM risk readout on one scene group and evaluate on held-out scenes.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="ltem")
    parser.add_argument("--stage", default="FT")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--device", default=None)
    parser.add_argument("--evidential-mode", choices=["niw", "mvder"], default="niw")
    parser.add_argument("--feature-set", default="evidence_trace")
    parser.add_argument("--train-scene-fraction", type=float, default=0.5)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--pixels-per-sample", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-steps", type=int, default=2000)
    parser.add_argument("--train-batch-size", type=int, default=8192)
    parser.add_argument("--pair-count", type=int, default=4096)
    parser.add_argument("--margin", type=float, default=0.005)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    model, checkpoint_payload = load_checkpoint_model(Path(args.checkpoint), device)
    model.evidential_mode = args.evidential_mode
    model.eval()
    dataloader, stage = _stage_loader(args.config, args.stage, args.split, args.batch_size)
    iters_per_scale = resolve_iters_per_scale(checkpoint_payload, None) or stage.iters_per_scale

    split_data = _collect_ltem_scene_splits(
        model=model,
        dataloader=dataloader,
        task_type=stage.task_type,
        iters_per_scale=iters_per_scale,
        feature_set=args.feature_set,
        device=device,
        max_steps=args.max_steps,
        pixels_per_sample=args.pixels_per_sample,
        train_fraction=args.train_scene_fraction,
        seed=args.seed,
    )
    readout, history = _train_readout(
        features=split_data["train_scenes"]["features"],
        errors=split_data["train_scenes"]["errors"],
        hidden_dim=args.hidden_dim,
        train_steps=args.train_steps,
        batch_size=args.train_batch_size,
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
            "history": history,
            "train_scene_fraction": args.train_scene_fraction,
        },
        output_dir / "readout.pt",
    )

    rows: list[dict[str, Any]] = []
    for split_name, data in split_data.items():
        features = data["features"].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            learned_scores = readout(features).detach().cpu()
        base_kwargs = {
            "dataset": split_name,
            "epe": float(data["epe"]),
            "errors": data["errors"],
            "valid_pixels": int(data["valid_pixels"]),
            "sampled_pixels": int(data["sampled_pixels"]),
            "nonfinite_count": int(data["nonfinite_count"]),
        }
        learned = _risk_row(readout=f"learned_{args.feature_set}", scores=learned_scores, **base_kwargs)
        learned["split"] = learned.pop("dataset")
        learned["scene_count"] = int(data["scene_count"])
        learned["sample_count"] = int(data["sample_count"])
        rows.append(learned)
        scores = data["scores"]
        _require(isinstance(scores, Mapping), "Internal error: expected scores mapping.")
        for mode in ("analytic_evidence", "trace", "abs_uv"):
            row = _risk_row(readout=mode, scores=scores[mode], **base_kwargs)
            row["split"] = row.pop("dataset")
            row["scene_count"] = int(data["scene_count"])
            row["sample_count"] = int(data["sample_count"])
            rows.append(row)

    columns = [
        "split",
        "readout",
        "epe",
        "spearman",
        "ause",
        "risk_at_80",
        "risk_at_50",
        "score_p99",
        "score_max",
        "scene_count",
        "sample_count",
        "valid_pixels",
        "sampled_pixels",
        "nonfinite_count",
    ]
    _write_csv(output_dir / "metrics.csv", rows, columns)
    (output_dir / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    _write_summary(output_dir / "summary.md", rows, history, args, split_data)
    print(f"[done] wrote {output_dir}")


if __name__ == "__main__":
    main()

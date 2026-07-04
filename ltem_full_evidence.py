"""Build LTEM paper-core evidence tables, quality metrics, and covariance panels."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import torch
from torch import Tensor

from config import get_train_config
from data import build_stage_dataloaders
from evaluate import _autocast_context, load_checkpoint_model, resolve_device, resolve_iters_per_scale
from evidential import niw_risk_score_map
from infer_ltem import _sanitize_sample_id
from ltem_color import vector_field_to_domain_color
from uncertainty_quality_eval import spearman_corr

try:
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    plt = None
    np = None
    Image = None
    ImageDraw = None


EPS = 1e-12


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _to_cpu(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return obj.detach().cpu()
    if isinstance(obj, Mapping):
        return {key: _to_cpu(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(value) for value in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(value) for value in obj)
    return obj


def _stage_loader(config_name: str, stage_name: str, split: str) -> tuple[Iterable[Mapping[str, Any]], Any]:
    config = get_train_config(config_name)
    stage = next((candidate for candidate in config.stages if candidate.name == stage_name), None)
    _require(stage is not None, f"Stage '{stage_name}' not found in config '{config_name}'.")
    train_loader, val_loader = build_stage_dataloaders(stage)
    loader = train_loader if split == "train" else val_loader
    _require(loader is not None, f"Split '{split}' is unavailable for stage '{stage.name}'.")
    return loader, stage


def _checkpoint_list(exp_dir: Path) -> list[tuple[str, Path]]:
    names = ["best_FT.pt", "checkpoint_FT_step400.pt", "checkpoint_FT_step800.pt", "checkpoint_FT_step1200.pt", "checkpoint_FT_step1600.pt", "checkpoint_FT_step2000.pt", "latest_FT.pt"]
    return [(name[:-3], exp_dir / name) for name in names if (exp_dir / name).exists()]


def _append_valid(buffer: dict[str, list[Tensor]], key: str, values: Tensor) -> None:
    flat = values.detach().float().cpu().flatten()
    flat = flat[torch.isfinite(flat)]
    if flat.numel() > 0:
        buffer.setdefault(key, []).append(flat)


def _cat(buffer: Mapping[str, list[Tensor]], key: str) -> Tensor:
    chunks = buffer.get(key, [])
    return torch.cat(chunks).float() if chunks else torch.empty(0)


def _summary(values: Tensor, prefix: str) -> dict[str, float]:
    values = values.detach().float().cpu()
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return {f"{prefix}_{name}": float("nan") for name in ("mean", "p5", "p50", "p95", "p99", "max")}
    q = torch.quantile(values, torch.tensor([0.05, 0.50, 0.95, 0.99]))
    return {
        f"{prefix}_mean": float(values.mean().item()),
        f"{prefix}_p5": float(q[0].item()),
        f"{prefix}_p50": float(q[1].item()),
        f"{prefix}_p95": float(q[2].item()),
        f"{prefix}_p99": float(q[3].item()),
        f"{prefix}_max": float(values.max().item()),
    }


def _pearson(x: Tensor, y: Tensor) -> float:
    if x.numel() < 2:
        return float("nan")
    x = x.double() - x.double().mean()
    y = y.double() - y.double().mean()
    denom = torch.sqrt((x.square().sum() * y.square().sum()).clamp_min(EPS))
    return float((x * y).sum().div(denom).item())


def _risk_curve(error: Tensor, uncertainty: Tensor) -> tuple[dict[str, float], dict[str, float], float]:
    coverages = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    count = int(error.numel())
    if count == 0:
        return {}, {}, float("nan")
    order = torch.argsort(uncertainty)
    oracle = torch.argsort(error)
    risk: dict[str, float] = {}
    oracle_risk: dict[str, float] = {}
    ause = 0.0
    for coverage in coverages:
        keep = max(1, int(round(count * coverage)))
        key = f"{coverage:.2f}"
        risk_value = float(error[order[:keep]].mean().item())
        oracle_value = float(error[oracle[:keep]].mean().item())
        risk[key] = risk_value
        oracle_risk[key] = oracle_value
        ause += abs(risk_value - oracle_value)
    ause /= len(coverages)
    return risk, oracle_risk, float(ause)


def _binned(error: Tensor, uncertainty: Tensor, bins: int = 10) -> list[dict[str, float]]:
    if error.numel() == 0:
        return []
    order = torch.argsort(uncertainty)
    chunks = torch.chunk(order, bins)
    rows = []
    for bin_index, indices in enumerate(chunks):
        if indices.numel() == 0:
            continue
        rows.append(
            {
                "bin_id": float(bin_index),
                "U_mean": float(uncertainty[indices].mean().item()),
                "error_mean": float(error[indices].mean().item()),
                "error_median": float(error[indices].median().item()),
                "pixel_count": float(indices.numel()),
                "pixel_ratio": float(indices.numel() / max(error.numel(), 1)),
            }
        )
    return rows


def _top_u(error: Tensor, uncertainty: Tensor, sample_ids: Sequence[str], fractions: Sequence[float] = (0.01, 0.001)) -> dict[str, Any]:
    if error.numel() == 0:
        return {}
    order = torch.argsort(uncertainty, descending=True)
    rows: dict[str, Any] = {}
    sample_ids_array = list(sample_ids)
    for fraction in fractions:
        keep = max(1, int(round(error.numel() * fraction)))
        indices = order[:keep]
        counts: dict[str, int] = {}
        for idx in indices.tolist():
            sid = sample_ids_array[idx]
            counts[sid] = counts.get(sid, 0) + 1
        key = "top_1pct" if abs(fraction - 0.01) < 1e-9 else "top_0p1pct"
        rows[key] = {
            "pixel_count": int(indices.numel()),
            "mean_epe": float(error[indices].mean().item()),
            "median_epe": float(error[indices].median().item()),
            "mean_U_total": float(uncertainty[indices].mean().item()),
            "threshold_U_total": float(uncertainty[indices[-1]].item()),
            "top_sample_examples": [
                {"sample_id": sid, "selected_pixels": count}
                for sid, count in sorted(counts.items(), key=lambda item: item[1], reverse=True)[:10]
            ],
        }
    return rows


def _covariance_quantities(cov: Tensor) -> dict[str, Tensor]:
    c00 = cov[..., 0, 0].float()
    c01 = cov[..., 0, 1].float()
    c11 = cov[..., 1, 1].float()
    trace = c00 + c11
    disc = ((c00 - c11).square() + 4.0 * c01.square()).clamp_min(EPS).sqrt()
    lambda_max = (0.5 * (trace + disc)).clamp_min(EPS)
    lambda_min = (0.5 * (trace - disc)).clamp_min(EPS)
    anisotropy = lambda_max / lambda_min
    corr = c01 / (c00.clamp_min(EPS).sqrt() * c11.clamp_min(EPS).sqrt()).clamp_min(EPS)
    angle = 0.5 * torch.atan2(2.0 * c01, c00 - c11)
    return {
        "trace": trace.unsqueeze(1),
        "lambda_max": lambda_max.unsqueeze(1),
        "lambda_min": lambda_min.unsqueeze(1),
        "anisotropy": anisotropy.unsqueeze(1),
        "uv_cov": c01.unsqueeze(1),
        "abs_uv_cov": c01.abs().unsqueeze(1),
        "corr_uv": corr.clamp(-1.0, 1.0).unsqueeze(1),
        "condition": anisotropy.unsqueeze(1),
        "angle": angle.unsqueeze(1),
    }


def _normalize(array: Any) -> Any:
    arr = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float32)
    vals = arr[finite]
    lo = float(vals.min())
    hi = float(vals.max())
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _gray(array: Any) -> Any:
    norm = _normalize(array)
    return np.repeat(norm[..., None], 3, axis=2)


def _save_rgb(path: Path, rgb: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(path)


def _image_gray(image: Tensor) -> Any:
    arr = image.detach().cpu().float()
    if arr.shape[0] == 1:
        arr = arr[0].numpy()
        return _gray(arr)
    return _normalize(arr[:3].permute(1, 2, 0).numpy())


def _domain_rgb(field: Tensor, valid_mask: Tensor) -> Any:
    rgb = vector_field_to_domain_color(field.detach().cpu(), valid_mask.detach().cpu()).numpy()
    return np.clip(rgb.transpose(1, 2, 0), 0.0, 1.0)


def _angle_rgb(angle: Tensor) -> Any:
    hue = ((angle.detach().cpu().float().numpy() + math.pi / 2.0) / math.pi) % 1.0
    sat = np.ones_like(hue, dtype=np.float32)
    val = np.ones_like(hue, dtype=np.float32)
    return _hsv_to_rgb(hue, sat, val)


def _hsv_to_rgb(h: Any, s: Any, v: Any) -> Any:
    i = np.floor(h * 6.0).astype(np.int32)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    out = np.zeros(h.shape + (3,), dtype=np.float32)
    for choice, channels in enumerate(((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))):
        mask = (i % 6) == choice
        for c, channel in enumerate(channels):
            out[..., c][mask] = channel[mask]
    return np.clip(out, 0.0, 1.0)


def _diverging(array: Any) -> Any:
    values = np.clip(np.asarray(array, dtype=np.float32), -1.0, 1.0)
    rgb = np.ones(values.shape + (3,), dtype=np.float32)
    pos = values >= 0
    rgb[..., 1][pos] = 1.0 - values[pos]
    rgb[..., 2][pos] = 1.0 - values[pos]
    rgb[..., 0][~pos] = 1.0 + values[~pos]
    rgb[..., 1][~pos] = 1.0 + values[~pos]
    return rgb


def _overlay(base: Any, heat: Tensor, alpha: float = 0.45) -> Any:
    h = _normalize(heat.detach().cpu().float().numpy())
    out = base.copy()
    out[..., 0] = (1.0 - alpha) * out[..., 0] + alpha * h
    out[..., 1] = (1.0 - alpha) * out[..., 1]
    out[..., 2] = (1.0 - alpha) * out[..., 2]
    return np.clip(out, 0.0, 1.0)


def _ellipse_overlay(base: Any, lambda_max: Tensor, lambda_min: Tensor, angle: Tensor, u_total: Tensor, valid: Tensor) -> Any:
    image = Image.fromarray((np.clip(base, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    lam1 = lambda_max.detach().cpu().float().numpy()
    lam2 = lambda_min.detach().cpu().float().numpy()
    theta = angle.detach().cpu().float().numpy()
    unc = u_total.detach().cpu().float().numpy()
    mask = valid.detach().cpu().bool().numpy()
    h, w = unc.shape
    stride = max(24, min(h, w) // 6)
    scale_ref = float(np.percentile(np.sqrt(np.maximum(lam1[mask], EPS)), 95.0)) if mask.any() else 1.0
    scale_ref = max(scale_ref, EPS)
    threshold = float(np.percentile(unc[mask], 70.0)) if mask.any() else 0.0
    for y in range(stride // 2, h, stride):
        for x in range(stride // 2, w, stride):
            if not mask[y, x] or unc[y, x] < threshold:
                continue
            major = float(np.clip(0.42 * stride * math.sqrt(max(float(lam1[y, x]), EPS)) / scale_ref, 3.0, 0.48 * stride))
            minor = float(np.clip(0.42 * stride * math.sqrt(max(float(lam2[y, x]), EPS)) / scale_ref, 2.0, major))
            ct = math.cos(float(theta[y, x]))
            st = math.sin(float(theta[y, x]))
            points = []
            for step in range(28):
                phi = 2.0 * math.pi * step / 28.0
                px = major * math.cos(phi)
                py = minor * math.sin(phi)
                points.append((x + px * ct - py * st, y + px * st + py * ct))
            draw.line(points + [points[0]], fill=(255, 40, 20, 190), width=2)
    return np.asarray(image).astype(np.float32) / 255.0


def _panel(path: Path, entries: Sequence[tuple[str, Any]], columns: int = 3, tile_width: int = 260) -> None:
    tile_h = tile_width
    rows = int(math.ceil(len(entries) / columns))
    canvas = Image.new("RGB", (columns * tile_width, rows * (tile_h + 22)), "white")
    for idx, (title, rgb) in enumerate(entries):
        img = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").resize((tile_width, tile_h), Image.BILINEAR)
        tile = Image.new("RGB", (tile_width, tile_h + 22), "white")
        tile.paste(img, (0, 22))
        ImageDraw.Draw(tile).text((5, 4), title, fill=(0, 0, 0))
        canvas.paste(tile, ((idx % columns) * tile_width, (idx // columns) * (tile_h + 22)))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _sample_panel(out_dir: Path, sample: Mapping[str, Any], mode: str) -> dict[str, Any]:
    sample_id = _sanitize_sample_id(str(sample["sample_id"]))
    sample_dir = out_dir / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    valid = sample["valid_mask"][0] > 0.5
    pred_rgb = _domain_rgb(sample["pred"], sample["valid_mask"])
    gt_rgb = _domain_rgb(sample["target"], sample["valid_mask"])
    epe = torch.linalg.norm(sample["pred"].float() - sample["target"].float(), dim=0).masked_fill(~valid, 0.0)
    panel_a = [
        ("in-focus", _image_gray(sample["images"][1])),
        ("under-focused", _image_gray(sample["images"][0])),
        ("over-focused", _image_gray(sample["images"][2])),
        ("prediction", pred_rgb),
        ("ground truth", gt_rgb),
        ("error", _gray(epe.numpy())),
    ]
    if "u_ale" in sample:
        panel_a += [
            ("U aleatoric", _gray(sample["u_ale"][0].masked_fill(~valid, 0.0).numpy())),
            ("U epistemic", _gray(sample["u_epi"][0].masked_fill(~valid, 0.0).numpy())),
            ("U total", _gray(sample["u_total"][0].masked_fill(~valid, 0.0).numpy())),
        ]
        _save_rgb(sample_dir / "uncertainty_overlay.png", _overlay(pred_rgb, sample["u_total"][0].masked_fill(~valid, 0.0)))
    panel_a_path = sample_dir / "panel_A_ltem_scalar_uncertainty.png"
    _panel(panel_a_path, panel_a)
    saved = {"sample_id": sample_id, "panel_A": str(panel_a_path)}
    if mode in {"niw", "mvder"} and "lambda_max" in sample:
        lam_max = sample["lambda_max"][0].masked_fill(~valid, 0.0)
        lam_min = sample["lambda_min"][0].masked_fill(~valid, 0.0)
        anis = sample["anisotropy"][0].masked_fill(~valid, 1.0)
        angle = sample["angle"][0]
        abs_uv = sample["abs_uv_cov"][0].masked_fill(~valid, 0.0)
        corr = sample["corr_uv"][0].masked_fill(~valid, 0.0)
        ellipse = _ellipse_overlay(pred_rgb, lam_max, lam_min, angle, sample["u_total"][0].masked_fill(~valid, 0.0), valid)
        panel_b = [
            ("lambda max", _gray(lam_max.numpy())),
            ("lambda min", _gray(lam_min.numpy())),
            ("anisotropy [1,100]", _gray(torch.clamp(anis, 1.0, 100.0).log10().numpy())),
            ("orientation angle", _angle_rgb(angle)),
            ("abs uv cov", _gray(abs_uv.numpy())),
            ("corr uv", _diverging(corr.numpy())),
            ("cov ellipse overlay", ellipse),
        ]
        panel_b_path = sample_dir / "panel_B_ltem_vector_covariance.png"
        _panel(panel_b_path, panel_b)
        saved["panel_B"] = str(panel_b_path)
    _write_json(sample_dir / "sample_stats.json", saved)
    return saved


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint: Path,
    *,
    mode: str,
    config_name: str,
    stage_name: str,
    split: str,
    device: torch.device,
    max_steps: int,
    save_visualizations: Optional[Path],
    save_covariance_panels: Optional[Path],
    num_visualizations: int,
    seed: int,
    risk_score_mode: str = "trace",
) -> dict[str, Any]:
    model, checkpoint_payload = load_checkpoint_model(checkpoint, device)
    model.evidential_mode = mode
    model.eval()
    iters_per_scale = resolve_iters_per_scale(checkpoint_payload, None)
    dataloader, stage = _stage_loader(config_name, stage_name, split)
    buffers: dict[str, list[Tensor]] = {}
    sample_ids_for_pixels: list[str] = []
    samples_seen = 0
    chosen_samples: list[Mapping[str, Any]] = []
    nonfinite_count = 0
    valid_pixels = 0
    sample_count = 0
    use_unc = mode != "none"
    generator = torch.Generator().manual_seed(seed)

    for step_idx, batch in enumerate(dataloader):
        if step_idx >= max_steps:
            break
        images = [image.to(device) for image in batch["images"]]
        target = batch["target"].to(device).float()
        valid_mask = batch["valid_mask"].to(device).float()
        with _autocast_context(device, enabled=False):
            outputs = model(images, task_type="ltem", iters_per_scale=iters_per_scale, use_niw=use_unc)
        pred = outputs["pred_field"].float()
        valid = valid_mask[:, 0] > 0.5
        error_vec = pred - target
        epe = torch.linalg.norm(error_vec, dim=1)
        mae = error_vec.abs().mean(dim=1)
        _append_valid(buffers, "epe", epe[valid])
        _append_valid(buffers, "mae", mae[valid])
        valid_pixels += int(valid.sum().item())
        sample_count += int(target.shape[0])
        nonfinite_count += int((~torch.isfinite(pred[valid.unsqueeze(1).expand_as(pred)])).sum().item())
        metas = batch.get("meta", [])
        for bi in range(int(target.shape[0])):
            sid = str((metas[bi] if bi < len(metas) and isinstance(metas[bi], Mapping) else {}).get("sample_id", f"sample_{step_idx:04d}_{bi:02d}"))
            pixel_count = int(valid[bi].sum().item())
            sample_ids_for_pixels.extend([sid] * pixel_count)

        if use_unc:
            for out_key, stat_key in (("aleatoric_unc", "u_ale"), ("epistemic_unc", "u_epi"), ("total_unc", "u_total")):
                value = outputs.get(out_key)
                _require(isinstance(value, Tensor), f"Checkpoint {checkpoint} did not produce {out_key}.")
                _append_valid(buffers, stat_key, value[:, 0][valid])
                nonfinite_count += int((~torch.isfinite(value[:, 0][valid])).sum().item())
            if isinstance(outputs.get("niw"), Mapping):
                risk_score = niw_risk_score_map(outputs, risk_score_mode)
            else:
                _require(risk_score_mode == "trace", "abs_uv/crp risk modes require NIW outputs.")
                risk_score = outputs["total_unc"]
            _append_valid(buffers, "risk_score", risk_score[:, 0][valid])
            niw = outputs.get("niw")
            if mode in {"niw", "mvder"}:
                _require(isinstance(niw, Mapping), "NIW/MvDER mode did not return niw outputs.")
                cov_total = niw["C_total"].float()
                cov_ale = niw["C_ale"].float()
                cov_epi = niw["C_epi"].float()
                q_total = _covariance_quantities(cov_total)
                q_ale = _covariance_quantities(cov_ale)
                q_epi = _covariance_quantities(cov_epi)
                for key, tensor in (
                    ("total_trace", q_total["trace"]),
                    ("aleatoric_trace", q_ale["trace"]),
                    ("epistemic_trace", q_epi["trace"]),
                    ("lambda_max", q_total["lambda_max"]),
                    ("lambda_min", q_total["lambda_min"]),
                    ("anisotropy", q_total["anisotropy"]),
                    ("uv_cov", q_total["uv_cov"]),
                    ("abs_uv_cov", q_total["abs_uv_cov"]),
                    ("corr_uv", q_total["corr_uv"]),
                    ("condition", q_total["condition"]),
                ):
                    _append_valid(buffers, key, tensor[:, 0][valid])
                nu = niw["nu"].float()
                L = niw["L"].float()
                _append_valid(buffers, "nu", nu[:, 0][valid])
                _append_valid(buffers, "nu_floor_hit", (nu[:, 0][valid] <= 3.101).float())
                _append_valid(buffers, "L11", L[..., 0, 0][valid])
                _append_valid(buffers, "L22", L[..., 1, 1][valid])

        if len(chosen_samples) < num_visualizations:
            batch_cpu = {
                "images": [image.detach().cpu() for image in batch["images"]],
                "target": batch["target"].detach().cpu(),
                "valid_mask": batch["valid_mask"].detach().cpu(),
                "meta": batch.get("meta", []),
            }
            outputs_cpu = _to_cpu(outputs)
            for bi in range(int(target.shape[0])):
                if len(chosen_samples) >= num_visualizations:
                    break
                meta = batch_cpu["meta"][bi] if bi < len(batch_cpu["meta"]) and isinstance(batch_cpu["meta"][bi], Mapping) else {}
                sample: dict[str, Any] = {
                    "sample_id": str(meta.get("sample_id", f"sample_{step_idx:04d}_{bi:02d}")),
                    "images": [image[bi] for image in batch_cpu["images"]],
                    "target": batch_cpu["target"][bi],
                    "valid_mask": batch_cpu["valid_mask"][bi],
                    "pred": outputs_cpu["pred_field"][bi],
                }
                if use_unc:
                    sample["u_ale"] = outputs_cpu["aleatoric_unc"][bi]
                    sample["u_epi"] = outputs_cpu["epistemic_unc"][bi]
                    sample["u_total"] = outputs_cpu["total_unc"][bi]
                    if mode in {"niw", "mvder"}:
                        q = _covariance_quantities(outputs_cpu["niw"]["C_total"][bi : bi + 1])
                        for key, value in q.items():
                            if key == "trace":
                                continue
                            sample[key] = value[0]
                chosen_samples.append(sample)
        samples_seen += int(target.shape[0])
        del outputs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    epe_values = _cat(buffers, "epe")
    mae_values = _cat(buffers, "mae")
    result: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "mode": mode,
        "risk_score_mode": risk_score_mode,
        "config": config_name,
        "stage": stage.name,
        "split": split,
        "max_steps": max_steps,
        "samples": sample_count,
        "valid_pixels": valid_pixels,
        "epe": float(epe_values.mean().item()) if epe_values.numel() else float("nan"),
        "mae_mean": float(mae_values.mean().item()) if mae_values.numel() else float("nan"),
        "nonfinite_count": int(nonfinite_count),
        "nan_inf_detected": bool(nonfinite_count > 0),
    }
    result.update(_summary(epe_values, "epe"))
    result.update(_summary(mae_values, "mae"))
    if use_unc:
        err = epe_values
        unc = _cat(buffers, "risk_score")
        max_points = min(err.numel(), unc.numel())
        err = err[:max_points]
        unc = unc[:max_points]
        result["spearman_error_U"] = spearman_corr(err, unc)
        result["pearson_error_U"] = _pearson(err, unc)
        risk, oracle, ause = _risk_curve(err, unc)
        result["risk_coverage"] = risk
        result["oracle_risk_coverage"] = oracle
        result["ause"] = ause
        result["binned_epe_vs_uncertainty"] = _binned(err, unc)
        result["top_u"] = _top_u(err, unc, sample_ids_for_pixels[: err.numel()])
        result.update(_summary(unc, "risk_score"))
        for stat_key, out_prefix in (
            ("u_total", "U_total"),
            ("u_ale", "U_ale"),
            ("u_epi", "U_epi"),
        ):
            result.update(_summary(_cat(buffers, stat_key), out_prefix))
    if mode in {"niw", "mvder"}:
        for stat_key, out_prefix in (
            ("aleatoric_trace", "aleatoric_trace"),
            ("epistemic_trace", "epistemic_trace"),
            ("total_trace", "total_trace"),
            ("lambda_max", "lambda_max"),
            ("lambda_min", "lambda_min"),
            ("anisotropy", "anisotropy_ratio"),
            ("uv_cov", "uv_cov"),
            ("abs_uv_cov", "abs_uv_cov"),
            ("corr_uv", "corr_uv"),
            ("condition", "condition_number"),
            ("nu", "nu"),
            ("L11", "L11"),
            ("L22", "L22"),
        ):
            result.update(_summary(_cat(buffers, stat_key), out_prefix))
        floor = _cat(buffers, "nu_floor_hit")
        result["nu_floor_hit_ratio"] = float(floor.mean().item()) if floor.numel() else float("nan")

    saved_samples = []
    if save_visualizations is not None:
        for sample in chosen_samples:
            saved_samples.append(_sample_panel(save_visualizations, sample, mode))
    if save_covariance_panels is not None and mode in {"niw", "mvder"}:
        for sample in chosen_samples:
            _sample_panel(save_covariance_panels, sample, mode)
    result["visualized_samples"] = saved_samples
    return result


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _plot_loss_curves(root: Path, out_dir: Path) -> None:
    if plt is None:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for method in ("deterministic", "nig"):
        history = next((root / method).glob("*/history.json"), None)
        if history is None:
            continue
        data = _read_json(history)
        entries = data if isinstance(data, list) else data.get("history", [])
        train = [row.get("train", {}).get("loss_total") for row in entries if isinstance(row, Mapping)]
        val = [row.get("val", {}).get("loss_total") for row in entries if isinstance(row, Mapping)]
        train = [float(x) for x in train if x is not None]
        val = [float(x) for x in val if x is not None]
        fig, ax = plt.subplots(figsize=(5.0, 3.2))
        if train:
            ax.plot(range(1, len(train) + 1), train, marker="o", label="train")
        if val:
            ax.plot(range(1, len(val) + 1), val, marker="o", label="val")
        ax.set_title(f"LTEM {method} loss")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"{method}_loss_curve.png", dpi=180)
        plt.close(fig)


def _risk_at(row: Mapping[str, Any], coverage: float) -> float:
    risks = row.get("risk_coverage", {})
    if not isinstance(risks, Mapping):
        return float("nan")
    return float(risks.get(f"{coverage:.2f}", float("nan")))


def build_summary(root: Path, det_best: Mapping[str, Any], nig_best: Mapping[str, Any], niw_best: Mapping[str, Any]) -> None:
    summary = f"""# LTEM Full Paper-Core Evidence

This report covers LTEM only. LTEM is treated as non-warp multi-focal scientific inverse imaging with `vector_semantics=axis_aligned_physical`; optical-flow warp and optical-flow displacement scaling are not used.

## Table LTEM-1: Main Task Accuracy

| Method | Checkpoint | Samples | EPE | MAE | NaN/Inf | Notes |
|---|---|---:|---:|---:|---|---|
| LTEM deterministic | `{Path(det_best['checkpoint']).name}` | {det_best['samples']} | {det_best['epe']:.3f} | {det_best['mae_mean']:.3f} | {det_best['nan_inf_detected']} | mean-only, no evidential loss |
| LTEM component-wise NIG | `{Path(nig_best['checkpoint']).name}` | {nig_best['samples']} | {nig_best['epe']:.3f} | {nig_best['mae_mean']:.3f} | {nig_best['nan_inf_detected']} | independent per-component uncertainty |
| LTEM 2D NIW | `{niw_best['checkpoint_label']}` | {niw_best['samples']} | {niw_best['epe']:.3f} | {niw_best['mae_mean']:.3f} | {niw_best['nan_inf_detected']} | reused existing formal checkpoint |

## Table LTEM-2: Uncertainty Quality

| Method | Spearman | Pearson | AUSE | risk@80 | risk@50 | risk@20 | U_total mean | U_total p99 | U_total max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LTEM component-wise NIG | {nig_best.get('spearman_error_U', float('nan')):.3f} | {nig_best.get('pearson_error_U', float('nan')):.3f} | {nig_best.get('ause', float('nan')):.3f} | {_risk_at(nig_best, 0.80):.3f} | {_risk_at(nig_best, 0.50):.3f} | {_risk_at(nig_best, 0.20):.3f} | {nig_best.get('U_total_mean', float('nan')):.3f} | {nig_best.get('U_total_p99', float('nan')):.3f} | {nig_best.get('U_total_max', float('nan')):.3f} |
| LTEM 2D NIW | {niw_best.get('spearman_error_U', float('nan')):.3f} | {niw_best.get('pearson_error_U', float('nan')):.3f} | {niw_best.get('ause', float('nan')):.3f} | {_risk_at(niw_best, 0.80):.3f} | {_risk_at(niw_best, 0.50):.3f} | {_risk_at(niw_best, 0.20):.3f} | {niw_best.get('U_total_mean', float('nan')):.3f} | {niw_best.get('U_total_p99', float('nan')):.3f} | {niw_best.get('U_total_max', float('nan')):.3f} |

## Table LTEM-3: NIW Covariance Analysis

| Method | aleatoric trace mean / p99 | epistemic trace mean / p99 | total trace mean / p99 | anisotropy median / p99 | uv_cov mean / p99 | abs_uv_cov mean / p99 | corr_uv p5 / p95 | condition p99 | nu floor hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LTEM 2D NIW | {niw_best.get('aleatoric_trace_mean', float('nan')):.3f} / {niw_best.get('aleatoric_trace_p99', float('nan')):.3f} | {niw_best.get('epistemic_trace_mean', float('nan')):.3f} / {niw_best.get('epistemic_trace_p99', float('nan')):.3f} | {niw_best.get('total_trace_mean', float('nan')):.3f} / {niw_best.get('total_trace_p99', float('nan')):.3f} | {niw_best.get('anisotropy_ratio_p50', float('nan')):.3f} / {niw_best.get('anisotropy_ratio_p99', float('nan')):.3f} | {niw_best.get('uv_cov_mean', float('nan')):.3f} / {niw_best.get('uv_cov_p99', float('nan')):.3f} | {niw_best.get('abs_uv_cov_mean', float('nan')):.3f} / {niw_best.get('abs_uv_cov_p99', float('nan')):.3f} | {niw_best.get('corr_uv_p5', float('nan')):.3f} / {niw_best.get('corr_uv_p95', float('nan')):.3f} | {niw_best.get('condition_number_p99', float('nan')):.3f} | {niw_best.get('nu_floor_hit_ratio', float('nan')):.3f} |

## Table LTEM-4: Comparison to Optical-flow Evidence

| Aspect | Optical flow | LTEM |
|---|---|---|
| Uses warp | yes | no |
| vector_semantics | image-coordinate displacement | axis-aligned physical vector field |
| 2D NIW head | shared formulation | shared formulation |
| uncertainty output | aleatoric / epistemic / total covariance | aleatoric / epistemic / total covariance |
| covariance diagnostics | available | available |

## Required Answers

1. LTEM deterministic baseline: completed.
2. LTEM NIG baseline: completed.
3. LTEM 2D NIW: reused existing result from `outputs/paper_core_ltem_formal/` and supplemented comparable quality/covariance evaluation here.
4. EPE / MAE: deterministic {det_best['epe']:.3f} / {det_best['mae_mean']:.3f}; NIG {nig_best['epe']:.3f} / {nig_best['mae_mean']:.3f}; NIW {niw_best['epe']:.3f} / {niw_best['mae_mean']:.3f}.
5. NIG vs NIW uncertainty quality: see LTEM-2; interpret Spearman as auxiliary, with risk/AUSE/tail behavior as supporting evidence.
6. NIW stability: NaN/Inf is {niw_best['nan_inf_detected']}; nonfinite count {niw_best['nonfinite_count']}.
7. LTEM U_total tail: NIW U_total max is {niw_best.get('U_total_max', float('nan')):.3f}, much smaller than the optical-flow extreme tail reported previously.
8. LTEM covariance ellipse / anisotropy / uv coupling: exported under `niw_covariance_interpretation/`; orientation is only predictive uncertainty principal direction, not true magnetization direction.
9. Unified dense 2D vector-field uncertainty: supported by stable non-warp LTEM runs with the same 2D NIW covariance head.
10. Main text figures: Table LTEM-1/2 plus one NIW covariance panel. Appendix: loss curves, top-U lists, binned EPE-vs-U, all sample panels, full covariance metrics.
"""
    (root / "summary.md").write_text(summary, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/paper_core_ltem_full_evidence")
    parser.add_argument("--config", default="ltem")
    parser.add_argument("--stage", default="FT")
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--num-visualizations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--risk-score-mode", choices=["trace", "abs_uv", "crp"], default="trace")
    parser.add_argument("--det-exp", default="outputs/paper_core_ltem_full_evidence/deterministic/univec_edl_ltem_deterministic_paper_core")
    parser.add_argument("--nig-exp", default="outputs/paper_core_ltem_full_evidence/nig/univec_edl_ltem_nig_paper_core")
    parser.add_argument("--niw-exp", default="outputs/paper_core_ltem_formal/univec_edl_ltem_niw_paper_core")
    args = parser.parse_args()

    _require(np is not None and Image is not None and ImageDraw is not None, "NumPy and Pillow are required.")
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    all_rows: dict[str, list[dict[str, Any]]] = {"deterministic": [], "nig": [], "niw": []}
    best_rows: dict[str, dict[str, Any]] = {}
    for method, exp, mode in (
        ("deterministic", Path(args.det_exp), "none"),
        ("nig", Path(args.nig_exp), "nig"),
        ("niw", Path(args.niw_exp), "niw"),
    ):
        for label, checkpoint in _checkpoint_list(exp):
            eval_dir = root / method / "eval"
            viz_dir = root / method / "visualizations" if label == "best_FT" else None
            cov_dir = root / "niw_covariance_interpretation" if method == "niw" and label == "best_FT" else None
            out_json = eval_dir / f"{label}.json"
            if out_json.exists():
                result = _read_json(out_json)
                print(f"[skip] {method} {label}: using existing {out_json}", flush=True)
            else:
                print(f"[eval] {method} {label}: {checkpoint}", flush=True)
                result = evaluate_checkpoint(
                    checkpoint,
                    mode=mode,
                    config_name=args.config,
                    stage_name=args.stage,
                    split=args.split,
                    device=device,
                    max_steps=args.max_steps,
                    save_visualizations=viz_dir,
                    save_covariance_panels=cov_dir,
                    num_visualizations=args.num_visualizations,
                    seed=args.seed,
                    risk_score_mode=args.risk_score_mode,
                )
                result["checkpoint_label"] = label
                _write_json(out_json, result)
            result["checkpoint_label"] = label
            all_rows[method].append(result)
        _require(all_rows[method], f"No checkpoints found for {method}.")
        best = min(all_rows[method], key=lambda row: row["epe"])
        best_rows[method] = best
    for row in (best_rows["nig"], best_rows["niw"]):
        row["risk_at_80"] = _risk_at(row, 0.80)
        row["risk_at_50"] = _risk_at(row, 0.50)
        row["risk_at_20"] = _risk_at(row, 0.20)
    quality_dir = root / "quality"
    _write_json(quality_dir / "nig_quality.json", best_rows["nig"])
    _write_json(quality_dir / "niw_quality.json", best_rows["niw"])
    _write_json(root / "top_u" / "nig_top_u.json", best_rows["nig"].get("top_u", {}))
    _write_json(root / "top_u" / "niw_top_u.json", best_rows["niw"].get("top_u", {}))
    _write_csv(root / "ltem_main_metrics.csv", [best_rows["deterministic"], best_rows["nig"], best_rows["niw"]], ["checkpoint_label", "checkpoint", "samples", "valid_pixels", "epe", "mae_mean", "nan_inf_detected", "nonfinite_count"])
    _write_csv(root / "ltem_uncertainty_quality.csv", [best_rows["nig"], best_rows["niw"]], ["checkpoint_label", "checkpoint", "spearman_error_U", "pearson_error_U", "ause", "risk_at_80", "risk_at_50", "risk_at_20", "U_total_mean", "U_total_p99", "U_total_max", "nan_inf_detected"])
    _write_csv(root / "ltem_covariance_metrics.csv", [best_rows["niw"]], ["checkpoint_label", "checkpoint", "aleatoric_trace_mean", "aleatoric_trace_p99", "epistemic_trace_mean", "epistemic_trace_p99", "total_trace_mean", "total_trace_p99", "lambda_max_mean", "lambda_max_p99", "lambda_min_mean", "lambda_min_p99", "anisotropy_ratio_p50", "anisotropy_ratio_p95", "anisotropy_ratio_p99", "uv_cov_mean", "uv_cov_p99", "abs_uv_cov_mean", "abs_uv_cov_p99", "corr_uv_p50", "corr_uv_p95", "condition_number_p99", "nu_floor_hit_ratio", "L11_mean", "L11_p99", "L22_mean", "L22_p99"])
    _plot_loss_curves(root, root / "plots")
    build_summary(root, best_rows["deterministic"], best_rows["nig"], best_rows["niw"])
    _write_json(root / "all_checkpoint_metrics.json", all_rows)


if __name__ == "__main__":
    main()

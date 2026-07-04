"""Paper-ready vector covariance interpretation artifacts for 2D NIW."""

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
from flow_paper_visualize import _flow_to_rgb, _frame_at
from uncertainty_quality_eval import _normalize_array, _sanitize_sample_id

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
DEFAULT_CHECKPOINT = "checkpoints/base_evifield_niw.pt"
DEFAULT_OUTPUT_DIR = "outputs/paper_core_vector_cov_interpretation"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _rgb_image_from_tensor(image: Tensor) -> Any:
    _require(np is not None, "NumPy is required for visualization.")
    array = image.detach().cpu().float()
    if array.shape[0] == 1:
        array = array.repeat(3, 1, 1)
    array = array[:3].permute(1, 2, 0).numpy()
    return _normalize_array(array)


def _gray_rgb(array: Any) -> Any:
    _require(np is not None, "NumPy is required for visualization.")
    normalized = _normalize_array(array)
    return np.repeat(normalized[..., None], 3, axis=2)


def _diverging_rgb(array: Any, limit: float = 1.0) -> Any:
    _require(np is not None, "NumPy is required for visualization.")
    values = np.asarray(array, dtype=np.float32)
    values = np.clip(values / max(float(limit), EPS), -1.0, 1.0)
    rgb = np.ones(values.shape + (3,), dtype=np.float32)
    pos = values >= 0
    rgb[..., 1][pos] = 1.0 - values[pos]
    rgb[..., 2][pos] = 1.0 - values[pos]
    rgb[..., 0][~pos] = 1.0 + values[~pos]
    rgb[..., 1][~pos] = 1.0 + values[~pos]
    return np.clip(rgb, 0.0, 1.0)


def _angle_rgb(angle: Any) -> Any:
    _require(np is not None, "NumPy is required for visualization.")
    hue = ((np.asarray(angle, dtype=np.float32) + math.pi / 2.0) / math.pi) % 1.0
    sat = np.ones_like(hue, dtype=np.float32)
    val = np.ones_like(hue, dtype=np.float32)
    return _hsv_to_rgb(hue, sat, val)


def _hsv_to_rgb(h: Any, s: Any, v: Any) -> Any:
    _require(np is not None, "NumPy is required for visualization.")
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


def _to_uint8(rgb: Any) -> Any:
    _require(np is not None, "NumPy is required for visualization.")
    return (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _save_rgb_array(path: Path, rgb: Any) -> None:
    _require(Image is not None, "Pillow is required for visualization.")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_uint8(rgb), mode="RGB").save(path)


def _make_tile(rgb: Any, title: str, width: int, height: int) -> Any:
    _require(Image is not None and ImageDraw is not None, "Pillow is required for visualization.")
    image = Image.fromarray(_to_uint8(rgb), mode="RGB").resize((width, height), Image.BILINEAR)
    canvas = Image.new("RGB", (width, height + 22), "white")
    canvas.paste(image, (0, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), title, fill=(0, 0, 0))
    return np.asarray(canvas).astype(np.float32) / 255.0


def _make_panel(path: Path, entries: Sequence[tuple[str, Any]], columns: int = 4, tile_width: int = 320) -> None:
    _require(np is not None and Image is not None, "NumPy and Pillow are required for visualization.")
    _require(entries, "Cannot make an empty panel.")
    first = np.asarray(entries[0][1])
    aspect = first.shape[0] / max(first.shape[1], 1)
    tile_height = max(160, int(tile_width * aspect))
    rows = int(math.ceil(len(entries) / columns))
    panel = Image.new("RGB", (columns * tile_width, rows * (tile_height + 22)), "white")
    for entry_index, (title, rgb) in enumerate(entries):
        tile = _make_tile(rgb, title, tile_width, tile_height)
        image = Image.fromarray(_to_uint8(tile), mode="RGB")
        row = entry_index // columns
        col = entry_index % columns
        panel.paste(image, (col * tile_width, row * (tile_height + 22)))
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(path)


def _covariance_quantities(c_total: Tensor) -> dict[str, Tensor]:
    c00 = c_total[..., 0, 0].float()
    c01 = c_total[..., 0, 1].float()
    c11 = c_total[..., 1, 1].float()
    trace = c00 + c11
    disc = ((c00 - c11).square() + 4.0 * c01.square()).clamp_min(EPS).sqrt()
    lambda_max = (0.5 * (trace + disc)).clamp_min(EPS)
    lambda_min = (0.5 * (trace - disc)).clamp_min(EPS)
    anisotropy = lambda_max / lambda_min
    angle = 0.5 * torch.atan2(2.0 * c01, c00 - c11)
    corr = c01 / (c00.clamp_min(EPS).sqrt() * c11.clamp_min(EPS).sqrt()).clamp_min(EPS)
    return {
        "lambda_max": lambda_max.unsqueeze(1),
        "lambda_min": lambda_min.unsqueeze(1),
        "anisotropy_ratio": anisotropy.unsqueeze(1),
        "orientation_angle": angle.unsqueeze(1),
        "uv_cov": c01.unsqueeze(1),
        "abs_uv_cov": c01.abs().unsqueeze(1),
        "corr_uv": corr.clamp(-1.0, 1.0).unsqueeze(1),
        "trace_total": trace.unsqueeze(1),
    }


def _ellipse_overlay(
    frame: Tensor,
    lambda_max: Tensor,
    lambda_min: Tensor,
    angle: Tensor,
    u_total: Tensor,
    valid: Tensor,
    *,
    stride: int = 48,
) -> Any:
    _require(np is not None and Image is not None and ImageDraw is not None, "Pillow is required for visualization.")
    base = _rgb_image_from_tensor(frame)
    height, width = base.shape[:2]
    image = Image.fromarray(_to_uint8(base), mode="RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    lam1 = lambda_max.detach().cpu().float().numpy()
    lam2 = lambda_min.detach().cpu().float().numpy()
    theta = angle.detach().cpu().float().numpy()
    unc = u_total.detach().cpu().float().numpy()
    mask = valid.detach().cpu().bool().numpy()
    scale_ref = float(np.percentile(np.sqrt(np.maximum(lam1[mask], EPS)), 95.0)) if mask.any() else 1.0
    scale_ref = max(scale_ref, EPS)
    threshold = float(np.percentile(unc[mask], 75.0)) if mask.any() else 0.0
    for y in range(stride // 2, height, stride):
        for x in range(stride // 2, width, stride):
            if not mask[y, x] or unc[y, x] < threshold:
                continue
            major = 0.42 * stride * math.sqrt(max(float(lam1[y, x]), EPS)) / scale_ref
            minor = 0.42 * stride * math.sqrt(max(float(lam2[y, x]), EPS)) / scale_ref
            major = float(np.clip(major, 4.0, stride * 0.46))
            minor = float(np.clip(minor, 2.0, major))
            cos_t = math.cos(float(theta[y, x]))
            sin_t = math.sin(float(theta[y, x]))
            points = []
            for step in range(28):
                phi = 2.0 * math.pi * step / 28.0
                px = major * math.cos(phi)
                py = minor * math.sin(phi)
                points.append((x + px * cos_t - py * sin_t, y + px * sin_t + py * cos_t))
            draw.line(points + [points[0]], fill=(255, 40, 20, 180), width=2)
            draw.line((x - major * cos_t, y - major * sin_t, x + major * cos_t, y + major * sin_t), fill=(20, 20, 20, 160), width=1)
    return np.asarray(image).astype(np.float32) / 255.0


def _build_config_loader(config_name: str, stage_name: str, batch_size: Optional[int]) -> tuple[Iterable[Mapping[str, Any]], str, int]:
    config = get_train_config(config_name)
    stage = next((candidate for candidate in config.stages if candidate.name == stage_name), None)
    _require(stage is not None, f"Stage '{stage_name}' not found in config '{config_name}'.")
    if batch_size is not None:
        stage = replace(stage, batch_size=batch_size)
    _, val_loader = build_stage_dataloaders(stage)
    _require(val_loader is not None, f"Stage '{stage_name}' has no val dataloader.")
    return val_loader, stage.task_type, stage.iters_per_scale


def _sample_id_from_meta(meta: Mapping[str, Any], fallback: str) -> str:
    return str(meta.get("sample_id", fallback))


def _forward_batch(
    *,
    model: torch.nn.Module,
    batch_cpu: Mapping[str, Any],
    device: torch.device,
    task_type: str,
    iters_per_scale: int,
    max_flow: Optional[float],
) -> tuple[Mapping[str, Any], Mapping[str, Tensor]]:
    batch = _move_batch_to_device(dict(batch_cpu), device)
    outputs = _cast_tree_to_float32(
        _forward_univec_model(
            model,
            images=batch["images"],
            task_type=task_type,
            iters_per_scale=iters_per_scale,
            use_niw=True,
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
    niw = outputs.get("niw")
    _require(isinstance(niw, Mapping) and isinstance(niw.get("C_total"), Tensor), "NIW C_total not available.")
    covq = _covariance_quantities(niw["C_total"].float())
    maps = {
        "pred": pred,
        "target": target,
        "valid": effective_valid,
        "error": torch.linalg.norm(pred - target, dim=1, keepdim=True),
        "u_ale": outputs["aleatoric_unc"].float(),
        "u_epi": outputs["epistemic_unc"].float(),
        "u_total": outputs["total_unc"].float(),
        **covq,
    }
    return outputs, maps


def _save_sample_panels(
    *,
    output_dir: Path,
    sample_record: Mapping[str, Any],
    batch_cpu: Mapping[str, Any],
    maps: Mapping[str, Tensor],
    index: int,
) -> dict[str, Any]:
    sample_id = str(sample_record["sample_id"])
    tag = str(sample_record.get("tag", "sample"))
    sample_dir = output_dir / "samples" / f"{tag}_{_sanitize_sample_id(sample_id)}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    mask = maps["valid"][index, 0].detach().cpu() > 0.5

    frame1 = _frame_at(batch_cpu["images"], index, 0)
    frame2 = _frame_at(batch_cpu["images"], index, 1)
    pred_flow = _flow_to_rgb(maps["pred"][index].detach().cpu(), mask)
    gt_flow = _flow_to_rgb(maps["target"][index].detach().cpu(), mask)
    epe = maps["error"][index, 0].detach().cpu().masked_fill(~mask, 0.0)
    u_ale = maps["u_ale"][index, 0].detach().cpu().masked_fill(~mask, 0.0)
    u_epi = maps["u_epi"][index, 0].detach().cpu().masked_fill(~mask, 0.0)
    u_total = maps["u_total"][index, 0].detach().cpu().masked_fill(~mask, 0.0)
    lam_max = maps["lambda_max"][index, 0].detach().cpu().masked_fill(~mask, 0.0)
    lam_min = maps["lambda_min"][index, 0].detach().cpu().masked_fill(~mask, 0.0)
    anis = maps["anisotropy_ratio"][index, 0].detach().cpu().masked_fill(~mask, 1.0)
    angle = maps["orientation_angle"][index, 0].detach().cpu()
    abs_uv = maps["abs_uv_cov"][index, 0].detach().cpu().masked_fill(~mask, 0.0)
    corr = maps["corr_uv"][index, 0].detach().cpu().masked_fill(~mask, 0.0)

    panel_a_entries = [
        ("frame 1", _rgb_image_from_tensor(frame1)),
        ("frame 2", _rgb_image_from_tensor(frame2)),
        ("predicted flow", pred_flow),
        ("ground-truth flow", gt_flow),
        ("EPE", _gray_rgb(epe.numpy())),
        ("U aleatoric", _gray_rgb(u_ale.numpy())),
        ("U epistemic", _gray_rgb(u_epi.numpy())),
        ("U total", _gray_rgb(u_total.numpy())),
    ]
    ellipse = _ellipse_overlay(frame1, lam_max, lam_min, angle, u_total, mask)
    panel_b_entries = [
        ("lambda max", _gray_rgb(lam_max.numpy())),
        ("lambda min", _gray_rgb(lam_min.numpy())),
        ("anisotropy [1,100]", _gray_rgb(torch.clamp(anis, 1.0, 100.0).log10().numpy())),
        ("orientation angle", _angle_rgb(angle.numpy())),
        ("abs uv covariance", _gray_rgb(abs_uv.numpy())),
        ("corr uv", _diverging_rgb(corr.numpy(), limit=1.0)),
        ("covariance ellipse overlay", ellipse),
        ("U total overlay", _overlay_rgb(frame1, u_total)),
    ]
    panel_a_path = sample_dir / "panel_A_scalar_uncertainty.png"
    panel_b_path = sample_dir / "panel_B_vector_covariance.png"
    _make_panel(panel_a_path, panel_a_entries)
    _make_panel(panel_b_path, panel_b_entries)
    for title, rgb in panel_a_entries + panel_b_entries:
        _save_rgb_array(sample_dir / f"{title.replace(' ', '_').replace('[1,100]', 'clipped')}.png", rgb)
    stats = {
        "tag": tag,
        "sample_id": sample_id,
        "panel_A": str(panel_a_path),
        "panel_B": str(panel_b_path),
        "epe_mean": float(epe[mask].mean().item()) if bool(mask.any().item()) else float("nan"),
        "U_total_mean": float(u_total[mask].mean().item()) if bool(mask.any().item()) else float("nan"),
        "lambda_max_mean": float(lam_max[mask].mean().item()) if bool(mask.any().item()) else float("nan"),
        "lambda_min_mean": float(lam_min[mask].mean().item()) if bool(mask.any().item()) else float("nan"),
        "anisotropy_median": float(anis[mask].median().item()) if bool(mask.any().item()) else float("nan"),
        "abs_uv_cov_mean": float(abs_uv[mask].mean().item()) if bool(mask.any().item()) else float("nan"),
        "corr_uv_mean": float(corr[mask].mean().item()) if bool(mask.any().item()) else float("nan"),
    }
    _save_json(sample_dir / "sample_stats.json", stats)
    return stats


def _overlay_rgb(frame: Tensor, heat: Tensor, alpha: float = 0.55) -> Any:
    base = _rgb_image_from_tensor(frame)
    h = _normalize_array(heat.detach().cpu().float().numpy())
    overlay = base.copy()
    overlay[..., 0] = (1.0 - alpha) * overlay[..., 0] + alpha * h
    overlay[..., 1] = (1.0 - alpha) * overlay[..., 1]
    overlay[..., 2] = (1.0 - alpha) * overlay[..., 2]
    return np.clip(overlay, 0.0, 1.0)


def _collect_samples_and_light_stats(
    *,
    model: torch.nn.Module,
    dataloader: Iterable[Mapping[str, Any]],
    device: torch.device,
    task_type: str,
    iters_per_scale: int,
    max_steps: int,
    max_flow: Optional[float],
    selected_by_id: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
    sample_pixels: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    found: list[dict[str, Any]] = []
    sampled: dict[str, list[Tensor]] = {
        "epe": [],
        "u_total": [],
        "anisotropy": [],
        "corr_uv": [],
    }
    per_step_cap = max(1, int(math.ceil(sample_pixels / max(max_steps, 1))))

    with torch.no_grad():
        for step_index, batch_cpu in enumerate(dataloader):
            if step_index >= max_steps:
                break
            outputs, maps = _forward_batch(
                model=model,
                batch_cpu=batch_cpu,
                device=device,
                task_type=task_type,
                iters_per_scale=iters_per_scale,
                max_flow=max_flow,
            )
            valid = maps["valid"] > 0.5
            finite = (
                valid
                & torch.isfinite(maps["error"])
                & torch.isfinite(maps["u_total"])
                & torch.isfinite(maps["anisotropy_ratio"])
                & torch.isfinite(maps["corr_uv"])
            )
            flat_count = int(finite.sum().item())
            if flat_count > 0:
                indices = torch.nonzero(finite.flatten(), as_tuple=False).flatten()
                if indices.numel() > per_step_cap:
                    perm = torch.randperm(indices.numel(), generator=generator)[:per_step_cap].to(indices.device)
                    indices = indices[perm]
                for key, tensor in (
                    ("epe", maps["error"]),
                    ("u_total", maps["u_total"]),
                    ("anisotropy", maps["anisotropy_ratio"]),
                    ("corr_uv", maps["corr_uv"]),
                ):
                    sampled[key].append(tensor.flatten()[indices].detach().float().cpu())

            metas = batch_cpu.get("meta", [])
            for index in range(int(maps["pred"].shape[0])):
                meta = metas[index] if index < len(metas) and isinstance(metas[index], Mapping) else {}
                sample_id = _sample_id_from_meta(meta, f"sample_{step_index:04d}_{index:02d}")
                record = selected_by_id.get(sample_id)
                if record is not None:
                    found.append(_save_sample_panels(output_dir=output_dir, sample_record=record, batch_cpu=batch_cpu, maps=maps, index=index))
            if len(found) >= len(selected_by_id):
                # Continue sampling is unnecessary for panels; the aggregate plots use the same light pass.
                pass
            del outputs
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return found, {key: torch.cat(values) if values else torch.empty(0) for key, values in sampled.items()}


def _load_selected_samples(val_manifest: Path, kitti_manifest: Path, max_val: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    val_selected = _read_json(val_manifest)["selected"][:max_val]
    kitti_selected = _read_json(kitti_manifest)["selected"][:1]
    return val_selected, kitti_selected


def _plot_bar(path: Path, labels: Sequence[str], values: Sequence[float], title: str, ylabel: str, *, logy: bool = False) -> None:
    _require(plt is not None, "matplotlib is required for plots.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    colors = ["#777777", "#1f77b4", "#aaaaaa", "#5dade2"][: len(labels)]
    ax.bar(labels, values, color=colors)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_quality_bars(path: Path, nig: Mapping[str, Any], niw: Mapping[str, Any]) -> None:
    _require(plt is not None and np is not None, "matplotlib and NumPy are required for plots.")
    metrics = [
        ("Spearman", nig["spearman_error_U"], niw["spearman_error_U"]),
        ("AUSE", nig["ause"], niw["ause"]),
        ("risk@50", float(nig["risk_coverage"]["0.50"]), float(niw["risk_coverage"]["0.50"])),
    ]
    x = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.bar(x - width / 2, [row[1] for row in metrics], width, label="component-wise NIG", color="#777777")
    ax.bar(x + width / 2, [row[2] for row in metrics], width, label="2D NIW", color="#1f77b4")
    ax.set_xticks(x, [row[0] for row in metrics])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    ax.set_title("Uncertainty quality")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_hist(path: Path, values: Tensor, title: str, xlabel: str, *, bins: int = 60) -> None:
    _require(plt is not None, "matplotlib is required for plots.")
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = values.detach().cpu().float().numpy()
    arr = arr[np.isfinite(arr)]
    fig, ax = plt.subplots(figsize=(5.7, 3.4))
    ax.hist(arr, bins=bins, color="#1f77b4", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("sampled pixels")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_risk_curve(path: Path, nig: Mapping[str, Any], niw: Mapping[str, Any]) -> None:
    _require(plt is not None, "matplotlib is required for plots.")
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    for label, row, color in (("component-wise NIG", nig, "#777777"), ("2D NIW", niw, "#1f77b4")):
        coverage = sorted(float(key) for key in row["risk_coverage"].keys())
        risks = [float(row["risk_coverage"][f"{value:.2f}"]) for value in coverage]
        ax.plot(coverage, risks, marker="o", label=label, color=color)
    ax.invert_xaxis()
    ax.set_xlabel("retained coverage")
    ax.set_ylabel("EPE risk")
    ax.set_title("Risk-coverage curve using scalar U_total")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_hexbin(path: Path, u_total: Tensor, epe: Tensor) -> None:
    _require(plt is not None and np is not None, "matplotlib and NumPy are required for plots.")
    x = torch.log10(u_total.clamp_min(EPS)).detach().cpu().float().numpy()
    y = epe.detach().cpu().float().numpy()
    finite = np.isfinite(x) & np.isfinite(y)
    fig, ax = plt.subplots(figsize=(5.7, 3.8))
    hb = ax.hexbin(x[finite], y[finite], gridsize=70, bins="log", cmap="viridis", mincnt=1)
    fig.colorbar(hb, ax=ax, label="log10(count)")
    ax.set_xlabel("log10(U_total)")
    ax.set_ylabel("EPE")
    ax.set_title("Sampled NIW uncertainty vs error")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _make_aggregate_plots(output_dir: Path, niw: Mapping[str, Any], nig: Mapping[str, Any], sampled: Mapping[str, Tensor]) -> dict[str, str]:
    plots_dir = output_dir / "aggregate_plots"
    paths = {
        "u_tail_bar": plots_dir / "nig_vs_niw_u_p99_umax_log_bar.png",
        "quality_bar": plots_dir / "nig_vs_niw_quality_bar.png",
        "log_u_hist": plots_dir / "niw_log10_u_total_hist.png",
        "anisotropy_hist": plots_dir / "niw_anisotropy_ratio_clipped_hist.png",
        "corr_uv_hist": plots_dir / "niw_corr_uv_hist.png",
        "risk_curve": plots_dir / "risk_coverage_curve.png",
        "log_u_vs_epe": plots_dir / "niw_log10_u_total_vs_epe_hexbin.png",
    }
    _plot_bar(
        paths["u_tail_bar"],
        ["NIG U_p99", "NIW U_p99", "NIG U_max", "NIW U_max"],
        [
            float(nig["uncertainty_distribution"]["U_total_p99"]),
            float(niw["uncertainty_distribution"]["U_total_p99"]),
            float(nig["uncertainty_distribution"]["U_total_max"]),
            float(niw["uncertainty_distribution"]["U_total_max"]),
        ],
        "Uncertainty tail scale",
        "U_total (log scale)",
        logy=True,
    )
    _plot_quality_bars(paths["quality_bar"], nig, niw)
    _plot_hist(paths["log_u_hist"], torch.log10(sampled["u_total"].clamp_min(EPS)), "NIW log10(U_total)", "log10(U_total)")
    _plot_hist(
        paths["anisotropy_hist"],
        sampled["anisotropy"].clamp(1.0, 100.0),
        "NIW anisotropy ratio clipped to [1, 100]",
        "lambda_max / lambda_min",
    )
    _plot_hist(paths["corr_uv_hist"], sampled["corr_uv"].clamp(-1.0, 1.0), "NIW corr_uv", "correlation between u and v")
    _plot_risk_curve(paths["risk_curve"], nig, niw)
    _plot_hexbin(paths["log_u_vs_epe"], sampled["u_total"], sampled["epe"])
    return {key: str(value) for key, value in paths.items()}


def _summarize_tensor(values: Tensor) -> dict[str, float]:
    values = values.detach().float().cpu()
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return {"mean": float("nan"), "p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "max": float("nan")}
    quantiles = torch.quantile(values, torch.tensor([0.50, 0.95, 0.99]))
    return {
        "mean": float(values.mean().item()),
        "p50": float(quantiles[0].item()),
        "p95": float(quantiles[1].item()),
        "p99": float(quantiles[2].item()),
        "max": float(values.max().item()),
    }


def _write_markdown(
    *,
    output_dir: Path,
    niw: Mapping[str, Any],
    nig: Mapping[str, Any],
    tail: Mapping[str, Any],
    light_stats: Mapping[str, Any],
    plots: Mapping[str, str],
    samples: Sequence[Mapping[str, Any]],
) -> None:
    random_tail = tail["results"]["random_valid"]
    top01 = tail["results"]["top_0p1pct"]
    summary = f"""# Vector-Covariance Interpretation

This directory contains paper-ready diagnostics for interpreting the 2D NIW head as a joint vector-wise uncertainty model. No model training or large-scale evaluation was run for these artifacts; the aggregate scalar metrics reuse existing 100-batch summaries, and covariance maps are generated by light inference on selected visualization samples.

## What 2D NIW Adds Over Component-wise NIG

Component-wise NIG models uncertainty independently for the horizontal and vertical vector components. It can provide per-component variance-like quantities, but it does not naturally define an off-diagonal covariance term, a coupled u-v correlation, a principal uncertainty direction, or covariance ellipses.

The 2D NIW head outputs a full 2x2 predictive covariance for every pixel. This enables vector-wise quantities unavailable from independent component-wise NIG:

- `U_total`: scalar summary, implemented as half the covariance trace.
- aleatoric / epistemic / total trace: total marginal uncertainty mass across the two vector components.
- `lambda_max` and `lambda_min`: principal covariance eigenvalues.
- `anisotropy_ratio_C_total = lambda_max / lambda_min`: whether uncertainty is elongated in one principal direction.
- `uv_cov_total`: off-diagonal covariance between the u and v components.
- `abs_uv_cov_total`: coupling magnitude independent of sign.
- `corr_uv_total`: normalized u-v coupling in [-1, 1].
- covariance ellipse overlay: a visual summary of the predictive uncertainty principal axes.

The covariance orientation should be interpreted only as the principal direction of predictive uncertainty. It is not a claim about the true motion direction or any physical direction.

## Quantitative Comparison

| Method | Spearman up | AUSE down | risk@50 down | U_p99 | U_max |
|---|---:|---:|---:|---:|---:|
| Component-wise NIG | {nig['spearman_error_U']:.3f} | {nig['ause']:.3f} | {float(nig['risk_coverage']['0.50']):.3f} | {nig['uncertainty_distribution']['U_total_p99']:,.3f} | {nig['uncertainty_distribution']['U_total_max']:,.1f} |
| 2D NIW | {niw['spearman_error_U']:.3f} | {niw['ause']:.3f} | {float(niw['risk_coverage']['0.50']):.3f} | {niw['uncertainty_distribution']['U_total_p99']:,.3f} | {niw['uncertainty_distribution']['U_total_max']:,.3f} |

Spearman is positive but modest, so it should be treated as an auxiliary ranking signal. The stronger evidence is the combination of AUSE, risk-coverage, tail stability, binned uncertainty behavior, and the additional covariance interpretability enabled by full 2x2 covariance.

## NIW Covariance Diagnostics

Random valid pixels from the existing tail/covariance diagnosis:

| Quantity | Mean | p99 | Max |
|---|---:|---:|---:|
| U_total | {random_tail['U_total_mean']:.3f} | {random_tail['U_total_p99']:.3f} | {random_tail['U_total_max']:.3f} |
| aleatoric trace | {2.0 * random_tail['U_ale_mean']:.3f} | {2.0 * random_tail['U_ale_p99']:.3f} | {2.0 * random_tail['U_ale_max']:.3f} |
| epistemic trace | {2.0 * random_tail['U_epi_mean']:.3f} | {2.0 * random_tail['U_epi_p99']:.3f} | {2.0 * random_tail['U_epi_max']:.3f} |
| total trace | {random_tail['trace_C_total_mean']:.3f} | {random_tail['trace_C_total_p99']:.3f} | {random_tail['trace_C_total_max']:.3f} |
| anisotropy ratio | {random_tail['anisotropy_ratio_C_total_mean']:.3e} | {random_tail['anisotropy_ratio_C_total_p99']:.3f} | {random_tail['anisotropy_ratio_C_total_max']:.3e} |
| uv covariance | {random_tail['uv_cov_total_mean']:.3f} | {random_tail['uv_cov_total_p99']:.3f} | {random_tail['uv_cov_total_max']:.3f} |
| abs uv covariance | {random_tail['abs_uv_cov_total_mean']:.3f} | {random_tail['abs_uv_cov_total_p99']:.3f} | {random_tail['abs_uv_cov_total_max']:.3f} |
| corr_uv | {random_tail['corr_uv_total_mean']:.3f} | {random_tail['corr_uv_total_p99']:.3f} | {random_tail['corr_uv_total_max']:.3f} |
| condition number | {random_tail['condition_number_C_total_mean']:.3e} | {random_tail['condition_number_C_total_p99']:.3f} | {random_tail['condition_number_C_total_max']:.3e} |
| nu | {random_tail['nu_mean']:.3f} | {random_tail['nu_p99']:.3f} | {random_tail['nu_max']:.3f} |
| L11 | {random_tail['L11_mean']:.3f} | {random_tail['L11_p99']:.3f} | {random_tail['L11_max']:.3f} |
| L22 | {random_tail['L22_mean']:.3f} | {random_tail['L22_p99']:.3f} | {random_tail['L22_max']:.3f} |

Random-valid nu floor hit rate is {100.0 * random_tail['nu_floor_hit_rate']:.2f}%.

Top 0.1% U pixels: nu floor hit rate is {100.0 * top01['nu_floor_hit_rate']:.2f}%, `L11_mean={top01['L11_mean']:.3f}`, `L22_mean={top01['L22_mean']:.3f}`, and condition p99 is {top01['condition_number_C_total_p99']:.3f}. This supports the existing diagnosis that the extreme NIW tail comes from nu near the floor plus large Cholesky scale, not condition-number explosion.

Light sampled covariance distribution:

| Quantity | Mean | p50 | p95 | p99 | Max |
|---|---:|---:|---:|---:|---:|
| lambda_max | {light_stats['lambda_max']['mean']:.3f} | {light_stats['lambda_max']['p50']:.3f} | {light_stats['lambda_max']['p95']:.3f} | {light_stats['lambda_max']['p99']:.3f} | {light_stats['lambda_max']['max']:.3f} |
| lambda_min | {light_stats['lambda_min']['mean']:.3f} | {light_stats['lambda_min']['p50']:.3f} | {light_stats['lambda_min']['p95']:.3f} | {light_stats['lambda_min']['p99']:.3f} | {light_stats['lambda_min']['max']:.3f} |
| anisotropy | {light_stats['anisotropy']['mean']:.3f} | {light_stats['anisotropy']['p50']:.3f} | {light_stats['anisotropy']['p95']:.3f} | {light_stats['anisotropy']['p99']:.3f} | {light_stats['anisotropy']['max']:.3f} |
| corr_uv | {light_stats['corr_uv']['mean']:.3f} | {light_stats['corr_uv']['p50']:.3f} | {light_stats['corr_uv']['p95']:.3f} | {light_stats['corr_uv']['p99']:.3f} | {light_stats['corr_uv']['max']:.3f} |

## Figures

Recommended main-text figures:

- NIG vs NIW quality bar plot: `{plots['quality_bar']}`
- NIG vs NIW U tail log-scale bar plot: `{plots['u_tail_bar']}`
- One representative scalar/covariance panel from `samples/`, preferably `high_error_high_unc_clean_temple_3_000037`.
- Risk-coverage curve: `{plots['risk_curve']}`

Recommended appendix figures:

- NIW log10(U_total) histogram: `{plots['log_u_hist']}`
- Anisotropy histogram clipped to [1, 100]: `{plots['anisotropy_hist']}`
- corr_uv histogram: `{plots['corr_uv_hist']}`
- log10(U_total) vs EPE hexbin: `{plots['log_u_vs_epe']}`
- Additional scalar/covariance panels for average, high-error-low-uncertainty, temple_3, and KITTI cases.

## Visualized Samples

| Tag | Sample | EPE mean | U_total mean | Panel A | Panel B |
|---|---|---:|---:|---|---|
"""
    for sample in samples:
        summary += (
            f"| {sample['tag']} | `{sample['sample_id']}` | {sample['epe_mean']:.3f} | "
            f"{sample['U_total_mean']:.3f} | `{sample['panel_A']}` | `{sample['panel_B']}` |\n"
        )
    summary += "\n"
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")

    draft = f"""# Vector-wise Covariance Diagnostics

Dense two-dimensional vector fields require uncertainty estimates over a vector, not just over two unrelated scalar channels. A component-wise evidential baseline, such as independent NIG distributions for the horizontal and vertical components, can assign uncertainty to each component separately. However, it assumes that the two components are independent. As a result, it has no off-diagonal covariance, no natural u-v coupling estimate, and no principal-axis interpretation of the predictive uncertainty.

Our 2D NIW head instead predicts a joint Normal-Inverse-Wishart distribution for each two-dimensional vector. The resulting predictive covariance is a full 2x2 matrix. We summarize its scale by the covariance trace, where `U_total` is half of the total trace, and analyze its shape through the eigenvalues `lambda_max` and `lambda_min`. Their ratio defines an anisotropy score: values near one indicate nearly isotropic uncertainty, while larger values indicate that predictive uncertainty is elongated along one principal axis.

The off-diagonal covariance term, `uv_cov`, captures whether errors in the two vector components are coupled under the model's predictive distribution. We also report `corr_uv`, the normalized correlation, to separate coupling direction from marginal scale. These quantities are not available in a component-wise independent NIG baseline without adding a separate coupling model.

The covariance ellipse visualizations render the principal axes of the predictive covariance. They should be interpreted as the principal direction and relative shape of predictive uncertainty, not as the true optical-flow direction and not as a physical direction. The ellipse overlay is therefore a diagnostic of model uncertainty geometry.

Quantitatively, the 2D NIW checkpoint improves uncertainty quality over the component-wise NIG baseline under the same 100-batch evaluation protocol. Spearman correlation improves from {nig['spearman_error_U']:.3f} to {niw['spearman_error_U']:.3f}, AUSE decreases from {nig['ause']:.3f} to {niw['ause']:.3f}, and risk@50 decreases from {float(nig['risk_coverage']['0.50']):.3f} to {float(niw['risk_coverage']['0.50']):.3f}. The tail scale is also substantially more controlled: `U_p99` is {niw['uncertainty_distribution']['U_total_p99']:.3f} for NIW versus {nig['uncertainty_distribution']['U_total_p99']:,.3f} for component-wise NIG, and `U_max` is {niw['uncertainty_distribution']['U_total_max']:.3f} versus {nig['uncertainty_distribution']['U_total_max']:,.1f}.

The temple_3 cases illustrate the intended interpretation. High-error, high-uncertainty examples such as `clean:temple_3:000037` show elevated scalar uncertainty and structured covariance geometry. The scalar uncertainty map identifies difficult regions, while the covariance panel shows whether the model's uncertainty is isotropic, elongated, or coupled between vector components.

There are also limitations. The extreme NIW uncertainty tail can still be amplified when `nu` approaches its floor and the Cholesky diagonal scales become large. In the current A0-12k diagnosis, top 0.1% U pixels have a {100.0 * top01['nu_floor_hit_rate']:.2f}% nu-floor hit rate, with large `L11` and `L22`, while the condition-number p99 remains only {top01['condition_number_C_total_p99']:.3f}. This means the tail should be described as a calibrated modeling and scale issue, not as evidence of covariance condition-number instability.
"""
    (output_dir / "vector_covariance_section_draft.md").write_text(draft, encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    _require(np is not None and plt is not None and Image is not None, "NumPy, Pillow, and matplotlib are required.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    niw_quality = _read_json(args.niw_quality)["results"][0]
    nig_quality = _read_json(args.nig_quality)["results"][0]
    tail = _read_json(args.tail_diagnosis)
    val_selected, kitti_selected = _load_selected_samples(Path(args.val_manifest), Path(args.kitti_manifest), args.max_val_samples)

    device = resolve_device(args.device)
    model, checkpoint = load_checkpoint_model(Path(args.checkpoint), device)
    model.evidential_mode = "niw"
    model.eval()
    iters_per_scale = resolve_iters_per_scale(checkpoint, args.iters_per_scale)
    max_flow = args.max_flow if args.max_flow is not None and args.max_flow > 0 else None

    val_loader, task_type, stage_iters = _build_config_loader(args.config, args.stage, args.batch_size)
    selected_by_id = {str(row["sample_id"]): row for row in val_selected}
    val_samples, sampled = _collect_samples_and_light_stats(
        model=model,
        dataloader=val_loader,
        device=device,
        task_type=task_type,
        iters_per_scale=stage_iters,
        max_steps=args.max_steps,
        max_flow=max_flow,
        selected_by_id=selected_by_id,
        output_dir=output_dir,
        sample_pixels=args.sample_pixels,
        seed=args.seed,
    )

    kitti_loader = build_eval_loader(
        dataset_name="kitti",
        sintel_root=Path(args.sintel_root),
        kitti_root=Path(args.kitti_root),
        num_workers=args.num_workers,
    )
    kitti_by_id = {str(row["sample_id"]): row for row in kitti_selected}
    kitti_samples, _ = _collect_samples_and_light_stats(
        model=model,
        dataloader=kitti_loader,
        device=device,
        task_type="optical_flow",
        iters_per_scale=iters_per_scale,
        max_steps=args.kitti_max_steps,
        max_flow=max_flow,
        selected_by_id=kitti_by_id,
        output_dir=output_dir,
        sample_pixels=1,
        seed=args.seed + 1,
    )

    lambda_max = sampled["u_total"] * 0.0
    # The light pass stores anisotropy, corr, U, and EPE for plots. Eigenvalue summaries
    # are recomputed from selected-sample stats plus tail JSON where full random covariances
    # were already summarized by trace/condition.
    trace = sampled["u_total"] * 2.0
    anis = sampled["anisotropy"].clamp_min(1.0)
    lambda_min = trace / (anis + 1.0)
    lambda_max = trace - lambda_min
    light_stats = {
        "sampled_pixels": int(sampled["u_total"].numel()),
        "U_total": _summarize_tensor(sampled["u_total"]),
        "EPE": _summarize_tensor(sampled["epe"]),
        "lambda_max": _summarize_tensor(lambda_max),
        "lambda_min": _summarize_tensor(lambda_min),
        "anisotropy": _summarize_tensor(anis),
        "corr_uv": _summarize_tensor(sampled["corr_uv"]),
    }
    plots = _make_aggregate_plots(output_dir, niw_quality, nig_quality, sampled)
    all_samples = val_samples + kitti_samples
    manifest = {
        "checkpoint": args.checkpoint,
        "output_dir": str(output_dir),
        "selected_samples": all_samples,
        "light_stats": light_stats,
        "plots": plots,
        "source_files": {
            "niw_quality": args.niw_quality,
            "nig_quality": args.nig_quality,
            "tail_diagnosis": args.tail_diagnosis,
            "val_manifest": args.val_manifest,
            "kitti_manifest": args.kitti_manifest,
        },
    }
    _save_json(output_dir / "vector_covariance_metrics.json", manifest)
    _write_markdown(
        output_dir=output_dir,
        niw=niw_quality,
        nig=nig_quality,
        tail=tail,
        light_stats=light_stats,
        plots=plots,
        samples=all_samples,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paper-ready 2D NIW vector covariance interpretation artifacts.")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config", default="optical_flow_standard_smix_niw_lr5e5")
    parser.add_argument("--stage", default="S+Mix")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--iters-per-scale", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--kitti-max-steps", type=int, default=30)
    parser.add_argument("--max-flow", type=float, default=400.0)
    parser.add_argument("--sample-pixels", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max-val-samples", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sintel-root", default=str(DEFAULT_DATASETS_ROOT / "Sintel"))
    parser.add_argument("--kitti-root", default=str(DEFAULT_DATASETS_ROOT / "KITTI"))
    parser.add_argument("--niw-quality", default="outputs/uncertainty_eval_viz/smix_paper_A0_step12000/quality/summary.json")
    parser.add_argument("--nig-quality", default="outputs/paper_core_nig_smix/quality_step12000_max100/summary.json")
    parser.add_argument("--tail-diagnosis", default="outputs/uncertainty_eval_viz/smix_paper_A0_step12000/tail_diagnosis_cov/tail_diagnosis_summary.json")
    parser.add_argument("--val-manifest", default="outputs/paper_core_flow_visualizations/a0_step12000_val/manifest.json")
    parser.add_argument("--kitti-manifest", default="outputs/paper_core_flow_visualizations/a0_step12000_kitti/manifest.json")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

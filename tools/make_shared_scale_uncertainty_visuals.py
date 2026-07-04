#!/usr/bin/env python3
"""Generate shared-scale uncertainty decomposition visualizations.

This script is intentionally non-invasive: it reads an existing NIW checkpoint
and validation sample, then writes a new visualization set without changing any
experiment outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluate import load_checkpoint_model, resolve_device
from vector_cov_interpretation import (
    DEFAULT_CHECKPOINT,
    _build_config_loader,
    _ellipse_overlay,
    _flow_to_rgb,
    _forward_batch,
    _frame_at,
    _rgb_image_from_tensor,
    _sample_id_from_meta,
)


DEFAULT_OUTPUT_DIR = Path(
    "outputs/manuscript_sections/results_analysis_cn_final/figures_shared_scale"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate shared-scale U_ale/U_epi/U_total visualizations."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config", default="optical_flow_standard_smix_niw_lr5e5")
    parser.add_argument("--stage", default="S+Mix")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--iters-per-scale", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-flow", type=float, default=400.0)
    parser.add_argument(
        "--sample-id",
        action="append",
        default=["clean:temple_3:000037"],
        help="Sample id to export, e.g. clean:temple_3:000037. Can be repeated.",
    )
    parser.add_argument(
        "--unc-vmax-quantile",
        type=float,
        default=0.99,
        help="Shared upper color limit for U maps, computed over ale/epi/total valid pixels.",
    )
    parser.add_argument(
        "--epe-vmax-quantile",
        type=float,
        default=0.99,
        help="Upper color limit for EPE map.",
    )
    return parser.parse_args()


def sanitize_sample_id(sample_id: str) -> str:
    clean = []
    for ch in sample_id:
        if ch.isalnum() or ch in {"-", "_"}:
            clean.append(ch)
        else:
            clean.append("_")
    return "".join(clean).strip("_")


def to_numpy_2d(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().float().cpu().numpy()
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def valid_values(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = arr[mask]
    vals = vals[np.isfinite(vals)]
    return vals


def quantile_or_max(values: np.ndarray, q: float, fallback: float = 1.0) -> float:
    if values.size == 0:
        return fallback
    out = float(np.quantile(values, q))
    if not np.isfinite(out) or out <= 0:
        out = float(np.nanmax(values))
    if not np.isfinite(out) or out <= 0:
        out = fallback
    return out


def map_to_rgb(
    arr: np.ndarray,
    mask: np.ndarray,
    *,
    vmin: float,
    vmax: float,
    cmap_name: str = "magma",
) -> np.ndarray:
    cmap = plt.get_cmap(cmap_name)
    denom = max(vmax - vmin, 1e-12)
    norm = np.clip((arr - vmin) / denom, 0.0, 1.0)
    rgb = cmap(norm)[..., :3]
    rgb[~mask] = 1.0
    return (rgb * 255.0).round().astype(np.uint8)


def save_image(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)


def stats_for(arr: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    vals = valid_values(arr, mask)
    if vals.size == 0:
        return {
            "mean": float("nan"),
            "p50": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
        }
    return {
        "mean": float(np.mean(vals)),
        "p50": float(np.quantile(vals, 0.50)),
        "p95": float(np.quantile(vals, 0.95)),
        "p99": float(np.quantile(vals, 0.99)),
        "max": float(np.max(vals)),
    }


def save_panel(
    out_path: Path,
    *,
    frame1: np.ndarray,
    pred_flow: np.ndarray,
    epe: np.ndarray,
    u_ale: np.ndarray,
    u_epi: np.ndarray,
    u_total: np.ndarray,
    epi_fraction: np.ndarray,
    mask: np.ndarray,
    u_vmax: float,
    epe_vmax: float,
    sample_id: str,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
    axes = axes.ravel()

    entries: List[Tuple[str, np.ndarray, str, float, float]] = [
        ("Input frame", frame1, "image", 0.0, 1.0),
        ("Predicted vector field", pred_flow, "image", 0.0, 1.0),
        ("EPE", epe, "viridis", 0.0, epe_vmax),
        ("U_total (shared scale)", u_total, "magma", 0.0, u_vmax),
        ("U_aleatoric (shared scale)", u_ale, "magma", 0.0, u_vmax),
        ("U_epistemic (shared scale)", u_epi, "magma", 0.0, u_vmax),
        ("U_epi / U_total", epi_fraction, "cividis", 0.0, 1.0),
        ("U_total - U_aleatoric", np.maximum(u_total - u_ale, 0.0), "magma", 0.0, u_vmax),
    ]

    for ax, (title, arr, cmap, vmin, vmax) in zip(axes, entries):
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        if cmap == "image":
            ax.imshow(arr)
        else:
            show_arr = np.array(arr, copy=True)
            show_arr[~mask] = np.nan
            im = ax.imshow(show_arr, cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(im, ax=ax, shrink=0.78, fraction=0.046)

    fig.suptitle(f"Shared-scale uncertainty decomposition: {sample_id}", fontsize=13)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_compact_decomposition_panel(
    out_path: Path,
    *,
    u_ale: np.ndarray,
    u_epi: np.ndarray,
    u_total: np.ndarray,
    epi_fraction: np.ndarray,
    mask: np.ndarray,
    u_vmax: float,
    sample_id: str,
) -> None:
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(12.2, 3.15),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1, 1, 1, 1.05]},
    )
    maps = [
        ("$U_{ale}$", u_ale, "magma", 0.0, u_vmax),
        ("$U_{epi}$", u_epi, "magma", 0.0, u_vmax),
        ("$U_{total}$", u_total, "magma", 0.0, u_vmax),
        ("$U_{epi}/U_{total}$", epi_fraction, "cividis", 0.0, 1.0),
    ]
    first_im = None
    ratio_im = None
    for ax, (title, arr, cmap, vmin, vmax) in zip(axes, maps):
        show_arr = np.array(arr, copy=True)
        show_arr[~mask] = np.nan
        im = ax.imshow(show_arr, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
        if first_im is None:
            first_im = im
        if title == "$U_{epi}/U_{total}$":
            ratio_im = im

    if first_im is not None:
        fig.colorbar(first_im, ax=axes[:3], shrink=0.82, fraction=0.030, pad=0.02, label="shared U scale")
    if ratio_im is not None:
        fig.colorbar(ratio_im, ax=axes[3], shrink=0.82, fraction=0.045, pad=0.02)

    fig.suptitle(f"Shared-scale uncertainty maps: {sample_id}", fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def save_vector_covariance_panel(
    out_path: Path,
    *,
    frame1_tensor: torch.Tensor,
    u_total: np.ndarray,
    lam_max: np.ndarray,
    lam_min: np.ndarray,
    anisotropy: np.ndarray,
    corr_uv: np.ndarray,
    ellipse: np.ndarray,
    mask: np.ndarray,
    u_vmax: float,
    sample_id: str,
) -> None:
    eps = 1e-12
    log_anis = np.log10(np.clip(anisotropy, 1.0, 100.0))
    eig_gap = np.clip((lam_max - lam_min) / (lam_max + lam_min + eps), 0.0, 1.0)

    fig, axes = plt.subplots(1, 5, figsize=(15.0, 3.1), constrained_layout=True)
    entries = [
        ("$U_{total}$", u_total, "magma", 0.0, u_vmax, "trace scale"),
        (r"$\log_{10}(\lambda_{max}/\lambda_{min})$", log_anis, "viridis", 0.0, 2.0, "anisotropy"),
        (r"$(\lambda_{max}-\lambda_{min})/(\lambda_{max}+\lambda_{min})$", eig_gap, "viridis", 0.0, 1.0, "eigen-gap"),
        (r"$corr_{uv}$", corr_uv, "coolwarm", -1.0, 1.0, "signed coupling"),
    ]
    for ax, (title, arr, cmap, vmin, vmax, label) in zip(axes[:4], entries):
        show_arr = np.array(arr, copy=True)
        show_arr[~mask] = np.nan
        im = ax.imshow(show_arr, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.76, fraction=0.048, pad=0.02, label=label)

    axes[4].imshow(ellipse)
    axes[4].set_title("covariance ellipse overlay", fontsize=10)
    axes[4].axis("off")

    fig.suptitle(f"Vector-covariance diagnostics: {sample_id}", fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def export_sample(
    out_dir: Path,
    sample_id: str,
    batch_cpu: Dict[str, object],
    maps: Dict[str, torch.Tensor],
    index: int,
    unc_vmax_quantile: float,
    epe_vmax_quantile: float,
) -> None:
    sample_dir = out_dir / sanitize_sample_id(sample_id)
    sample_dir.mkdir(parents=True, exist_ok=True)

    mask = to_numpy_2d(maps["valid"][index]) > 0.5
    u_ale = to_numpy_2d(maps["u_ale"][index])
    u_epi = to_numpy_2d(maps["u_epi"][index])
    u_total = to_numpy_2d(maps["u_total"][index])
    epe = to_numpy_2d(maps["error"][index])
    lam_max = to_numpy_2d(maps["lambda_max"][index])
    lam_min = to_numpy_2d(maps["lambda_min"][index])
    anisotropy = to_numpy_2d(maps["anisotropy_ratio"][index])
    corr_uv = to_numpy_2d(maps["corr_uv"][index])
    abs_uv = to_numpy_2d(maps["abs_uv_cov"][index])

    combined_unc = np.concatenate(
        [
            valid_values(u_ale, mask),
            valid_values(u_epi, mask),
            valid_values(u_total, mask),
        ]
    )
    u_vmax = quantile_or_max(combined_unc, unc_vmax_quantile)
    epe_vmax = quantile_or_max(valid_values(epe, mask), epe_vmax_quantile)

    eps = 1e-12
    epi_fraction = np.zeros_like(u_total, dtype=np.float32)
    epi_fraction[mask] = np.clip(u_epi[mask] / (u_total[mask] + eps), 0.0, 1.0)
    epi_over_ale = np.zeros_like(u_total, dtype=np.float32)
    epi_over_ale[mask] = np.clip(u_epi[mask] / (u_ale[mask] + eps), 0.0, 5.0)

    pred_flow_rgb = _flow_to_rgb(maps["pred"][index].detach().cpu(), torch.from_numpy(mask))
    frame1_tensor = _frame_at(batch_cpu["images"], index, 0)
    frame1 = _rgb_image_from_tensor(frame1_tensor)
    mask_t = maps["valid"][index, 0].detach().cpu() > 0.5
    ellipse = _ellipse_overlay(
        frame1_tensor,
        maps["lambda_max"][index, 0].detach().cpu(),
        maps["lambda_min"][index, 0].detach().cpu(),
        maps["orientation_angle"][index, 0].detach().cpu(),
        maps["u_total"][index, 0].detach().cpu(),
        mask_t,
    )

    save_image(
        sample_dir / "U_aleatoric_shared_scale.png",
        map_to_rgb(u_ale, mask, vmin=0.0, vmax=u_vmax, cmap_name="magma"),
    )
    save_image(
        sample_dir / "U_epistemic_shared_scale.png",
        map_to_rgb(u_epi, mask, vmin=0.0, vmax=u_vmax, cmap_name="magma"),
    )
    save_image(
        sample_dir / "U_total_shared_scale.png",
        map_to_rgb(u_total, mask, vmin=0.0, vmax=u_vmax, cmap_name="magma"),
    )
    save_image(
        sample_dir / "U_epistemic_fraction.png",
        map_to_rgb(epi_fraction, mask, vmin=0.0, vmax=1.0, cmap_name="cividis"),
    )
    save_image(
        sample_dir / "U_epistemic_over_aleatoric_clipped.png",
        map_to_rgb(epi_over_ale, mask, vmin=0.0, vmax=5.0, cmap_name="cividis"),
    )
    save_image(
        sample_dir / "EPE_p99_scale.png",
        map_to_rgb(epe, mask, vmin=0.0, vmax=epe_vmax, cmap_name="viridis"),
    )
    lam_vmax = quantile_or_max(
        np.concatenate([valid_values(lam_max, mask), valid_values(lam_min, mask)]),
        0.99,
    )
    save_image(
        sample_dir / "lambda_max_shared_scale.png",
        map_to_rgb(lam_max, mask, vmin=0.0, vmax=lam_vmax, cmap_name="magma"),
    )
    save_image(
        sample_dir / "lambda_min_shared_scale.png",
        map_to_rgb(lam_min, mask, vmin=0.0, vmax=lam_vmax, cmap_name="magma"),
    )
    log_anis = np.log10(np.clip(anisotropy, 1.0, 100.0))
    save_image(
        sample_dir / "log10_anisotropy_clipped.png",
        map_to_rgb(log_anis, mask, vmin=0.0, vmax=2.0, cmap_name="viridis"),
    )
    eig_gap = np.clip((lam_max - lam_min) / (lam_max + lam_min + 1e-12), 0.0, 1.0)
    save_image(
        sample_dir / "normalized_eigenvalue_gap.png",
        map_to_rgb(eig_gap, mask, vmin=0.0, vmax=1.0, cmap_name="viridis"),
    )
    save_image(
        sample_dir / "corr_uv_signed.png",
        map_to_rgb(corr_uv, mask, vmin=-1.0, vmax=1.0, cmap_name="coolwarm"),
    )
    save_image(
        sample_dir / "abs_uv_covariance_p99_scale.png",
        map_to_rgb(abs_uv, mask, vmin=0.0, vmax=quantile_or_max(valid_values(abs_uv, mask), 0.99), cmap_name="magma"),
    )
    save_image(sample_dir / "covariance_ellipse_overlay_regenerated.png", (ellipse * 255.0).round().astype(np.uint8))

    save_panel(
        sample_dir / "panel_shared_scale_uncertainty_decomposition.png",
        frame1=frame1,
        pred_flow=pred_flow_rgb,
        epe=epe,
        u_ale=u_ale,
        u_epi=u_epi,
        u_total=u_total,
        epi_fraction=epi_fraction,
        mask=mask,
        u_vmax=u_vmax,
        epe_vmax=epe_vmax,
        sample_id=sample_id,
    )
    save_compact_decomposition_panel(
        sample_dir / "panel_uncertainty_shared_scale_compact.png",
        u_ale=u_ale,
        u_epi=u_epi,
        u_total=u_total,
        epi_fraction=epi_fraction,
        mask=mask,
        u_vmax=u_vmax,
        sample_id=sample_id,
    )
    save_vector_covariance_panel(
        sample_dir / "panel_vector_covariance_diagnostics_compact.png",
        frame1_tensor=frame1_tensor,
        u_total=u_total,
        lam_max=lam_max,
        lam_min=lam_min,
        anisotropy=anisotropy,
        corr_uv=corr_uv,
        ellipse=ellipse,
        mask=mask,
        u_vmax=u_vmax,
        sample_id=sample_id,
    )

    stats = {
        "sample_id": sample_id,
        "shared_uncertainty_vmax_quantile": unc_vmax_quantile,
        "shared_uncertainty_vmax": u_vmax,
        "epe_vmax_quantile": epe_vmax_quantile,
        "epe_vmax": epe_vmax,
        "U_aleatoric": stats_for(u_ale, mask),
        "U_epistemic": stats_for(u_epi, mask),
        "U_total": stats_for(u_total, mask),
        "U_epistemic_fraction": stats_for(epi_fraction, mask),
        "U_epistemic_over_aleatoric_clipped": stats_for(epi_over_ale, mask),
        "lambda_max": stats_for(lam_max, mask),
        "lambda_min": stats_for(lam_min, mask),
        "anisotropy_ratio": stats_for(anisotropy, mask),
        "log10_anisotropy_clipped": stats_for(log_anis, mask),
        "normalized_eigenvalue_gap": stats_for(eig_gap, mask),
        "corr_uv": stats_for(corr_uv, mask),
        "abs_uv_covariance": stats_for(abs_uv, mask),
    }
    with (sample_dir / "shared_scale_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    target_ids = set(args.sample_id)
    device = resolve_device(args.device)
    model, _ = load_checkpoint_model(args.checkpoint, device)
    model.eval()
    model.evidential_mode = "niw"

    val_loader, task_type, stage_iters = _build_config_loader(
        args.config, args.stage, args.batch_size
    )

    found: List[str] = []
    with torch.no_grad():
        for step, batch_cpu in enumerate(val_loader):
            if step >= args.max_steps:
                break
            batch_n = int(batch_cpu["target"].shape[0])
            metas = batch_cpu.get("meta", [{} for _ in range(batch_n)])
            batch_ids = [
                _sample_id_from_meta(meta, fallback=f"step{step:04d}_idx{idx:02d}")
                for idx, meta in enumerate(metas)
            ]
            matched = [(idx, sid) for idx, sid in enumerate(batch_ids) if sid in target_ids]
            if not matched:
                continue

            _, maps = _forward_batch(
                model=model,
                batch_cpu=batch_cpu,
                device=device,
                task_type=task_type,
                iters_per_scale=stage_iters,
                max_flow=args.max_flow,
            )
            for idx, sid in matched:
                export_sample(
                    args.output_dir,
                    sid,
                    batch_cpu,
                    maps,
                    idx,
                    args.unc_vmax_quantile,
                    args.epe_vmax_quantile,
                )
                found.append(sid)

            if target_ids.issubset(set(found)):
                break

    missing = sorted(target_ids.difference(found))
    manifest = {
        "checkpoint": str(args.checkpoint),
        "output_dir": str(args.output_dir),
        "sample_ids_requested": sorted(target_ids),
        "sample_ids_exported": sorted(found),
        "sample_ids_missing": missing,
        "visualization_policy": (
            "U_aleatoric, U_epistemic, and U_total use one shared color scale "
            "computed from valid pixels across the three maps; additional ratio "
            "maps expose epistemic contribution."
        ),
    }
    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if missing:
        raise SystemExit(f"Missing requested sample ids within max_steps={args.max_steps}: {missing}")


if __name__ == "__main__":
    main()

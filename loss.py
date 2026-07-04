"""Training losses for EviField vector regression and evidential uncertainty."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from evidential import (
    gaussian_nll_2d,
    isolated_evidence_spike_suppression,
    nig_student_t_nll_diag_2d,
    niw_risk_score_map,
    niw_student_t_nll_2d,
    structured_uncertainty_smoothness,
    unpack_gaussian_full_cov_2d,
    unpack_nig_diag_2d,
    unpack_niw_2d,
)


EPS = 1e-6


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _resize_vector_field(field: Tensor, size: Tuple[int, int], is_flow: bool = True) -> Tensor:
    _require(field.ndim == 4 and field.shape[1] == 2, f"Expected field [B, 2, H, W], got {tuple(field.shape)}.")
    if field.shape[-2:] == size:
        return field
    target_h, target_w = size
    source_h, source_w = field.shape[-2:]
    resized = F.interpolate(field, size=size, mode="bilinear", align_corners=False)
    if not is_flow:
        return resized
    resized_x = resized[:, 0:1] * (target_w / max(source_w, 1))
    resized_y = resized[:, 1:2] * (target_h / max(source_h, 1))
    return torch.cat([resized_x, resized_y], dim=1)


def _resize_mask(mask: Tensor, size: Tuple[int, int]) -> Tensor:
    _require(mask.ndim == 4 and mask.shape[1] == 1, f"Expected mask [B, 1, H, W], got {tuple(mask.shape)}.")
    if mask.shape[-2:] == size:
        return mask
    return F.interpolate(mask, size=size, mode="nearest")


def _safe_reduce(loss_map: Tensor, valid_mask: Tensor | None, reduction: str) -> Tensor:
    if reduction == "none":
        return loss_map
    if valid_mask is not None:
        weights = valid_mask.expand(-1, loss_map.shape[1], -1, -1)
        weighted = loss_map * weights
        if reduction == "sum":
            return weighted.sum()
        if reduction == "mean":
            return weighted.sum() / weights.sum().clamp_min(1.0)
        raise ValueError(f"Unsupported reduction='{reduction}'.")
    if reduction == "sum":
        return loss_map.sum()
    if reduction == "mean":
        return loss_map.mean()
    raise ValueError(f"Unsupported reduction='{reduction}'.")


def _masked_mean(value: Tensor, valid_mask: Tensor | None) -> Tensor:
    safe_value = torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if valid_mask is None:
        return safe_value.mean()
    weights = valid_mask.expand_as(safe_value)
    return (safe_value * weights).sum() / weights.sum().clamp_min(1.0)


def _masked_max(value: Tensor, valid_mask: Tensor | None) -> Tensor:
    safe_value = torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if valid_mask is None:
        return safe_value.max()
    valid = valid_mask.expand_as(safe_value) > 0.5
    if not bool(valid.any().item()):
        return safe_value.new_zeros(())
    return safe_value[valid].max()


def _masked_quantile(value: Tensor, valid_mask: Tensor | None, q: float) -> Tensor:
    safe_value = torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if valid_mask is None:
        return torch.quantile(safe_value.reshape(-1), q)
    valid = valid_mask.expand_as(safe_value) > 0.5
    if not bool(valid.any().item()):
        return safe_value.new_zeros(())
    return torch.quantile(safe_value[valid].float(), q)


def build_effective_valid_mask(
    prediction: Tensor,
    target: Tensor,
    valid_mask: Tensor | None = None,
    *,
    max_flow: float | None = None,
    is_flow: bool = True,
) -> Tensor:
    _require(prediction.shape == target.shape, f"Prediction/target mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}.")
    _require(prediction.ndim == 4 and prediction.shape[1] == 2, f"Expected vector field [B, 2, H, W], got {tuple(prediction.shape)}.")
    target_finite = torch.isfinite(target).all(dim=1, keepdim=True)
    pred_finite = torch.isfinite(prediction).all(dim=1, keepdim=True)
    effective_mask = target_finite & pred_finite

    if valid_mask is not None:
        _require(valid_mask.ndim == 4 and valid_mask.shape[1] == 1, f"Expected valid mask [B, 1, H, W], got {tuple(valid_mask.shape)}.")
        mask_finite = torch.isfinite(valid_mask)
        effective_mask = effective_mask & mask_finite & (valid_mask > 0.5)

    if max_flow is not None and max_flow > 0:
        flow_magnitude = torch.linalg.norm(torch.nan_to_num(target.float(), nan=0.0, posinf=0.0, neginf=0.0), dim=1, keepdim=True)
        if is_flow:
            effective_mask = effective_mask & (flow_magnitude < float(max_flow))
        else:
            effective_mask = effective_mask & torch.ones_like(flow_magnitude, dtype=torch.bool)

    return effective_mask.float()


def vector_charbonnier_loss(
    prediction: Tensor,
    target: Tensor,
    valid_mask: Tensor | None = None,
    reduction: str = "mean",
    epsilon: float = 1e-3,
) -> Tensor:
    """Robust vector regression loss based on the 2D residual magnitude."""
    _require(prediction.shape == target.shape, f"Prediction/target mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}.")
    _require(prediction.ndim == 4 and prediction.shape[1] == 2, f"Expected vector field [B, 2, H, W], got {tuple(prediction.shape)}.")
    safe_prediction = torch.nan_to_num(prediction, nan=0.0, posinf=0.0, neginf=0.0)
    safe_target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    error_sq = (safe_prediction - safe_target).pow(2).sum(dim=1, keepdim=True)
    loss_map = torch.sqrt(error_sq + epsilon**2)
    return _safe_reduce(loss_map, valid_mask, reduction)


def niw_student_t_nll_loss(
    niw_params: Tensor,
    target: Tensor,
    valid_mask: Tensor | None = None,
    reduction: str = "mean",
    *,
    niw_r: float = 1.0,
    niw_eps: float = EPS,
    niw_nu_max: float | None = None,
    niw_nu_min: float = 3.01,
    detach_mean: bool = False,
) -> Tensor:
    """Final-scale 2D Student-t NLL induced by NIW parameters."""
    _require(target.ndim == 4 and target.shape[1] == 2, f"Expected target [B, 2, H, W], got {tuple(target.shape)}.")
    _require(
        niw_params.shape[0] == target.shape[0] and niw_params.shape[-2:] == target.shape[-2:],
        "Target and NIW params must align in batch and spatial size.",
    )
    if valid_mask is not None:
        _require(
            valid_mask.shape[0] == target.shape[0] and valid_mask.shape[-2:] == target.shape[-2:],
            "valid_mask must align with target spatial dimensions.",
        )

    unpacked = unpack_niw_2d(niw_params, r=niw_r, eps=niw_eps, nu_max=niw_nu_max, nu_min=niw_nu_min)
    nll_map, nll_mean = niw_student_t_nll_2d(
        unpacked["mean"].detach() if detach_mean else unpacked["mean"],
        unpacked["kappa"],
        unpacked["nu"],
        unpacked["Psi"],
        target,
        valid_mask=valid_mask,
        eps=niw_eps,
    )
    if reduction == "none":
        return nll_map
    if reduction == "mean":
        return nll_mean
    return _safe_reduce(nll_map, valid_mask, reduction)


def nig_student_t_nll_loss(
    nig_params: Tensor,
    target: Tensor,
    valid_mask: Tensor | None = None,
    reduction: str = "mean",
    *,
    eps: float = EPS,
) -> Tensor:
    """Final-scale factorized 2D Student-t NLL induced by component-wise NIG parameters."""
    _require(target.ndim == 4 and target.shape[1] == 2, f"Expected target [B, 2, H, W], got {tuple(target.shape)}.")
    _require(
        nig_params.shape[0] == target.shape[0] and nig_params.shape[-2:] == target.shape[-2:],
        "Target and NIG params must align in batch and spatial size.",
    )
    if valid_mask is not None:
        _require(
            valid_mask.shape[0] == target.shape[0] and valid_mask.shape[-2:] == target.shape[-2:],
            "valid_mask must align with target spatial dimensions.",
        )

    unpacked = unpack_nig_diag_2d(nig_params, eps=eps)
    nll_map, nll_mean = nig_student_t_nll_diag_2d(
        unpacked["mean"],
        unpacked["v"],
        unpacked["alpha"],
        unpacked["beta"],
        target,
        valid_mask=valid_mask,
        eps=eps,
    )
    if reduction == "none":
        return nll_map
    if reduction == "mean":
        return nll_mean
    return _safe_reduce(nll_map, valid_mask, reduction)


def gaussian_nll_loss(
    gaussian_params: Tensor,
    target: Tensor,
    valid_mask: Tensor | None = None,
    reduction: str = "mean",
    *,
    eps: float = EPS,
) -> Tensor:
    """Final-scale full-covariance Gaussian NLL."""
    _require(target.ndim == 4 and target.shape[1] == 2, f"Expected target [B, 2, H, W], got {tuple(target.shape)}.")
    _require(
        gaussian_params.shape[0] == target.shape[0] and gaussian_params.shape[-2:] == target.shape[-2:],
        "Target and Gaussian params must align in batch and spatial size.",
    )
    if valid_mask is not None:
        _require(
            valid_mask.shape[0] == target.shape[0] and valid_mask.shape[-2:] == target.shape[-2:],
            "valid_mask must align with target spatial dimensions.",
        )
    unpacked = unpack_gaussian_full_cov_2d(gaussian_params, eps=eps)
    nll_map, nll_mean = gaussian_nll_2d(
        unpacked["mean"],
        unpacked["covariance"],
        target,
        valid_mask=valid_mask,
        eps=eps,
    )
    if reduction == "none":
        return nll_map
    if reduction == "mean":
        return nll_mean
    return _safe_reduce(nll_map, valid_mask, reduction)


def niw_cholesky_scale_prior_loss(
    niw_outputs: Dict[str, Tensor],
    valid_mask: Tensor | None,
    *,
    tau: float,
    eps: float = EPS,
) -> Tensor:
    l_matrix = niw_outputs.get("L")
    if not isinstance(l_matrix, Tensor):
        raise ValueError("NIW scale prior requires niw_outputs['L'].")
    _require(l_matrix.ndim == 5 and l_matrix.shape[-2:] == (2, 2), f"Expected L [B, H, W, 2, 2], got {tuple(l_matrix.shape)}.")
    l11 = l_matrix[..., 0, 0].clamp_min(eps)
    l22 = l_matrix[..., 1, 1].clamp_min(eps)
    prior_map = F.relu(torch.log(l11) - float(tau)).square() + F.relu(torch.log(l22) - float(tau)).square()
    if valid_mask is None:
        return prior_map.mean()
    valid = valid_mask[:, 0] > 0.5
    if not bool(valid.any().item()):
        return prior_map.new_zeros(())
    return prior_map[valid].mean()


def niw_tail_stable_regularizer(
    niw_outputs: Dict[str, Tensor],
    valid_mask: Tensor | None,
    *,
    margin: float,
    temperature: float,
    eps: float = EPS,
) -> Tensor:
    nu = niw_outputs.get("nu")
    if not isinstance(nu, Tensor):
        raise ValueError("NIW tail-stable regularizer requires niw_outputs['nu'].")
    _require(margin >= 0.0, f"tail_nu_excess_margin must be non-negative, got {margin}.")
    _require(temperature > 0.0, f"tail_temperature must be positive, got {temperature}.")
    rho = (torch.nan_to_num(nu.float(), nan=3.0 + eps, posinf=3.0 + eps, neginf=3.0 + eps) - 3.0).clamp_min(0.0)
    penalty = F.softplus((float(margin) - rho) / float(temperature)).square()
    if valid_mask is None:
        return torch.nan_to_num(penalty.mean(), nan=0.0, posinf=0.0, neginf=0.0)
    valid = valid_mask > 0.5
    if not bool(valid.any().item()):
        return penalty.sum() * 0.0
    return torch.nan_to_num(penalty[valid].mean(), nan=0.0, posinf=0.0, neginf=0.0)


def risk_projector_pairwise_ranking_loss(
    prediction: Tensor,
    target: Tensor,
    risk_score: Tensor,
    valid_mask: Tensor | None,
    *,
    pair_count: int,
    margin: float,
    tau: float,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    _require(pair_count > 0, f"risk_projector_pairs must be positive, got {pair_count}.")
    _require(margin >= 0.0, f"risk_projector_margin must be non-negative, got {margin}.")
    _require(tau > 0.0, f"risk_projector_tau must be positive, got {tau}.")
    _require(prediction.shape == target.shape, f"Prediction/target mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}.")
    _require(risk_score.ndim == 4 and risk_score.shape[1] == 1, f"Expected risk_score [B, 1, H, W], got {tuple(risk_score.shape)}.")
    _require(
        risk_score.shape[0] == prediction.shape[0] and risk_score.shape[-2:] == prediction.shape[-2:],
        "risk_score must align with prediction spatial dimensions.",
    )

    error = torch.linalg.norm(
        torch.nan_to_num(prediction.float(), nan=0.0, posinf=0.0, neginf=0.0)
        - torch.nan_to_num(target.float(), nan=0.0, posinf=0.0, neginf=0.0),
        dim=1,
        keepdim=True,
    ).detach()
    safe_score = torch.nan_to_num(risk_score.float(), nan=0.0, posinf=0.0, neginf=0.0)
    finite = torch.isfinite(error) & torch.isfinite(safe_score)
    if valid_mask is not None:
        finite = finite & (valid_mask > 0.5)
    error_flat = error[finite]
    score_flat = safe_score[finite]
    valid_count = int(error_flat.numel())
    if valid_count < 2:
        zero = risk_score.sum() * 0.0
        return zero, {
            "pairs_total": prediction.new_tensor(float(pair_count)),
            "pairs_used": prediction.new_zeros(()),
            "valid_pixels": prediction.new_tensor(float(valid_count)),
        }

    indices_i = torch.randint(valid_count, (pair_count,), device=prediction.device)
    indices_j = torch.randint(valid_count, (pair_count,), device=prediction.device)
    error_diff = error_flat[indices_i] - error_flat[indices_j]
    keep = error_diff.abs() >= float(margin)
    used_count = int(keep.sum().item())
    if used_count == 0:
        zero = risk_score.sum() * 0.0
        return zero, {
            "pairs_total": prediction.new_tensor(float(pair_count)),
            "pairs_used": prediction.new_zeros(()),
            "valid_pixels": prediction.new_tensor(float(valid_count)),
        }

    sign = error_diff[keep].sign()
    score_diff = score_flat[indices_i[keep]] - score_flat[indices_j[keep]]
    loss = F.softplus(-sign * score_diff / float(tau)).mean()
    return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0), {
        "pairs_total": prediction.new_tensor(float(pair_count)),
        "pairs_used": prediction.new_tensor(float(used_count)),
        "valid_pixels": prediction.new_tensor(float(valid_count)),
    }


def risk_alignment_pairwise_ranking_loss(
    prediction: Tensor,
    target: Tensor,
    risk_score: Tensor,
    valid_mask: Tensor | None,
    *,
    sample_pixels: int,
    tau: float,
    detach_prediction_target: bool,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    _require(sample_pixels > 1, f"risk_sample_pixels must be greater than 1, got {sample_pixels}.")
    _require(tau > 0.0, f"rank_temperature must be positive, got {tau}.")
    _require(prediction.shape == target.shape, f"Prediction/target mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}.")
    _require(risk_score.ndim == 4 and risk_score.shape[1] == 1, f"Expected risk_score [B, 1, H, W], got {tuple(risk_score.shape)}.")
    _require(
        risk_score.shape[0] == prediction.shape[0] and risk_score.shape[-2:] == prediction.shape[-2:],
        "risk_score must align with prediction spatial dimensions.",
    )
    ranking_prediction = prediction.detach() if detach_prediction_target else prediction
    error = torch.linalg.norm(
        torch.nan_to_num(ranking_prediction.float(), nan=0.0, posinf=0.0, neginf=0.0)
        - torch.nan_to_num(target.float(), nan=0.0, posinf=0.0, neginf=0.0),
        dim=1,
        keepdim=True,
    ).detach()
    safe_score = torch.nan_to_num(risk_score.float(), nan=0.0, posinf=0.0, neginf=0.0)
    finite = torch.isfinite(error) & torch.isfinite(safe_score)
    if valid_mask is not None:
        finite = finite & (valid_mask > 0.5)
    error_flat = error[finite]
    score_flat = safe_score[finite]
    valid_count = int(error_flat.numel())
    if valid_count < 2:
        zero = risk_score.sum() * 0.0
        return zero, {
            "pairs_total": prediction.new_tensor(float(sample_pixels)),
            "pairs_used": prediction.new_zeros(()),
            "valid_pixels": prediction.new_tensor(float(valid_count)),
            "sampled_pixels": prediction.new_zeros(()),
        }

    sample_count = min(valid_count, int(sample_pixels))
    if valid_count > sample_count:
        sample_indices = torch.randperm(valid_count, device=prediction.device)[:sample_count]
        error_flat = error_flat[sample_indices]
        score_flat = score_flat[sample_indices]

    indices_i = torch.randint(sample_count, (sample_count,), device=prediction.device)
    indices_j = torch.randint(sample_count, (sample_count,), device=prediction.device)
    error_diff = error_flat[indices_i] - error_flat[indices_j]
    keep = error_diff != 0
    used_count = int(keep.sum().item())
    if used_count == 0:
        zero = risk_score.sum() * 0.0
        return zero, {
            "pairs_total": prediction.new_tensor(float(sample_count)),
            "pairs_used": prediction.new_zeros(()),
            "valid_pixels": prediction.new_tensor(float(valid_count)),
            "sampled_pixels": prediction.new_tensor(float(sample_count)),
        }

    sign = error_diff[keep].sign()
    score_diff = score_flat[indices_i[keep]] - score_flat[indices_j[keep]]
    loss = F.softplus(-sign * score_diff / float(tau)).mean()
    return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0), {
        "pairs_total": prediction.new_tensor(float(sample_count)),
        "pairs_used": prediction.new_tensor(float(used_count)),
        "valid_pixels": prediction.new_tensor(float(valid_count)),
        "sampled_pixels": prediction.new_tensor(float(sample_count)),
    }


class MultiScaleEvidentialLoss(nn.Module):
    """Multi-scale robust regression with a final-scale NIW Student-t uncertainty term."""

    def __init__(
        self,
        decay: float = 0.8,
        final_mean_weight: float = 1.0,
        final_niw_weight: float = 5e-2,
        charbonnier_eps: float = 1e-3,
        niw_warmup_ratio: float = 0.1,
        niw_warmup_steps: Optional[int] = None,
        niw_r: float = 1.0,
        niw_eps: float = EPS,
        niw_nu_max: float | None = None,
        niw_nu_min: float = 3.01,
        niw_scale_prior_weight: float = 0.0,
        niw_scale_prior_tau: float = math.log(20.0),
        use_sef: bool = False,
        sef_weight: float = 0.0,
        sef_warmup_steps: int = 0,
        sef_sigma_image: float = 0.1,
        sef_sigma_vector: float = 1.0,
        sef_eps: float = EPS,
        sef_use_total_only: bool = True,
        sef_detach_weights: bool = True,
        use_sef_iso: bool = False,
        sef_iso_weight: float = 0.0,
        sef_iso_warmup_steps: int = 0,
        sef_iso_delta: float = 1.0,
        sef_iso_sigma_error: float = 1.0,
        sef_iso_sigma_boundary: float = 1.0,
        sef_grad_mode: str = "normal",
        detach_mean_for_niw: bool = False,
        optical_flow_uncertainty_weight: float = 1.0,
        ltem_uncertainty_weight: float = 1.0,
        use_risk_projector: bool = False,
        risk_projector_loss_weight: float = 0.0,
        risk_projector_warmup_steps: int = 0,
        risk_projector_pairs: int = 4096,
        risk_projector_margin: float = 0.02,
        risk_projector_tau: float = 0.2,
        enable_tail_stable_reg: bool = False,
        tail_reg_weight: float = 1e-4,
        tail_nu_excess_margin: float = 0.25,
        tail_temperature: float = 0.05,
        enable_risk_alignment: bool = False,
        risk_align_score: str = "analytic_evidence",
        risk_rank_weight: float = 3e-4,
        rank_temperature: float = 0.25,
        risk_sample_pixels: int = 4096,
        detach_mean_for_rank: bool = True,
    ) -> None:
        super().__init__()
        _require(0.0 < decay <= 1.0, f"decay must be in (0, 1], got {decay}.")
        _require(0.0 <= niw_warmup_ratio <= 1.0, f"niw_warmup_ratio must be in [0, 1], got {niw_warmup_ratio}.")
        _require(niw_warmup_steps is None or niw_warmup_steps >= 0, f"niw_warmup_steps must be >= 0, got {niw_warmup_steps}.")
        _require(niw_scale_prior_weight >= 0.0, f"niw_scale_prior_weight must be non-negative, got {niw_scale_prior_weight}.")
        _require(sef_warmup_steps >= 0, f"sef_warmup_steps must be >= 0, got {sef_warmup_steps}.")
        _require(sef_sigma_image > 0.0, f"sef_sigma_image must be positive, got {sef_sigma_image}.")
        _require(sef_sigma_vector > 0.0, f"sef_sigma_vector must be positive, got {sef_sigma_vector}.")
        _require(sef_eps > 0.0, f"sef_eps must be positive, got {sef_eps}.")
        _require(sef_iso_warmup_steps >= 0, f"sef_iso_warmup_steps must be >= 0, got {sef_iso_warmup_steps}.")
        _require(sef_iso_delta >= 0.0, f"sef_iso_delta must be non-negative, got {sef_iso_delta}.")
        _require(sef_iso_sigma_error > 0.0, f"sef_iso_sigma_error must be positive, got {sef_iso_sigma_error}.")
        _require(sef_iso_sigma_boundary > 0.0, f"sef_iso_sigma_boundary must be positive, got {sef_iso_sigma_boundary}.")
        _require(sef_grad_mode in {"normal", "head_only"}, f"Unsupported sef_grad_mode='{sef_grad_mode}'.")
        _require(risk_projector_loss_weight >= 0.0, f"risk_projector_loss_weight must be non-negative, got {risk_projector_loss_weight}.")
        _require(risk_projector_warmup_steps >= 0, f"risk_projector_warmup_steps must be >= 0, got {risk_projector_warmup_steps}.")
        _require(risk_projector_pairs > 0, f"risk_projector_pairs must be positive, got {risk_projector_pairs}.")
        _require(risk_projector_margin >= 0.0, f"risk_projector_margin must be non-negative, got {risk_projector_margin}.")
        _require(risk_projector_tau > 0.0, f"risk_projector_tau must be positive, got {risk_projector_tau}.")
        _require(tail_reg_weight >= 0.0, f"tail_reg_weight must be non-negative, got {tail_reg_weight}.")
        _require(tail_nu_excess_margin >= 0.0, f"tail_nu_excess_margin must be non-negative, got {tail_nu_excess_margin}.")
        _require(tail_temperature > 0.0, f"tail_temperature must be positive, got {tail_temperature}.")
        _require(risk_rank_weight >= 0.0, f"risk_rank_weight must be non-negative, got {risk_rank_weight}.")
        _require(rank_temperature > 0.0, f"rank_temperature must be positive, got {rank_temperature}.")
        _require(risk_sample_pixels > 1, f"risk_sample_pixels must be greater than 1, got {risk_sample_pixels}.")
        _require(
            risk_align_score in {"analytic_evidence", "evidence_trace", "trace", "crp", "risk_score_crp"},
            f"Unsupported risk_align_score='{risk_align_score}'.",
        )
        self.decay = decay
        self.final_mean_weight = final_mean_weight
        self.final_niw_weight = final_niw_weight
        self.charbonnier_eps = charbonnier_eps
        self.niw_warmup_ratio = niw_warmup_ratio
        self.niw_warmup_steps = niw_warmup_steps
        self.niw_r = niw_r
        self.niw_eps = niw_eps
        self.niw_nu_max = niw_nu_max
        self.niw_nu_min = niw_nu_min
        self.niw_scale_prior_weight = niw_scale_prior_weight
        self.niw_scale_prior_tau = niw_scale_prior_tau
        self.use_sef = use_sef
        self.sef_weight = sef_weight
        self.sef_warmup_steps = sef_warmup_steps
        self.sef_sigma_image = sef_sigma_image
        self.sef_sigma_vector = sef_sigma_vector
        self.sef_eps = sef_eps
        self.sef_use_total_only = sef_use_total_only
        self.sef_detach_weights = sef_detach_weights
        self.use_sef_iso = use_sef_iso
        self.sef_iso_weight = sef_iso_weight
        self.sef_iso_warmup_steps = sef_iso_warmup_steps
        self.sef_iso_delta = sef_iso_delta
        self.sef_iso_sigma_error = sef_iso_sigma_error
        self.sef_iso_sigma_boundary = sef_iso_sigma_boundary
        self.sef_grad_mode = sef_grad_mode
        self.detach_mean_for_niw = detach_mean_for_niw
        self.optical_flow_uncertainty_weight = optical_flow_uncertainty_weight
        self.ltem_uncertainty_weight = ltem_uncertainty_weight
        self.use_risk_projector = use_risk_projector
        self.risk_projector_loss_weight = risk_projector_loss_weight
        self.risk_projector_warmup_steps = risk_projector_warmup_steps
        self.risk_projector_pairs = risk_projector_pairs
        self.risk_projector_margin = risk_projector_margin
        self.risk_projector_tau = risk_projector_tau
        self.enable_tail_stable_reg = enable_tail_stable_reg
        self.tail_reg_weight = tail_reg_weight
        self.tail_nu_excess_margin = tail_nu_excess_margin
        self.tail_temperature = tail_temperature
        self.enable_risk_alignment = enable_risk_alignment
        self.risk_align_score = risk_align_score
        self.risk_rank_weight = risk_rank_weight
        self.rank_temperature = rank_temperature
        self.risk_sample_pixels = risk_sample_pixels
        self.detach_mean_for_rank = detach_mean_for_rank

    def compute_niw_weight_scale(self, stage_step: int, total_stage_steps: Optional[int]) -> float:
        if self.final_niw_weight <= 0.0:
            return 1.0
        if self.niw_warmup_steps is not None:
            if self.niw_warmup_steps <= 0:
                return 1.0
            warmup_steps = int(self.niw_warmup_steps)
            clamped_step = max(stage_step, 0)
            return min(clamped_step / float(warmup_steps), 1.0)
        if self.niw_warmup_ratio <= 0.0:
            return 1.0
        if total_stage_steps is None or total_stage_steps <= 0:
            return 1.0
        warmup_steps = max(int(round(total_stage_steps * self.niw_warmup_ratio)), 1)
        clamped_step = max(stage_step, 0)
        return min(clamped_step / float(warmup_steps), 1.0)

    def compute_sef_weight_scale(self, stage_step: int) -> float:
        if not self.use_sef or self.sef_weight <= 0.0 or self.sef_warmup_steps <= 0:
            return 1.0
        clamped_step = max(stage_step, 0)
        return min(clamped_step / float(max(self.sef_warmup_steps, 1)), 1.0)

    def compute_sef_iso_weight_scale(self, stage_step: int) -> float:
        if not self.use_sef_iso or self.sef_iso_weight <= 0.0 or self.sef_iso_warmup_steps <= 0:
            return 1.0
        clamped_step = max(stage_step, 0)
        return min(clamped_step / float(max(self.sef_iso_warmup_steps, 1)), 1.0)

    def compute_risk_projector_weight_scale(self, stage_step: int) -> float:
        if not self.use_risk_projector or self.risk_projector_loss_weight <= 0.0 or self.risk_projector_warmup_steps <= 0:
            return 1.0
        clamped_step = max(stage_step, 0)
        return min(clamped_step / float(max(self.risk_projector_warmup_steps, 1)), 1.0)

    def _task_uncertainty_weight(self, task_type: str) -> float:
        if task_type == "optical_flow":
            return self.optical_flow_uncertainty_weight
        if task_type == "ltem":
            return self.ltem_uncertainty_weight
        raise ValueError(f"Unsupported task_type='{task_type}'.")

    def forward(
        self,
        outputs: Dict[str, Any],
        target: Tensor,
        valid_mask: Tensor | None = None,
        task_type: str | None = None,
        niw_weight_scale: float = 1.0,
        sef_weight_scale: float = 1.0,
        sef_iso_weight_scale: float = 1.0,
        risk_projector_weight_scale: float = 1.0,
        max_flow: float | None = None,
        ref_image: Tensor | None = None,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        _require(target.ndim == 4 and target.shape[1] == 2, f"Expected target [B, 2, H, W], got {tuple(target.shape)}.")
        if valid_mask is not None:
            _require(valid_mask.ndim == 4 and valid_mask.shape[1] == 1, f"Expected valid mask [B, 1, H, W], got {tuple(valid_mask.shape)}.")
        if task_type is None:
            task_type = outputs.get("task_type", "optical_flow")
        _require(
            task_type in {"optical_flow", "ltem"},
            f"Unsupported task_type='{task_type}'. Expected 'optical_flow' or 'ltem'.",
        )
        is_flow = task_type == "optical_flow"

        intermediate_preds = outputs.get("intermediate_preds")
        if intermediate_preds is None:
            intermediate_preds = []
        aux_preds = list(intermediate_preds[:-1]) if len(intermediate_preds) > 1 else list(intermediate_preds)
        if not aux_preds:
            aux_preds = [{"pred_field": outputs["pred_field"]}]

        effective_final_mask = build_effective_valid_mask(
            outputs["pred_field"],
            target,
            valid_mask,
            max_flow=max_flow,
            is_flow=is_flow,
        )
        valid_count = effective_final_mask.sum()
        valid_ratio = effective_final_mask.mean()

        total_preds = len(aux_preds)
        raw_weights = torch.tensor(
            [self.decay ** (total_preds - 1 - index) for index in range(total_preds)],
            dtype=target.dtype,
            device=target.device,
        )
        weights = raw_weights / raw_weights.sum().clamp_min(EPS)

        total_multiscale = target.new_zeros(())
        for index, prediction in enumerate(aux_preds):
            pred_field = prediction["pred_field"]
            pred_size = pred_field.shape[-2:]
            target_resized = _resize_vector_field(target, pred_size, is_flow=is_flow)
            base_mask_resized = _resize_mask(valid_mask, pred_size) if valid_mask is not None else None
            mask_resized = build_effective_valid_mask(
                pred_field,
                target_resized,
                base_mask_resized,
                max_flow=max_flow,
                is_flow=is_flow,
            )
            reg = vector_charbonnier_loss(
                pred_field,
                target_resized,
                valid_mask=mask_resized,
                reduction="mean",
                epsilon=self.charbonnier_eps,
            )
            total_multiscale = total_multiscale + weights[index] * reg

        final_mean_loss = vector_charbonnier_loss(
            outputs["pred_field"],
            target,
            valid_mask=effective_final_mask,
            reduction="mean",
            epsilon=self.charbonnier_eps,
        )
        task_loss = total_multiscale + self.final_mean_weight * final_mean_loss
        niw_params = outputs.get("niw_params")
        niw_outputs = outputs.get("niw")
        nig_params = outputs.get("nig_params")
        nig_outputs = outputs.get("nig")
        gaussian_params = outputs.get("gaussian_params")
        gaussian_outputs = outputs.get("gaussian")
        final_niw = target.new_zeros(())
        if niw_outputs is None and niw_params is not None:
            niw_outputs = unpack_niw_2d(
                niw_params,
                r=self.niw_r,
                eps=self.niw_eps,
                nu_max=self.niw_nu_max,
                nu_min=self.niw_nu_min,
            )
        if niw_params is not None:
            final_niw = niw_student_t_nll_loss(
                niw_params,
                target,
                valid_mask=effective_final_mask,
                reduction="mean",
                niw_r=self.niw_r,
                niw_eps=self.niw_eps,
                niw_nu_max=self.niw_nu_max,
                niw_nu_min=self.niw_nu_min,
                detach_mean=self.detach_mean_for_niw,
            )
        final_nig = target.new_zeros(())
        if nig_outputs is None and nig_params is not None:
            nig_outputs = unpack_nig_diag_2d(nig_params, eps=self.niw_eps)
        if nig_params is not None:
            final_nig = nig_student_t_nll_loss(
                nig_params,
                target,
                valid_mask=effective_final_mask,
                reduction="mean",
                eps=self.niw_eps,
            )
        final_gaussian = target.new_zeros(())
        if gaussian_outputs is None and gaussian_params is not None:
            gaussian_outputs = unpack_gaussian_full_cov_2d(gaussian_params, eps=self.niw_eps)
        if gaussian_params is not None:
            final_gaussian = gaussian_nll_loss(
                gaussian_params,
                target,
                valid_mask=effective_final_mask,
                reduction="mean",
                eps=self.niw_eps,
            )

        final_uncertainty = final_niw + final_nig + final_gaussian

        task_uncertainty_weight = self._task_uncertainty_weight(task_type)
        niw_scale = float(max(0.0, min(1.0, niw_weight_scale)))
        effective_final_niw_weight = self.final_niw_weight * niw_scale * task_uncertainty_weight
        raw_scale_prior = target.new_zeros(())
        if self.niw_scale_prior_weight > 0.0 and niw_outputs is not None:
            raw_scale_prior = niw_cholesky_scale_prior_loss(
                niw_outputs,
                effective_final_mask,
                tau=self.niw_scale_prior_tau,
                eps=self.niw_eps,
            )
        weighted_scale_prior = target.new_tensor(self.niw_scale_prior_weight * task_uncertainty_weight) * raw_scale_prior

        raw_tail_stable = target.new_zeros(())
        effective_tail_reg_weight = 0.0
        if self.enable_tail_stable_reg and self.tail_reg_weight > 0.0:
            if niw_outputs is None:
                raise ValueError("Tail-stable regularizer is enabled, but NIW outputs are missing.")
            raw_tail_stable = niw_tail_stable_regularizer(
                niw_outputs,
                effective_final_mask,
                margin=self.tail_nu_excess_margin,
                temperature=self.tail_temperature,
                eps=self.niw_eps,
            )
            effective_tail_reg_weight = self.tail_reg_weight
        weighted_tail_stable = target.new_tensor(effective_tail_reg_weight) * raw_tail_stable

        raw_sef = target.new_zeros(())
        sef_valid_edges = target.new_zeros(())
        sef_scale = float(max(0.0, min(1.0, sef_weight_scale)))
        effective_sef_weight = 0.0
        if self.use_sef and self.sef_weight > 0.0 and niw_outputs is not None and valid_mask is not None:
            if not self.sef_use_total_only:
                raise NotImplementedError("SEF-light currently supports total uncertainty only.")
            raw_sef, sef_stats = structured_uncertainty_smoothness(
                niw_outputs["U_total"],
                outputs["pred_field"],
                ref_image=ref_image,
                valid_mask=effective_final_mask,
                sigma_image=self.sef_sigma_image,
                sigma_vector=self.sef_sigma_vector,
                eps=self.sef_eps,
                detach_weights=self.sef_detach_weights,
                return_stats=True,
            )
            sef_valid_edges = sef_stats["valid_edges"].to(device=target.device, dtype=target.dtype)
            effective_sef_weight = self.sef_weight * sef_scale * task_uncertainty_weight

        raw_sef_iso = target.new_zeros(())
        sef_iso_valid_pixels = target.new_zeros(())
        sef_iso_gate_mean = target.new_zeros(())
        sef_iso_gate_p50 = target.new_zeros(())
        sef_iso_gate_p95 = target.new_zeros(())
        sef_iso_gate_p99 = target.new_zeros(())
        sef_iso_spike_frac = target.new_zeros(())
        sef_iso_spike_mean = target.new_zeros(())
        sef_iso_spike_max = target.new_zeros(())
        sef_iso_raw_spike_loss_before_gate = target.new_zeros(())
        sef_iso_gated_spike_loss_after_gate = target.new_zeros(())
        sef_iso_boundary_mean = target.new_zeros(())
        sef_iso_scale = float(max(0.0, min(1.0, sef_iso_weight_scale)))
        effective_sef_iso_weight = 0.0
        if self.use_sef_iso and self.sef_iso_weight > 0.0 and niw_outputs is not None and valid_mask is not None:
            sef_niw_outputs = outputs.get("niw_sef") if self.sef_grad_mode == "head_only" else None
            if not isinstance(sef_niw_outputs, dict):
                sef_niw_outputs = niw_outputs
            raw_sef_iso, sef_iso_stats = isolated_evidence_spike_suppression(
                sef_niw_outputs["U_total"],
                outputs["pred_field"],
                target,
                ref_image=ref_image,
                valid_mask=effective_final_mask,
                delta=self.sef_iso_delta,
                sigma_error=self.sef_iso_sigma_error,
                sigma_boundary=self.sef_iso_sigma_boundary,
                eps=self.sef_eps,
                return_stats=True,
            )
            sef_iso_valid_pixels = sef_iso_stats["valid_pixels"].to(device=target.device, dtype=target.dtype)
            sef_iso_gate_mean = sef_iso_stats["gate_mean"].to(device=target.device, dtype=target.dtype)
            sef_iso_gate_p50 = sef_iso_stats["gate_p50"].to(device=target.device, dtype=target.dtype)
            sef_iso_gate_p95 = sef_iso_stats["gate_p95"].to(device=target.device, dtype=target.dtype)
            sef_iso_gate_p99 = sef_iso_stats["gate_p99"].to(device=target.device, dtype=target.dtype)
            sef_iso_spike_frac = sef_iso_stats["spike_frac"].to(device=target.device, dtype=target.dtype)
            sef_iso_spike_mean = sef_iso_stats["spike_mean"].to(device=target.device, dtype=target.dtype)
            sef_iso_spike_max = sef_iso_stats["spike_max"].to(device=target.device, dtype=target.dtype)
            sef_iso_raw_spike_loss_before_gate = sef_iso_stats["raw_spike_loss_before_gate"].to(
                device=target.device,
                dtype=target.dtype,
            )
            sef_iso_gated_spike_loss_after_gate = sef_iso_stats["gated_spike_loss_after_gate"].to(
                device=target.device,
                dtype=target.dtype,
            )
            sef_iso_boundary_mean = sef_iso_stats["boundary_mean"].to(device=target.device, dtype=target.dtype)
            effective_sef_iso_weight = self.sef_iso_weight * sef_iso_scale * task_uncertainty_weight

        weighted_niw_loss = target.new_tensor(effective_final_niw_weight) * final_uncertainty
        weighted_sef_loss = target.new_tensor(effective_sef_weight) * raw_sef
        weighted_sef_iso_loss = target.new_tensor(effective_sef_iso_weight) * raw_sef_iso
        raw_risk_projector = target.new_zeros(())
        risk_projector_pairs_total = target.new_zeros(())
        risk_projector_pairs_used = target.new_zeros(())
        risk_projector_valid_pixels = target.new_zeros(())
        risk_projector_scale = float(max(0.0, min(1.0, risk_projector_weight_scale)))
        effective_risk_projector_weight = 0.0
        if self.use_risk_projector and self.risk_projector_loss_weight > 0.0:
            risk_score = outputs.get("risk_score_crp")
            if not isinstance(risk_score, Tensor):
                raise ValueError("Risk projector loss is enabled, but outputs['risk_score_crp'] is missing.")
            raw_risk_projector, risk_stats = risk_projector_pairwise_ranking_loss(
                outputs["pred_field"],
                target,
                risk_score,
                effective_final_mask,
                pair_count=self.risk_projector_pairs,
                margin=self.risk_projector_margin,
                tau=self.risk_projector_tau,
            )
            risk_projector_pairs_total = risk_stats["pairs_total"].to(device=target.device, dtype=target.dtype)
            risk_projector_pairs_used = risk_stats["pairs_used"].to(device=target.device, dtype=target.dtype)
            risk_projector_valid_pixels = risk_stats["valid_pixels"].to(device=target.device, dtype=target.dtype)
            effective_risk_projector_weight = self.risk_projector_loss_weight * risk_projector_scale
        weighted_risk_projector_loss = target.new_tensor(effective_risk_projector_weight) * raw_risk_projector
        raw_risk_alignment = target.new_zeros(())
        risk_alignment_pairs_total = target.new_zeros(())
        risk_alignment_pairs_used = target.new_zeros(())
        risk_alignment_valid_pixels = target.new_zeros(())
        risk_alignment_sampled_pixels = target.new_zeros(())
        effective_risk_alignment_weight = 0.0
        if self.enable_risk_alignment and self.risk_rank_weight > 0.0:
            if niw_outputs is None:
                raise ValueError("Risk-alignment regularizer is enabled, but NIW outputs are missing.")
            risk_alignment_score = niw_risk_score_map(outputs, self.risk_align_score)
            raw_risk_alignment, risk_alignment_stats = risk_alignment_pairwise_ranking_loss(
                outputs["pred_field"],
                target,
                risk_alignment_score,
                effective_final_mask,
                sample_pixels=self.risk_sample_pixels,
                tau=self.rank_temperature,
                detach_prediction_target=self.detach_mean_for_rank,
            )
            risk_alignment_pairs_total = risk_alignment_stats["pairs_total"].to(device=target.device, dtype=target.dtype)
            risk_alignment_pairs_used = risk_alignment_stats["pairs_used"].to(device=target.device, dtype=target.dtype)
            risk_alignment_valid_pixels = risk_alignment_stats["valid_pixels"].to(device=target.device, dtype=target.dtype)
            risk_alignment_sampled_pixels = risk_alignment_stats["sampled_pixels"].to(device=target.device, dtype=target.dtype)
            effective_risk_alignment_weight = self.risk_rank_weight
        weighted_risk_alignment_loss = target.new_tensor(effective_risk_alignment_weight) * raw_risk_alignment
        total_sef_loss = raw_sef + raw_sef_iso
        total_weighted_sef_loss = weighted_sef_loss + weighted_sef_iso_loss
        total_loss = (
            task_loss
            + weighted_niw_loss
            + weighted_scale_prior
            + weighted_tail_stable
            + total_weighted_sef_loss
            + weighted_risk_projector_loss
            + weighted_risk_alignment_loss
        )
        metrics = {
            "loss_total": total_loss.detach(),
            "loss_multiscale": total_multiscale.detach(),
            "loss_task": task_loss.detach(),
            "loss_final_mean": (self.final_mean_weight * final_mean_loss).detach(),
            "loss_niw": final_niw.detach(),
            "loss_nig": final_nig.detach(),
            "loss_gaussian": final_gaussian.detach(),
            "loss_evidential": final_uncertainty.detach(),
            "loss_niw_weighted": weighted_niw_loss.detach(),
            "loss_final_niw": weighted_niw_loss.detach(),
            "loss_niw_scale_prior": raw_scale_prior.detach(),
            "loss_niw_scale_prior_weighted": weighted_scale_prior.detach(),
            "loss_tail_stable": raw_tail_stable.detach(),
            "loss_tail_stable_weighted": weighted_tail_stable.detach(),
            "loss_sef": total_sef_loss.detach(),
            "loss_sef_weighted": total_weighted_sef_loss.detach(),
            "loss_sef_pairwise": raw_sef.detach(),
            "loss_sef_pairwise_weighted": weighted_sef_loss.detach(),
            "loss_sef_iso": raw_sef_iso.detach(),
            "loss_sef_iso_weighted": weighted_sef_iso_loss.detach(),
            "loss_risk_projector": raw_risk_projector.detach(),
            "loss_risk_projector_weighted": weighted_risk_projector_loss.detach(),
            "loss_risk_alignment": raw_risk_alignment.detach(),
            "loss_risk_alignment_weighted": weighted_risk_alignment_loss.detach(),
            "niw_warmup_scale": target.new_tensor(niw_scale).detach(),
            "niw_weight_current": target.new_tensor(effective_final_niw_weight).detach(),
            "tail_reg_weight_current": target.new_tensor(effective_tail_reg_weight).detach(),
            "risk_projector_weight_current": target.new_tensor(effective_risk_projector_weight).detach(),
            "risk_projector_warmup_scale": target.new_tensor(risk_projector_scale).detach(),
            "risk_projector_pairs_total": risk_projector_pairs_total.detach(),
            "risk_projector_pairs_used": risk_projector_pairs_used.detach(),
            "risk_projector_valid_pixels": risk_projector_valid_pixels.detach(),
            "risk_alignment_weight_current": target.new_tensor(effective_risk_alignment_weight).detach(),
            "risk_alignment_pairs_total": risk_alignment_pairs_total.detach(),
            "risk_alignment_pairs_used": risk_alignment_pairs_used.detach(),
            "risk_alignment_valid_pixels": risk_alignment_valid_pixels.detach(),
            "risk_alignment_sampled_pixels": risk_alignment_sampled_pixels.detach(),
            "sef_weight_current": target.new_tensor(effective_sef_weight + effective_sef_iso_weight).detach(),
            "sef_pairwise_weight_current": target.new_tensor(effective_sef_weight).detach(),
            "sef_valid_edges": sef_valid_edges.detach(),
            "sef_iso_weight_current": target.new_tensor(effective_sef_iso_weight).detach(),
            "sef_iso_valid_pixels": sef_iso_valid_pixels.detach(),
            "sef_iso_gate_mean": sef_iso_gate_mean.detach(),
            "sef_iso_gate_p50": sef_iso_gate_p50.detach(),
            "sef_iso_gate_p95": sef_iso_gate_p95.detach(),
            "sef_iso_gate_p99": sef_iso_gate_p99.detach(),
            "sef_iso_spike_frac": sef_iso_spike_frac.detach(),
            "sef_iso_spike_mean": sef_iso_spike_mean.detach(),
            "sef_iso_spike_max": sef_iso_spike_max.detach(),
            "sef_iso_raw_spike_loss_before_gate": sef_iso_raw_spike_loss_before_gate.detach(),
            "sef_iso_gated_spike_loss_after_gate": sef_iso_gated_spike_loss_after_gate.detach(),
            "sef_iso_boundary_mean": sef_iso_boundary_mean.detach(),
            "uncertainty_task_weight": target.new_tensor(task_uncertainty_weight).detach(),
            "detach_mean_for_niw": target.new_tensor(1.0 if self.detach_mean_for_niw else 0.0).detach(),
            "valid_count": valid_count.detach(),
            "valid_ratio": valid_ratio.detach(),
        }
        if niw_outputs is not None:
            metrics["niw_kappa_mean"] = _masked_mean(niw_outputs["kappa"], effective_final_mask).detach()
            metrics["niw_nu_mean"] = _masked_mean(niw_outputs["nu"], effective_final_mask).detach()
            metrics["U_ale_mean"] = _masked_mean(niw_outputs["U_ale"], effective_final_mask).detach()
            metrics["U_epi_mean"] = _masked_mean(niw_outputs["U_epi"], effective_final_mask).detach()
            metrics["U_total_mean"] = _masked_mean(niw_outputs["U_total"], effective_final_mask).detach()
            metrics["U_total_p95"] = _masked_quantile(niw_outputs["U_total"], effective_final_mask, 0.95).detach()
            metrics["U_total_p99"] = _masked_quantile(niw_outputs["U_total"], effective_final_mask, 0.99).detach()
            metrics["U_total_max"] = _masked_max(niw_outputs["U_total"], effective_final_mask).detach()
            metrics["sef_u_total_mean"] = metrics["U_total_mean"]
            metrics["sef_u_total_max"] = metrics["U_total_max"]
        risk_score_crp = outputs.get("risk_score_crp")
        if isinstance(risk_score_crp, Tensor):
            safe_risk_score = torch.nan_to_num(risk_score_crp.float(), nan=0.0, posinf=0.0, neginf=0.0)
            metrics["risk_score_crp_mean"] = _masked_mean(safe_risk_score, effective_final_mask).detach()
            metrics["risk_score_crp_p99"] = _masked_quantile(safe_risk_score, effective_final_mask, 0.99).detach()
            metrics["risk_score_crp_max"] = _masked_max(safe_risk_score, effective_final_mask).detach()
        if nig_outputs is not None:
            metrics["nig_v_mean"] = _masked_mean(nig_outputs["v"], effective_final_mask.expand_as(nig_outputs["v"])).detach()
            metrics["nig_alpha_mean"] = _masked_mean(nig_outputs["alpha"], effective_final_mask.expand_as(nig_outputs["alpha"])).detach()
            metrics["nig_beta_mean"] = _masked_mean(nig_outputs["beta"], effective_final_mask.expand_as(nig_outputs["beta"])).detach()
            metrics["U_ale_mean"] = _masked_mean(nig_outputs["U_ale"], effective_final_mask).detach()
            metrics["U_epi_mean"] = _masked_mean(nig_outputs["U_epi"], effective_final_mask).detach()
            metrics["U_total_mean"] = _masked_mean(nig_outputs["U_total"], effective_final_mask).detach()
            metrics["U_total_p95"] = _masked_quantile(nig_outputs["U_total"], effective_final_mask, 0.95).detach()
            metrics["U_total_p99"] = _masked_quantile(nig_outputs["U_total"], effective_final_mask, 0.99).detach()
            metrics["U_total_max"] = _masked_max(nig_outputs["U_total"], effective_final_mask).detach()
            metrics["sef_u_total_mean"] = metrics["U_total_mean"]
            metrics["sef_u_total_max"] = metrics["U_total_max"]
        if gaussian_outputs is not None:
            metrics["U_total_mean"] = _masked_mean(gaussian_outputs["U_total"], effective_final_mask).detach()
            metrics["U_total_p95"] = _masked_quantile(gaussian_outputs["U_total"], effective_final_mask, 0.95).detach()
            metrics["U_total_p99"] = _masked_quantile(gaussian_outputs["U_total"], effective_final_mask, 0.99).detach()
            metrics["U_total_max"] = _masked_max(gaussian_outputs["U_total"], effective_final_mask).detach()
            metrics["sef_u_total_mean"] = metrics["U_total_mean"]
            metrics["sef_u_total_max"] = metrics["U_total_max"]
        return total_loss, metrics

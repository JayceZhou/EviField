"""Training entrypoint for EviField."""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime, timezone
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple

import torch
from torch import Tensor, nn

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional dependency
    Image = None

from config import LossConfig, StageConfig, TrainConfig, get_train_config
from data import build_stage_dataloaders
from loss import MultiScaleEvidentialLoss, build_effective_valid_mask
from model import UniVecEDL


_VERBOSE_DEBUG_LOG_HANDLE: Optional[TextIO] = None


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: Optional[str]) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _close_verbose_debug_log() -> None:
    global _VERBOSE_DEBUG_LOG_HANDLE
    if _VERBOSE_DEBUG_LOG_HANDLE is not None:
        _VERBOSE_DEBUG_LOG_HANDLE.close()
        _VERBOSE_DEBUG_LOG_HANDLE = None


def _configure_verbose_debug_log(path: Optional[Path]) -> Optional[Path]:
    global _VERBOSE_DEBUG_LOG_HANDLE
    _close_verbose_debug_log()
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    _VERBOSE_DEBUG_LOG_HANDLE = path.open("w", encoding="utf-8")
    return path


def _default_verbose_debug_log_path(output_dir: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return output_dir / "logs" / f"verbose_debug_{timestamp}.log"


def _emit_log(message: str, *, verbose: bool = False) -> None:
    if verbose and _VERBOSE_DEBUG_LOG_HANDLE is not None:
        print(message, file=_VERBOSE_DEBUG_LOG_HANDLE, flush=True)
        return
    if verbose:
        return
    print(message)


def _is_stage_safety_warmup_active(stage_step: int, safety_warmup_steps: int) -> bool:
    return safety_warmup_steps > 0 and stage_step <= safety_warmup_steps


def parse_gpu_ids(gpu_ids_arg: Optional[str], device: torch.device) -> List[int]:
    if device.type != "cuda" or not gpu_ids_arg:
        return []
    gpu_ids = [int(item.strip()) for item in gpu_ids_arg.split(",") if item.strip()]
    if not gpu_ids:
        return []
    visible_devices = torch.cuda.device_count()
    for gpu_id in gpu_ids:
        if gpu_id < 0 or gpu_id >= visible_devices:
            raise ValueError(
                f"GPU id {gpu_id} is out of range for {visible_devices} visible CUDA device(s)."
            )
    return gpu_ids


def apply_single_gpu_debug(gpu_ids: List[int], single_gpu_debug: bool) -> List[int]:
    if not single_gpu_debug or len(gpu_ids) <= 1:
        return gpu_ids
    return [gpu_ids[0]]


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def _normalize_evidential_runtime(use_niw: bool, evidential_mode: str) -> Tuple[bool, str]:
    if evidential_mode not in {"none", "nig", "niw", "mvder", "gaussian"}:
        raise ValueError(f"Unsupported evidential_mode='{evidential_mode}'. Expected 'none', 'nig', 'niw', 'mvder', or 'gaussian'.")
    if not use_niw:
        return False, "none"
    return evidential_mode != "none", evidential_mode


def _runtime_niw_enabled(use_niw: bool, evidential_mode: str) -> bool:
    _, resolved_mode = _normalize_evidential_runtime(use_niw, evidential_mode)
    return resolved_mode != "none"


def _runtime_sef_enabled(use_sef: bool, use_niw: bool) -> bool:
    return use_sef and use_niw


def _runtime_sef_iso_enabled(use_sef_iso: bool, use_niw: bool) -> bool:
    return use_sef_iso and use_niw


def _stage_uses_niw_outputs(config: TrainConfig, loss_config: LossConfig) -> bool:
    if not _runtime_niw_enabled(config.runtime.use_niw, config.runtime.evidential_mode):
        return False
    return (
        _resolved_final_niw_weight(loss_config) > 0.0
        or config.runtime.use_risk_projector
        or (loss_config.enable_tail_stable_reg and loss_config.tail_reg_weight > 0.0)
        or (loss_config.enable_risk_alignment and loss_config.risk_rank_weight > 0.0)
    )


def _resolved_final_niw_weight(loss_config: LossConfig) -> float:
    if loss_config.niw_loss_weight is not None:
        return float(loss_config.niw_loss_weight)
    return float(loss_config.final_niw_weight)


def _resolved_sef_weight(loss_config: LossConfig) -> float:
    return float(loss_config.sef_weight)


def _resolved_sef_iso_weight(loss_config: LossConfig) -> float:
    return float(loss_config.sef_iso_weight)


def _model_evidential_kwargs(config: TrainConfig) -> Dict[str, Any]:
    _, resolved_mode = _normalize_evidential_runtime(config.runtime.use_niw, config.runtime.evidential_mode)
    return {
        "evidential_mode": resolved_mode,
        "flow_support_aggregation": config.runtime.flow_support_aggregation,
        "niw_r": config.runtime.niw_r,
        "niw_eps": config.runtime.niw_eps,
        "niw_nu_max": config.runtime.niw_nu_max,
        "niw_nu_min": config.runtime.niw_nu_min,
        "gaussian_use_base_mean": config.runtime.gaussian_use_base_mean,
        "gaussian_use_niw_mean": config.runtime.gaussian_use_niw_mean,
        "use_risk_projector": config.runtime.use_risk_projector,
        "risk_projector_features": config.runtime.risk_projector_features,
    }


_NIW_HEAD_INCOMPATIBLE_WARNING = (
    "NIW head shape is incompatible with checkpoint. The NIW/mean head is randomly initialized. "
    "This run should be treated as a new experiment, not a finetune from the old checkpoint."
)


def apply_source_weight_ramp(
    config: TrainConfig,
    *,
    stage_name: str,
    source_name: str,
    start_scale: float,
    ramp_steps: int,
) -> int:
    if start_scale < 0.0:
        raise ValueError(f"start_scale must be non-negative, got {start_scale}.")
    if ramp_steps < 0:
        raise ValueError(f"ramp_steps must be non-negative, got {ramp_steps}.")
    updated = 0
    for stage in config.stages:
        if stage.name != stage_name:
            continue
        updated_sources = []
        for source in stage.train_sources:
            if source.name == source_name:
                updated_sources.append(
                    replace(
                        source,
                        mixture_weight_ramp_start_scale=float(start_scale),
                        mixture_weight_ramp_steps=max(int(ramp_steps), 0),
                    )
                )
                updated += 1
            else:
                updated_sources.append(source)
        stage.train_sources = updated_sources
    return updated


def _is_batchnorm_module(module: nn.Module) -> bool:
    return isinstance(module, nn.modules.batchnorm._BatchNorm)


def _is_norm_module(module: nn.Module) -> bool:
    return isinstance(
        module,
        (
            nn.modules.batchnorm._BatchNorm,
            nn.modules.instancenorm._InstanceNorm,
            nn.LayerNorm,
            nn.GroupNorm,
        ),
    )


def summarize_norm_layers(model: nn.Module) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for module in unwrap_model(model).modules():
        if not _is_norm_module(module):
            continue
        key = type(module).__name__
        counts[key] = counts.get(key, 0) + 1
    return counts


def format_norm_layer_summary(counts: Mapping[str, int]) -> str:
    if not counts:
        return "none"
    return ",".join(f"{key}:{counts[key]}" for key in sorted(counts))


def freeze_batchnorm_running_stats(model: nn.Module) -> int:
    """Keep BatchNorm running statistics fixed while leaving affine params trainable."""
    frozen = 0
    for module in unwrap_model(model).modules():
        if _is_batchnorm_module(module):
            module.eval()
            frozen += 1
    return frozen


def _extract_state_dict(checkpoint: Mapping[str, Any]) -> Mapping[str, Tensor]:
    if "model" in checkpoint and isinstance(checkpoint["model"], Mapping):
        return checkpoint["model"]
    if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], Mapping):
        return checkpoint["state_dict"]
    return checkpoint  # type: ignore[return-value]


def _canonical_parameter_name(name: str) -> str:
    if name.startswith("module."):
        return name[len("module.") :]
    return name


def _count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _count_named_trainable_parameters(model: nn.Module, prefix: str) -> int:
    return sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and _canonical_parameter_name(name).startswith(prefix)
    )


def _freeze_for_risk_projector_head_only(model: UniVecEDL) -> None:
    risk_projector = getattr(model, "risk_projector", None)
    if not isinstance(risk_projector, nn.Module):
        raise ValueError("--risk-projector-head-only requires --use-risk-projector.")
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in risk_projector.parameters():
        parameter.requires_grad = True


def _zero_first_two_output_channels(grad: Tensor) -> Tensor:
    if grad.ndim == 0 or grad.shape[0] < 2:
        return grad
    masked = grad.clone()
    masked[:2] = 0
    return masked


def _freeze_for_uncertainty_refinement(model: UniVecEDL, *, freeze_mean: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False

    if model.evidential_mode == "mvder":
        evidence_head = model.final_mvder_head
    elif model.evidential_mode == "niw":
        evidence_head = model.final_niw_head
    elif model.evidential_mode == "gaussian":
        evidence_head = model.final_gaussian_head
    else:
        raise ValueError("--freeze-backbone uncertainty refinement currently requires --evidential-mode niw, mvder, or gaussian.")

    gaussian_uses_frozen_external_mean = (
        model.evidential_mode == "gaussian"
        and (
            getattr(model, "gaussian_use_base_mean", False)
            or getattr(model, "gaussian_use_niw_mean", False)
        )
    )
    if freeze_mean and not gaussian_uses_frozen_external_mean:
        final_conv = evidence_head.head[-1]
        if not isinstance(final_conv, nn.Conv2d):
            raise ValueError("Expected final evidential head layer to be Conv2d for --freeze-mean.")
        for parameter in final_conv.parameters():
            parameter.requires_grad = True
        final_conv.weight.register_hook(_zero_first_two_output_channels)
        if final_conv.bias is not None:
            final_conv.bias.register_hook(_zero_first_two_output_channels)
    else:
        for parameter in evidence_head.parameters():
            parameter.requires_grad = True

    risk_projector = getattr(model, "risk_projector", None)
    if isinstance(risk_projector, nn.Module):
        for parameter in risk_projector.parameters():
            parameter.requires_grad = True


def _strip_prefix(state_dict: Mapping[str, Tensor], prefix: str) -> Dict[str, Tensor]:
    if not state_dict:
        return {}
    if all(key.startswith(prefix) for key in state_dict):
        return {key[len(prefix) :]: value for key, value in state_dict.items()}
    return dict(state_dict)


def _drop_obsolete_model_keys(state_dict: Mapping[str, Tensor]) -> Dict[str, Tensor]:
    return {
        key: value
        for key, value in state_dict.items()
        if not key.startswith("ltem_preprocessor.")
    }


def _checkpoint_uses_niw(checkpoint: Mapping[str, Any]) -> bool:
    config = checkpoint.get("config")
    runtime = config.get("runtime") if isinstance(config, Mapping) else None
    if not isinstance(runtime, Mapping):
        return False
    use_niw = bool(runtime.get("use_niw", False))
    evidential_mode = runtime.get("evidential_mode", "none")
    if not isinstance(evidential_mode, str):
        evidential_mode = str(evidential_mode)
    return _runtime_niw_enabled(use_niw, evidential_mode)


def _drop_deterministic_uncertainty_head_for_niw_warmstart(
    state_dict: Mapping[str, Tensor],
    *,
    checkpoint: Mapping[str, Any],
    target_uses_niw: bool,
) -> Dict[str, Tensor]:
    filtered = dict(state_dict)
    if not target_uses_niw or _checkpoint_uses_niw(checkpoint):
        return filtered
    head_prefixes = ("final_niw_head.", "final_mvder_head.", "final_nig_head.", "final_gaussian_head.")
    head_keys = [key for key in filtered if key.startswith(head_prefixes)]
    if not head_keys:
        return filtered
    for key in head_keys:
        filtered.pop(key, None)
    print(
        "[runtime] deterministic checkpoint warm-start detected. "
        f"loaded shared backbone/encoder/fusion/decoder weights; skipped {len(head_keys)} evidential-head keys. "
        "The target evidential head is randomly initialized."
    )
    return filtered


def _load_model_state_with_compat(
    model: nn.Module,
    state_dict: Mapping[str, Tensor],
) -> Tuple[List[str], List[str], List[str]]:
    model_state = model.state_dict()
    filtered_state: Dict[str, Tensor] = {}
    skipped_keys: List[str] = []
    head_prefix = "final_niw_head."
    checkpoint_head_keys = [key for key in state_dict if key.startswith(head_prefix)]
    drop_checkpoint_head = False
    if checkpoint_head_keys:
        model_head_keys = [key for key in model_state if key.startswith(head_prefix)]
        if set(checkpoint_head_keys) != set(model_head_keys):
            drop_checkpoint_head = True
        else:
            for key in checkpoint_head_keys:
                target_value = model_state.get(key)
                value = state_dict[key]
                if target_value is None or tuple(value.shape) != tuple(target_value.shape):
                    drop_checkpoint_head = True
                    break
    if drop_checkpoint_head:
        print(_NIW_HEAD_INCOMPATIBLE_WARNING)
    for key, value in state_dict.items():
        if drop_checkpoint_head and key.startswith(head_prefix):
            skipped_keys.append(key)
            continue
        target_value = model_state.get(key)
        if target_value is None:
            skipped_keys.append(key)
            continue
        if tuple(value.shape) != tuple(target_value.shape):
            skipped_keys.append(key)
            continue
        filtered_state[key] = value

    missing, unexpected = model.load_state_dict(filtered_state, strict=False)
    allowed_missing = [
        key
        for key in missing
        if key.startswith(("final_niw_head.", "final_mvder_head.", "final_nig_head.", "final_gaussian_head.", "risk_projector."))
    ]
    blocking_missing = [key for key in missing if key not in allowed_missing]
    return blocking_missing, list(unexpected), skipped_keys


def _find_stage_index(config: TrainConfig, stage_name: str) -> int:
    for index, stage in enumerate(config.stages):
        if stage.name == stage_name:
            return index
    raise ValueError(f"Stage '{stage_name}' not found in config '{config.experiment_name}'.")


def _stage_epoch_bounds(config: TrainConfig) -> List[Tuple[int, int]]:
    bounds: List[Tuple[int, int]] = []
    start = 1
    for stage in config.stages:
        end = start + stage.epochs - 1
        bounds.append((start, end))
        start = end + 1
    return bounds


def _infer_resume_position(
    config: TrainConfig,
    checkpoint_epoch: int,
    checkpoint_stage_name: Optional[str],
    requested_start_stage: Optional[str],
) -> Tuple[int, int]:
    bounds = _stage_epoch_bounds(config)

    if requested_start_stage is not None:
        stage_index = _find_stage_index(config, requested_start_stage)
    elif checkpoint_stage_name is not None:
        stage_index = _find_stage_index(config, checkpoint_stage_name)
    else:
        return 0, 0

    stage_start_epoch, stage_end_epoch = bounds[stage_index]
    if requested_start_stage is None and checkpoint_epoch >= stage_end_epoch:
        next_stage_index = stage_index + 1
        if next_stage_index >= len(config.stages):
            raise ValueError(
                f"Checkpoint is already at the end of the last stage '{config.stages[stage_index].name}'. "
                "There is no later stage to resume."
            )
        return next_stage_index, 0

    if checkpoint_epoch < stage_start_epoch:
        return stage_index, 0

    epoch_in_stage_completed = checkpoint_epoch - stage_start_epoch + 1
    if epoch_in_stage_completed >= config.stages[stage_index].epochs:
        next_stage_index = stage_index + 1
        if next_stage_index >= len(config.stages):
            raise ValueError(
                f"Checkpoint is already at the end of the last stage '{config.stages[stage_index].name}'. "
                "There is no later stage to resume."
            )
        return next_stage_index, 0
    return stage_index, epoch_in_stage_completed


def _determine_resume_mode(
    config: TrainConfig,
    resume_stage_index: int,
    resume_epoch_in_stage: int,
    checkpoint_stage_name: Optional[str],
) -> str:
    target_stage_name = config.stages[resume_stage_index].name
    if checkpoint_stage_name == target_stage_name and resume_epoch_in_stage > 0:
        return "same_stage_full_state"
    return "cross_stage_model_only"


def load_training_checkpoint(checkpoint_path: Path, device: torch.device) -> Dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Checkpoint at {checkpoint_path} is not a mapping.")
    return dict(checkpoint)


def _cast_tree_to_float32(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.float()
    if isinstance(value, dict):
        return {key: _cast_tree_to_float32(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cast_tree_to_float32(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cast_tree_to_float32(item) for item in value)
    return value


def _detach_to_cpu(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _detach_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_detach_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_detach_to_cpu(item) for item in value)
    return value


def _normalize_task_type(task_type: Any) -> str:
    if isinstance(task_type, str):
        return task_type
    if isinstance(task_type, (list, tuple)):
        if not task_type:
            raise ValueError("Received empty task_type container.")
        normalized = {_normalize_task_type(item) for item in task_type}
        if len(normalized) != 1:
            raise ValueError(f"Expected a single task_type per batch, received {sorted(normalized)}.")
        return next(iter(normalized))
    if hasattr(task_type, "__iter__") and not isinstance(task_type, (Tensor, dict)):
        materialized = list(task_type)
        return _normalize_task_type(materialized)
    raise ValueError(f"Unsupported task_type container: {type(task_type)!r}")


def _tensor_finite_summary(name: str, value: Any) -> Dict[str, Any]:
    if not isinstance(value, Tensor):
        return {"name": name, "type": type(value).__name__}
    tensor = value.detach()
    finite_mask = torch.isfinite(tensor)
    finite_count = int(finite_mask.sum().item())
    total_count = tensor.numel()
    summary: Dict[str, Any] = {
        "name": name,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "numel": total_count,
        "finite_count": finite_count,
        "nan_count": int(torch.isnan(tensor).sum().item()),
        "posinf_count": int(torch.isposinf(tensor).sum().item()),
        "neginf_count": int(torch.isneginf(tensor).sum().item()),
        "all_finite": finite_count == total_count,
    }
    if total_count > 0:
        summary["finite_ratio"] = finite_count / total_count
    if finite_count > 0:
        finite_values = tensor[finite_mask]
        summary["min"] = float(finite_values.min().item())
        summary["max"] = float(finite_values.max().item())
        summary["mean"] = float(finite_values.mean().item())
        summary["std"] = float(finite_values.std(unbiased=False).item())
    return summary


def _gather_nonfinite_diagnostics(
    batch: Dict[str, Any],
    outputs: Dict[str, Any],
    target: Tensor,
    valid_mask: Optional[Tensor],
    loss: Tensor,
    metrics: Dict[str, Tensor],
) -> Dict[str, Any]:
    image_summaries = [_tensor_finite_summary(f"images[{index}]", image) for index, image in enumerate(batch["images"])]
    payload: Dict[str, Any] = {
        "meta": batch.get("meta"),
        "task_type": batch.get("task_type"),
        "summaries": {
            "loss": _tensor_finite_summary("loss", loss),
            "target": _tensor_finite_summary("target", target),
            "valid_mask": _tensor_finite_summary("valid_mask", valid_mask) if valid_mask is not None else None,
            "pred_field": _tensor_finite_summary("pred_field", outputs.get("pred_field")),
            "niw_params": _tensor_finite_summary("niw_params", outputs.get("niw_params")),
            "total_unc": _tensor_finite_summary("total_unc", outputs.get("total_unc")),
            "images": image_summaries,
            "metrics": {key: _tensor_finite_summary(key, value) for key, value in metrics.items()},
        },
        "batch_tensors": {
            "images": _detach_to_cpu(batch["images"]),
            "target": _detach_to_cpu(target),
            "valid_mask": _detach_to_cpu(valid_mask),
        },
        "output_tensors": {
            "pred_field": _detach_to_cpu(outputs.get("pred_field")),
            "niw_params": _detach_to_cpu(outputs.get("niw_params")),
            "total_unc": _detach_to_cpu(outputs.get("total_unc")),
        },
    }
    intermediate_preds = outputs.get("intermediate_preds")
    if isinstance(intermediate_preds, list):
        payload["summaries"]["intermediate_preds"] = [
            {
                "index": index,
                "pred_field": _tensor_finite_summary(f"intermediate_preds[{index}].pred_field", item.get("pred_field")),
            }
            for index, item in enumerate(intermediate_preds)
            if isinstance(item, dict)
        ]
    return payload


def _collect_nonfinite_parameter_summaries(model: nn.Module) -> Dict[str, Any]:
    parameter_summaries: List[Dict[str, Any]] = []
    gradient_summaries: List[Dict[str, Any]] = []
    nonfinite_parameter_count = 0
    nonfinite_gradient_count = 0

    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter.detach()).all():
            nonfinite_parameter_count += 1
            summary = _tensor_finite_summary(f"param:{name}", parameter.detach())
            summary["parameter_name"] = name
            parameter_summaries.append(summary)
        if parameter.grad is not None and not torch.isfinite(parameter.grad.detach()).all():
            nonfinite_gradient_count += 1
            summary = _tensor_finite_summary(f"grad:{name}", parameter.grad.detach())
            summary["parameter_name"] = name
            gradient_summaries.append(summary)

    return {
        "has_nonfinite_parameters": nonfinite_parameter_count > 0,
        "has_nonfinite_gradients": nonfinite_gradient_count > 0,
        "nonfinite_parameter_count": nonfinite_parameter_count,
        "nonfinite_gradient_count": nonfinite_gradient_count,
        "parameter_summaries": parameter_summaries[:20],
        "gradient_summaries": gradient_summaries[:20],
    }


def _save_nonfinite_diagnostics(
    debug_dir: Path,
    stage_name: str,
    epoch_index: int,
    step_index: int,
    stage_step: int,
    lr: float,
    diagnostics: Dict[str, Any],
) -> Path:
    debug_dir.mkdir(parents=True, exist_ok=True)
    debug_path = debug_dir / f"nonfinite_{stage_name}_epoch{epoch_index:03d}_step{stage_step:06d}_batch{step_index + 1:04d}.pt"
    payload = {
        "stage": stage_name,
        "epoch": epoch_index,
        "batch_step": step_index + 1,
        "stage_step": stage_step,
        "lr": lr,
        **diagnostics,
    }
    torch.save(payload, debug_path)
    return debug_path


def _json_safe(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _normalize_image_for_png(image: Tensor) -> Tensor:
    tensor = image.detach().float().cpu()
    if tensor.ndim != 3:
        raise ValueError(f"Expected CHW image tensor, got {tuple(tensor.shape)}.")
    if tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    elif tensor.shape[0] >= 3:
        tensor = tensor[:3]
    min_value = float(tensor.min().item())
    max_value = float(tensor.max().item())
    if min_value < 0.0 or max_value > 1.0:
        denom = max(max_value - min_value, 1e-6)
        tensor = (tensor - min_value) / denom
    return tensor.clamp(0.0, 1.0)


def _normalize_map_for_png(value: Tensor) -> Tensor:
    tensor = value.detach().float().cpu()
    if tensor.ndim == 3:
        tensor = tensor.squeeze(0)
    if tensor.ndim != 2:
        raise ValueError(f"Expected HW map tensor, got {tuple(tensor.shape)}.")
    finite = torch.isfinite(tensor)
    safe = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if not bool(finite.any().item()):
        return torch.zeros(1, tensor.shape[0], tensor.shape[1], dtype=torch.float32)
    finite_values = safe[finite]
    min_value = float(finite_values.min().item())
    max_value = float(finite_values.max().item())
    denom = max(max_value - min_value, 1e-6)
    normalized = (safe - min_value) / denom
    return normalized.clamp(0.0, 1.0).unsqueeze(0)


def _save_tensor_png(path: Path, tensor: Tensor) -> None:
    if Image is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    chw = tensor.detach().float().cpu()
    if chw.ndim != 3:
        raise ValueError(f"Expected CHW tensor for png save, got {tuple(chw.shape)}.")
    if chw.shape[0] == 1:
        array = chw[0].clamp(0.0, 1.0).mul(255).byte().numpy()
        Image.fromarray(array, mode="L").save(path)
        return
    array = chw.permute(1, 2, 0).clamp(0.0, 1.0).mul(255).byte().numpy()
    Image.fromarray(array, mode="RGB").save(path)


def _sample_meta_entry(meta: Any) -> Dict[str, Any]:
    if isinstance(meta, dict):
        return {
            "dataset_name": meta.get("dataset_name", meta.get("dataset")),
            "sample_id": meta.get("sample_id"),
            "vector_semantics": meta.get("vector_semantics"),
            "vector_semantics_family": meta.get("vector_semantics_family"),
            "resize_info": meta.get("resize_info"),
            "augmentation_info": meta.get("augmentation_info"),
            "flow_scale_factor": meta.get("flow_scale_factor", meta.get("flow_scale")),
            "raw_meta": meta,
        }
    return {
        "dataset_name": None,
        "sample_id": None,
        "vector_semantics": None,
        "vector_semantics_family": None,
        "resize_info": None,
        "augmentation_info": None,
        "flow_scale_factor": None,
        "raw_meta": meta,
    }


def _save_anomaly_batch(
    output_dir: Path,
    *,
    kind: str,
    stage_name: str,
    epoch_index: int,
    step_index: int,
    stage_step: int,
    batch: Dict[str, Any],
    outputs: Dict[str, Any],
    target: Tensor,
    valid_mask: Optional[Tensor],
    metrics: Dict[str, Tensor],
    reasons: List[str],
) -> Tuple[Path, Optional[Path]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{kind}_{stage_name}_epoch{epoch_index:03d}_step{stage_step:06d}_batch{step_index + 1:04d}"
    pt_path = output_dir / f"{stem}.pt"
    json_path = output_dir / f"{stem}.json"
    vis_dir = output_dir / f"{stem}_vis"

    pred_field = outputs["pred_field"].detach()
    safe_pred = torch.nan_to_num(pred_field.float(), nan=0.0, posinf=0.0, neginf=0.0)
    safe_target = torch.nan_to_num(target.float(), nan=0.0, posinf=0.0, neginf=0.0)
    safe_valid_mask = torch.nan_to_num(valid_mask.float(), nan=0.0, posinf=0.0, neginf=0.0) if valid_mask is not None else None

    per_sample: List[Dict[str, Any]] = []
    meta_list = batch.get("meta") if isinstance(batch.get("meta"), list) else []
    image_list = batch["images"]
    batch_size = int(target.shape[0])
    for sample_index in range(batch_size):
        meta_entry = _sample_meta_entry(meta_list[sample_index] if sample_index < len(meta_list) else None)
        sample_record = {
            "sample_index": sample_index,
            **meta_entry,
            "input_shapes": [list(image[sample_index].shape) for image in image_list],
            "gt_stats": _tensor_finite_summary(f"gt[{sample_index}]", target[sample_index]),
            "pred_stats": _tensor_finite_summary(f"pred[{sample_index}]", pred_field[sample_index]),
            "valid_ratio": float(safe_valid_mask[sample_index].mean().item()) if safe_valid_mask is not None else 1.0,
        }
        per_sample.append(sample_record)

        if Image is not None:
            for image_index, image in enumerate(image_list):
                _save_tensor_png(
                    vis_dir / f"sample{sample_index:02d}_image{image_index}.png",
                    _normalize_image_for_png(image[sample_index]),
                )
            gt_magnitude = torch.linalg.norm(safe_target[sample_index], dim=0)
            pred_magnitude = torch.linalg.norm(safe_pred[sample_index], dim=0)
            _save_tensor_png(vis_dir / f"sample{sample_index:02d}_gt_magnitude.png", _normalize_map_for_png(gt_magnitude))
            _save_tensor_png(vis_dir / f"sample{sample_index:02d}_pred_magnitude.png", _normalize_map_for_png(pred_magnitude))
            if safe_valid_mask is not None:
                _save_tensor_png(vis_dir / f"sample{sample_index:02d}_valid_mask.png", safe_valid_mask[sample_index].clamp(0.0, 1.0))

    payload = {
        "kind": kind,
        "stage": stage_name,
        "epoch": epoch_index,
        "batch_step": step_index + 1,
        "stage_step": stage_step,
        "reasons": reasons,
        "metrics": _detach_to_cpu(metrics),
        "meta": _detach_to_cpu(batch.get("meta")),
        "images": _detach_to_cpu(batch["images"]),
        "target": _detach_to_cpu(target),
        "pred_field": _detach_to_cpu(pred_field),
        "valid_mask": _detach_to_cpu(valid_mask),
    }
    torch.save(payload, pt_path)

    json_payload = {
        "kind": kind,
        "stage": stage_name,
        "epoch": epoch_index,
        "batch_step": step_index + 1,
        "stage_step": stage_step,
        "reasons": reasons,
        "batch_metrics": {
            key: float(value.detach().cpu().item()) if isinstance(value, Tensor) and value.ndim == 0 else _json_safe(value)
            for key, value in metrics.items()
        },
        "per_sample": per_sample,
        "visualizations_dir": str(vis_dir) if Image is not None else None,
    }
    json_path.write_text(json.dumps(_json_safe(json_payload), indent=2))
    return pt_path, (json_path if json_path.exists() else None)


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        "images": [image.to(device) for image in batch["images"]],
        "target": batch["target"].to(device),
        "valid_mask": batch["valid_mask"].to(device) if batch.get("valid_mask") is not None else None,
        "task_type": _normalize_task_type(batch["task_type"]),
        "meta": batch["meta"],
    }


def compute_endpoint_error(prediction: Tensor, target: Tensor, valid_mask: Optional[Tensor]) -> Tensor:
    prediction = torch.nan_to_num(prediction.float(), nan=0.0, posinf=0.0, neginf=0.0)
    target = torch.nan_to_num(target.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if valid_mask is not None:
        valid_mask = valid_mask.float()
    error = torch.linalg.norm(prediction - target, dim=1, keepdim=True)
    if valid_mask is None:
        return error.mean()
    weighted = error * valid_mask
    return weighted.sum() / valid_mask.sum().clamp_min(1.0)


def _autocast_context(device: torch.device, enabled: bool):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=enabled)
    return torch.autocast(device_type=device.type, enabled=False)


LOW_VALID_RATIO_SKIP_THRESHOLD = 1e-3
ANOMALY_EPE_THRESHOLD = 20.0
ANOMALY_FINAL_MEAN_THRESHOLD = 20.0
ANOMALY_GRAD_NORM_THRESHOLD = 2000.0


def _forward_univec_model(
    model: nn.Module,
    *,
    images: List[Tensor],
    task_type: str,
    iters_per_scale: int,
    use_niw: bool,
    fp32_feature_prep: bool = False,
    sef_grad_mode: str = "normal",
) -> Dict[str, Any]:
    if isinstance(model, nn.DataParallel):
        batch_size = int(images[0].shape[0])
        if batch_size < len(model.device_ids):
            return unwrap_model(model)(
                images=images,
                task_type=task_type,
                iters_per_scale=iters_per_scale,
                use_niw=use_niw,
                fp32_feature_prep=fp32_feature_prep,
                sef_grad_mode=sef_grad_mode,
            )
    return model(
        images=images,
        task_type=task_type,
        iters_per_scale=iters_per_scale,
        use_niw=use_niw,
        fp32_feature_prep=fp32_feature_prep,
        sef_grad_mode=sef_grad_mode,
    )


def _debug_tensor_snapshot(name: str, value: Tensor) -> Dict[str, Any]:
    summary = _tensor_finite_summary(name, value)
    if value.ndim >= 2:
        summary["spatial_shape"] = list(value.shape[-2:])
    return summary


@torch.no_grad()
def debug_eval_one_batch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    *,
    use_amp: bool,
    use_niw: bool,
    freeze_bn: bool,
    max_flow: Optional[float],
    batch_index: int = 0,
) -> Dict[str, Any]:
    if batch_index < 0:
        raise ValueError(f"batch_index must be non-negative, got {batch_index}.")

    selected_batch: Optional[Dict[str, Any]] = None
    for current_index, batch in enumerate(dataloader):
        if current_index == batch_index:
            selected_batch = move_batch_to_device(batch, device)
            break
    if selected_batch is None:
        raise ValueError(f"Requested batch_index={batch_index}, but dataloader exhausted early.")

    stage_config = getattr(dataloader, "stage_config", None)
    if stage_config is None:
        raise ValueError("debug_eval_one_batch requires a dataloader with attached stage_config.")

    task_type = selected_batch["task_type"]
    images = selected_batch["images"]
    target = selected_batch["target"].float()
    valid_mask = selected_batch.get("valid_mask")
    valid_mask = valid_mask.float() if valid_mask is not None else None

    def _run_once(mode: str) -> Dict[str, Any]:
        if mode == "train":
            model.train()
            if freeze_bn:
                freeze_batchnorm_running_stats(model)
        elif mode == "eval":
            model.eval()
        else:
            raise ValueError(f"Unsupported debug mode '{mode}'.")

        with _autocast_context(device, enabled=use_amp):
            outputs = _forward_univec_model(
                model,
                images=images,
                task_type=task_type,
                iters_per_scale=stage_config.iters_per_scale,
                use_niw=use_niw,
            )
        outputs = _cast_tree_to_float32(outputs)
        pred = outputs["pred_field"]
        effective_valid_mask = build_effective_valid_mask(
            pred,
            target,
            valid_mask,
            max_flow=max_flow,
            is_flow=task_type == "optical_flow",
        )
        return {
            "mode": mode,
            "input_shapes": [list(image.shape) for image in images],
            "input_stats": [
                _debug_tensor_snapshot(f"{mode}.images[{index}]", image) for index, image in enumerate(images)
            ],
            "pred_shape": list(pred.shape),
            "gt_shape": list(target.shape),
            "pred_stats": _debug_tensor_snapshot(f"{mode}.pred_field", pred),
            "gt_stats": _debug_tensor_snapshot(f"{mode}.target", target),
            "valid_ratio": float(effective_valid_mask.mean().item()),
            "epe": float(compute_endpoint_error(pred, target, effective_valid_mask).item()),
            "pred_field": pred.detach(),
        }

    original_training_state = model.training
    eval_summary = _run_once("eval")
    train_summary = _run_once("train")
    model.train(original_training_state)

    train_pred = train_summary["pred_stats"]
    eval_pred = eval_summary["pred_stats"]
    comparison: Dict[str, Any] = {
        "stage": stage_config.name,
        "task_type": task_type,
        "batch_index": batch_index,
        "meta": selected_batch.get("meta"),
        "use_niw": use_niw,
        "freeze_bn": freeze_bn,
        "train_mode": {key: value for key, value in train_summary.items() if key != "pred_field"},
        "eval_mode": {key: value for key, value in eval_summary.items() if key != "pred_field"},
    }
    pred_abs_diff = (train_summary["pred_field"] - eval_summary["pred_field"]).abs()
    comparison["train_eval_pred_abs_diff"] = {
        "mean": float(pred_abs_diff.mean().item()),
        "max": float(pred_abs_diff.max().item()),
    }
    comparison["consistent_shapes"] = (
        train_summary["input_shapes"] == eval_summary["input_shapes"]
        and train_summary["pred_shape"] == eval_summary["pred_shape"]
        and train_summary["gt_shape"] == eval_summary["gt_shape"]
    )
    comparison["pred_finite_train"] = bool(train_pred["all_finite"])
    comparison["pred_finite_eval"] = bool(eval_pred["all_finite"])
    return comparison


def _format_lr_groups(optimizer: torch.optim.Optimizer) -> str:
    entries = []
    for index, group in enumerate(optimizer.param_groups):
        group_name = str(group.get("name", f"group{index}"))
        entries.append(f"{group_name}:{group['lr']:.6e}")
    return ",".join(entries)


def _dataset_counts_from_meta(meta_entries: Any) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    if not isinstance(meta_entries, list):
        return counts
    for meta_entry in meta_entries:
        dataset_name = "unknown"
        if isinstance(meta_entry, dict):
            dataset_name = str(meta_entry.get("dataset_name", meta_entry.get("dataset", "unknown")))
        counts[dataset_name] = counts.get(dataset_name, 0) + 1
    return counts


def _print_stage_mix_summary(
    dataloader: torch.utils.data.DataLoader,
    stage: StageConfig,
) -> None:
    source_summaries = getattr(dataloader, "train_source_summaries", None)
    if not isinstance(source_summaries, list) or len(source_summaries) <= 1:
        return
    sampler_type = getattr(dataloader, "sampler_type", None)
    total_samples_per_epoch = stage.steps_per_epoch * stage.batch_size if stage.steps_per_epoch is not None else None
    parts = []
    for summary in source_summaries:
        expected_samples = summary.get("expected_samples_per_epoch")
        initial_expected_samples = summary.get("initial_expected_samples_per_epoch")
        expected_display = (
            f"{expected_samples:.1f}" if isinstance(expected_samples, (int, float)) and expected_samples is not None else "n/a"
        )
        initial_expected_display = (
            f"{initial_expected_samples:.1f}"
            if isinstance(initial_expected_samples, (int, float)) and initial_expected_samples is not None
            else "n/a"
        )
        ramp_start_scale = float(summary.get("mixture_weight_ramp_start_scale", 1.0))
        ramp_steps = int(summary.get("mixture_weight_ramp_steps", 0))
        ramp_text = ""
        if ramp_start_scale != 1.0 or ramp_steps > 0:
            ramp_text = (
                f" ramp_scale={ramp_start_scale:.3f}->1.000/{ramp_steps}steps"
                f" initial_weight={summary.get('initial_effective_mixture_weight', summary['mixture_weight']):.3f}"
                f" initial_frac={summary.get('initial_sampling_fraction', summary['sampling_fraction']):.4f}"
                f" initial_exp_samples={initial_expected_display}"
            )
        parts.append(
            f"{summary['name']}:len={summary['dataset_length']} weight={summary['mixture_weight']:.3f} "
            f"frac={summary['sampling_fraction']:.4f} exp_samples={expected_display} "
            f"semantics={summary['vector_semantics']}{ramp_text}"
        )
    _emit_log(
        f"[stage-mix] stage={stage.name} sampler={sampler_type or 'shuffle'} "
        f"total_samples_per_epoch={total_samples_per_epoch} sources={' | '.join(parts)}"
    )


def _maybe_log_mixed_batch_debug(
    *,
    dataloader: torch.utils.data.DataLoader,
    batch: Dict[str, Any],
    target: Tensor,
    valid_mask: Optional[Tensor],
    stage_name: str,
    epoch_index: int,
    step_index: int,
    stage_step: int,
    total_stage_steps: Optional[int],
) -> None:
    if not bool(getattr(dataloader, "has_mixed_sources", False)):
        return
    if stage_step > 20:
        return
    meta_entries = batch.get("meta") if isinstance(batch.get("meta"), list) else []
    dataset_counts = _dataset_counts_from_meta(meta_entries)
    mixed_batch = len(dataset_counts) > 1
    _emit_log(
        f"[mix-batch] stage={stage_name} epoch={epoch_index} batch_step={step_index + 1} "
        f"stage_step={stage_step}/{total_stage_steps} mixed_batch={mixed_batch} "
        f"dataset_counts={dataset_counts}"
    , verbose=True)

    safe_target = torch.nan_to_num(target.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    if valid_mask is None:
        safe_valid = torch.ones(
            target.shape[0],
            1,
            target.shape[-2],
            target.shape[-1],
            dtype=torch.float32,
            device=target.device,
        )
    else:
        safe_valid = torch.nan_to_num(valid_mask.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    image0 = batch["images"][0]
    for sample_index in range(int(target.shape[0])):
        meta_entry = meta_entries[sample_index] if sample_index < len(meta_entries) else {}
        dataset_name = "unknown"
        sample_id = f"sample_{sample_index:02d}"
        resize_info = None
        flow_scale_factor = None
        if isinstance(meta_entry, dict):
            dataset_name = str(meta_entry.get("dataset_name", meta_entry.get("dataset", "unknown")))
            sample_id = str(meta_entry.get("sample_id", sample_id))
            resize_info = meta_entry.get("resize_info")
            flow_scale_factor = meta_entry.get("flow_scale_factor")
        sample_valid = safe_valid[sample_index].squeeze(0) > 0.5
        sample_target = safe_target[sample_index]
        sample_target_values = sample_target[:, sample_valid] if bool(sample_valid.any().item()) else sample_target.reshape(2, -1)
        sample_magnitude = torch.linalg.norm(sample_target, dim=0)
        sample_magnitude_values = sample_magnitude[sample_valid] if bool(sample_valid.any().item()) else sample_magnitude.reshape(-1)
        gt_xy_min = float(sample_target_values.min().item()) if sample_target_values.numel() > 0 else 0.0
        gt_xy_max = float(sample_target_values.max().item()) if sample_target_values.numel() > 0 else 0.0
        gt_mag_mean = float(sample_magnitude_values.mean().item()) if sample_magnitude_values.numel() > 0 else 0.0
        gt_mag_max = float(sample_magnitude_values.max().item()) if sample_magnitude_values.numel() > 0 else 0.0
        input_hw = list(image0[sample_index].shape[-2:])
        valid_ratio = float(safe_valid[sample_index].mean().item())
        _emit_log(
            f"[mix-sample] idx={sample_index} dataset={dataset_name} sample_id={sample_id} "
            f"input_hw={input_hw} gt_xy_min={gt_xy_min:.3f} gt_xy_max={gt_xy_max:.3f} "
            f"gt_mag_mean={gt_mag_mean:.3f} gt_mag_max={gt_mag_max:.3f} "
            f"valid_ratio={valid_ratio:.4f} flow_scale={flow_scale_factor} resize={resize_info}"
        , verbose=True)


def _stage_filename_suffix(stage_name: str) -> str:
    sanitized = "".join(character if character.isalnum() else "_" for character in stage_name.strip())
    sanitized = sanitized.strip("_")
    return sanitized or "stage"


def _parse_checkpoint_stage_steps(value: Optional[str]) -> Optional[List[int]]:
    if value is None:
        return None
    steps: List[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        step = int(item)
        if step <= 0:
            raise argparse.ArgumentTypeError("--checkpoint-stage-steps entries must be positive integers.")
        steps.append(step)
    return steps or None


def _build_stage_loss_config(base_loss: LossConfig, stage: StageConfig) -> LossConfig:
    loss_kwargs = asdict(base_loss)
    if stage.final_niw_weight is not None:
        loss_kwargs["final_niw_weight"] = stage.final_niw_weight
    if stage.niw_warmup_ratio is not None:
        loss_kwargs["niw_warmup_ratio"] = stage.niw_warmup_ratio
    return LossConfig(**loss_kwargs)


def create_optimizer(model: nn.Module, config: TrainConfig, stage: Optional[StageConfig] = None) -> torch.optim.Optimizer:
    lr = stage.lr if stage is not None and stage.lr is not None else config.optimizer.lr
    encoder_lr_scale = stage.encoder_lr_scale if stage is not None else 1.0
    encoder_parameters: List[Tensor] = []
    other_parameters: List[Tensor] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        canonical_name = _canonical_parameter_name(name)
        if canonical_name.startswith("encoder."):
            encoder_parameters.append(parameter)
        else:
            other_parameters.append(parameter)
    parameter_groups = []
    if encoder_parameters:
        parameter_groups.append(
            {
                "params": encoder_parameters,
                "lr": lr * encoder_lr_scale,
                "name": "encoder",
            }
        )
    if other_parameters:
        parameter_groups.append(
            {
                "params": other_parameters,
                "lr": lr,
                "name": "main",
            }
        )
    return torch.optim.AdamW(
        parameter_groups,
        lr=lr,
        betas=config.optimizer.betas,
        weight_decay=config.optimizer.weight_decay,
    )


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    stage: Optional[StageConfig] = None,
) -> tuple[Optional[torch.optim.lr_scheduler._LRScheduler], bool]:
    scheduler_name = stage.scheduler_name if stage is not None and stage.scheduler_name is not None else config.scheduler.name
    if scheduler_name == "none":
        return None, False

    if scheduler_name == "onecycle":
        if stage is None or stage.steps_per_epoch is None:
            raise ValueError("OneCycleLR requires a stage with steps_per_epoch defined.")
        total_steps = max(stage.epochs * stage.steps_per_epoch, 1)
        max_lrs = [group["lr"] for group in optimizer.param_groups]
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lrs if len(max_lrs) > 1 else max_lrs[0],
            total_steps=total_steps,
            pct_start=stage.scheduler_pct_start,
            anneal_strategy="cos",
            cycle_momentum=False,
        )
        return scheduler, True

    if stage is not None:
        total_epochs = max(stage.epochs, 1)
    else:
        total_epochs = max(sum(item.epochs for item in config.stages), 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_epochs,
        eta_min=config.scheduler.min_lr,
    )
    return scheduler, False


def update_running_metrics(running: Dict[str, float], metrics: Dict[str, Tensor], count: int = 1) -> None:
    for key, value in metrics.items():
        running[key] = running.get(key, 0.0) + float(value.detach().cpu()) * count
    running["_count"] = running.get("_count", 0.0) + count


def finalize_metrics(running: Dict[str, float]) -> Dict[str, float]:
    count = max(running.get("_count", 0.0), 1.0)
    return {key: value / count for key, value in running.items() if key != "_count"}


def create_grad_scaler(
    device: torch.device,
    use_amp: bool,
    init_scale: float = 65536.0,
) -> torch.cuda.amp.GradScaler:
    enabled = use_amp and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device.type, enabled=enabled, init_scale=init_scale)  # type: ignore[return-value]
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled, init_scale=init_scale)  # type: ignore[return-value]
    return torch.cuda.amp.GradScaler(enabled=enabled, init_scale=init_scale)


def train_one_epoch(
    model: UniVecEDL,
    criterion: MultiScaleEvidentialLoss,
    optimizer: torch.optim.Optimizer,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    stage_name: str,
    epoch_index: int,
    log_every: int,
    max_steps: Optional[int],
    scaler: Optional[torch.cuda.amp.GradScaler],
    use_amp: bool,
    grad_clip_norm: float,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    scheduler_step_per_batch: bool,
    stage_step_offset: int,
    total_stage_steps: Optional[int],
    debug_dir: Path,
    anomaly_dir: Path,
    use_niw: bool,
    max_flow: Optional[float],
    skip_low_valid_batch: bool,
    freeze_bn: bool,
    amp_fp32_feature_prep: bool,
    max_anomaly_saves: Optional[int],
    anomaly_save_state: Dict[str, int],
    stage_start_lr_scale: float = 1.0,
    safety_warmup_steps: int = 0,
    safety_warmup_grad_clip_scale: float = 1.0,
    sef_grad_mode: str = "normal",
) -> Tuple[Dict[str, float], int]:
    model.train()
    if freeze_bn:
        freeze_batchnorm_running_stats(model)
    running: Dict[str, float] = {}
    optimizer_step_count = 0
    amp_overflow_count = 0
    anomaly_event_count = 0
    anomaly_saved_count = 0
    anomaly_epe_loss_count = 0
    anomaly_hard_things_count = 0
    anomaly_grad_only_count = 0
    sampler = getattr(dataloader, "sampler", None)
    if hasattr(sampler, "set_stage_step_start"):
        sampler.set_stage_step_start(stage_step_offset)

    for step_index, batch in enumerate(dataloader):
        if max_steps is not None and step_index >= max_steps:
            break
        stage_step = stage_step_offset + step_index + 1
        safety_warmup_active = _is_stage_safety_warmup_active(stage_step, safety_warmup_steps)
        effective_use_niw = use_niw and not safety_warmup_active
        batch = move_batch_to_device(batch, device)
        target = batch["target"].float()
        valid_mask = batch.get("valid_mask")
        valid_mask = valid_mask.float() if valid_mask is not None else None
        _maybe_log_mixed_batch_debug(
            dataloader=dataloader,
            batch=batch,
            target=target,
            valid_mask=valid_mask,
            stage_name=stage_name,
            epoch_index=epoch_index,
            step_index=step_index,
            stage_step=stage_step,
            total_stage_steps=total_stage_steps,
        )
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, enabled=use_amp):
            outputs = _forward_univec_model(
                model,
                images=batch["images"],
                task_type=batch["task_type"],
                iters_per_scale=dataloader.stage_config.iters_per_scale,  # type: ignore[attr-defined]
                use_niw=effective_use_niw,
                fp32_feature_prep=amp_fp32_feature_prep,
                sef_grad_mode=sef_grad_mode,
            )
        outputs = _cast_tree_to_float32(outputs)
        niw_weight_scale = criterion.compute_niw_weight_scale(stage_step, total_stage_steps)
        sef_weight_scale = criterion.compute_sef_weight_scale(stage_step)
        sef_iso_weight_scale = criterion.compute_sef_iso_weight_scale(stage_step)
        risk_projector_weight_scale = criterion.compute_risk_projector_weight_scale(stage_step)
        loss, metrics = criterion(
            outputs,
            target,
            valid_mask,
            task_type=batch["task_type"],
            niw_weight_scale=niw_weight_scale,
            sef_weight_scale=sef_weight_scale,
            sef_iso_weight_scale=sef_iso_weight_scale,
            risk_projector_weight_scale=risk_projector_weight_scale,
            max_flow=max_flow,
            ref_image=batch["images"][0].float(),
        )
        metrics = dict(metrics)
        effective_valid_mask = build_effective_valid_mask(
            outputs["pred_field"],
            target,
            valid_mask,
            max_flow=max_flow,
            is_flow=batch["task_type"] == "optical_flow",
        )
        metrics["epe"] = compute_endpoint_error(outputs["pred_field"], target, effective_valid_mask)
        effective_valid_ratio = float(metrics["valid_ratio"].detach().cpu())
        if skip_low_valid_batch and effective_valid_ratio < LOW_VALID_RATIO_SKIP_THRESHOLD:
            print(
                f"[train] skip batch due to low valid ratio "
                f"stage={stage_name} epoch={epoch_index} batch_step={step_index + 1} "
                f"stage_step={stage_step}/{total_stage_steps} valid_ratio={effective_valid_ratio:.6f} "
                f"valid_count={float(metrics['valid_count'].detach().cpu()):.1f}"
            )
            continue
        if not torch.isfinite(loss):
            diagnostics = _gather_nonfinite_diagnostics(batch, outputs, target, valid_mask, loss, metrics)
            debug_path = _save_nonfinite_diagnostics(
                debug_dir=debug_dir,
                stage_name=stage_name,
                epoch_index=epoch_index,
                step_index=step_index,
                stage_step=stage_step,
                lr=optimizer.param_groups[0]["lr"],
                diagnostics=diagnostics,
            )
            summary = diagnostics["summaries"]
            print(
                "[nonfinite] "
                f"saved={debug_path} "
                f"loss={summary['loss']} "
                f"pred_field={summary['pred_field']} "
                f"niw_params={summary['niw_params']} "
                f"target={summary['target']}"
            )
            anomaly_pt, anomaly_json = _save_anomaly_batch(
                anomaly_dir,
                kind="nonfinite_loss",
                stage_name=stage_name,
                epoch_index=epoch_index,
                step_index=step_index,
                stage_step=stage_step,
                batch=batch,
                outputs=outputs,
                target=target,
                valid_mask=effective_valid_mask,
                metrics=metrics,
                reasons=["nonfinite_loss"],
            )
            print(f"[anomaly] saved={anomaly_pt} json={anomaly_json}")
            if diagnostics.get("meta") is not None:
                print(f"[nonfinite] meta={diagnostics['meta']}")
            raise RuntimeError(
                f"Non-finite loss detected at stage={stage_name} epoch={epoch_index} "
                f"stage_step={stage_step}/{total_stage_steps} batch_step={step_index + 1} "
                f"lr_groups={_format_lr_groups(optimizer)} debug_path={debug_path}"
            )

        effective_grad_clip_norm = grad_clip_norm * (
            safety_warmup_grad_clip_scale if safety_warmup_active else 1.0
        )
        original_group_lrs: Optional[List[float]] = None
        if safety_warmup_active and stage_start_lr_scale != 1.0:
            original_group_lrs = [float(group["lr"]) for group in optimizer.param_groups]
            for group in optimizer.param_groups:
                group["lr"] = float(group["lr"]) * stage_start_lr_scale

        if scaler is not None and scaler.is_enabled():
            prev_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), effective_grad_clip_norm)
            total_grad_norm_value = float(total_grad_norm.detach().cpu())
            metrics["grad_norm"] = target.new_tensor(total_grad_norm_value if math.isfinite(total_grad_norm_value) else 0.0)
            scaler.step(optimizer)
            scaler.update()
            new_scale = scaler.get_scale()
            optimizer_step_happened = new_scale >= prev_scale
            if not optimizer_step_happened:
                amp_overflow_count += 1
            if not optimizer_step_happened and not math.isfinite(total_grad_norm_value):
                _emit_log(
                    f"[amp-overflow] stage={stage_name} epoch={epoch_index} batch_step={step_index + 1} "
                    f"stage_step={stage_step}/{total_stage_steps} grad_norm={total_grad_norm_value} "
                    f"scale={prev_scale:.1f}->{new_scale:.1f}"
                )
        else:
            loss.backward()
            total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), effective_grad_clip_norm)
            total_grad_norm_value = float(total_grad_norm.detach().cpu())
            metrics["grad_norm"] = target.new_tensor(total_grad_norm_value)
            if not math.isfinite(total_grad_norm_value):
                parameter_diagnostics = _collect_nonfinite_parameter_summaries(model)
                diagnostics = _gather_nonfinite_diagnostics(batch, outputs, target, valid_mask, loss, metrics)
                diagnostics["parameter_diagnostics"] = parameter_diagnostics
                diagnostics["grad_norm"] = total_grad_norm_value
                debug_path = _save_nonfinite_diagnostics(
                    debug_dir=debug_dir,
                    stage_name=stage_name,
                    epoch_index=epoch_index,
                    step_index=step_index,
                    stage_step=stage_step,
                    lr=optimizer.param_groups[0]["lr"],
                    diagnostics=diagnostics,
                )
                print(
                    "[nonfinite-grad] "
                    f"saved={debug_path} grad_norm={total_grad_norm_value} "
                    f"nonfinite_parameter_count={parameter_diagnostics['nonfinite_parameter_count']} "
                    f"nonfinite_gradient_count={parameter_diagnostics['nonfinite_gradient_count']}"
                )
                anomaly_pt, anomaly_json = _save_anomaly_batch(
                    anomaly_dir,
                    kind="nonfinite_grad",
                    stage_name=stage_name,
                    epoch_index=epoch_index,
                    step_index=step_index,
                    stage_step=stage_step,
                    batch=batch,
                    outputs=outputs,
                    target=target,
                    valid_mask=effective_valid_mask,
                    metrics=metrics,
                    reasons=["nonfinite_grad"],
                )
                print(f"[anomaly] saved={anomaly_pt} json={anomaly_json}")
                if parameter_diagnostics["gradient_summaries"]:
                    print(f"[nonfinite-grad] first_bad_grad={parameter_diagnostics['gradient_summaries'][0]}")
                raise RuntimeError(
                    f"Non-finite gradients detected before optimizer step at stage={stage_name} epoch={epoch_index} "
                    f"stage_step={stage_step}/{total_stage_steps} batch_step={step_index + 1} "
                    f"lr_groups={_format_lr_groups(optimizer)} debug_path={debug_path}"
                )
            optimizer.step()
            optimizer_step_happened = True

        if original_group_lrs is not None:
            for group, original_lr in zip(optimizer.param_groups, original_group_lrs):
                group["lr"] = original_lr

        if scheduler is not None and scheduler_step_per_batch and optimizer_step_happened:
            scheduler.step()
        if optimizer_step_happened:
            optimizer_step_count += 1

        if optimizer_step_happened:
            parameter_diagnostics = _collect_nonfinite_parameter_summaries(model)
            if parameter_diagnostics["has_nonfinite_parameters"] or parameter_diagnostics["has_nonfinite_gradients"]:
                diagnostics = _gather_nonfinite_diagnostics(batch, outputs, target, valid_mask, loss, metrics)
                diagnostics["parameter_diagnostics"] = parameter_diagnostics
                debug_path = _save_nonfinite_diagnostics(
                    debug_dir=debug_dir,
                    stage_name=stage_name,
                    epoch_index=epoch_index,
                    step_index=step_index,
                    stage_step=stage_step,
                    lr=optimizer.param_groups[0]["lr"],
                    diagnostics=diagnostics,
                )
                print(
                    "[nonfinite-params] "
                    f"saved={debug_path} "
                    f"nonfinite_parameter_count={parameter_diagnostics['nonfinite_parameter_count']} "
                    f"nonfinite_gradient_count={parameter_diagnostics['nonfinite_gradient_count']}"
                )
                anomaly_pt, anomaly_json = _save_anomaly_batch(
                    anomaly_dir,
                    kind="nonfinite_params",
                    stage_name=stage_name,
                    epoch_index=epoch_index,
                    step_index=step_index,
                    stage_step=stage_step,
                    batch=batch,
                    outputs=outputs,
                    target=target,
                    valid_mask=effective_valid_mask,
                    metrics=metrics,
                    reasons=["nonfinite_params"],
                )
                print(f"[anomaly] saved={anomaly_pt} json={anomaly_json}")
                if parameter_diagnostics["parameter_summaries"]:
                    print(f"[nonfinite-params] first_bad_param={parameter_diagnostics['parameter_summaries'][0]}")
                if parameter_diagnostics["gradient_summaries"]:
                    print(f"[nonfinite-params] first_bad_grad={parameter_diagnostics['gradient_summaries'][0]}")
                raise RuntimeError(
                    f"Non-finite model state detected after optimizer step at stage={stage_name} epoch={epoch_index} "
                    f"stage_step={stage_step}/{total_stage_steps} batch_step={step_index + 1} "
                    f"lr_groups={_format_lr_groups(optimizer)} debug_path={debug_path}"
                )

        update_running_metrics(running, metrics)
        anomaly_reasons: List[str] = []
        epe_value = float(metrics["epe"].detach().cpu())
        loss_final_mean_value = float(metrics["loss_final_mean"].detach().cpu())
        grad_norm_value = float(metrics.get("grad_norm", target.new_tensor(0.0)).detach().cpu())
        if epe_value > ANOMALY_EPE_THRESHOLD:
            anomaly_reasons.append(f"epe>{ANOMALY_EPE_THRESHOLD:g}")
        if loss_final_mean_value > ANOMALY_FINAL_MEAN_THRESHOLD:
            anomaly_reasons.append(f"loss_final_mean>{ANOMALY_FINAL_MEAN_THRESHOLD:g}")
        if grad_norm_value > ANOMALY_GRAD_NORM_THRESHOLD:
            anomaly_reasons.append(f"grad_norm>{ANOMALY_GRAD_NORM_THRESHOLD:g}")
        if anomaly_reasons:
            anomaly_event_count += 1
            is_hard_anomaly = any(reason.startswith(("epe>", "loss_final_mean>")) for reason in anomaly_reasons)
            is_grad_only_anomaly = anomaly_reasons == [f"grad_norm>{ANOMALY_GRAD_NORM_THRESHOLD:g}"]
            if is_hard_anomaly:
                anomaly_epe_loss_count += 1
                meta_entries = batch.get("meta") if isinstance(batch.get("meta"), list) else []
                dataset_counts = _dataset_counts_from_meta(meta_entries)
                if dataset_counts.get("FlyingThings3D", 0) > 0:
                    anomaly_hard_things_count += 1
            if is_grad_only_anomaly:
                anomaly_grad_only_count += 1
            can_save_anomaly = (
                is_hard_anomaly
                and (max_anomaly_saves is None or anomaly_save_state.get("saved", 0) < max_anomaly_saves)
            )
            anomaly_pt: Optional[Path] = None
            anomaly_json: Optional[Path] = None
            if can_save_anomaly:
                anomaly_pt, anomaly_json = _save_anomaly_batch(
                    anomaly_dir,
                    kind="anomaly",
                    stage_name=stage_name,
                    epoch_index=epoch_index,
                    step_index=step_index,
                    stage_step=stage_step,
                    batch=batch,
                    outputs=outputs,
                    target=target,
                    valid_mask=effective_valid_mask,
                    metrics=metrics,
                    reasons=anomaly_reasons,
                )
                anomaly_save_state["saved"] = anomaly_save_state.get("saved", 0) + 1
                anomaly_saved_count += 1
            if is_hard_anomaly:
                sample_ids = []
                for meta_entry in meta_entries:
                    if isinstance(meta_entry, dict):
                        sample_ids.append(str(meta_entry.get("sample_id", "unknown")))
                save_status = f"saved={anomaly_pt} json={anomaly_json}"
                if not can_save_anomaly:
                    save_status = f"saved=skipped max_anomaly_saves={max_anomaly_saves}"
                _emit_log(
                    f"[anomaly] stage={stage_name} epoch={epoch_index} batch_step={step_index + 1} "
                    f"stage_step={stage_step}/{total_stage_steps} reasons={','.join(anomaly_reasons)} "
                    f"{save_status} dataset_counts={dataset_counts} sample_ids={sample_ids}",
                    verbose=True,
                )
        if (step_index + 1) % max(log_every, 1) == 0:
            snapshot = finalize_metrics(running)
            print(
                f"[train] stage={stage_name} epoch={epoch_index} batch_step={step_index + 1} "
                f"stage_step={stage_step}/{total_stage_steps} "
                + " ".join(f"{key}={value:.4f}" for key, value in snapshot.items())
                + f" lr_groups={_format_lr_groups(optimizer)}"
            )
    summary = finalize_metrics(running)
    summary["amp_overflow_count"] = float(amp_overflow_count)
    summary["anomaly_count"] = float(anomaly_event_count)
    summary["anomaly_saved_count"] = float(anomaly_saved_count)
    summary["anomaly_epe_loss_count"] = float(anomaly_epe_loss_count)
    summary["anomaly_hard_things_count"] = float(anomaly_hard_things_count)
    summary["anomaly_hard_things_ratio"] = (
        float(anomaly_hard_things_count) / float(anomaly_epe_loss_count)
        if anomaly_epe_loss_count > 0
        else 0.0
    )
    summary["anomaly_grad_only_count"] = float(anomaly_grad_only_count)
    return summary, optimizer_step_count


@torch.no_grad()
def evaluate(
    model: UniVecEDL,
    criterion: MultiScaleEvidentialLoss,
    dataloader: Optional[torch.utils.data.DataLoader],
    device: torch.device,
    max_steps: Optional[int],
    niw_weight_scale: float = 1.0,
    sef_weight_scale: float = 1.0,
    sef_iso_weight_scale: float = 1.0,
    risk_projector_weight_scale: float = 1.0,
    use_niw: bool = True,
    max_flow: Optional[float] = None,
    sef_grad_mode: str = "normal",
) -> Dict[str, float]:
    if dataloader is None:
        return {}
    model.eval()
    running: Dict[str, float] = {}
    for step_index, batch in enumerate(dataloader):
        if max_steps is not None and step_index >= max_steps:
            break
        batch = move_batch_to_device(batch, device)
        outputs = _forward_univec_model(
            model,
            images=batch["images"],
            task_type=batch["task_type"],
            iters_per_scale=dataloader.stage_config.iters_per_scale,  # type: ignore[attr-defined]
            use_niw=use_niw,
            sef_grad_mode=sef_grad_mode,
        )
        outputs = _cast_tree_to_float32(outputs)
        target = batch["target"].float()
        valid_mask = batch.get("valid_mask")
        valid_mask = valid_mask.float() if valid_mask is not None else None
        loss, metrics = criterion(
            outputs,
            target,
            valid_mask,
            task_type=batch["task_type"],
            niw_weight_scale=niw_weight_scale,
            sef_weight_scale=sef_weight_scale,
            sef_iso_weight_scale=sef_iso_weight_scale,
            risk_projector_weight_scale=risk_projector_weight_scale,
            max_flow=max_flow,
            ref_image=batch["images"][0].float(),
        )
        metrics = dict(metrics)
        effective_valid_mask = build_effective_valid_mask(
            outputs["pred_field"],
            target,
            valid_mask,
            max_flow=max_flow,
            is_flow=batch["task_type"] == "optical_flow",
        )
        metrics["epe"] = compute_endpoint_error(outputs["pred_field"], target, effective_valid_mask)
        metrics["loss_total"] = loss.detach()
        update_running_metrics(running, metrics)
    return finalize_metrics(running)


def save_checkpoint(
    output_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    scaler: Optional[torch.cuda.amp.GradScaler],
    epoch: int,
    stage_name: str,
    best_val_loss: float,
    config: TrainConfig,
    is_best: bool,
    is_stage_best: bool,
    extra_names: Optional[Sequence[str]] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_model = unwrap_model(model)
    checkpoint = {
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "stage_name": stage_name,
        "best_val_loss": best_val_loss,
        "config": asdict(config),
        "runtime_config_effective": asdict(config.runtime),
        "loss_config_effective": asdict(config.loss),
        "config_effective": asdict(config),
    }
    stage_suffix = _stage_filename_suffix(stage_name)
    latest_path = output_dir / "latest.pt"
    stage_latest_path = output_dir / f"latest_{stage_suffix}.pt"
    torch.save(checkpoint, latest_path)
    torch.save(checkpoint, stage_latest_path)
    if is_best:
        torch.save(checkpoint, output_dir / "best.pt")
    if is_stage_best:
        torch.save(checkpoint, output_dir / f"best_{stage_suffix}.pt")
    for name in extra_names or ():
        torch.save(checkpoint, output_dir / name)


def attach_stage_config(dataloader: torch.utils.data.DataLoader, stage_config) -> None:
    setattr(dataloader, "stage_config", stage_config)


def run_debug_eval_one_batch(
    config: TrainConfig,
    device: torch.device,
    *,
    gpu_ids: Optional[List[int]] = None,
    stage_name: Optional[str] = None,
    split: str = "val",
    batch_index: int = 0,
    resume_from: Optional[str] = None,
) -> Dict[str, Any]:
    set_global_seed(config.runtime.seed)
    base_model = UniVecEDL(**_model_evidential_kwargs(config)).to(device)

    if resume_from is not None:
        checkpoint_path = Path(resume_from)
        if not checkpoint_path.exists():
            raise ValueError(f"Resume checkpoint not found: {checkpoint_path}")
        resume_checkpoint = load_training_checkpoint(checkpoint_path, device)
        state_dict = _drop_obsolete_model_keys(_strip_prefix(_extract_state_dict(resume_checkpoint), "module."))
        state_dict = _drop_deterministic_uncertainty_head_for_niw_warmstart(
            state_dict,
            checkpoint=resume_checkpoint,
            target_uses_niw=_runtime_niw_enabled(config.runtime.use_niw, config.runtime.evidential_mode),
        )
        missing, unexpected, skipped = _load_model_state_with_compat(base_model, state_dict)
        if missing or unexpected:
            raise RuntimeError(
                "Resume checkpoint does not match UniVecEDL.\n"
                f"Missing keys: {sorted(missing)}\n"
                f"Unexpected keys: {sorted(unexpected)}"
            )
        if skipped:
            print(f"[debug] skipped_incompatible_model_keys={sorted(skipped)}")
        print(f"[debug] loaded_checkpoint={checkpoint_path}")

    original_gpu_ids = gpu_ids or []
    gpu_ids = apply_single_gpu_debug(original_gpu_ids, config.runtime.single_gpu_debug)
    if config.runtime.single_gpu_debug and len(original_gpu_ids) > 1:
        print(f"[debug] single_gpu_debug enabled: requested_gpus={original_gpu_ids} using_gpu={gpu_ids[0]}")
    if device.type == "cuda" and len(gpu_ids) > 1:
        model: nn.Module = nn.DataParallel(base_model, device_ids=gpu_ids, output_device=gpu_ids[0])
        print(f"[debug] DataParallel enabled on cuda devices={gpu_ids}")
    else:
        model = base_model
        print(f"[debug] model_device={device}")
    norm_counts = summarize_norm_layers(model)
    print(
        f"[debug] norm_layers={format_norm_layer_summary(norm_counts)} "
        f"freeze_bn={config.runtime.freeze_bn}"
    )

    if stage_name is None:
        stage = config.stages[0]
    else:
        stage = config.stages[_find_stage_index(config, stage_name)]
    stage_loss_config = _build_stage_loss_config(config.loss, stage)
    stage_use_niw = _stage_uses_niw_outputs(config, stage_loss_config)
    train_loader, val_loader = build_stage_dataloaders(stage)
    attach_stage_config(train_loader, stage)
    if val_loader is not None:
        attach_stage_config(val_loader, stage)

    normalized_split = split.lower()
    if normalized_split == "train":
        dataloader = train_loader
    elif normalized_split == "val":
        dataloader = val_loader
    else:
        raise ValueError(f"Unsupported debug split '{split}'. Expected 'train' or 'val'.")
    if dataloader is None:
        raise ValueError(f"Requested debug split '{split}' is unavailable for stage '{stage.name}'.")

    print(
        f"[debug] debug_eval_one_batch stage={stage.name} split={normalized_split} "
        f"batch_index={batch_index} use_amp={config.runtime.use_amp} "
        f"use_niw={stage_use_niw} freeze_bn={config.runtime.freeze_bn} "
        f"single_gpu_debug={config.runtime.single_gpu_debug}"
    )
    return debug_eval_one_batch(
        model=model,
        dataloader=dataloader,
        device=device,
        use_amp=config.runtime.use_amp,
        use_niw=stage_use_niw,
        freeze_bn=config.runtime.freeze_bn,
        max_flow=config.runtime.max_flow,
        batch_index=batch_index,
    )


def run_training(
    config: TrainConfig,
    device: torch.device,
    gpu_ids: Optional[List[int]] = None,
    max_train_steps: Optional[int] = None,
    max_val_steps: Optional[int] = None,
    override_output_dir: Optional[str] = None,
    resume_from: Optional[str] = None,
    start_stage: Optional[str] = None,
) -> Dict[str, Any]:
    set_global_seed(config.runtime.seed)
    output_dir = Path(override_output_dir or config.runtime.output_dir) / config.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = output_dir / "debug_nonfinite"
    anomaly_dir = output_dir / "debug_anomalies"
    verbose_debug_log_path: Optional[Path] = None
    if config.runtime.verbose_debug_log:
        if config.runtime.verbose_debug_log_file:
            candidate = Path(config.runtime.verbose_debug_log_file)
            verbose_debug_log_path = candidate if candidate.is_absolute() else output_dir / candidate
        else:
            verbose_debug_log_path = _default_verbose_debug_log_path(output_dir)
    _configure_verbose_debug_log(verbose_debug_log_path)
    max_train_steps = max_train_steps if max_train_steps is not None else config.runtime.debug_max_steps
    max_val_steps = max_val_steps if max_val_steps is not None else config.runtime.debug_max_steps
    base_model = UniVecEDL(**_model_evidential_kwargs(config)).to(device)
    resume_checkpoint: Optional[Dict[str, Any]] = None
    resume_stage_index = 0
    resume_epoch_in_stage = 0
    resume_mode: Optional[str] = None
    best_val_loss = float("inf")
    global_epoch = 0

    if resume_from is not None:
        checkpoint_path = Path(resume_from)
        if not checkpoint_path.exists():
            raise ValueError(f"Resume checkpoint not found: {checkpoint_path}")
        resume_checkpoint = load_training_checkpoint(checkpoint_path, device)
        state_dict = _drop_obsolete_model_keys(_strip_prefix(_extract_state_dict(resume_checkpoint), "module."))
        state_dict = _drop_deterministic_uncertainty_head_for_niw_warmstart(
            state_dict,
            checkpoint=resume_checkpoint,
            target_uses_niw=_runtime_niw_enabled(config.runtime.use_niw, config.runtime.evidential_mode),
        )
        missing, unexpected, skipped = _load_model_state_with_compat(base_model, state_dict)
        if missing or unexpected:
            raise RuntimeError(
                "Resume checkpoint does not match UniVecEDL.\n"
                f"Missing keys: {sorted(missing)}\n"
                f"Unexpected keys: {sorted(unexpected)}"
            )
        if skipped:
            print(f"[runtime] skipped_incompatible_model_keys={sorted(skipped)}")
        checkpoint_epoch = int(resume_checkpoint.get("epoch", 0) or 0)
        checkpoint_stage_name = resume_checkpoint.get("stage_name")
        if checkpoint_stage_name is not None and not isinstance(checkpoint_stage_name, str):
            checkpoint_stage_name = str(checkpoint_stage_name)
        resume_stage_index, resume_epoch_in_stage = _infer_resume_position(
            config=config,
            checkpoint_epoch=checkpoint_epoch,
            checkpoint_stage_name=checkpoint_stage_name,
            requested_start_stage=start_stage,
        )
        resume_mode = _determine_resume_mode(
            config=config,
            resume_stage_index=resume_stage_index,
            resume_epoch_in_stage=resume_epoch_in_stage,
            checkpoint_stage_name=checkpoint_stage_name,
        )
        forced_deterministic_to_niw_warmstart = (
            _runtime_niw_enabled(config.runtime.use_niw, config.runtime.evidential_mode)
            and not _checkpoint_uses_niw(resume_checkpoint)
        )
        if forced_deterministic_to_niw_warmstart:
            resume_epoch_in_stage = 0
            resume_mode = "cross_stage_model_only"
            print(
                "[runtime] deterministic_to_niw_warmstart=True forcing_model_only=True "
                "restore_optimizer=False restore_scheduler=False restore_scaler=False"
            )
        best_val_loss = float(resume_checkpoint.get("best_val_loss", float("inf")))
        global_epoch = checkpoint_epoch
        if forced_deterministic_to_niw_warmstart:
            global_epoch = _stage_epoch_bounds(config)[resume_stage_index][0] - 1
            best_val_loss = float("inf")
            print(
                "[runtime] deterministic_to_niw_warmstart=True reset_global_epoch_to_stage_start=True "
                "reset_best_val_loss=True"
            )
        print(
            f"[runtime] resumed_from={checkpoint_path} checkpoint_epoch={checkpoint_epoch} "
            f"checkpoint_stage={checkpoint_stage_name} start_stage={config.stages[resume_stage_index].name} "
            f"start_epoch_in_stage={resume_epoch_in_stage + 1}"
        )
        print(
            f"[runtime] resume_mode={resume_mode} "
            f"restore_model_only={resume_mode == 'cross_stage_model_only'} "
            f"restore_optimizer={resume_mode == 'same_stage_full_state'} "
            f"restore_scheduler={resume_mode == 'same_stage_full_state'} "
            f"restore_scaler={resume_mode == 'same_stage_full_state'}"
        )

    if config.runtime.freeze_backbone:
        _freeze_for_uncertainty_refinement(base_model, freeze_mean=config.runtime.freeze_mean)
        config.runtime.freeze_bn = True
        if config.runtime.freeze_mean:
            config.runtime.detach_mean_for_niw = True
        print(
            "[runtime] freeze_backbone=True: uncertainty_refinement=True "
            f"freeze_mean={config.runtime.freeze_mean} trainable_prefixes=final_niw_head/final_mvder_head/final_gaussian_head,risk_projector freeze_bn=True"
        )
    elif config.runtime.risk_projector_head_only:
        _freeze_for_risk_projector_head_only(base_model)
        config.runtime.freeze_bn = True
        print(
            "[runtime] risk_projector_head_only=True: frozen_model_parameters=True "
            "trainable_prefix=risk_projector. freeze_bn=True"
        )

    original_gpu_ids = gpu_ids or []
    gpu_ids = apply_single_gpu_debug(original_gpu_ids, config.runtime.single_gpu_debug)
    if config.runtime.single_gpu_debug and len(original_gpu_ids) > 1:
        print(f"[runtime] single_gpu_debug enabled: requested_gpus={original_gpu_ids} using_gpu={gpu_ids[0]}")
    if device.type == "cuda" and len(gpu_ids) > 1:
        model: nn.Module = nn.DataParallel(base_model, device_ids=gpu_ids, output_device=gpu_ids[0])
        print(f"[runtime] DataParallel enabled on cuda devices={gpu_ids}")
    else:
        model = base_model
        if device.type == "cuda":
            print(f"[runtime] single-device training on cuda device={device}")
        else:
            print(f"[runtime] training on device={device}")
    norm_counts = summarize_norm_layers(model)
    print(f"[runtime] norm_layers={format_norm_layer_summary(norm_counts)}")
    if config.runtime.freeze_bn:
        batchnorm_count = sum(count for name, count in norm_counts.items() if "BatchNorm" in name)
        print(
            f"[runtime] freeze_bn enabled: frozen_batchnorm_layers={batchnorm_count} "
            "running_stats_fixed=True affine_params_trainable=True"
        )
    scaler = create_grad_scaler(device, config.runtime.use_amp, init_scale=config.runtime.amp_init_scale)
    if resume_checkpoint is not None and resume_mode == "same_stage_full_state":
        scaler_state = resume_checkpoint.get("scaler")
        if isinstance(scaler_state, Mapping):
            try:
                scaler.load_state_dict(scaler_state)
            except (ValueError, RuntimeError) as exc:
                print(f"[runtime] skipped_scaler_state_restore reason={exc}")
    print(
        f"[runtime] debug_settings use_amp={config.runtime.use_amp} "
        f"amp_init_scale={config.runtime.amp_init_scale:.1f} use_niw={config.runtime.use_niw} "
        f"use_sef={config.runtime.use_sef} "
        f"use_sef_iso={config.runtime.use_sef_iso} "
        f"sef_grad_mode={config.runtime.sef_grad_mode} "
        f"evidential_mode={config.runtime.evidential_mode} "
        f"gaussian_use_base_mean={config.runtime.gaussian_use_base_mean} "
        f"gaussian_use_niw_mean={config.runtime.gaussian_use_niw_mean} "
        f"use_risk_projector={config.runtime.use_risk_projector} "
        f"risk_projector_features={config.runtime.risk_projector_features} "
        f"risk_projector_head_only={config.runtime.risk_projector_head_only} "
        f"detach_mean_for_niw={config.runtime.detach_mean_for_niw} "
        f"freeze_backbone={config.runtime.freeze_backbone} "
        f"freeze_mean={config.runtime.freeze_mean} "
        f"niw_r={config.runtime.niw_r:.4f} niw_eps={config.runtime.niw_eps:.1e} "
        f"niw_nu_min={config.runtime.niw_nu_min:.4f} niw_nu_max={config.runtime.niw_nu_max} "
        f"freeze_bn={config.runtime.freeze_bn} amp_fp32_feature_prep={config.runtime.amp_fp32_feature_prep} "
        f"single_gpu_debug={config.runtime.single_gpu_debug} debug_max_steps={config.runtime.debug_max_steps} "
        f"debug_max_epochs={config.runtime.debug_max_epochs} "
        f"debug_batch_size={config.runtime.debug_batch_size} "
        f"debug_stop_after_stage={config.runtime.debug_stop_after_stage} "
        f"max_flow={config.runtime.max_flow} skip_low_valid_batch={config.runtime.skip_low_valid_batch} "
        f"stage_start_lr_scale={config.runtime.stage_start_lr_scale:.3f} "
        f"stage_safety_warmup={config.runtime.stage_safety_warmup} "
        f"stage_safety_warmup_steps={config.runtime.stage_safety_warmup_steps} "
        f"stage_safety_warmup_grad_clip_scale={config.runtime.stage_safety_warmup_grad_clip_scale:.3f} "
        f"max_anomaly_saves={config.runtime.max_anomaly_saves} "
        f"verbose_debug_log={str(verbose_debug_log_path) if verbose_debug_log_path is not None else None}"
    )
    trainable_param_count = _count_trainable_parameters(model)
    evidential_head_param_count = sum(
        _count_named_trainable_parameters(model, prefix)
        for prefix in ("final_niw_head.", "final_mvder_head.", "final_nig_head.", "final_gaussian_head.")
    )
    risk_projector_param_count = _count_named_trainable_parameters(model, "risk_projector.")
    print(
        f"[runtime] trainable_parameters={trainable_param_count} "
        f"evidential_head_trainable_parameters={evidential_head_param_count} "
        f"risk_projector_trainable_parameters={risk_projector_param_count} "
        f"detach_mean_for_niw={config.runtime.detach_mean_for_niw}"
    )
    if config.runtime.detach_mean_for_niw:
        print(
            "[runtime] detached_mean_for_niw=True: deterministic mean loss updates mean path; "
            "NIW NLL receives detached mean and only backpropagates through evidence channels."
        )

    history_path = output_dir / "history.json"
    if resume_checkpoint is not None and history_path.exists():
        history = json.loads(history_path.read_text())
        history["config"] = asdict(config)
        history["resumed_from"] = str(Path(resume_from).resolve())
    else:
        history = {"config": asdict(config), "stages": []}
        if resume_checkpoint is not None:
            history["resumed_from"] = str(Path(resume_from).resolve())
    anomaly_save_state: Dict[str, int] = {"saved": 0}

    try:
        for stage_index, stage in enumerate(config.stages):
            if stage_index < resume_stage_index:
                continue
            train_loader, val_loader = build_stage_dataloaders(stage)
            attach_stage_config(train_loader, stage)
            if val_loader is not None:
                attach_stage_config(val_loader, stage)
            stage_loss_config = _build_stage_loss_config(config.loss, stage)
            stage_use_niw = _stage_uses_niw_outputs(config, stage_loss_config)
            stage_use_sef = _runtime_sef_enabled(config.runtime.use_sef, stage_use_niw) and _resolved_sef_weight(stage_loss_config) > 0.0
            stage_use_sef_iso = (
                _runtime_sef_iso_enabled(config.runtime.use_sef_iso, stage_use_niw)
                and _resolved_sef_iso_weight(stage_loss_config) > 0.0
            )
            criterion = MultiScaleEvidentialLoss(
                decay=stage_loss_config.decay,
                final_mean_weight=stage_loss_config.final_mean_weight,
                final_niw_weight=_resolved_final_niw_weight(stage_loss_config),
                charbonnier_eps=stage_loss_config.charbonnier_eps,
                niw_warmup_ratio=stage_loss_config.niw_warmup_ratio,
                niw_warmup_steps=stage_loss_config.niw_loss_warmup_steps,
                niw_r=config.runtime.niw_r,
                niw_eps=config.runtime.niw_eps,
                niw_nu_max=config.runtime.niw_nu_max,
                niw_nu_min=config.runtime.niw_nu_min,
                niw_scale_prior_weight=stage_loss_config.niw_scale_prior_weight,
                niw_scale_prior_tau=stage_loss_config.niw_scale_prior_tau,
                use_sef=stage_use_sef,
                sef_weight=_resolved_sef_weight(stage_loss_config),
                sef_warmup_steps=stage_loss_config.sef_warmup_steps,
                sef_sigma_image=stage_loss_config.sef_sigma_image,
                sef_sigma_vector=stage_loss_config.sef_sigma_vector,
                sef_eps=stage_loss_config.sef_eps,
                sef_use_total_only=stage_loss_config.sef_use_total_only,
                sef_detach_weights=stage_loss_config.sef_detach_weights,
                use_sef_iso=stage_use_sef_iso,
                sef_iso_weight=_resolved_sef_iso_weight(stage_loss_config),
                sef_iso_warmup_steps=stage_loss_config.sef_iso_warmup_steps,
                sef_iso_delta=stage_loss_config.sef_iso_delta,
                sef_iso_sigma_error=stage_loss_config.sef_iso_sigma_error,
                sef_iso_sigma_boundary=stage_loss_config.sef_iso_sigma_boundary,
                sef_grad_mode=config.runtime.sef_grad_mode,
                detach_mean_for_niw=config.runtime.detach_mean_for_niw,
                optical_flow_uncertainty_weight=stage_loss_config.optical_flow_uncertainty_weight,
                ltem_uncertainty_weight=stage_loss_config.ltem_uncertainty_weight,
                use_risk_projector=config.runtime.use_risk_projector,
                risk_projector_loss_weight=stage_loss_config.risk_projector_loss_weight,
                risk_projector_warmup_steps=stage_loss_config.risk_projector_warmup_steps,
                risk_projector_pairs=stage_loss_config.risk_projector_pairs,
                risk_projector_margin=stage_loss_config.risk_projector_margin,
                risk_projector_tau=stage_loss_config.risk_projector_tau,
                enable_tail_stable_reg=stage_loss_config.enable_tail_stable_reg,
                tail_reg_weight=stage_loss_config.tail_reg_weight,
                tail_nu_excess_margin=stage_loss_config.tail_nu_excess_margin,
                tail_temperature=stage_loss_config.tail_temperature,
                enable_risk_alignment=stage_loss_config.enable_risk_alignment,
                risk_align_score=stage_loss_config.risk_align_score,
                risk_rank_weight=stage_loss_config.risk_rank_weight,
                rank_temperature=stage_loss_config.rank_temperature,
                risk_sample_pixels=stage_loss_config.risk_sample_pixels,
                detach_mean_for_rank=stage_loss_config.detach_mean_for_rank,
            ).to(device)
            optimizer = create_optimizer(model, config, stage)
            scheduler, scheduler_step_per_batch = create_scheduler(optimizer, config, stage)
            total_stage_steps = stage.epochs * stage.steps_per_epoch if stage.steps_per_epoch is not None else None
            stage_resume_epoch = resume_epoch_in_stage if stage_index == resume_stage_index else 0
            stage_safety_warmup_enabled = (
                config.runtime.stage_safety_warmup
                and config.runtime.stage_safety_warmup_steps > 0
                and stage_resume_epoch == 0
            )
            if (
                resume_checkpoint is not None
                and resume_mode == "same_stage_full_state"
                and stage_index == resume_stage_index
                and resume_checkpoint.get("stage_name") == stage.name
                and stage_resume_epoch > 0
            ):
                optimizer_state = resume_checkpoint.get("optimizer")
                if isinstance(optimizer_state, Mapping):
                    try:
                        optimizer.load_state_dict(optimizer_state)
                    except ValueError as exc:
                        print(f"[runtime] skipped_optimizer_state_restore stage={stage.name} reason={exc}")
                scheduler_state = resume_checkpoint.get("scheduler")
                if scheduler is not None and isinstance(scheduler_state, Mapping):
                    try:
                        scheduler.load_state_dict(scheduler_state)
                    except ValueError as exc:
                        print(f"[runtime] skipped_scheduler_state_restore stage={stage.name} reason={exc}")
            elif stage_safety_warmup_enabled and config.runtime.use_amp:
                scaler = create_grad_scaler(device, config.runtime.use_amp, init_scale=config.runtime.amp_init_scale)
                print(
                    f"[runtime] reset_scaler_for_stage_warmup stage={stage.name} "
                    f"init_scale={config.runtime.amp_init_scale:.1f}"
                )
            stage_max_lr = stage.lr if stage.lr is not None else config.optimizer.lr
            print(
                f"[stage] name={stage.name} task={stage.task_type} epochs={stage.epochs} "
                f"batch_size={stage.batch_size} max_lr={stage_max_lr:.6e} "
                f"lr_groups={_format_lr_groups(optimizer)} encoder_lr_scale={stage.encoder_lr_scale:.3f} "
                f"grad_clip_norm={(stage.grad_clip_norm if stage.grad_clip_norm is not None else config.optimizer.grad_clip_norm):.3f} "
                f"use_niw={stage_use_niw} "
                f"use_sef={stage_use_sef} "
                f"use_sef_iso={stage_use_sef_iso} "
                f"sef_grad_mode={config.runtime.sef_grad_mode} "
                f"evidential_mode={config.runtime.evidential_mode} "
                f"detach_mean_for_niw={config.runtime.detach_mean_for_niw} "
                f"final_niw_weight={_resolved_final_niw_weight(stage_loss_config):.4e} "
                f"niw_warmup_ratio={stage_loss_config.niw_warmup_ratio:.3f} "
                f"niw_warmup_steps={stage_loss_config.niw_loss_warmup_steps} "
                f"sef_weight={_resolved_sef_weight(stage_loss_config):.4e} "
                f"sef_warmup_steps={stage_loss_config.sef_warmup_steps} "
                f"sef_sigma_image={stage_loss_config.sef_sigma_image:.3f} "
                f"sef_sigma_vector={stage_loss_config.sef_sigma_vector:.3f} "
                f"sef_eps={stage_loss_config.sef_eps:.1e} "
                f"sef_detach_weights={stage_loss_config.sef_detach_weights} "
                f"sef_iso_weight={_resolved_sef_iso_weight(stage_loss_config):.4e} "
                f"sef_iso_warmup_steps={stage_loss_config.sef_iso_warmup_steps} "
                f"sef_iso_delta={stage_loss_config.sef_iso_delta:.3f} "
                f"sef_iso_sigma_error={stage_loss_config.sef_iso_sigma_error:.3f} "
                f"sef_iso_sigma_boundary={stage_loss_config.sef_iso_sigma_boundary:.3f} "
                f"risk_projector_loss_weight={stage_loss_config.risk_projector_loss_weight:.4e} "
                f"risk_projector_warmup_steps={stage_loss_config.risk_projector_warmup_steps} "
                f"risk_projector_pairs={stage_loss_config.risk_projector_pairs} "
                f"risk_projector_margin={stage_loss_config.risk_projector_margin:.4f} "
                f"risk_projector_tau={stage_loss_config.risk_projector_tau:.4f} "
                f"tail_stable={stage_loss_config.enable_tail_stable_reg} "
                f"tail_reg_weight={stage_loss_config.tail_reg_weight:.4e} "
                f"tail_margin={stage_loss_config.tail_nu_excess_margin:.4f} "
                f"tail_temperature={stage_loss_config.tail_temperature:.4f} "
                f"risk_alignment={stage_loss_config.enable_risk_alignment} "
                f"risk_align_score={stage_loss_config.risk_align_score} "
                f"risk_rank_weight={stage_loss_config.risk_rank_weight:.4e} "
                f"rank_temperature={stage_loss_config.rank_temperature:.4f} "
                f"risk_sample_pixels={stage_loss_config.risk_sample_pixels} "
                f"detach_mean_for_rank={stage_loss_config.detach_mean_for_rank} "
                f"scheduler={stage.scheduler_name or config.scheduler.name} total_steps={total_stage_steps} "
                f"safety_warmup={stage_safety_warmup_enabled} "
                f"safety_steps={config.runtime.stage_safety_warmup_steps if stage_safety_warmup_enabled else 0} "
                f"safety_lr_scale={config.runtime.stage_start_lr_scale:.3f} "
                f"safety_grad_clip_scale={config.runtime.stage_safety_warmup_grad_clip_scale:.3f}"
            )
            if stage_safety_warmup_enabled:
                print(
                    f"[stage-safety] stage={stage.name} steps={config.runtime.stage_safety_warmup_steps} "
                    f"lr_scale={config.runtime.stage_start_lr_scale:.3f} "
                    f"grad_clip_scale={config.runtime.stage_safety_warmup_grad_clip_scale:.3f} "
                    f"disable_niw=True reset_scaler={config.runtime.use_amp}"
                )
            _print_stage_mix_summary(train_loader, stage)
            stage_best_val_loss = float("inf")

            stage_debug_epoch_count = 0
            for epoch_in_stage in range(stage_resume_epoch, stage.epochs):
                if (
                    config.runtime.debug_max_epochs is not None
                    and stage_debug_epoch_count >= config.runtime.debug_max_epochs
                ):
                    break
                global_epoch += 1
                stage_step_offset = epoch_in_stage * (stage.steps_per_epoch or 0)
                epoch_train_steps = max_train_steps or stage.steps_per_epoch or len(train_loader)
                train_metrics, optimizer_step_count = train_one_epoch(
                    model=model,
                    criterion=criterion,
                    optimizer=optimizer,
                    dataloader=train_loader,
                    device=device,
                    stage_name=stage.name,
                    epoch_index=global_epoch,
                    log_every=config.runtime.log_every,
                    max_steps=max_train_steps or stage.steps_per_epoch,
                    scaler=scaler,
                    use_amp=config.runtime.use_amp,
                    grad_clip_norm=stage.grad_clip_norm if stage.grad_clip_norm is not None else config.optimizer.grad_clip_norm,
                    scheduler=scheduler,
                    scheduler_step_per_batch=scheduler_step_per_batch,
                    stage_step_offset=stage_step_offset,
                    total_stage_steps=total_stage_steps,
                    debug_dir=debug_dir,
                    anomaly_dir=anomaly_dir,
                    use_niw=stage_use_niw,
                    max_flow=config.runtime.max_flow,
                    skip_low_valid_batch=config.runtime.skip_low_valid_batch,
                    freeze_bn=config.runtime.freeze_bn,
                    amp_fp32_feature_prep=config.runtime.amp_fp32_feature_prep,
                    max_anomaly_saves=config.runtime.max_anomaly_saves,
                    anomaly_save_state=anomaly_save_state,
                    stage_start_lr_scale=config.runtime.stage_start_lr_scale,
                    safety_warmup_steps=config.runtime.stage_safety_warmup_steps if stage_safety_warmup_enabled else 0,
                    safety_warmup_grad_clip_scale=config.runtime.stage_safety_warmup_grad_clip_scale,
                    sef_grad_mode=config.runtime.sef_grad_mode if stage_use_sef_iso else "normal",
                )
                eval_stage_step = stage_step_offset + epoch_train_steps
                eval_niw_weight_scale = criterion.compute_niw_weight_scale(eval_stage_step, total_stage_steps)
                eval_sef_weight_scale = criterion.compute_sef_weight_scale(eval_stage_step)
                eval_sef_iso_weight_scale = criterion.compute_sef_iso_weight_scale(eval_stage_step)
                eval_risk_projector_weight_scale = criterion.compute_risk_projector_weight_scale(eval_stage_step)
                eval_use_niw = stage_use_niw and not _is_stage_safety_warmup_active(
                    eval_stage_step,
                    config.runtime.stage_safety_warmup_steps if stage_safety_warmup_enabled else 0,
                )
                val_metrics = evaluate(
                    model=model,
                    criterion=criterion,
                    dataloader=val_loader,
                    device=device,
                    max_steps=max_val_steps or stage.val_steps,
                    niw_weight_scale=eval_niw_weight_scale,
                    sef_weight_scale=eval_sef_weight_scale,
                    sef_iso_weight_scale=eval_sef_iso_weight_scale,
                    risk_projector_weight_scale=eval_risk_projector_weight_scale,
                    use_niw=eval_use_niw,
                    max_flow=config.runtime.max_flow,
                    sef_grad_mode=config.runtime.sef_grad_mode if stage_use_sef_iso else "normal",
                )
                if scheduler is not None and not scheduler_step_per_batch and optimizer_step_count > 0:
                    scheduler.step()

                record = {
                    "stage": stage.name,
                    "epoch": global_epoch,
                    "train": train_metrics,
                    "val": val_metrics,
                    "lr": optimizer.param_groups[0]["lr"],
                }
                history["stages"].append(record)
                print(
                    f"[epoch] stage={stage.name} epoch={global_epoch} "
                    f"train_loss={train_metrics.get('loss_total', float('nan')):.4f} "
                    f"val_loss={val_metrics.get('loss_total', float('nan')):.4f} "
                    f"val_epe={val_metrics.get('epe', float('nan')):.4f} "
                    f"val_valid_ratio={val_metrics.get('valid_ratio', float('nan')):.4f} "
                    f"val_valid_count={val_metrics.get('valid_count', float('nan')):.1f} "
                    f"amp_overflow={int(train_metrics.get('amp_overflow_count', 0.0))} "
                    f"anomaly_count={int(train_metrics.get('anomaly_count', 0.0))} "
                    f"anomaly_saved={int(train_metrics.get('anomaly_saved_count', 0.0))} "
                    f"anomaly_epe_loss={int(train_metrics.get('anomaly_epe_loss_count', 0.0))} "
                    f"anomaly_hard_things={int(train_metrics.get('anomaly_hard_things_count', 0.0))} "
                    f"anomaly_hard_things_ratio={train_metrics.get('anomaly_hard_things_ratio', float('nan')):.4f} "
                    f"anomaly_grad_only={int(train_metrics.get('anomaly_grad_only_count', 0.0))}"
                )

                current_val_loss = val_metrics.get("loss_total", train_metrics.get("loss_total", float("inf")))
                is_best = current_val_loss < best_val_loss
                if is_best:
                    best_val_loss = current_val_loss
                is_stage_best = current_val_loss < stage_best_val_loss
                if is_stage_best:
                    stage_best_val_loss = current_val_loss
                stage_step_checkpoints = set(config.runtime.checkpoint_stage_steps or [])
                extra_checkpoint_names: List[str] = []
                if eval_stage_step in stage_step_checkpoints:
                    stage_suffix = _stage_filename_suffix(stage.name)
                    extra_checkpoint_names.append(f"checkpoint_{stage_suffix}_step{eval_stage_step}.pt")
                if config.runtime.checkpoint_every_stage or is_best or is_stage_best or extra_checkpoint_names:
                    save_checkpoint(
                        output_dir=output_dir,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=global_epoch,
                        stage_name=stage.name,
                        best_val_loss=best_val_loss,
                        config=config,
                        is_best=is_best,
                        is_stage_best=is_stage_best,
                        extra_names=extra_checkpoint_names,
                    )
                stage_debug_epoch_count += 1
            if config.runtime.debug_stop_after_stage == stage.name:
                break

        history_path.write_text(json.dumps(history, indent=2))
        return history
    finally:
        _close_verbose_debug_log()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train EviField.")
    parser.add_argument("--config", default="optical_flow", help="Built-in config name.")
    parser.add_argument("--device", default=None, help="Torch device, e.g. cpu or cuda.")
    parser.add_argument(
        "--gpu-ids",
        default=None,
        help="Comma-separated CUDA device ids for DataParallel, e.g. 0,1. Ignored on cpu.",
    )
    parser.add_argument("--output-dir", default=None, help="Optional override for runtime.output_dir.")
    parser.add_argument("--experiment-name", default=None, help="Optional override for config.experiment_name.")
    parser.add_argument("--resume-from", default=None, help="Optional checkpoint path to resume model weights/state from.")
    parser.add_argument("--start-stage", default=None, help="Optional stage name to start from when resuming.")
    parser.add_argument("--max-train-steps", type=int, default=None, help="Cap train steps per epoch for debugging.")
    parser.add_argument("--max-val-steps", type=int, default=None, help="Cap eval steps per epoch for debugging.")
    parser.add_argument("--log-every", type=int, default=None, help="Override training log interval in batches.")
    parser.add_argument("--debug-max-epochs", type=int, default=None, help="Cap epochs per stage for debugging.")
    parser.add_argument(
        "--checkpoint-stage-steps",
        default=None,
        help="Comma-separated stage steps that should be saved as checkpoint_<stage>_step<N>.pt.",
    )
    parser.add_argument(
        "--debug-batch-size",
        type=int,
        default=None,
        help="Override stage batch size for resource-limited debug/ablation runs.",
    )
    parser.add_argument(
        "--debug-stop-after-stage",
        default=None,
        help="Stop training after this stage completes its selected epochs. Useful for one-stage debug runs.",
    )
    parser.add_argument(
        "--use-amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override mixed-precision autocast usage.",
    )
    parser.add_argument(
        "--amp-init-scale",
        type=float,
        default=None,
        help="Optional override for GradScaler initial scale.",
    )
    parser.add_argument(
        "--amp-fp32-feature-prep",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run encoder/fusion feature preparation outside autocast while keeping AMP/GradScaler enabled.",
    )
    parser.add_argument(
        "--use-niw",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable NIW loss contribution for debugging.",
    )
    parser.add_argument(
        "--use-risk-projector",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable the covariance risk projector head for NIW/MvDER outputs.",
    )
    parser.add_argument(
        "--risk-projector-features",
        choices=[
            "covariance",
            "no_coupling",
            "strict_no_coupling",
            "evidence_only",
            "evidence_trace",
            "monotonic_evidence",
        ],
        default=None,
        help="Feature family used by the risk projector.",
    )
    parser.add_argument(
        "--crp-feature-set",
        choices=[
            "covariance",
            "no_coupling",
            "strict_no_coupling",
            "evidence_only",
            "evidence_trace",
            "monotonic_evidence",
        ],
        default=None,
        help="Alias for --risk-projector-features.",
    )
    parser.add_argument(
        "--risk-projector-head-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Freeze the existing model and train only the risk projector head.",
    )
    parser.add_argument(
        "--enable-tail-stable-reg",
        action="store_true",
        help="Enable the NIW nu-excess tail-stability regularizer.",
    )
    parser.add_argument("--tail-reg-weight", type=float, default=None, help="Weight for the NIW tail-stability regularizer.")
    parser.add_argument(
        "--tail-nu-excess-margin",
        type=float,
        default=None,
        help="Target margin for rho = nu - d - 1 in the tail-stability regularizer.",
    )
    parser.add_argument("--tail-temperature", type=float, default=None, help="Temperature for the NIW tail-stability regularizer.")
    parser.add_argument(
        "--enable-risk-alignment",
        action="store_true",
        help="Enable pairwise ranking regularization for an analytic or learned risk readout.",
    )
    parser.add_argument(
        "--risk-align-score",
        choices=["analytic_evidence", "evidence_trace", "trace", "crp", "risk_score_crp"],
        default=None,
        help="Risk score used by the risk-alignment ranking regularizer.",
    )
    parser.add_argument("--risk-rank-weight", type=float, default=None, help="Weight for risk-alignment ranking loss.")
    parser.add_argument("--rank-temperature", type=float, default=None, help="Temperature for risk-alignment ranking loss.")
    parser.add_argument("--risk-sample-pixels", type=int, default=None, help="Maximum valid pixels sampled per batch for risk alignment.")
    parser.add_argument(
        "--detach-mean-for-rank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Detach prediction when building residual targets for risk-alignment ranking.",
    )
    parser.add_argument(
        "--freeze-backbone",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Freeze the main prediction network and refine only uncertainty/readout parameters.",
    )
    parser.add_argument(
        "--freeze-mean",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="During uncertainty refinement, keep NIW mean output channels fixed by zeroing their gradients.",
    )
    parser.add_argument(
        "--use-sef",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable SEF-light uncertainty regularization.",
    )
    parser.add_argument(
        "--use-sef-iso",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable SEF-v2 isolated uncertainty spike suppression.",
    )
    parser.add_argument(
        "--sef-grad-mode",
        choices=["normal", "head_only"],
        default=None,
        help="SEF gradient routing. head_only recomputes NIW from detached features for SEF-v2.",
    )
    parser.add_argument(
        "--evidential-mode",
        choices=["none", "nig", "niw", "mvder", "gaussian"],
        default=None,
        help="Select evidential output mode. mvder uses a direct dense multivariate DER/NIW head with independent nu; gaussian uses a full-covariance Gaussian head.",
    )
    parser.add_argument(
        "--flow-support-aggregation",
        choices=["warp", "nonwarp"],
        default=None,
        help="Support-feature aggregation for optical flow. Use nonwarp for Dense-MvDER-Direct-no-task-path ablations.",
    )
    parser.add_argument(
        "--gaussian-use-base-mean",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="For full-covariance Gaussian mode, keep the deterministic decoder field as the predictive mean and train only the covariance readout.",
    )
    parser.add_argument(
        "--gaussian-use-niw-mean",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="For full-covariance Gaussian mode, keep the frozen NIW predictive mean from the warm-start checkpoint and train only the covariance readout.",
    )
    parser.add_argument(
        "--detach-mean-for-niw",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Detach NIW mean channels for the NIW NLL while leaving deterministic mean loss fully trainable.",
    )
    parser.add_argument("--niw-r", type=float, default=None, help="NIW scalar tying nu = r * kappa.")
    parser.add_argument("--niw-eps", type=float, default=None, help="Numerical epsilon used in NIW unpacking.")
    parser.add_argument("--niw-nu-max", type=float, default=None, help="Optional clamp on NIW nu.")
    parser.add_argument("--niw-nu-min", type=float, default=None, help="Lower bound for NIW nu. Must be > 3.")
    parser.add_argument("--seed", type=int, default=None, help="Override runtime random seed.")
    parser.add_argument(
        "--freeze-bn",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep BatchNorm layers in eval mode during training while leaving affine parameters trainable.",
    )
    parser.add_argument(
        "--things-replay-ramp-stage",
        default="S+Mix",
        help="Stage whose FlyingThings3D replay source should receive the optional mixture-weight ramp.",
    )
    parser.add_argument(
        "--things-replay-source-name",
        default="FlyingThings3D",
        help="Dataset source name targeted by the optional replay mixture-weight ramp.",
    )
    parser.add_argument(
        "--things-replay-ramp-start-scale",
        type=float,
        default=None,
        help="Initial scale applied to the targeted replay source mixture weight. When set without steps, defaults to a 5000-step ramp.",
    )
    parser.add_argument(
        "--things-replay-ramp-steps",
        type=int,
        default=None,
        help="Number of stage steps used to linearly ramp the targeted replay source back to its configured mixture weight.",
    )
    parser.add_argument(
        "--single-gpu-debug",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force single-GPU execution even when multiple gpu ids are provided.",
    )
    parser.add_argument(
        "--debug-max-steps",
        type=int,
        default=None,
        help="Override both train/val step caps with a single debug-friendly value.",
    )
    parser.add_argument(
        "--max-flow",
        type=float,
        default=None,
        help="Debug/runtime max flow threshold placeholder for later loss masking.",
    )
    parser.add_argument(
        "--skip-low-valid-batch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Debug/runtime switch placeholder for later low-valid-ratio batch skipping.",
    )
    parser.add_argument(
        "--stage-start-lr-scale",
        type=float,
        default=None,
        help="Debug/runtime stage-start LR scaling factor placeholder for later safety warmup.",
    )
    parser.add_argument(
        "--stage-safety-warmup",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable a conservative safety warmup for the first steps of a newly started stage.",
    )
    parser.add_argument(
        "--stage-safety-warmup-steps",
        type=int,
        default=None,
        help="Number of stage steps covered by the optional safety warmup.",
    )
    parser.add_argument(
        "--stage-safety-warmup-grad-clip-scale",
        type=float,
        default=None,
        help="Multiplier applied to grad_clip_norm during optional stage safety warmup.",
    )
    parser.add_argument(
        "--verbose-debug-log",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write verbose debug lines (mix-batch/mix-sample/anomaly details) to a dedicated log file.",
    )
    parser.add_argument(
        "--verbose-debug-log-file",
        default=None,
        help="Optional path for the dedicated verbose debug log file. Relative paths are resolved inside the experiment output directory and the file is overwritten on each run.",
    )
    parser.add_argument(
        "--max-anomaly-saves",
        type=int,
        default=None,
        help="Cap hard anomaly batch artifact saves for a run. Grad-norm-only anomalies are counted only.",
    )
    parser.add_argument(
        "--debug-eval-one-batch",
        action="store_true",
        help="Run one batch through both train-mode and eval-mode forward paths, print tensor stats, then exit.",
    )
    parser.add_argument(
        "--debug-stage",
        default=None,
        help="Stage name used with --debug-eval-one-batch. Defaults to the first stage in the config.",
    )
    parser.add_argument(
        "--debug-split",
        choices=["train", "val"],
        default="val",
        help="Dataset split used with --debug-eval-one-batch.",
    )
    parser.add_argument(
        "--debug-batch-index",
        type=int,
        default=0,
        help="Batch index used with --debug-eval-one-batch.",
    )
    parser.add_argument("--loss-decay", type=float, default=None, help="Optional override for multi-scale loss decay.")
    parser.add_argument(
        "--final-mean-weight",
        type=float,
        default=None,
        help="Optional override for the final full-resolution regression weight.",
    )
    parser.add_argument(
        "--final-niw-weight",
        type=float,
        default=None,
        help="Optional override for the final-scale NIW Student-t loss weight.",
    )
    parser.add_argument(
        "--charbonnier-eps",
        type=float,
        default=None,
        help="Optional override for the Charbonnier epsilon used in vector regression.",
    )
    parser.add_argument(
        "--niw-warmup-ratio",
        type=float,
        default=None,
        help="Optional override for the fraction of stage steps used to warm up the NIW loss weight.",
    )
    parser.add_argument(
        "--niw-loss-weight",
        type=float,
        default=None,
        help="Optional alias for the NIW Student-t loss weight used by the staged 2D NIW path.",
    )
    parser.add_argument(
        "--niw-loss-warmup-steps",
        type=int,
        default=None,
        help="Optional explicit NIW loss warmup length in steps.",
    )
    parser.add_argument(
        "--niw-scale-prior-weight",
        type=float,
        default=None,
        help="Optional weak Cholesky diagonal log-scale prior weight for NIW runs.",
    )
    parser.add_argument(
        "--niw-scale-prior-tau",
        type=float,
        default=None,
        help="Optional log-scale threshold for the weak NIW Cholesky diagonal prior.",
    )
    parser.add_argument("--sef-weight", type=float, default=None, help="Optional override for the SEF-light loss weight.")
    parser.add_argument("--sef-warmup-steps", type=int, default=None, help="Optional explicit SEF warmup length in steps.")
    parser.add_argument("--sef-sigma-image", type=float, default=None, help="Image-domain sigma for SEF edge-aware weights.")
    parser.add_argument("--sef-sigma-vector", type=float, default=None, help="Vector-domain sigma for SEF edge-aware weights.")
    parser.add_argument("--sef-eps", type=float, default=None, help="Numerical epsilon for SEF-light Charbonnier/log terms.")
    parser.add_argument(
        "--sef-detach-weights",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Detach SEF edge weights and features used to build them.",
    )
    parser.add_argument("--sef-iso-weight", type=float, default=None, help="Optional override for SEF-v2 isolated spike loss weight.")
    parser.add_argument("--sef-iso-warmup-steps", type=int, default=None, help="Optional explicit SEF-v2 warmup length in steps.")
    parser.add_argument("--sef-iso-delta", type=float, default=None, help="Allowed log-U excess before SEF-v2 penalizes a spike.")
    parser.add_argument("--sef-iso-sigma-error", type=float, default=None, help="Error-gate sigma for SEF-v2.")
    parser.add_argument("--sef-iso-sigma-boundary", type=float, default=None, help="Boundary-gate sigma for SEF-v2 after per-sample normalization.")
    parser.add_argument(
        "--optical-flow-uncertainty-weight",
        type=float,
        default=None,
        help="Task-specific multiplier applied to NIW/SEF losses for optical flow.",
    )
    parser.add_argument(
        "--ltem-uncertainty-weight",
        type=float,
        default=None,
        help="Task-specific multiplier applied to NIW/SEF losses for LTEM.",
    )
    parser.add_argument("--risk-projector-loss-weight", type=float, default=None, help="Pairwise CRP ranking loss weight.")
    parser.add_argument("--risk-projector-warmup-steps", type=int, default=None, help="CRP ranking loss warmup length in steps.")
    parser.add_argument("--risk-projector-pairs", type=int, default=None, help="Number of sampled pixel pairs per batch for CRP ranking.")
    parser.add_argument("--risk-projector-margin", type=float, default=None, help="Minimum detached error gap for CRP ranking pairs.")
    parser.add_argument("--risk-projector-tau", type=float, default=None, help="Temperature for the CRP pairwise ranking loss.")
    parser.add_argument("--smoke-test", action="store_true", help="Run the built-in synthetic smoke-test config.")
    parser.add_argument("--task-type", choices=["optical_flow", "ltem"], default=None, help="Task type used with --smoke-test.")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.smoke_test:
        task_type = args.task_type or "optical_flow"
        config = get_train_config(f"synthetic_{task_type}")
    else:
        config = get_train_config(args.config)
    if args.experiment_name is not None:
        config.experiment_name = args.experiment_name

    if args.use_amp is not None:
        config.runtime.use_amp = args.use_amp
    if args.amp_init_scale is not None:
        config.runtime.amp_init_scale = args.amp_init_scale
    if args.amp_fp32_feature_prep is not None:
        config.runtime.amp_fp32_feature_prep = args.amp_fp32_feature_prep
    if args.use_niw is not None:
        config.runtime.use_niw = args.use_niw
    if args.use_risk_projector is not None:
        config.runtime.use_risk_projector = args.use_risk_projector
    if args.risk_projector_features is not None and args.crp_feature_set is not None:
        if args.risk_projector_features != args.crp_feature_set:
            raise ValueError("--risk-projector-features and --crp-feature-set must match when both are set.")
    if args.risk_projector_features is not None:
        config.runtime.risk_projector_features = args.risk_projector_features
    if args.crp_feature_set is not None:
        config.runtime.risk_projector_features = args.crp_feature_set
    if args.risk_projector_head_only is not None:
        config.runtime.risk_projector_head_only = args.risk_projector_head_only
    if args.freeze_backbone is not None:
        config.runtime.freeze_backbone = args.freeze_backbone
    if args.freeze_mean is not None:
        config.runtime.freeze_mean = args.freeze_mean
    if args.use_sef is not None:
        config.runtime.use_sef = args.use_sef
    if args.use_sef_iso is not None:
        config.runtime.use_sef_iso = args.use_sef_iso
    if args.sef_grad_mode is not None:
        config.runtime.sef_grad_mode = args.sef_grad_mode
    if args.evidential_mode is not None:
        config.runtime.evidential_mode = args.evidential_mode
    if args.flow_support_aggregation is not None:
        config.runtime.flow_support_aggregation = args.flow_support_aggregation
    if args.gaussian_use_base_mean is not None:
        config.runtime.gaussian_use_base_mean = args.gaussian_use_base_mean
    if args.gaussian_use_niw_mean is not None:
        config.runtime.gaussian_use_niw_mean = args.gaussian_use_niw_mean
    if args.detach_mean_for_niw is not None:
        config.runtime.detach_mean_for_niw = args.detach_mean_for_niw
    if args.niw_r is not None:
        config.runtime.niw_r = args.niw_r
    if args.niw_eps is not None:
        config.runtime.niw_eps = args.niw_eps
    if args.niw_nu_max is not None:
        config.runtime.niw_nu_max = args.niw_nu_max
    if args.niw_nu_min is not None:
        config.runtime.niw_nu_min = args.niw_nu_min
    if args.seed is not None:
        config.runtime.seed = int(args.seed)
    if args.freeze_bn is not None:
        config.runtime.freeze_bn = args.freeze_bn
    if args.things_replay_ramp_start_scale is not None or args.things_replay_ramp_steps is not None:
        ramp_start_scale = args.things_replay_ramp_start_scale
        ramp_steps = args.things_replay_ramp_steps
        if ramp_start_scale is None:
            ramp_start_scale = 0.25
        if ramp_steps is None:
            ramp_steps = 5000
        updated_sources = apply_source_weight_ramp(
            config,
            stage_name=args.things_replay_ramp_stage,
            source_name=args.things_replay_source_name,
            start_scale=ramp_start_scale,
            ramp_steps=ramp_steps,
        )
        if updated_sources == 0:
            raise ValueError(
                f"No train source named '{args.things_replay_source_name}' found in stage "
                f"'{args.things_replay_ramp_stage}' for Things replay ramp."
            )
    if args.single_gpu_debug is not None:
        config.runtime.single_gpu_debug = args.single_gpu_debug
    if args.debug_max_steps is not None:
        config.runtime.debug_max_steps = args.debug_max_steps
    if args.debug_max_epochs is not None:
        config.runtime.debug_max_epochs = args.debug_max_epochs
    if args.checkpoint_stage_steps is not None:
        config.runtime.checkpoint_stage_steps = _parse_checkpoint_stage_steps(args.checkpoint_stage_steps)
    if args.log_every is not None:
        if args.log_every <= 0:
            raise ValueError(f"--log-every must be positive, got {args.log_every}.")
        config.runtime.log_every = args.log_every
    if args.debug_batch_size is not None:
        if args.debug_batch_size <= 0:
            raise ValueError(f"--debug-batch-size must be positive, got {args.debug_batch_size}.")
        config.runtime.debug_batch_size = args.debug_batch_size
        config.stages = [replace(stage, batch_size=args.debug_batch_size) for stage in config.stages]
    if args.debug_stop_after_stage is not None:
        config.runtime.debug_stop_after_stage = args.debug_stop_after_stage
    if args.max_flow is not None:
        config.runtime.max_flow = args.max_flow
    if args.skip_low_valid_batch is not None:
        config.runtime.skip_low_valid_batch = args.skip_low_valid_batch
    if args.stage_start_lr_scale is not None:
        config.runtime.stage_start_lr_scale = args.stage_start_lr_scale
    if args.stage_safety_warmup is not None:
        config.runtime.stage_safety_warmup = args.stage_safety_warmup
    if args.stage_safety_warmup_steps is not None:
        config.runtime.stage_safety_warmup_steps = args.stage_safety_warmup_steps
    if args.stage_safety_warmup_grad_clip_scale is not None:
        config.runtime.stage_safety_warmup_grad_clip_scale = args.stage_safety_warmup_grad_clip_scale
    if args.verbose_debug_log is not None:
        config.runtime.verbose_debug_log = args.verbose_debug_log
    if args.verbose_debug_log_file is not None:
        config.runtime.verbose_debug_log_file = args.verbose_debug_log_file
    if args.max_anomaly_saves is not None:
        config.runtime.max_anomaly_saves = args.max_anomaly_saves
    config.runtime.use_niw, config.runtime.evidential_mode = _normalize_evidential_runtime(
        config.runtime.use_niw,
        config.runtime.evidential_mode,
    )
    if config.runtime.gaussian_use_base_mean and config.runtime.gaussian_use_niw_mean:
        raise ValueError("--gaussian-use-base-mean and --gaussian-use-niw-mean are mutually exclusive.")
    requested_risk_align_score = args.risk_align_score or config.loss.risk_align_score
    if args.enable_risk_alignment and requested_risk_align_score == "evidence_trace":
        config.runtime.use_risk_projector = True
        config.runtime.risk_projector_features = "evidence_trace"
    if config.runtime.use_risk_projector and not _runtime_niw_enabled(config.runtime.use_niw, config.runtime.evidential_mode):
        raise ValueError("--use-risk-projector requires --use-niw with --evidential-mode niw or mvder.")
    if config.runtime.risk_projector_head_only and not config.runtime.use_risk_projector:
        raise ValueError("--risk-projector-head-only requires --use-risk-projector.")
    if config.runtime.risk_projector_head_only and config.runtime.freeze_backbone:
        raise ValueError("--risk-projector-head-only and --freeze-backbone are mutually exclusive.")
    if config.runtime.freeze_mean and not config.runtime.freeze_backbone:
        raise ValueError("--freeze-mean requires --freeze-backbone.")
    if config.runtime.freeze_mean:
        config.runtime.detach_mean_for_niw = True

    loss_overrides = {}
    if args.loss_decay is not None:
        loss_overrides["decay"] = args.loss_decay
    if args.final_mean_weight is not None:
        loss_overrides["final_mean_weight"] = args.final_mean_weight
    if args.final_niw_weight is not None:
        loss_overrides["final_niw_weight"] = args.final_niw_weight
        loss_overrides["niw_loss_weight"] = args.final_niw_weight
    if args.charbonnier_eps is not None:
        loss_overrides["charbonnier_eps"] = args.charbonnier_eps
    if args.niw_warmup_ratio is not None:
        loss_overrides["niw_warmup_ratio"] = args.niw_warmup_ratio
    if args.niw_loss_weight is not None:
        loss_overrides["final_niw_weight"] = args.niw_loss_weight
        loss_overrides["niw_loss_weight"] = args.niw_loss_weight
    if args.niw_loss_warmup_steps is not None:
        loss_overrides["niw_loss_warmup_steps"] = args.niw_loss_warmup_steps
    if args.niw_scale_prior_weight is not None:
        loss_overrides["niw_scale_prior_weight"] = args.niw_scale_prior_weight
    if args.niw_scale_prior_tau is not None:
        loss_overrides["niw_scale_prior_tau"] = args.niw_scale_prior_tau
    if args.sef_weight is not None:
        loss_overrides["sef_weight"] = args.sef_weight
    if args.sef_warmup_steps is not None:
        loss_overrides["sef_warmup_steps"] = args.sef_warmup_steps
    if args.sef_sigma_image is not None:
        loss_overrides["sef_sigma_image"] = args.sef_sigma_image
    if args.sef_sigma_vector is not None:
        loss_overrides["sef_sigma_vector"] = args.sef_sigma_vector
    if args.sef_eps is not None:
        loss_overrides["sef_eps"] = args.sef_eps
    if args.sef_detach_weights is not None:
        loss_overrides["sef_detach_weights"] = args.sef_detach_weights
    if args.sef_iso_weight is not None:
        loss_overrides["sef_iso_weight"] = args.sef_iso_weight
    if args.sef_iso_warmup_steps is not None:
        loss_overrides["sef_iso_warmup_steps"] = args.sef_iso_warmup_steps
    if args.sef_iso_delta is not None:
        loss_overrides["sef_iso_delta"] = args.sef_iso_delta
    if args.sef_iso_sigma_error is not None:
        loss_overrides["sef_iso_sigma_error"] = args.sef_iso_sigma_error
    if args.sef_iso_sigma_boundary is not None:
        loss_overrides["sef_iso_sigma_boundary"] = args.sef_iso_sigma_boundary
    if args.optical_flow_uncertainty_weight is not None:
        loss_overrides["optical_flow_uncertainty_weight"] = args.optical_flow_uncertainty_weight
    if args.ltem_uncertainty_weight is not None:
        loss_overrides["ltem_uncertainty_weight"] = args.ltem_uncertainty_weight
    if args.risk_projector_loss_weight is not None:
        loss_overrides["risk_projector_loss_weight"] = args.risk_projector_loss_weight
    if args.risk_projector_warmup_steps is not None:
        loss_overrides["risk_projector_warmup_steps"] = args.risk_projector_warmup_steps
    if args.risk_projector_pairs is not None:
        loss_overrides["risk_projector_pairs"] = args.risk_projector_pairs
    if args.risk_projector_margin is not None:
        loss_overrides["risk_projector_margin"] = args.risk_projector_margin
    if args.risk_projector_tau is not None:
        loss_overrides["risk_projector_tau"] = args.risk_projector_tau
    if args.enable_tail_stable_reg:
        loss_overrides["enable_tail_stable_reg"] = True
    if args.tail_reg_weight is not None:
        loss_overrides["tail_reg_weight"] = args.tail_reg_weight
    if args.tail_nu_excess_margin is not None:
        loss_overrides["tail_nu_excess_margin"] = args.tail_nu_excess_margin
    if args.tail_temperature is not None:
        loss_overrides["tail_temperature"] = args.tail_temperature
    if args.enable_risk_alignment:
        loss_overrides["enable_risk_alignment"] = True
    if args.risk_align_score is not None:
        loss_overrides["risk_align_score"] = args.risk_align_score
    if args.risk_rank_weight is not None:
        loss_overrides["risk_rank_weight"] = args.risk_rank_weight
    if args.rank_temperature is not None:
        loss_overrides["rank_temperature"] = args.rank_temperature
    if args.risk_sample_pixels is not None:
        loss_overrides["risk_sample_pixels"] = args.risk_sample_pixels
    if args.detach_mean_for_rank is not None:
        loss_overrides["detach_mean_for_rank"] = args.detach_mean_for_rank
    if loss_overrides:
        config.loss = LossConfig(**{**asdict(config.loss), **loss_overrides})
    if not config.runtime.use_niw:
        config.runtime.use_sef = False
        config.runtime.use_sef_iso = False
        config.loss = LossConfig(
            **{
                **asdict(config.loss),
                "final_niw_weight": 0.0,
                "niw_loss_weight": 0.0,
                "sef_weight": 0.0,
                "sef_iso_weight": 0.0,
            }
        )
        for stage in config.stages:
            stage.final_niw_weight = 0.0
    if not config.runtime.use_sef:
        config.loss = LossConfig(**{**asdict(config.loss), "sef_weight": 0.0})
    if not config.runtime.use_sef_iso:
        config.loss = LossConfig(**{**asdict(config.loss), "sef_iso_weight": 0.0})

    device = resolve_device(args.device)
    gpu_ids = parse_gpu_ids(args.gpu_ids, device)
    if args.debug_eval_one_batch:
        result = run_debug_eval_one_batch(
            config=config,
            device=device,
            gpu_ids=gpu_ids,
            stage_name=args.debug_stage,
            split=args.debug_split,
            batch_index=args.debug_batch_index,
            resume_from=args.resume_from,
        )
        print(json.dumps({"debug_eval_one_batch": result}, indent=2))
        return
    history = run_training(
        config=config,
        device=device,
        gpu_ids=gpu_ids,
        max_train_steps=args.max_train_steps,
        max_val_steps=args.max_val_steps,
        override_output_dir=args.output_dir,
        resume_from=args.resume_from,
        start_stage=args.start_stage,
    )
    print(json.dumps({"final_stage": history["stages"][-1] if history["stages"] else {}}, indent=2))


if __name__ == "__main__":
    main()

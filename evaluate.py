"""Evaluation entrypoint for EviField optical-flow checkpoints."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from config import DEFAULT_DATASETS_ROOT, LossConfig, StageConfig, TrainConfig, get_train_config
from data import _load_image_tensor, _load_target_tensor, build_stage_dataloaders, normalize_optical_flow_image, univec_collate
from loss import MultiScaleEvidentialLoss, build_effective_valid_mask
from model import UniVecEDL

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional dependency
    Image = None


EPS = 1e-6
def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _datasets_root() -> Path:
    return DEFAULT_DATASETS_ROOT


@dataclass
class EvalSample:
    images: List[str]
    target: Optional[str]
    dataset_name: str
    meta: Dict[str, Any]


class OpticalFlowEvalDataset(Dataset[Dict[str, Any]]):
    """Minimal dataset wrapper for full-resolution optical-flow evaluation."""

    def __init__(self, samples: Sequence[EvalSample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        images = []
        for path in sample.images:
            image = normalize_optical_flow_image(_load_image_tensor(Path(path)))
            images.append(image)
        if sample.target is None:
            height, width = images[0].shape[-2:]
            target = torch.zeros(2, height, width, dtype=torch.float32)
            valid_mask = torch.ones(1, height, width, dtype=torch.float32)
        else:
            target, valid_mask = _load_target_tensor(Path(sample.target))
            if valid_mask is None:
                valid_mask = torch.ones(1, target.shape[-2], target.shape[-1], dtype=target.dtype)
        return {
            "images": images,
            "target": target.float(),
            "valid_mask": valid_mask.float(),
            "task_type": "optical_flow",
            "meta": dict(sample.meta),
        }


def _discover_sintel_samples(root: Path, pass_name: str, split: str = "training") -> List[EvalSample]:
    image_root = root / split / pass_name
    _require(image_root.exists(), f"Sintel image directory not found: {image_root}")
    flow_root = root / split / "flow"
    has_ground_truth = split == "training"
    if has_ground_truth:
        _require(flow_root.exists(), f"Sintel flow directory not found: {flow_root}")

    samples: List[EvalSample] = []
    for scene_dir in sorted(path for path in image_root.iterdir() if path.is_dir()):
        images = sorted(scene_dir.glob("*.png"))
        _require(len(images) >= 2, f"Sintel scene '{scene_dir.name}' under pass '{pass_name}' is incomplete.")
        if has_ground_truth:
            flow_dir = flow_root / scene_dir.name
            _require(flow_dir.exists(), f"Missing Sintel flow directory for scene '{scene_dir.name}': {flow_dir}")
            flows: Sequence[Optional[Path]] = sorted(flow_dir.glob("*.flo"))
            _require(
                len(flows) == len(images) - 1,
                f"Sintel scene '{scene_dir.name}' under pass '{pass_name}' is incomplete.",
            )
        else:
            flows = [None] * (len(images) - 1)
        for frame_index, flow_path in enumerate(flows):
            output_name = images[frame_index].with_suffix(".flo").name
            samples.append(
                EvalSample(
                    images=[str(images[frame_index]), str(images[frame_index + 1])],
                    target=None if flow_path is None else str(flow_path),
                    dataset_name=f"sintel_{pass_name}" if has_ground_truth else f"sintel_test_{pass_name}",
                    meta={
                        "dataset": "Sintel",
                        "pass": pass_name,
                        "split": split,
                        "scene": scene_dir.name,
                        "frame_index": frame_index,
                        "sample_id": f"sintel:{split}:{pass_name}:{scene_dir.name}:{frame_index:06d}",
                        "output_relpath": f"{pass_name}/{scene_dir.name}/{output_name}",
                    },
                )
            )
    _require(samples, f"No Sintel samples discovered under {image_root}.")
    return samples


def _discover_kitti_samples(root: Path, split: str = "training") -> List[EvalSample]:
    subset_root = root / split
    image_root = subset_root / "image_2"
    flow_root = subset_root / "flow_occ"
    _require(image_root.exists(), f"KITTI image directory not found: {image_root}")
    _require(flow_root.exists(), f"KITTI flow directory not found: {flow_root}")

    samples: List[EvalSample] = []
    images1 = sorted(image_root.glob("*_10.png"))
    _require(images1, f"No KITTI evaluation images found under {image_root}.")

    for img1 in images1:
        frame_id = img1.name
        img2 = image_root / frame_id.replace("_10.png", "_11.png")
        flow = flow_root / frame_id
        _require(img2.exists(), f"Missing KITTI second frame for {frame_id}: {img2}")
        _require(flow.exists(), f"Missing KITTI flow label for {frame_id}: {flow}")
        samples.append(
            EvalSample(
                images=[str(img1), str(img2)],
                target=str(flow),
                dataset_name="kitti",
                meta={
                    "dataset": "KITTI",
                    "frame_id": frame_id,
                    "sample_id": f"kitti:{frame_id}",
                },
            )
        )
    return samples


def resolve_device(device_arg: Optional[str]) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _autocast_context(device: torch.device, enabled: bool):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=enabled)
    return nullcontext()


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


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    moved: Dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, Tensor):
            moved[key] = value.to(device, non_blocking=True)
        elif isinstance(value, list) and value and all(isinstance(item, Tensor) for item in value):
            moved[key] = [item.to(device, non_blocking=True) for item in value]
        else:
            moved[key] = value
    return moved


def _forward_univec_model(
    model: torch.nn.Module,
    *,
    images: List[Tensor],
    task_type: str,
    iters_per_scale: int,
    use_niw: bool,
    sef_grad_mode: str = "normal",
) -> Dict[str, Any]:
    return model(
        images=images,
        task_type=task_type,
        iters_per_scale=iters_per_scale,
        use_niw=use_niw,
        sef_grad_mode=sef_grad_mode,
    )


def _tensor_summary(name: str, tensor: Tensor) -> Dict[str, Any]:
    detached = tensor.detach()
    finite = torch.isfinite(detached)
    total = int(detached.numel())
    finite_count = int(finite.sum().item())
    summary: Dict[str, Any] = {
        "name": name,
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "numel": total,
        "finite_count": finite_count,
        "all_finite": finite_count == total,
    }
    if total > 0:
        summary["finite_ratio"] = finite_count / total
    if finite_count > 0:
        finite_values = detached[finite].float()
        summary["min"] = float(finite_values.min().item())
        summary["max"] = float(finite_values.max().item())
        summary["mean"] = float(finite_values.mean().item())
    if detached.ndim >= 2:
        summary["spatial_shape"] = list(detached.shape[-2:])
    return summary


def compute_endpoint_error(prediction: Tensor, target: Tensor, valid_mask: Tensor) -> Tensor:
    prediction = torch.nan_to_num(prediction.float(), nan=0.0, posinf=0.0, neginf=0.0)
    target = torch.nan_to_num(target.float(), nan=0.0, posinf=0.0, neginf=0.0)
    valid_mask = valid_mask.float()
    error = torch.linalg.norm(prediction - target, dim=1, keepdim=True)
    weighted = error * valid_mask
    return weighted.sum() / valid_mask.sum().clamp_min(1.0)


def _extract_state_dict(checkpoint: Mapping[str, Any]) -> Mapping[str, Tensor]:
    if "model" in checkpoint and isinstance(checkpoint["model"], Mapping):
        return checkpoint["model"]
    if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], Mapping):
        return checkpoint["state_dict"]
    return checkpoint  # type: ignore[return-value]


def _strip_prefix(state_dict: Mapping[str, Tensor], prefix: str) -> Dict[str, Tensor]:
    if not state_dict:
        return {}
    if all(key.startswith(prefix) for key in state_dict):
        return {key[len(prefix) :]: value for key, value in state_dict.items()}
    return dict(state_dict)


def _resolved_final_niw_weight(loss_config: LossConfig) -> float:
    if loss_config.niw_loss_weight is not None:
        return float(loss_config.niw_loss_weight)
    return float(loss_config.final_niw_weight)


def _resolved_sef_weight(loss_config: LossConfig) -> float:
    return float(loss_config.sef_weight)


def _resolved_sef_iso_weight(loss_config: LossConfig) -> float:
    return float(loss_config.sef_iso_weight)


def _normalize_evidential_runtime(use_niw: bool, evidential_mode: str) -> Tuple[bool, str]:
    if evidential_mode not in {"none", "nig", "niw", "mvder", "gaussian"}:
        raise ValueError(f"Unsupported evidential_mode='{evidential_mode}'. Expected 'none', 'nig', 'niw', 'mvder', or 'gaussian'.")
    if not use_niw:
        return False, "none"
    return evidential_mode != "none", evidential_mode


def _checkpoint_effective_config_mapping(checkpoint: Mapping[str, Any]) -> Mapping[str, Any] | None:
    config_effective = checkpoint.get("config_effective")
    if isinstance(config_effective, Mapping):
        return config_effective
    config = checkpoint.get("config")
    if isinstance(config, Mapping):
        return config
    return None


def _checkpoint_effective_runtime_mapping(checkpoint: Mapping[str, Any]) -> Mapping[str, Any] | None:
    runtime = checkpoint.get("runtime_config_effective")
    if isinstance(runtime, Mapping):
        return runtime
    config = _checkpoint_effective_config_mapping(checkpoint)
    runtime = config.get("runtime") if isinstance(config, Mapping) else None
    return runtime if isinstance(runtime, Mapping) else None


def _checkpoint_effective_loss_mapping(checkpoint: Mapping[str, Any]) -> Mapping[str, Any] | None:
    loss = checkpoint.get("loss_config_effective")
    if isinstance(loss, Mapping):
        return loss
    config = _checkpoint_effective_config_mapping(checkpoint)
    loss = config.get("loss") if isinstance(config, Mapping) else None
    return loss if isinstance(loss, Mapping) else None


def _overlay_dataclass(base: Any, override: Mapping[str, Any] | None) -> Any:
    if override is None:
        return base
    allowed_fields = {field.name for field in fields(type(base))}
    updates = {key: value for key, value in override.items() if key in allowed_fields}
    if not updates:
        return base
    return replace(base, **updates)


def _model_evidential_kwargs_from_mapping(config: Mapping[str, Any] | None) -> Dict[str, Any]:
    runtime = config.get("runtime") if isinstance(config, Mapping) else None
    if not isinstance(runtime, Mapping):
        runtime = {}
    use_niw = bool(runtime.get("use_niw", False))
    evidential_mode = runtime.get("evidential_mode", "none")
    if not isinstance(evidential_mode, str):
        evidential_mode = str(evidential_mode)
    use_niw, evidential_mode = _normalize_evidential_runtime(use_niw, evidential_mode)
    niw_r = runtime.get("niw_r", 1.0)
    niw_eps = runtime.get("niw_eps", 1e-6)
    niw_nu_max = runtime.get("niw_nu_max")
    niw_nu_min = runtime.get("niw_nu_min", 3.01)
    flow_support_aggregation = runtime.get("flow_support_aggregation", "warp")
    gaussian_use_base_mean = bool(runtime.get("gaussian_use_base_mean", False))
    gaussian_use_niw_mean = bool(runtime.get("gaussian_use_niw_mean", False))
    use_risk_projector = bool(runtime.get("use_risk_projector", False))
    risk_projector_features = runtime.get("risk_projector_features", "covariance")
    return {
        "evidential_mode": evidential_mode,
        "flow_support_aggregation": str(flow_support_aggregation),
        "niw_r": float(niw_r),
        "niw_eps": float(niw_eps),
        "niw_nu_max": None if niw_nu_max is None else float(niw_nu_max),
        "niw_nu_min": float(niw_nu_min),
        "gaussian_use_base_mean": gaussian_use_base_mean,
        "gaussian_use_niw_mean": gaussian_use_niw_mean,
        "use_risk_projector": use_risk_projector,
        "risk_projector_features": str(risk_projector_features),
    }


def _drop_obsolete_state_dict_keys(state_dict: Mapping[str, Tensor]) -> Dict[str, Tensor]:
    return {
        key: value
        for key, value in state_dict.items()
        if not key.startswith("ltem_preprocessor.")
    }


_NIW_HEAD_INCOMPATIBLE_WARNING = (
    "NIW head shape is incompatible with checkpoint. The NIW/mean head is randomly initialized. "
    "This run should be treated as a new experiment, not a finetune from the old checkpoint."
)


def _emit_config_resolution_log(
    *,
    named_config: str,
    checkpoint_effective_loaded: bool,
    cli_override_niw_loss_weight: bool,
    cli_override_niw_loss_warmup_steps: bool,
    cli_override_sef_weight: bool,
    cli_override_sef_warmup_steps: bool,
    cli_override_sef_iso_weight: bool,
    cli_override_sef_iso_warmup_steps: bool,
    final_niw_loss_weight: float,
    final_niw_loss_warmup_steps: Optional[int],
    final_sef_weight: float,
    final_sef_warmup_steps: int,
    final_sef_iso_weight: float,
    final_sef_iso_warmup_steps: int,
    final_use_niw: bool,
    final_use_sef: bool,
    final_use_sef_iso: bool,
    final_evidential_mode: str,
) -> None:
    print(f"[config] source named_config={named_config}", file=sys.stderr)
    print(f"[config] loaded checkpoint effective config: {'yes' if checkpoint_effective_loaded else 'no'}", file=sys.stderr)
    print(f"[config] cli override niw_loss_weight: {'yes' if cli_override_niw_loss_weight else 'no'}", file=sys.stderr)
    print(
        f"[config] cli override niw_loss_warmup_steps: {'yes' if cli_override_niw_loss_warmup_steps else 'no'}",
        file=sys.stderr,
    )
    print(f"[config] final niw_loss_weight={final_niw_loss_weight}", file=sys.stderr)
    print(f"[config] final niw_loss_warmup_steps={final_niw_loss_warmup_steps}", file=sys.stderr)
    print(f"[config] cli override sef_weight: {'yes' if cli_override_sef_weight else 'no'}", file=sys.stderr)
    print(f"[config] cli override sef_warmup_steps: {'yes' if cli_override_sef_warmup_steps else 'no'}", file=sys.stderr)
    print(f"[config] final sef_weight={final_sef_weight}", file=sys.stderr)
    print(f"[config] final sef_warmup_steps={final_sef_warmup_steps}", file=sys.stderr)
    print(f"[config] cli override sef_iso_weight: {'yes' if cli_override_sef_iso_weight else 'no'}", file=sys.stderr)
    print(
        f"[config] cli override sef_iso_warmup_steps: {'yes' if cli_override_sef_iso_warmup_steps else 'no'}",
        file=sys.stderr,
    )
    print(f"[config] final sef_iso_weight={final_sef_iso_weight}", file=sys.stderr)
    print(f"[config] final sef_iso_warmup_steps={final_sef_iso_warmup_steps}", file=sys.stderr)
    print(f"[config] final use_niw={final_use_niw}", file=sys.stderr)
    print(f"[config] final use_sef={final_use_sef}", file=sys.stderr)
    print(f"[config] final use_sef_iso={final_use_sef_iso}", file=sys.stderr)
    print(f"[config] final evidential_mode={final_evidential_mode}", file=sys.stderr)
    print("[config] eval_weight_mode=fully_warmed", file=sys.stderr)


def _load_model_state_with_compat(
    model: UniVecEDL,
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


def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> Tuple[UniVecEDL, Dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, Mapping):
        checkpoint = {"model": checkpoint}
    state_dict = _drop_obsolete_state_dict_keys(_strip_prefix(_extract_state_dict(checkpoint), "module."))

    model = UniVecEDL(**_model_evidential_kwargs_from_mapping(checkpoint.get("config") if isinstance(checkpoint, Mapping) else None))
    missing, unexpected, skipped = _load_model_state_with_compat(model, state_dict)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint does not match UniVecEDL.\n"
            f"Missing keys: {sorted(missing)}\n"
            f"Unexpected keys: {sorted(unexpected)}"
        )
    if skipped:
        print(f"[eval] skipped_incompatible_model_keys={sorted(skipped)}")
    model.to(device)
    model.eval()
    return model, dict(checkpoint)


def resolve_iters_per_scale(checkpoint: Mapping[str, Any], override: Optional[int]) -> int:
    if override is not None:
        _require(override > 0, f"iters_per_scale must be positive, got {override}.")
        return override

    config = checkpoint.get("config")
    stage_name = checkpoint.get("stage_name")
    if isinstance(config, Mapping):
        stages = config.get("stages")
        if isinstance(stages, Sequence):
            for stage in stages:
                if isinstance(stage, Mapping) and stage.get("name") == stage_name:
                    iters_per_scale = stage.get("iters_per_scale")
                    if isinstance(iters_per_scale, int) and iters_per_scale > 0:
                        return iters_per_scale
    return 4


def build_eval_loader(dataset_name: str, sintel_root: Path, kitti_root: Path, num_workers: int) -> DataLoader:
    if dataset_name == "sintel_clean":
        dataset = OpticalFlowEvalDataset(_discover_sintel_samples(sintel_root, pass_name="clean"))
    elif dataset_name == "sintel_final":
        dataset = OpticalFlowEvalDataset(_discover_sintel_samples(sintel_root, pass_name="final"))
    elif dataset_name == "sintel_test_clean":
        dataset = OpticalFlowEvalDataset(_discover_sintel_samples(sintel_root, pass_name="clean", split="test"))
    elif dataset_name == "sintel_test_final":
        dataset = OpticalFlowEvalDataset(_discover_sintel_samples(sintel_root, pass_name="final", split="test"))
    elif dataset_name == "kitti":
        dataset = OpticalFlowEvalDataset(_discover_kitti_samples(kitti_root))
    else:
        raise ValueError(f"Unsupported dataset '{dataset_name}'.")

    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=univec_collate,
    )


def compute_metrics(
    prediction: Tensor,
    target: Tensor,
    valid_mask: Tensor,
    *,
    max_flow: Optional[float],
) -> Dict[str, float]:
    _require(prediction.shape == target.shape, f"Prediction/target mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}")
    _require(valid_mask.shape[0] == target.shape[0], "valid_mask batch size must match target.")
    _require(valid_mask.shape[-2:] == target.shape[-2:], "valid_mask spatial size must match target.")

    effective_valid_mask = build_effective_valid_mask(
        prediction,
        target,
        valid_mask,
        max_flow=max_flow,
        is_flow=True,
    )
    epe_map = torch.linalg.norm(prediction - target, dim=1)
    gt_mag = torch.linalg.norm(target, dim=1).clamp_min(EPS)
    valid = effective_valid_mask[:, 0] > 0.5

    valid_count = int(valid.sum().item())
    if valid_count == 0:
        return {"epe_sum": 0.0, "outlier_sum": 0.0, "valid_count": 0.0, "pixel_count": float(valid.numel())}

    epe_valid = epe_map[valid]
    relative = epe_valid / gt_mag[valid]
    outlier = (epe_valid > 3.0) & (relative > 0.05)
    return {
        "epe_sum": float(epe_valid.sum().item()),
        "outlier_sum": float(outlier.float().sum().item()),
        "valid_count": float(valid_count),
        "pixel_count": float(valid.numel()),
    }


def compute_uncertainty_metrics(outputs: Dict[str, Any], valid_mask: Tensor) -> Dict[str, float]:
    valid = valid_mask[:, 0] > 0.5
    valid_count = int(valid.sum().item())
    if valid_count == 0:
        return {"available": 0.0, "aleatoric_sum": 0.0, "epistemic_sum": 0.0, "total_unc_sum": 0.0}

    metrics = {"available": 0.0, "aleatoric_sum": 0.0, "epistemic_sum": 0.0, "total_unc_sum": 0.0}
    for output_key, metric_key in (
        ("aleatoric_unc", "aleatoric_sum"),
        ("epistemic_unc", "epistemic_sum"),
        ("total_unc", "total_unc_sum"),
    ):
        value = outputs.get(output_key)
        if not isinstance(value, Tensor):
            continue
        _require(
            value.shape[0] == valid_mask.shape[0] and value.shape[-2:] == valid_mask.shape[-2:],
            f"{output_key} must align with valid_mask spatial dimensions.",
        )
        metrics[metric_key] = float(value[:, 0][valid].sum().item())
        metrics["available"] = 1.0
    return metrics


def _sanitize_sample_id(sample_id: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in sample_id)


def _save_heatmap_png(path: Path, tensor: Tensor, valid_mask: Optional[Tensor]) -> None:
    if np is None or Image is None:
        raise ImportError("NumPy and Pillow are required to save uncertainty heatmaps.")
    array = tensor.detach().cpu().float().numpy()
    if valid_mask is not None:
        mask = (valid_mask.detach().cpu().float().numpy() > 0.5).astype(np.float32)
        array = array * mask
    min_value = float(array.min())
    max_value = float(array.max())
    if max_value > min_value:
        normalized = (array - min_value) / (max_value - min_value)
    else:
        normalized = np.zeros_like(array)
    image = Image.fromarray((255.0 * normalized).clip(0.0, 255.0).astype(np.uint8))
    image.save(path)


def _write_flo(path: Path, flow: Tensor) -> None:
    if np is None:
        raise ImportError("NumPy is required to save .flo files.")
    array = flow.detach().cpu().float().permute(1, 2, 0).contiguous().numpy().astype(np.float32)
    height, width, channels = array.shape
    _require(channels == 2, f".flo export expects [2, H, W], got {tuple(flow.shape)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("f", 202021.25))
        handle.write(struct.pack("i", width))
        handle.write(struct.pack("i", height))
        handle.write(array.tobytes())


def save_prediction_artifacts(
    save_dir: Path,
    batch: Dict[str, Any],
    outputs: Dict[str, Any],
    save_heatmaps: bool,
) -> None:
    if np is None:
        raise ImportError("NumPy is required to save prediction artifacts.")
    save_dir.mkdir(parents=True, exist_ok=True)

    metas = batch.get("meta", [])
    pred_field = outputs["pred_field"].detach().cpu()
    target = batch["target"].detach().cpu()
    valid_mask = batch["valid_mask"].detach().cpu()

    optional_keys = [
        "niw_params",
        "aleatoric_unc",
        "epistemic_unc",
        "total_unc",
        "risk_score_crp",
        "aleatoric_cov",
        "epistemic_cov",
        "total_cov",
    ]
    optional_tensors = {
        key: outputs[key].detach().cpu()
        for key in optional_keys
        if isinstance(outputs.get(key), Tensor)
    }

    batch_size = pred_field.shape[0]
    for index in range(batch_size):
        meta = metas[index] if index < len(metas) and isinstance(metas[index], dict) else {}
        sample_id = _sanitize_sample_id(str(meta.get("sample_id", f"sample_{index:06d}")))
        output_path = save_dir / f"{sample_id}.npz"
        payload: Dict[str, Any] = {
            "pred_field": pred_field[index].numpy(),
            "target": target[index].numpy(),
            "valid_mask": valid_mask[index].numpy(),
        }
        for key, tensor in optional_tensors.items():
            payload[key] = tensor[index].numpy()
        np.savez_compressed(output_path, **payload)

        metadata_path = save_dir / f"{sample_id}.json"
        metadata_path.write_text(json.dumps(meta, indent=2, ensure_ascii=True))

        if not save_heatmaps:
            continue
        for key in ("aleatoric_unc", "epistemic_unc", "total_unc"):
            tensor = optional_tensors.get(key)
            if tensor is None:
                continue
            heatmap_path = save_dir / f"{sample_id}_{key}.png"
            _save_heatmap_png(heatmap_path, tensor[index, 0], valid_mask[index, 0])


@torch.no_grad()
def export_sintel_submission(
    model: UniVecEDL,
    dataloader: DataLoader,
    device: torch.device,
    *,
    amp: bool,
    dataset_name: str,
    iters_per_scale: int,
    use_niw: bool,
    submission_dir: Path,
    max_steps: Optional[int],
) -> Dict[str, Any]:
    model.eval()
    written = 0
    for batch_index, batch in enumerate(dataloader):
        if max_steps is not None and batch_index >= max_steps:
            break
        images = [image.to(device) for image in batch["images"]]
        with _autocast_context(device, enabled=amp):
            outputs = _forward_univec_model(
                model,
                images=images,
                task_type="optical_flow",
                iters_per_scale=iters_per_scale,
                use_niw=use_niw,
            )
        pred_field = _cast_tree_to_float32(outputs)["pred_field"].detach().cpu()
        metas = batch.get("meta", [])
        for index in range(pred_field.shape[0]):
            meta = metas[index] if index < len(metas) and isinstance(metas[index], dict) else {}
            relpath = meta.get("output_relpath")
            _require(isinstance(relpath, str) and relpath.endswith(".flo"), f"Missing output_relpath for {dataset_name}.")
            _write_flo(submission_dir / relpath, pred_field[index])
            written += 1
    return {"dataset": dataset_name, "written": written, "submission_dir": str(submission_dir)}


def _build_stage_loss_config(base_loss: LossConfig, stage: StageConfig) -> LossConfig:
    loss_kwargs = asdict(base_loss)
    if stage.final_niw_weight is not None:
        loss_kwargs["final_niw_weight"] = stage.final_niw_weight
    if stage.niw_warmup_ratio is not None:
        loss_kwargs["niw_warmup_ratio"] = stage.niw_warmup_ratio
    return LossConfig(**loss_kwargs)


def _make_criterion(config: TrainConfig, stage: StageConfig, device: torch.device, use_niw: bool) -> MultiScaleEvidentialLoss:
    stage_loss = _build_stage_loss_config(config.loss, stage)
    final_niw_weight = _resolved_final_niw_weight(stage_loss) if use_niw else 0.0
    sef_weight = _resolved_sef_weight(stage_loss) if (config.runtime.use_sef and use_niw) else 0.0
    sef_iso_weight = _resolved_sef_iso_weight(stage_loss) if (config.runtime.use_sef_iso and use_niw) else 0.0
    return MultiScaleEvidentialLoss(
        decay=stage_loss.decay,
        final_mean_weight=stage_loss.final_mean_weight,
        final_niw_weight=final_niw_weight,
        charbonnier_eps=stage_loss.charbonnier_eps,
        niw_warmup_ratio=stage_loss.niw_warmup_ratio,
        niw_warmup_steps=stage_loss.niw_loss_warmup_steps,
        niw_r=config.runtime.niw_r,
        niw_eps=config.runtime.niw_eps,
        niw_nu_max=config.runtime.niw_nu_max,
        niw_nu_min=config.runtime.niw_nu_min,
        niw_scale_prior_weight=stage_loss.niw_scale_prior_weight,
        niw_scale_prior_tau=stage_loss.niw_scale_prior_tau,
        use_sef=config.runtime.use_sef and use_niw and sef_weight > 0.0,
        sef_weight=sef_weight,
        sef_warmup_steps=stage_loss.sef_warmup_steps,
        sef_sigma_image=stage_loss.sef_sigma_image,
        sef_sigma_vector=stage_loss.sef_sigma_vector,
        sef_eps=stage_loss.sef_eps,
        sef_use_total_only=stage_loss.sef_use_total_only,
        sef_detach_weights=stage_loss.sef_detach_weights,
        use_sef_iso=config.runtime.use_sef_iso and use_niw and sef_iso_weight > 0.0,
        sef_iso_weight=sef_iso_weight,
        sef_iso_warmup_steps=stage_loss.sef_iso_warmup_steps,
        sef_iso_delta=stage_loss.sef_iso_delta,
        sef_iso_sigma_error=stage_loss.sef_iso_sigma_error,
        sef_iso_sigma_boundary=stage_loss.sef_iso_sigma_boundary,
        sef_grad_mode=config.runtime.sef_grad_mode,
        optical_flow_uncertainty_weight=stage_loss.optical_flow_uncertainty_weight,
        ltem_uncertainty_weight=stage_loss.ltem_uncertainty_weight,
        use_risk_projector=config.runtime.use_risk_projector,
        risk_projector_loss_weight=stage_loss.risk_projector_loss_weight,
        risk_projector_warmup_steps=stage_loss.risk_projector_warmup_steps,
        risk_projector_pairs=stage_loss.risk_projector_pairs,
        risk_projector_margin=stage_loss.risk_projector_margin,
        risk_projector_tau=stage_loss.risk_projector_tau,
    ).to(device)


def _update_running_metrics(running: Dict[str, float], metrics: Dict[str, Tensor], count: int = 1) -> None:
    for key, value in metrics.items():
        running[key] = running.get(key, 0.0) + float(value.detach().cpu()) * count
    running["_count"] = running.get("_count", 0.0) + count


def _finalize_metrics(running: Dict[str, float]) -> Dict[str, float]:
    count = max(running.get("_count", 0.0), 1.0)
    return {key: value / count for key, value in running.items() if key != "_count"}


@torch.no_grad()
def evaluate_aligned_dataloader(
    model: UniVecEDL,
    criterion: MultiScaleEvidentialLoss,
    dataloader: DataLoader,
    device: torch.device,
    *,
    amp: bool,
    iters_per_scale: int,
    use_niw: bool,
    max_flow: Optional[float],
    max_steps: Optional[int],
    sef_grad_mode: str = "normal",
) -> Dict[str, float]:
    model.eval()
    running: Dict[str, float] = {}
    sample_count = 0
    for step_index, batch in enumerate(dataloader):
        if max_steps is not None and step_index >= max_steps:
            break
        batch = _move_batch_to_device(batch, device)
        with _autocast_context(device, enabled=amp):
            outputs = _forward_univec_model(
                model,
                images=batch["images"],
                task_type=batch["task_type"],
                iters_per_scale=iters_per_scale,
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
            niw_weight_scale=1.0,
            sef_weight_scale=1.0,
            sef_iso_weight_scale=1.0,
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
        _update_running_metrics(running, metrics)
        sample_count += int(target.shape[0])

    finalized = _finalize_metrics(running)
    return {
        "samples": float(sample_count),
        "val_loss": finalized.get("loss_total", 0.0),
        "val_epe": finalized.get("epe", 0.0),
        "val_valid_ratio": finalized.get("valid_ratio", 0.0),
        "val_valid_count": finalized.get("valid_count", 0.0),
        "loss_task": finalized.get("loss_task", 0.0),
        "loss_niw": finalized.get("loss_niw", 0.0),
        "loss_niw_weighted": finalized.get("loss_niw_weighted", 0.0),
        "loss_sef": finalized.get("loss_sef", 0.0),
        "loss_sef_weighted": finalized.get("loss_sef_weighted", 0.0),
        "loss_sef_iso": finalized.get("loss_sef_iso", 0.0),
        "loss_sef_iso_weighted": finalized.get("loss_sef_iso_weighted", 0.0),
        "val_loss_sef": finalized.get("loss_sef", 0.0),
        "val_loss_sef_weighted": finalized.get("loss_sef_weighted", 0.0),
        "val_sef_weight_current": finalized.get("sef_weight_current", 0.0),
        "val_loss_sef_iso": finalized.get("loss_sef_iso", 0.0),
        "val_loss_sef_iso_weighted": finalized.get("loss_sef_iso_weighted", 0.0),
        "val_sef_iso_weight_current": finalized.get("sef_iso_weight_current", 0.0),
        "loss_multiscale": finalized.get("loss_multiscale", 0.0),
        "loss_final_mean": finalized.get("loss_final_mean", 0.0),
        "loss_final_niw": finalized.get("loss_final_niw", 0.0),
        "niw_weight_current": finalized.get("niw_weight_current", 0.0),
        "niw_kappa_mean": finalized.get("niw_kappa_mean", 0.0),
        "niw_nu_mean": finalized.get("niw_nu_mean", 0.0),
        "val_U_ale_mean": finalized.get("U_ale_mean", 0.0),
        "val_U_epi_mean": finalized.get("U_epi_mean", 0.0),
        "val_U_total_mean": finalized.get("U_total_mean", 0.0),
        "val_U_total_max": finalized.get("U_total_max", 0.0),
        "sef_u_total_mean": finalized.get("sef_u_total_mean", 0.0),
        "sef_u_total_max": finalized.get("sef_u_total_max", 0.0),
        "sef_valid_edges": finalized.get("sef_valid_edges", 0.0),
        "sef_iso_valid_pixels": finalized.get("sef_iso_valid_pixels", 0.0),
        "sef_iso_gate_mean": finalized.get("sef_iso_gate_mean", 0.0),
        "sef_iso_gate_p50": finalized.get("sef_iso_gate_p50", 0.0),
        "sef_iso_gate_p95": finalized.get("sef_iso_gate_p95", 0.0),
        "sef_iso_gate_p99": finalized.get("sef_iso_gate_p99", 0.0),
        "sef_iso_spike_frac": finalized.get("sef_iso_spike_frac", 0.0),
        "sef_iso_spike_mean": finalized.get("sef_iso_spike_mean", 0.0),
        "sef_iso_spike_max": finalized.get("sef_iso_spike_max", 0.0),
        "sef_iso_raw_spike_loss_before_gate": finalized.get("sef_iso_raw_spike_loss_before_gate", 0.0),
        "sef_iso_gated_spike_loss_after_gate": finalized.get("sef_iso_gated_spike_loss_after_gate", 0.0),
    }


@torch.no_grad()
def debug_aligned_one_batch(
    model: UniVecEDL,
    criterion: MultiScaleEvidentialLoss,
    dataloader: DataLoader,
    device: torch.device,
    *,
    amp: bool,
    iters_per_scale: int,
    use_niw: bool,
    max_flow: Optional[float],
    batch_index: int,
    sef_grad_mode: str = "normal",
) -> Dict[str, Any]:
    if batch_index < 0:
        raise ValueError(f"batch_index must be non-negative, got {batch_index}.")

    selected_batch: Optional[Dict[str, Any]] = None
    for current_index, batch in enumerate(dataloader):
        if current_index == batch_index:
            selected_batch = _move_batch_to_device(batch, device)
            break
    if selected_batch is None:
        raise ValueError(f"Requested batch_index={batch_index}, but dataloader exhausted early.")

    model.eval()
    with _autocast_context(device, enabled=amp):
        outputs = _forward_univec_model(
            model,
            images=selected_batch["images"],
            task_type=selected_batch["task_type"],
            iters_per_scale=iters_per_scale,
            use_niw=use_niw,
            sef_grad_mode=sef_grad_mode,
        )
    outputs = _cast_tree_to_float32(outputs)
    target = selected_batch["target"].float()
    valid_mask = selected_batch.get("valid_mask")
    valid_mask = valid_mask.float() if valid_mask is not None else None
    loss, metrics = criterion(
        outputs,
        target,
        valid_mask,
        task_type=selected_batch["task_type"],
        niw_weight_scale=1.0,
        sef_weight_scale=1.0,
        sef_iso_weight_scale=1.0,
        max_flow=max_flow,
        ref_image=selected_batch["images"][0].float(),
    )
    effective_valid_mask = build_effective_valid_mask(
        outputs["pred_field"],
        target,
        valid_mask,
        max_flow=max_flow,
        is_flow=selected_batch["task_type"] == "optical_flow",
    )
    pred = outputs["pred_field"]
    return {
        "batch_index": batch_index,
        "task_type": selected_batch["task_type"],
        "meta": selected_batch.get("meta"),
        "input_shapes": [list(image.shape) for image in selected_batch["images"]],
        "pred_shape": list(pred.shape),
        "gt_shape": list(target.shape),
        "pred_stats": _tensor_summary("pred_field", pred),
        "gt_stats": _tensor_summary("target", target),
        "valid_ratio": float(effective_valid_mask.mean().item()),
        "valid_count": float(effective_valid_mask.sum().item()),
        "epe": float(compute_endpoint_error(pred, target, effective_valid_mask).item()),
        "loss_total": float(loss.detach().cpu().item()),
        "loss_task": float(metrics.get("loss_task", target.new_zeros(())).detach().cpu().item()),
        "loss_niw": float(metrics.get("loss_niw", target.new_zeros(())).detach().cpu().item()),
        "loss_niw_weighted": float(metrics.get("loss_niw_weighted", target.new_zeros(())).detach().cpu().item()),
        "loss_sef": float(metrics.get("loss_sef", target.new_zeros(())).detach().cpu().item()),
        "loss_sef_weighted": float(metrics.get("loss_sef_weighted", target.new_zeros(())).detach().cpu().item()),
        "loss_sef_iso": float(metrics.get("loss_sef_iso", target.new_zeros(())).detach().cpu().item()),
        "loss_sef_iso_weighted": float(metrics.get("loss_sef_iso_weighted", target.new_zeros(())).detach().cpu().item()),
        "sef_weight_current": float(metrics.get("sef_weight_current", target.new_zeros(())).detach().cpu().item()),
        "sef_iso_weight_current": float(metrics.get("sef_iso_weight_current", target.new_zeros(())).detach().cpu().item()),
        "sef_valid_edges": float(metrics.get("sef_valid_edges", target.new_zeros(())).detach().cpu().item()),
        "sef_iso_valid_pixels": float(metrics.get("sef_iso_valid_pixels", target.new_zeros(())).detach().cpu().item()),
        "sef_iso_gate_mean": float(metrics.get("sef_iso_gate_mean", target.new_zeros(())).detach().cpu().item()),
        "sef_iso_gate_p50": float(metrics.get("sef_iso_gate_p50", target.new_zeros(())).detach().cpu().item()),
        "sef_iso_gate_p95": float(metrics.get("sef_iso_gate_p95", target.new_zeros(())).detach().cpu().item()),
        "sef_iso_gate_p99": float(metrics.get("sef_iso_gate_p99", target.new_zeros(())).detach().cpu().item()),
        "sef_iso_spike_frac": float(metrics.get("sef_iso_spike_frac", target.new_zeros(())).detach().cpu().item()),
        "sef_iso_spike_mean": float(metrics.get("sef_iso_spike_mean", target.new_zeros(())).detach().cpu().item()),
        "sef_iso_spike_max": float(metrics.get("sef_iso_spike_max", target.new_zeros(())).detach().cpu().item()),
        "sef_iso_raw_spike_loss_before_gate": float(
            metrics.get("sef_iso_raw_spike_loss_before_gate", target.new_zeros(())).detach().cpu().item()
        ),
        "sef_iso_gated_spike_loss_after_gate": float(
            metrics.get("sef_iso_gated_spike_loss_after_gate", target.new_zeros(())).detach().cpu().item()
        ),
        "loss_multiscale": float(metrics["loss_multiscale"].detach().cpu().item()),
        "loss_final_mean": float(metrics["loss_final_mean"].detach().cpu().item()),
        "loss_final_niw": float(metrics["loss_final_niw"].detach().cpu().item()),
        "niw_weight_current": float(metrics.get("niw_weight_current", target.new_zeros(())).detach().cpu().item()),
    }


@torch.no_grad()
def evaluate_dataset(
    model: UniVecEDL,
    dataloader: DataLoader,
    device: torch.device,
    amp: bool,
    dataset_name: str,
    iters_per_scale: int,
    use_niw: bool,
    max_flow: Optional[float],
    save_output_dir: Optional[Path] = None,
    save_heatmaps: bool = False,
) -> Dict[str, Any]:
    totals = {
        "epe_sum": 0.0,
        "outlier_sum": 0.0,
        "valid_count": 0.0,
        "aleatoric_sum": 0.0,
        "epistemic_sum": 0.0,
        "total_unc_sum": 0.0,
        "pixel_count": 0.0,
    }
    num_samples = 0
    uncertainty_available = False

    for batch in dataloader:
        images = [image.to(device) for image in batch["images"]]
        target = batch["target"].to(device)
        valid_mask = batch["valid_mask"].to(device)

        with _autocast_context(device, enabled=amp):
            outputs = _forward_univec_model(
                model,
                images=images,
                task_type="optical_flow",
                iters_per_scale=iters_per_scale,
                use_niw=use_niw,
            )
        outputs = _cast_tree_to_float32(outputs)
        metrics = compute_metrics(outputs["pred_field"], target, valid_mask, max_flow=max_flow)
        for key, value in metrics.items():
            totals[key] += value
        effective_valid_mask = build_effective_valid_mask(
            outputs["pred_field"],
            target,
            valid_mask,
            max_flow=max_flow,
            is_flow=True,
        )
        uncertainty_metrics = compute_uncertainty_metrics(outputs, effective_valid_mask)
        if uncertainty_metrics["available"] > 0.0:
            uncertainty_available = True
        totals["aleatoric_sum"] += uncertainty_metrics["aleatoric_sum"]
        totals["epistemic_sum"] += uncertainty_metrics["epistemic_sum"]
        totals["total_unc_sum"] += uncertainty_metrics["total_unc_sum"]
        num_samples += int(target.shape[0])

        if save_output_dir is not None:
            save_prediction_artifacts(save_output_dir / dataset_name, batch, outputs, save_heatmaps)

    valid_count = max(totals["valid_count"], 1.0)
    pixel_count = max(totals["pixel_count"], 1.0)
    val_epe = totals["epe_sum"] / valid_count
    results = {
        "dataset": dataset_name,
        "samples": num_samples,
        "valid_pixels": int(totals["valid_count"]),
        "val_valid_count": int(totals["valid_count"]),
        "val_valid_ratio": totals["valid_count"] / pixel_count,
        "epe": val_epe,
        "val_epe": val_epe,
        "fl_all": 100.0 * totals["outlier_sum"] / valid_count,
    }
    if uncertainty_available:
        results["aleatoric_unc_mean"] = totals["aleatoric_sum"] / valid_count
        results["epistemic_unc_mean"] = totals["epistemic_sum"] / valid_count
        results["total_unc_mean"] = totals["total_unc_sum"] / valid_count
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EviField checkpoints on Sintel and KITTI.")
    parser.add_argument("--checkpoint", required=True, help="Path to a checkpoint such as best.pt or latest.pt.")
    parser.add_argument(
        "--config",
        default=None,
        help="Optional training config name. When set, evaluate.py reuses the train.py stage dataloader/loss/mask path.",
    )
    parser.add_argument(
        "--stage",
        default=None,
        help="Stage name used with --config. Defaults to checkpoint stage_name when available, otherwise the first stage.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val"],
        default="val",
        help="Split used with --config.",
    )
    parser.add_argument(
        "--dataset",
        default="all",
        choices=[
            "all",
            "sintel",
            "sintel_clean",
            "sintel_final",
            "sintel_test",
            "sintel_test_clean",
            "sintel_test_final",
            "kitti",
        ],
        help="Dataset(s) to evaluate when --config is not set.",
    )
    parser.add_argument("--device", default=None, help="Torch device, e.g. cpu or cuda.")
    parser.add_argument("--sintel-root", default=str(_datasets_root() / "Sintel"), help="Root directory for MPI-Sintel.")
    parser.add_argument("--kitti-root", default=str(_datasets_root() / "KITTI"), help="Root directory for KITTI 2015.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA autocast during evaluation.")
    parser.add_argument(
        "--use-niw",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable the EviField NIW head during evaluation.",
    )
    parser.add_argument(
        "--use-sef",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable SEF-light when config-based validation loss is computed.",
    )
    parser.add_argument(
        "--use-sef-iso",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable SEF-v2 isolated spike loss when config-based validation loss is computed.",
    )
    parser.add_argument(
        "--sef-grad-mode",
        choices=["normal", "head_only"],
        default=None,
        help="SEF gradient routing stored in config; evaluation uses it only to mirror output routing.",
    )
    parser.add_argument(
        "--evidential-mode",
        choices=["none", "nig", "niw", "mvder", "gaussian"],
        default=None,
        help="Optional evidential-mode override applied after checkpoint load.",
    )
    parser.add_argument(
        "--flow-support-aggregation",
        choices=["warp", "nonwarp"],
        default=None,
        help="Optional optical-flow support aggregation override. nonwarp disables task-aware warping.",
    )
    parser.add_argument(
        "--gaussian-use-base-mean",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional override for Gaussian mode to use the deterministic decoder field as predictive mean.",
    )
    parser.add_argument(
        "--gaussian-use-niw-mean",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional override for Gaussian mode to use the frozen NIW predictive mean as predictive mean.",
    )
    parser.add_argument("--niw-r", type=float, default=None, help="Optional NIW r override applied after checkpoint load.")
    parser.add_argument("--niw-eps", type=float, default=None, help="Optional NIW epsilon override applied after checkpoint load.")
    parser.add_argument("--niw-nu-max", type=float, default=None, help="Optional NIW nu clamp override applied after checkpoint load.")
    parser.add_argument("--niw-nu-min", type=float, default=None, help="Optional NIW nu lower-bound override applied after checkpoint load.")
    parser.add_argument("--niw-loss-weight", type=float, default=None, help="Optional NIW loss-weight override for config evaluation.")
    parser.add_argument(
        "--niw-loss-warmup-steps",
        type=int,
        default=None,
        help="Optional NIW loss warmup override for config evaluation.",
    )
    parser.add_argument("--niw-scale-prior-weight", type=float, default=None, help="Optional NIW scale-prior weight override.")
    parser.add_argument("--niw-scale-prior-tau", type=float, default=None, help="Optional NIW scale-prior log threshold override.")
    parser.add_argument("--sef-weight", type=float, default=None, help="Optional SEF-light weight override for config evaluation.")
    parser.add_argument("--sef-warmup-steps", type=int, default=None, help="Optional SEF warmup override for config evaluation.")
    parser.add_argument("--sef-sigma-image", type=float, default=None, help="Optional SEF image sigma override for config evaluation.")
    parser.add_argument("--sef-sigma-vector", type=float, default=None, help="Optional SEF vector sigma override for config evaluation.")
    parser.add_argument("--sef-eps", type=float, default=None, help="Optional SEF epsilon override for config evaluation.")
    parser.add_argument(
        "--sef-detach-weights",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Detach SEF edge weights and features used to build them.",
    )
    parser.add_argument("--sef-iso-weight", type=float, default=None, help="Optional SEF-v2 isolated spike weight override.")
    parser.add_argument("--sef-iso-warmup-steps", type=int, default=None, help="Optional SEF-v2 warmup override.")
    parser.add_argument("--sef-iso-delta", type=float, default=None, help="Optional SEF-v2 log-U spike margin override.")
    parser.add_argument("--sef-iso-sigma-error", type=float, default=None, help="Optional SEF-v2 error gate sigma override.")
    parser.add_argument("--sef-iso-sigma-boundary", type=float, default=None, help="Optional SEF-v2 normalized boundary gate sigma override.")
    parser.add_argument(
        "--max-flow",
        type=float,
        default=400.0,
        help="Max optical-flow magnitude included in valid/eval masks. Use <=0 to disable.",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Cap evaluation batches.")
    parser.add_argument(
        "--debug-one-batch",
        action="store_true",
        help="With --config, print fixed-batch pred/gt stats instead of aggregate metrics.",
    )
    parser.add_argument("--batch-index", type=int, default=0, help="Batch index used with --debug-one-batch.")
    parser.add_argument(
        "--iters-per-scale",
        type=int,
        default=None,
        help="Optional override for model refinement iterations per decoder scale.",
    )
    parser.add_argument(
        "--save-output-dir",
        default=None,
        help="Optional directory for per-sample NPZ predictions and uncertainty outputs.",
    )
    parser.add_argument(
        "--save-heatmaps",
        action="store_true",
        help="Save per-sample PNG heatmaps for aleatoric/epistemic/total uncertainty traces.",
    )
    parser.add_argument(
        "--submission-dir",
        default=None,
        help="Optional output directory for Sintel test .flo submission files.",
    )
    parser.add_argument("--json", action="store_true", help="Print metrics as JSON only.")
    return parser.parse_args()


def resolve_datasets(selection: str) -> List[str]:
    if selection == "all":
        return ["sintel_clean", "sintel_final", "kitti"]
    if selection == "sintel":
        return ["sintel_clean", "sintel_final"]
    if selection == "sintel_test":
        return ["sintel_test_clean", "sintel_test_final"]
    return [selection]


def _resolve_config_stage(config: TrainConfig, checkpoint: Mapping[str, Any], stage_name: Optional[str]) -> StageConfig:
    target_name = stage_name or checkpoint.get("stage_name")
    if target_name is not None:
        target_name = str(target_name)
        for stage in config.stages:
            if stage.name == target_name:
                return stage
        raise ValueError(f"Stage '{target_name}' not found in config '{config.experiment_name}'.")
    return config.stages[0]


def run_config_evaluation(
    args: argparse.Namespace,
    model: UniVecEDL,
    checkpoint: Mapping[str, Any],
    device: torch.device,
    *,
    use_niw: bool,
    use_sef: bool,
) -> Dict[str, Any]:
    config = get_train_config(args.config)
    checkpoint_runtime = _checkpoint_effective_runtime_mapping(checkpoint)
    checkpoint_loss = _checkpoint_effective_loss_mapping(checkpoint)
    checkpoint_effective_loaded = checkpoint_runtime is not None or checkpoint_loss is not None
    config.runtime = _overlay_dataclass(config.runtime, checkpoint_runtime)
    config.loss = _overlay_dataclass(config.loss, checkpoint_loss)
    config.runtime.use_niw = use_niw
    config.runtime.use_sef = use_sef
    if args.use_sef_iso is not None:
        config.runtime.use_sef_iso = bool(args.use_sef_iso)
    if args.sef_grad_mode is not None:
        config.runtime.sef_grad_mode = args.sef_grad_mode
    if args.evidential_mode is not None:
        config.runtime.evidential_mode = args.evidential_mode
    if args.flow_support_aggregation is not None:
        config.runtime.flow_support_aggregation = args.flow_support_aggregation
    if args.gaussian_use_base_mean is not None:
        config.runtime.gaussian_use_base_mean = bool(args.gaussian_use_base_mean)
    if args.gaussian_use_niw_mean is not None:
        config.runtime.gaussian_use_niw_mean = bool(args.gaussian_use_niw_mean)
    if config.runtime.gaussian_use_base_mean and config.runtime.gaussian_use_niw_mean:
        raise ValueError("--gaussian-use-base-mean and --gaussian-use-niw-mean are mutually exclusive.")
    if args.niw_r is not None:
        config.runtime.niw_r = args.niw_r
    if args.niw_eps is not None:
        config.runtime.niw_eps = args.niw_eps
    if args.niw_nu_max is not None:
        config.runtime.niw_nu_max = args.niw_nu_max
    if args.niw_nu_min is not None:
        config.runtime.niw_nu_min = args.niw_nu_min
    if args.niw_loss_weight is not None:
        config.loss = replace(
            config.loss,
            niw_loss_weight=args.niw_loss_weight,
            final_niw_weight=args.niw_loss_weight,
        )
    if args.niw_loss_warmup_steps is not None:
        config.loss = replace(config.loss, niw_loss_warmup_steps=args.niw_loss_warmup_steps)
    if args.niw_scale_prior_weight is not None:
        config.loss = replace(config.loss, niw_scale_prior_weight=args.niw_scale_prior_weight)
    if args.niw_scale_prior_tau is not None:
        config.loss = replace(config.loss, niw_scale_prior_tau=args.niw_scale_prior_tau)
    if args.sef_weight is not None:
        config.loss.sef_weight = args.sef_weight
    if args.sef_warmup_steps is not None:
        config.loss.sef_warmup_steps = args.sef_warmup_steps
    if args.sef_sigma_image is not None:
        config.loss.sef_sigma_image = args.sef_sigma_image
    if args.sef_sigma_vector is not None:
        config.loss.sef_sigma_vector = args.sef_sigma_vector
    if args.sef_eps is not None:
        config.loss.sef_eps = args.sef_eps
    if args.sef_detach_weights is not None:
        config.loss.sef_detach_weights = args.sef_detach_weights
    if args.sef_iso_weight is not None:
        config.loss.sef_iso_weight = args.sef_iso_weight
    if args.sef_iso_warmup_steps is not None:
        config.loss.sef_iso_warmup_steps = args.sef_iso_warmup_steps
    if args.sef_iso_delta is not None:
        config.loss.sef_iso_delta = args.sef_iso_delta
    if args.sef_iso_sigma_error is not None:
        config.loss.sef_iso_sigma_error = args.sef_iso_sigma_error
    if args.sef_iso_sigma_boundary is not None:
        config.loss.sef_iso_sigma_boundary = args.sef_iso_sigma_boundary
    config.runtime.use_niw, config.runtime.evidential_mode = _normalize_evidential_runtime(
        config.runtime.use_niw,
        config.runtime.evidential_mode,
    )
    if not config.runtime.use_niw:
        config.runtime.use_sef = False
        config.runtime.use_sef_iso = False
    stage = _resolve_config_stage(config, checkpoint, args.stage)
    stage_loss = _build_stage_loss_config(config.loss, stage)
    final_niw_loss_weight = _resolved_final_niw_weight(stage_loss) if config.runtime.use_niw else 0.0
    final_sef_weight = _resolved_sef_weight(stage_loss) if (config.runtime.use_niw and config.runtime.use_sef) else 0.0
    final_sef_iso_weight = _resolved_sef_iso_weight(stage_loss) if (config.runtime.use_niw and config.runtime.use_sef_iso) else 0.0
    _emit_config_resolution_log(
        named_config=args.config,
        checkpoint_effective_loaded=checkpoint_effective_loaded,
        cli_override_niw_loss_weight=args.niw_loss_weight is not None,
        cli_override_niw_loss_warmup_steps=args.niw_loss_warmup_steps is not None,
        cli_override_sef_weight=args.sef_weight is not None,
        cli_override_sef_warmup_steps=args.sef_warmup_steps is not None,
        cli_override_sef_iso_weight=args.sef_iso_weight is not None,
        cli_override_sef_iso_warmup_steps=args.sef_iso_warmup_steps is not None,
        final_niw_loss_weight=final_niw_loss_weight,
        final_niw_loss_warmup_steps=stage_loss.niw_loss_warmup_steps,
        final_sef_weight=final_sef_weight,
        final_sef_warmup_steps=stage_loss.sef_warmup_steps,
        final_sef_iso_weight=final_sef_iso_weight,
        final_sef_iso_warmup_steps=stage_loss.sef_iso_warmup_steps,
        final_use_niw=config.runtime.use_niw,
        final_use_sef=config.runtime.use_sef,
        final_use_sef_iso=config.runtime.use_sef_iso,
        final_evidential_mode=config.runtime.evidential_mode,
    )
    train_loader, val_loader = build_stage_dataloaders(stage)
    dataloader = train_loader if args.split == "train" else val_loader
    if dataloader is None:
        raise ValueError(f"Stage '{stage.name}' does not define a validation dataloader.")

    iters_per_scale = args.iters_per_scale if args.iters_per_scale is not None else stage.iters_per_scale
    criterion = _make_criterion(config, stage, device, use_niw=use_niw)
    max_flow = args.max_flow if args.max_flow is not None and args.max_flow > 0 else None

    if args.debug_one_batch:
        payload = debug_aligned_one_batch(
            model=model,
            criterion=criterion,
            dataloader=dataloader,
            device=device,
            amp=args.amp,
            iters_per_scale=iters_per_scale,
            use_niw=use_niw,
            max_flow=max_flow,
            batch_index=args.batch_index,
            sef_grad_mode=config.runtime.sef_grad_mode,
        )
        return {
            "checkpoint": str(args.checkpoint),
            "device": str(device),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "checkpoint_stage": checkpoint.get("stage_name"),
            "config": args.config,
            "stage": stage.name,
            "split": args.split,
            "iters_per_scale": iters_per_scale,
            "use_niw": use_niw,
            "use_sef": use_sef,
            "use_sef_iso": config.runtime.use_sef_iso,
            "max_flow": max_flow,
            "checkpoint_effective_config_loaded": checkpoint_effective_loaded,
            "final_niw_loss_weight": final_niw_loss_weight,
            "final_niw_loss_warmup_steps": stage_loss.niw_loss_warmup_steps,
            "final_sef_weight": final_sef_weight,
            "final_sef_warmup_steps": stage_loss.sef_warmup_steps,
            "final_sef_iso_weight": final_sef_iso_weight,
            "final_sef_iso_warmup_steps": stage_loss.sef_iso_warmup_steps,
            "eval_weight_mode": "fully_warmed",
            "debug_one_batch": payload,
        }

    metrics = evaluate_aligned_dataloader(
        model=model,
        criterion=criterion,
        dataloader=dataloader,
        device=device,
        amp=args.amp,
        iters_per_scale=iters_per_scale,
        use_niw=use_niw,
        max_flow=max_flow,
        max_steps=args.max_steps,
        sef_grad_mode=config.runtime.sef_grad_mode,
    )
    return {
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_stage": checkpoint.get("stage_name"),
        "config": args.config,
        "stage": stage.name,
        "split": args.split,
        "iters_per_scale": iters_per_scale,
        "use_niw": use_niw,
        "use_sef": use_sef,
        "use_sef_iso": config.runtime.use_sef_iso,
        "max_flow": max_flow,
        "checkpoint_effective_config_loaded": checkpoint_effective_loaded,
        "final_niw_loss_weight": final_niw_loss_weight,
        "final_niw_loss_warmup_steps": stage_loss.niw_loss_warmup_steps,
        "final_sef_weight": final_sef_weight,
        "final_sef_warmup_steps": stage_loss.sef_warmup_steps,
        "final_sef_iso_weight": final_sef_iso_weight,
        "final_sef_iso_warmup_steps": stage_loss.sef_iso_warmup_steps,
        "eval_weight_mode": "fully_warmed",
        "results": metrics,
    }


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint_path = Path(args.checkpoint)
    _require(checkpoint_path.exists(), f"Checkpoint not found: {checkpoint_path}")

    model, checkpoint = load_checkpoint_model(checkpoint_path, device)
    checkpoint_runtime = _checkpoint_effective_runtime_mapping(checkpoint)
    checkpoint_use_niw = bool(checkpoint_runtime.get("use_niw", False)) if isinstance(checkpoint_runtime, Mapping) else False
    checkpoint_use_sef = bool(checkpoint_runtime.get("use_sef", False)) if isinstance(checkpoint_runtime, Mapping) else False
    checkpoint_use_sef_iso = bool(checkpoint_runtime.get("use_sef_iso", False)) if isinstance(checkpoint_runtime, Mapping) else False
    use_niw = checkpoint_use_niw if args.use_niw is None else bool(args.use_niw)
    use_sef = checkpoint_use_sef if args.use_sef is None else bool(args.use_sef)
    use_sef_iso = checkpoint_use_sef_iso if args.use_sef_iso is None else bool(args.use_sef_iso)
    if args.evidential_mode is not None:
        model.evidential_mode = args.evidential_mode
    if args.flow_support_aggregation is not None:
        model.flow_support_aggregation = args.flow_support_aggregation
    if args.gaussian_use_base_mean is not None:
        model.gaussian_use_base_mean = bool(args.gaussian_use_base_mean)
    if args.gaussian_use_niw_mean is not None:
        model.gaussian_use_niw_mean = bool(args.gaussian_use_niw_mean)
    if getattr(model, "gaussian_use_base_mean", False) and getattr(model, "gaussian_use_niw_mean", False):
        raise ValueError("--gaussian-use-base-mean and --gaussian-use-niw-mean are mutually exclusive.")
    use_niw, model.evidential_mode = _normalize_evidential_runtime(use_niw, model.evidential_mode)
    if not use_niw:
        use_sef = False
        use_sef_iso = False
    if args.niw_r is not None:
        model.niw_r = args.niw_r
    if args.niw_eps is not None:
        model.niw_eps = args.niw_eps
    if args.niw_nu_max is not None:
        model.niw_nu_max = args.niw_nu_max
    if args.niw_nu_min is not None:
        model.niw_nu_min = args.niw_nu_min
    if args.config is not None:
        args.use_sef_iso = use_sef_iso
        results = run_config_evaluation(args, model, checkpoint, device, use_niw=use_niw, use_sef=use_sef)
        if args.json or args.debug_one_batch:
            print(json.dumps(results, indent=2))
            return
        metrics = results["results"]
        print(
            f"checkpoint={results['checkpoint']} device={results['device']} "
            f"checkpoint_epoch={results['checkpoint_epoch']} checkpoint_stage={results['checkpoint_stage']}"
        )
        print(
            f"[eval] config={results['config']} stage={results['stage']} split={results['split']} "
            f"samples={int(metrics['samples'])} val_loss={metrics['val_loss']:.6f} "
            f"val_epe={metrics['val_epe']:.6f} val_valid_ratio={metrics['val_valid_ratio']:.6f} "
            f"val_valid_count={metrics['val_valid_count']:.1f} "
            f"loss_multiscale={metrics['loss_multiscale']:.6f} "
            f"loss_final_mean={metrics['loss_final_mean']:.6f} "
            f"loss_final_niw={metrics['loss_final_niw']:.6f}"
        )
        return

    iters_per_scale = resolve_iters_per_scale(checkpoint, args.iters_per_scale)
    dataset_names = resolve_datasets(args.dataset)

    results: Dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_stage": checkpoint.get("stage_name"),
        "iters_per_scale": iters_per_scale,
        "results": [],
    }

    for dataset_name in dataset_names:
        dataloader = build_eval_loader(
            dataset_name=dataset_name,
            sintel_root=Path(args.sintel_root),
            kitti_root=Path(args.kitti_root),
            num_workers=args.num_workers,
        )
        if dataset_name.startswith("sintel_test_"):
            _require(args.submission_dir is not None, "--submission-dir is required for Sintel test export.")
            metrics = export_sintel_submission(
                model=model,
                dataloader=dataloader,
                device=device,
                amp=args.amp,
                dataset_name=dataset_name,
                iters_per_scale=iters_per_scale,
                use_niw=use_niw,
                submission_dir=Path(args.submission_dir),
                max_steps=args.max_steps,
            )
            results["results"].append(metrics)
            continue
        metrics = evaluate_dataset(
            model=model,
            dataloader=dataloader,
            device=device,
            amp=args.amp,
            dataset_name=dataset_name,
            iters_per_scale=iters_per_scale,
            use_niw=use_niw,
            max_flow=args.max_flow if args.max_flow is not None and args.max_flow > 0 else None,
            save_output_dir=Path(args.save_output_dir) if args.save_output_dir else None,
            save_heatmaps=args.save_heatmaps,
        )
        results["results"].append(metrics)

    if args.json:
        print(json.dumps(results, indent=2))
        return

    print(f"checkpoint={results['checkpoint']} device={results['device']}")
    if results["checkpoint_epoch"] is not None or results["checkpoint_stage"] is not None:
        print(
            f"checkpoint_epoch={results['checkpoint_epoch']} "
            f"checkpoint_stage={results['checkpoint_stage']} "
            f"iters_per_scale={results['iters_per_scale']}"
        )
    for metrics in results["results"]:
        if "val_epe" not in metrics:
            print(
                f"[export] dataset={metrics['dataset']} written={metrics['written']} "
                f"submission_dir={metrics['submission_dir']}"
            )
            continue
        message = (
            f"[eval] dataset={metrics['dataset']} samples={metrics['samples']} "
            f"valid_pixels={metrics['valid_pixels']} "
            f"val_epe={metrics['val_epe']:.6f} "
            f"val_valid_ratio={metrics['val_valid_ratio']:.6f} "
            f"val_valid_count={metrics['val_valid_count']} "
            f"Fl-all={metrics['fl_all']:.4f}%"
        )
        if "total_unc_mean" in metrics:
            message += (
                f" aleatoric={metrics['aleatoric_unc_mean']:.6f}"
                f" epistemic={metrics['epistemic_unc_mean']:.6f}"
                f" total_unc={metrics['total_unc_mean']:.6f}"
            )
        print(message)


if __name__ == "__main__":
    main()

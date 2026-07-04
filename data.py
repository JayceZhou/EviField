"""Data pipeline for EviField training and evaluation."""

from __future__ import annotations

import json
import math
import random
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler, WeightedRandomSampler

from config import AugmentationConfig, DatasetSourceConfig, StageConfig, VectorSemantics
from ltem_color import domain_color_to_vector_field
from ltem_sample_discovery import discover_ltem_sample_bundles

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None

try:
    import cv2
except ImportError:  # pragma: no cover - optional dependency
    cv2 = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional dependency
    Image = None


EPS = 1e-6


@dataclass
class SampleRecord:
    """One dataset sample before tensor loading."""

    images: List[str]
    target: Optional[str]
    valid_mask: Optional[str]
    occlusion: Optional[str]
    task_type: str
    meta: Dict[str, Any]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _vector_resize(field: Tensor, size: Tuple[int, int], semantics: VectorSemantics) -> Tensor:
    """Resize vector fields with semantics-aware magnitude handling.

    Assumption for LTEM:
    `axis_aligned_physical` means vectors are physical components expressed in the image
    x/y basis. Resizing only resamples the field, while flips still negate the mirrored
    component because the image axis direction changes under reflection.
    """
    _require(field.ndim == 3 and field.shape[0] == 2, f"Expected field [2, H, W], got {tuple(field.shape)}.")
    if field.shape[-2:] == size:
        return field
    target_h, target_w = size
    source_h, source_w = field.shape[-2:]
    resized = F.interpolate(field.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)
    if semantics == "axis_aligned_physical":
        return resized
    scale_x = target_w / max(source_w, 1)
    scale_y = target_h / max(source_h, 1)
    resized[0] = resized[0] * scale_x
    resized[1] = resized[1] * scale_y
    return resized


def _mask_resize(mask: Tensor, size: Tuple[int, int]) -> Tensor:
    if mask.shape[-2:] == size:
        return mask
    return F.interpolate(mask.unsqueeze(0), size=size, mode="nearest").squeeze(0)


def _image_resize(image: Tensor, size: Tuple[int, int]) -> Tensor:
    if image.shape[-2:] == size:
        return image
    return F.interpolate(image.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)


def _resize_sparse_flow(
    field: Tensor,
    valid_mask: Tensor,
    size: Tuple[int, int],
    semantics: VectorSemantics,
) -> Tuple[Tensor, Tensor]:
    """Resize sparse flow fields by rescaling valid vectors and rasterizing them.

    This is closer to the sparse-flow handling used by common optical-flow loaders
    than dense bilinear interpolation over invalid regions.
    """
    _require(field.ndim == 3 and field.shape[0] == 2, f"Expected field [2, H, W], got {tuple(field.shape)}.")
    _require(valid_mask.ndim == 3 and valid_mask.shape[0] == 1, f"Expected valid mask [1, H, W], got {tuple(valid_mask.shape)}.")
    if field.shape[-2:] == size:
        return field, valid_mask

    target_h, target_w = size
    source_h, source_w = field.shape[-2:]
    scale_x = target_w / max(source_w, 1)
    scale_y = target_h / max(source_h, 1)

    valid = (valid_mask[0] > 0.5) & torch.isfinite(field).all(dim=0)
    if not bool(valid.any().item()):
        empty_flow = torch.zeros(2, target_h, target_w, dtype=field.dtype, device=field.device)
        empty_mask = torch.zeros(1, target_h, target_w, dtype=valid_mask.dtype, device=valid_mask.device)
        return empty_flow, empty_mask

    yy, xx = torch.where(valid)
    flow_x = field[0, yy, xx]
    flow_y = field[1, yy, xx]
    if semantics != "axis_aligned_physical":
        flow_x = flow_x * scale_x
        flow_y = flow_y * scale_y

    yy_new = torch.round((yy.to(field.dtype) + 0.5) * scale_y - 0.5).long().clamp_(0, target_h - 1)
    xx_new = torch.round((xx.to(field.dtype) + 0.5) * scale_x - 0.5).long().clamp_(0, target_w - 1)
    linear_index = yy_new * target_w + xx_new

    flat_size = target_h * target_w
    sum_x = torch.zeros(flat_size, dtype=field.dtype, device=field.device)
    sum_y = torch.zeros(flat_size, dtype=field.dtype, device=field.device)
    count = torch.zeros(flat_size, dtype=field.dtype, device=field.device)
    ones = torch.ones_like(flow_x, dtype=field.dtype)

    sum_x.index_add_(0, linear_index, flow_x)
    sum_y.index_add_(0, linear_index, flow_y)
    count.index_add_(0, linear_index, ones)

    nonzero = count > 0
    resized_flow = torch.zeros(2, flat_size, dtype=field.dtype, device=field.device)
    resized_flow[0, nonzero] = sum_x[nonzero] / count[nonzero]
    resized_flow[1, nonzero] = sum_y[nonzero] / count[nonzero]
    resized_valid = nonzero.to(valid_mask.dtype).unsqueeze(0)
    return resized_flow.view(2, target_h, target_w), resized_valid.view(1, target_h, target_w)


def _vector_resize_metadata(
    source_size: Tuple[int, int],
    target_size: Tuple[int, int],
    semantics: VectorSemantics,
) -> Dict[str, Any]:
    source_h, source_w = source_size
    target_h, target_w = target_size
    image_scale_x = target_w / max(source_w, 1)
    image_scale_y = target_h / max(source_h, 1)
    if semantics == "axis_aligned_physical":
        vector_scale_x = 1.0
        vector_scale_y = 1.0
        semantics_family = "physical"
    else:
        vector_scale_x = image_scale_x
        vector_scale_y = image_scale_y
        semantics_family = "optical_flow"
    return {
        "input_size": [int(source_h), int(source_w)],
        "output_size": [int(target_h), int(target_w)],
        "image_scale_factor": {"x": float(image_scale_x), "y": float(image_scale_y)},
        "flow_scale_factor": {"x": float(vector_scale_x), "y": float(vector_scale_y)},
        "vector_semantics": semantics,
        "vector_semantics_family": semantics_family,
    }


def _tensor_from_numpy(array: Any) -> Tensor:
    if np is None:
        raise ImportError("NumPy is required to load .npy/.npz/.pfm/.flo-based data formats.")
    if hasattr(array, "flags") and not array.flags.writeable:
        array = array.copy()
    return torch.from_numpy(array)


def _load_flo(path: Path) -> Tensor:
    _require(np is not None, "NumPy is required to load .flo files.")
    with path.open("rb") as handle:
        magic = struct.unpack("f", handle.read(4))[0]
        _require(abs(magic - 202021.25) < 1e-4, f"Invalid .flo file: {path}")
        width = struct.unpack("i", handle.read(4))[0]
        height = struct.unpack("i", handle.read(4))[0]
        data = np.frombuffer(handle.read(width * height * 8), dtype=np.float32)
    data = data.reshape(height, width, 2)
    return _tensor_from_numpy(data).permute(2, 0, 1).contiguous()


def _load_pfm(path: Path) -> Tensor:
    if np is None:
        raise ImportError("NumPy is required to load .pfm files.")
    with path.open("rb") as handle:
        header = handle.readline().decode("latin-1").rstrip()
        color = header == "PF"
        _require(color or header == "Pf", f"Invalid .pfm header in {path}.")
        dims = handle.readline().decode("latin-1").strip()
        while dims.startswith("#"):
            dims = handle.readline().decode("latin-1").strip()
        width, height = map(int, dims.split())
        scale = float(handle.readline().decode("latin-1").strip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(handle, endian + "f")
        channels = 3 if color else 1
        data = np.reshape(data, (height, width, channels))
    data = np.flipud(data)
    tensor = _tensor_from_numpy(data.copy())
    if channels == 1:
        tensor = tensor.unsqueeze(-1)
    tensor = tensor[..., :2].permute(2, 0, 1).contiguous()
    _require(tensor.shape[0] == 2, f"Expected 2 channels from .pfm target, got {tensor.shape[0]} in {path}.")
    return tensor


def _load_png_flow(path: Path) -> Tuple[Tensor, Tensor]:
    _require(cv2 is not None and np is not None, "OpenCV and NumPy are required to load KITTI/HD1K flow PNG targets.")
    array = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    _require(array is not None, f"Failed to read flow PNG at {path}.")
    _require(array.ndim == 3 and array.shape[2] == 3, f"Expected 3-channel flow PNG at {path}, got shape {array.shape}.")
    array = array.astype(np.float32)
    flow_x = (array[..., 2] - 2**15) / 64.0
    flow_y = (array[..., 1] - 2**15) / 64.0
    valid = (array[..., 0] > 0).astype(np.float32)
    flow = np.stack([flow_x, flow_y], axis=0)
    return _tensor_from_numpy(flow.copy()), _tensor_from_numpy(valid[None, ...].copy())


def _ensure_chw_tensor(tensor: Tensor, channels: Optional[int] = None) -> Tensor:
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 3 and tensor.shape[0] not in {1, 2, 3, 4} and tensor.shape[-1] in {1, 2, 3, 4}:
        tensor = tensor.permute(2, 0, 1)
    _require(tensor.ndim == 3, f"Expected 3D tensor after conversion, got {tuple(tensor.shape)}.")
    if channels is not None and tensor.shape[0] != channels:
        raise ValueError(f"Expected tensor with {channels} channels, got {tensor.shape[0]}.")
    return tensor.contiguous().float()


def _load_image_tensor(path: Path, expected_channels: Optional[int] = None) -> Tensor:
    suffix = path.suffix.lower()
    if suffix in {".pt", ".pth"}:
        loaded = torch.load(path, map_location="cpu")
        if isinstance(loaded, dict):
            if "image" in loaded:
                loaded = loaded["image"]
            elif "tensor" in loaded:
                loaded = loaded["tensor"]
            else:
                raise ValueError(f"Unsupported tensor dict format for image at {path}.")
        tensor = torch.as_tensor(loaded)
        tensor = _ensure_chw_tensor(tensor)
        return _match_image_channels(tensor, expected_channels) if expected_channels is not None else tensor
    if suffix in {".npy", ".npz"}:
        _require(np is not None, "NumPy is required to load image arrays.")
        loaded = np.load(path)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            key = "image" if "image" in loaded else next(iter(loaded.files))
            loaded = loaded[key]
        tensor = _ensure_chw_tensor(_tensor_from_numpy(loaded))
        return _match_image_channels(tensor, expected_channels) if expected_channels is not None else tensor
    if Image is None:
        raise ImportError(f"Pillow is required to load image file {path}.")
    image = Image.open(path)
    if expected_channels == 3:
        image = image.convert("RGB")
    elif expected_channels == 1:
        image = image.convert("L")
    array = np.array(image, copy=True) if np is not None else None
    if array is None:
        raise ImportError("NumPy is required to convert image files into tensors.")
    tensor = _tensor_from_numpy(array)
    tensor = _ensure_chw_tensor(tensor)
    if tensor.dtype.is_floating_point:
        tensor = tensor.float()
    return _match_image_channels(tensor, expected_channels) if expected_channels is not None else tensor


def _match_image_channels(image: Tensor, expected_channels: int) -> Tensor:
    image = _ensure_chw_tensor(image)
    channels = image.shape[0]
    if channels == expected_channels:
        return image
    if expected_channels == 3:
        if channels == 1:
            return image.repeat(3, 1, 1)
        if channels >= 3:
            return image[:3]
    if expected_channels == 1:
        if channels >= 1:
            return image[:1]
    raise ValueError(
        f"Unable to adapt image with {channels} channels to expected {expected_channels} channels."
    )


def _load_target_tensor(path: Path) -> Tuple[Tensor, Optional[Tensor]]:
    suffix = path.suffix.lower()
    if suffix == ".flo":
        return _load_flo(path), None
    if suffix == ".pfm":
        return _load_pfm(path), None
    if suffix in {".pt", ".pth"}:
        loaded = torch.load(path, map_location="cpu")
        mask = None
        if isinstance(loaded, dict):
            if "target" in loaded:
                mask = loaded.get("valid_mask")
                loaded = loaded["target"]
            elif "field" in loaded:
                mask = loaded.get("valid_mask")
                loaded = loaded["field"]
            else:
                raise ValueError(f"Unsupported tensor dict format for target at {path}.")
        target = _ensure_chw_tensor(torch.as_tensor(loaded), channels=2)
        if mask is None:
            return target, None
        return target, _ensure_chw_tensor(torch.as_tensor(mask), channels=1)
    if suffix in {".npy", ".npz"}:
        _require(np is not None, "NumPy is required to load target arrays.")
        loaded = np.load(path, allow_pickle=False)
        mask = None
        if isinstance(loaded, np.lib.npyio.NpzFile):
            key = "target" if "target" in loaded else ("field" if "field" in loaded else next(iter(loaded.files)))
            mask = loaded["valid_mask"] if "valid_mask" in loaded else None
            loaded = loaded[key]
        target = _ensure_chw_tensor(_tensor_from_numpy(loaded), channels=2)
        if mask is None:
            return target, None
        return target, _ensure_chw_tensor(_tensor_from_numpy(mask), channels=1)
    if suffix == ".png":
        return _load_png_flow(path)
    raise ValueError(f"Unsupported target format '{suffix}' for {path}.")


def _load_ltem_color_target_tensor(path: Path) -> Tuple[Tensor, Tensor]:
    image = _load_image_tensor(path, expected_channels=3)
    image = image.float() / 255.0 if image.max() > 1.0 else image.float()
    target, valid_mask = domain_color_to_vector_field(image)
    return target, valid_mask


def normalize_optical_flow_image(image: Tensor) -> Tensor:
    image = image.float()
    if image.numel() == 0:
        return image
    if float(image.min().item()) < 0.0:
        return image
    if float(image.max().item()) > 1.0:
        image = image / 255.0
    return image * 2.0 - 1.0


def _sanitize_target_and_mask(target: Tensor, valid_mask: Optional[Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
    finite_mask = torch.isfinite(target).all(dim=0, keepdim=True)
    if bool(finite_mask.all().item()):
        return target, valid_mask
    safe_target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    finite_mask = finite_mask.float()
    if valid_mask is None:
        return safe_target, finite_mask
    safe_mask = torch.nan_to_num(valid_mask.float(), nan=0.0, posinf=0.0, neginf=0.0)
    return safe_target, safe_mask * finite_mask


def _load_mask_tensor(path: Path) -> Tensor:
    suffix = path.suffix.lower()
    if suffix in {".pt", ".pth"}:
        return _ensure_chw_tensor(torch.as_tensor(torch.load(path, map_location="cpu")), channels=1)
    if suffix in {".npy", ".npz"}:
        _require(np is not None, "NumPy is required to load mask arrays.")
        loaded = np.load(path)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            key = "valid_mask" if "valid_mask" in loaded else next(iter(loaded.files))
            loaded = loaded[key]
        return _ensure_chw_tensor(_tensor_from_numpy(loaded), channels=1)
    if Image is None or np is None:
        raise ImportError(f"Pillow and NumPy are required to load mask file {path}.")
    array = np.array(Image.open(path), copy=True).astype("float32")
    return _ensure_chw_tensor(_tensor_from_numpy(array > 0), channels=1)


def _load_occlusion_as_noc_valid(path: Path) -> Tensor:
    """Convert Sintel-style occlusion masks into non-occluded valid masks."""
    occluded = _load_mask_tensor(path).float()
    return 1.0 - occluded.clamp(0.0, 1.0)


def _resolve_path(raw_path: str, source: DatasetSourceConfig, manifest_parent: Optional[Path]) -> str:
    path = Path(raw_path)
    if path.is_absolute():
        return str(path)
    if manifest_parent is not None:
        candidate = (manifest_parent / path).resolve()
        if candidate.exists():
            return str(candidate)
    if source.root:
        return str((Path(source.root) / path).resolve())
    return str(path.resolve())


def _load_manifest_records(source: DatasetSourceConfig) -> List[SampleRecord]:
    _require(source.manifest is not None and str(source.manifest).strip() != "", f"Manifest path is empty for dataset '{source.name}'.")
    manifest_path = Path(source.manifest)
    _require(manifest_path.exists(), f"Manifest not found for dataset '{source.name}': {manifest_path}")
    _require(manifest_path.is_file(), f"Manifest path for dataset '{source.name}' is not a file: {manifest_path}")
    manifest_parent = manifest_path.parent.resolve()
    if manifest_path.suffix.lower() == ".jsonl":
        entries = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    else:
        payload = json.loads(manifest_path.read_text())
        entries = payload["samples"] if isinstance(payload, dict) and "samples" in payload else payload
    records: List[SampleRecord] = []
    for index, entry in enumerate(entries):
        meta = dict(entry.get("meta", {}))
        meta.setdefault("sample_id", entry.get("sample_id", f"{source.name}:{source.split}:{index:06d}"))
        entry_task_type = entry.get("task_type")
        if entry_task_type is not None:
            _require(
                entry_task_type == source.task_type,
                "Manifest sample task_type must match its dataset source task_type. "
                f"Dataset='{source.name}' source_task_type='{source.task_type}' "
                f"sample_id='{meta['sample_id']}' entry_task_type='{entry_task_type}'.",
            )
        records.append(
            SampleRecord(
                images=[_resolve_path(path, source, manifest_parent) for path in entry["images"]],
                target=_resolve_path(entry["target"], source, manifest_parent) if entry.get("target") else None,
                valid_mask=_resolve_path(entry["valid_mask"], source, manifest_parent) if entry.get("valid_mask") else None,
                occlusion=_resolve_path(entry["occlusion"], source, manifest_parent) if entry.get("occlusion") else None,
                task_type=source.task_type,
                meta=meta,
            )
        )
    return records


def _split_name(split: str) -> str:
    normalized = split.lower()
    if normalized in {"train", "training"}:
        return "train"
    if normalized in {"val", "valid", "validation"}:
        return "val"
    if normalized in {"test", "testing"}:
        return "test"
    return normalized


def _partition_records(
    records: Sequence[SampleRecord],
    split: str,
    val_ratio: float = 0.1,
    group_by_scene: bool = False,
) -> List[SampleRecord]:
    normalized = _split_name(split)
    if normalized == "test":
        return list(records)

    if not group_by_scene:
        cutoff = max(1, int(round((1.0 - val_ratio) * len(records))))
        return list(records[:cutoff]) if normalized == "train" else list(records[cutoff:])

    scene_order: List[str] = []
    scene_to_records: Dict[str, List[SampleRecord]] = {}
    for record in records:
        scene = str(record.meta.get("scene", "default"))
        if scene not in scene_to_records:
            scene_order.append(scene)
            scene_to_records[scene] = []
        scene_to_records[scene].append(record)

    cutoff = max(1, int(round((1.0 - val_ratio) * len(scene_order))))
    selected = scene_order[:cutoff] if normalized == "train" else scene_order[cutoff:]
    return [record for scene in selected for record in scene_to_records[scene]]


def _uniform_subset(records: Sequence[SampleRecord], subset_size: int) -> List[SampleRecord]:
    if len(records) <= subset_size:
        return list(records)
    stride = max(len(records) // subset_size, 1)
    sampled = list(records)[::stride]
    return sampled[:subset_size]


def _normalized_dataset_name(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "")


def _find_existing_path(candidates: Sequence[Path]) -> Optional[Path]:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _resolve_chairs_data_root(root: Path) -> Path:
    return _find_existing_path([root / "data", root]) or root


def _find_chairs_split_file(root: Path) -> Optional[Path]:
    candidates = [
        Path(__file__).with_name("chairs_split.txt"),
        root / "chairs_split.txt",
        root.parent / "chairs_split.txt",
    ]
    return _find_existing_path(candidates)


def _discover_flyingchairs(source: DatasetSourceConfig) -> List[SampleRecord]:
    root = _resolve_chairs_data_root(Path(source.root))
    _require(root.exists(), f"Dataset root does not exist for '{source.name}': {root}")
    images = sorted(root.glob("*.ppm"))
    flows = sorted(root.glob("*.flo"))
    _require(len(images) // 2 == len(flows) and len(flows) > 0, f"Could not match FlyingChairs image/flow pairs under {root}.")
    split_file = _find_chairs_split_file(root)
    split_flags: Optional[List[int]] = None
    if split_file is not None and np is not None:
        split_flags = np.loadtxt(split_file, dtype=np.int32).tolist()

    records: List[SampleRecord] = []
    for index, flow in enumerate(flows):
        normalized_split = _split_name(source.split)
        if split_flags is not None:
            flag = split_flags[index]
            include = (normalized_split == "train" and flag == 1) or (normalized_split == "val" and flag == 2) or normalized_split == "test"
            if not include:
                continue
        img1 = images[2 * index]
        img2 = images[2 * index + 1]
        if not img1.exists() or not img2.exists():
            continue
        records.append(
            SampleRecord(
                images=[str(img1), str(img2)],
                target=str(flow),
                valid_mask=None,
                occlusion=None,
                task_type="optical_flow",
                meta={"sample_id": flow.stem, "dataset": source.name},
            )
        )
    _require(records, f"No FlyingChairs samples discovered under {root}.")
    if split_flags is None:
        return _partition_records(records, source.split, val_ratio=0.1, group_by_scene=False)
    return records


def _discover_flyingthings3d(source: DatasetSourceConfig) -> List[SampleRecord]:
    root = Path(source.root)
    _require(root.exists(), f"Dataset root does not exist for '{source.name}': {root}")
    normalized_split = _split_name(source.split)
    split_dir = "TRAIN" if normalized_split == "train" else "TEST"
    if not (root / "frames_cleanpass" / split_dir).exists():
        split_dir = "TRAIN"

    requested_passes = source.render_passes or ("frames_cleanpass", "frames_finalpass")
    render_passes = [name for name in requested_passes if (root / name / split_dir).exists()]
    _require(render_passes, f"No FlyingThings3D render passes found under {root}.")

    records: List[SampleRecord] = []
    for render_pass in render_passes:
        image_dirs = sorted((root / render_pass / split_dir).glob("*/*"))
        flow_dirs = sorted((root / "optical_flow" / split_dir).glob("*/*"))
        for cam in ("left",):
            for direction in ("into_future", "into_past"):
                cam_image_dirs = [path / cam for path in image_dirs if (path / cam).exists()]
                cam_flow_dirs = [path / direction / cam for path in flow_dirs if (path / direction / cam).exists()]
                for idir, fdir in zip(cam_image_dirs, cam_flow_dirs):
                    images = sorted(idir.glob("*.png"))
                    flows = sorted(fdir.glob("*.pfm"))
                    for index in range(len(flows) - 1):
                        if direction == "into_future":
                            image_pair = [str(images[index]), str(images[index + 1])]
                            flow_path = str(flows[index])
                        else:
                            image_pair = [str(images[index + 1]), str(images[index])]
                            flow_path = str(flows[index + 1])
                        records.append(
                            SampleRecord(
                                images=image_pair,
                                target=flow_path,
                                valid_mask=None,
                                occlusion=None,
                                task_type="optical_flow",
                                meta={
                                    "sample_id": f"{render_pass}:{idir.parent.name}:{cam}:{direction}:{index:06d}",
                                    "dataset": source.name,
                                    "render_pass": render_pass,
                                    "camera": cam,
                                    "direction": direction,
                                    "scene": idir.parent.name,
                                    "subset": split_dir,
                                },
                            )
                        )
    _require(records, f"No FlyingThings3D samples discovered under {root}.")
    if normalized_split == "val" and split_dir == "TEST":
        return _uniform_subset(records, subset_size=1024)
    if normalized_split == "val":
        return _partition_records(records, source.split, val_ratio=0.1, group_by_scene=True)
    return records


def _discover_sintel(source: DatasetSourceConfig) -> List[SampleRecord]:
    root = Path(source.root)
    _require(root.exists(), f"Dataset root does not exist for '{source.name}': {root}")
    normalized_split = _split_name(source.split)
    subset_dir = "test" if normalized_split == "test" else "training"
    render_passes = [name for name in ("clean", "final") if (root / subset_dir / name).exists()]
    _require(render_passes, f"No Sintel clean/final directories found under {root / subset_dir}.")

    flow_root = root / subset_dir / "flow"
    occlusion_root = root / subset_dir / "occlusions"
    has_occlusion = occlusion_root.exists()
    records: List[SampleRecord] = []
    for render_pass in render_passes:
        image_root = root / subset_dir / render_pass
        for scene_dir in sorted(path for path in image_root.iterdir() if path.is_dir()):
            images = sorted(scene_dir.glob("*.png"))
            flows = sorted((flow_root / scene_dir.name).glob("*.flo")) if flow_root.exists() else []
            occlusions = sorted((occlusion_root / scene_dir.name).glob("*.png")) if has_occlusion else []
            for index in range(len(images) - 1):
                records.append(
                    SampleRecord(
                        images=[str(images[index]), str(images[index + 1])],
                        target=str(flows[index]) if index < len(flows) else None,
                        valid_mask=None,
                        occlusion=str(occlusions[index]) if index < len(occlusions) else None,
                        task_type="optical_flow",
                        meta={
                            "sample_id": f"{render_pass}:{scene_dir.name}:{index:06d}",
                            "dataset": source.name,
                            "render_pass": render_pass,
                            "scene": scene_dir.name,
                            "subset": subset_dir,
                        },
                    )
                )
    _require(records, f"No Sintel samples discovered under {root}.")
    if normalized_split == "test":
        return records
    return _partition_records(records, source.split, val_ratio=0.2, group_by_scene=True)


def _discover_kitti(source: DatasetSourceConfig) -> List[SampleRecord]:
    root = Path(source.root)
    _require(root.exists(), f"Dataset root does not exist for '{source.name}': {root}")
    normalized_split = _split_name(source.split)
    subset_dir = "testing" if normalized_split == "test" else "training"
    subset_root = root / subset_dir
    _require(subset_root.exists(), f"Expected KITTI subset directory at {subset_root}.")
    images1 = sorted((subset_root / "image_2").glob("*_10.png"))
    images2 = sorted((subset_root / "image_2").glob("*_11.png"))
    flows = sorted((subset_root / "flow_occ").glob("*_10.png")) if (subset_root / "flow_occ").exists() else []

    records: List[SampleRecord] = []
    for index, (img1, img2) in enumerate(zip(images1, images2)):
        records.append(
            SampleRecord(
                images=[str(img1), str(img2)],
                target=str(flows[index]) if index < len(flows) else None,
                valid_mask=None,
                occlusion=None,
                task_type="optical_flow",
                meta={
                    "sample_id": img1.stem,
                    "dataset": source.name,
                    "frame_id": img1.name,
                    "subset": subset_dir,
                },
            )
        )
    _require(records, f"No KITTI samples discovered under {subset_root}.")
    if normalized_split == "test":
        return records
    return _partition_records(records, source.split, val_ratio=0.2, group_by_scene=False)


def _discover_hd1k(source: DatasetSourceConfig) -> List[SampleRecord]:
    root = Path(source.root)
    _require(root.exists(), f"Dataset root does not exist for '{source.name}': {root}")
    flow_root = root / "hd1k_flow_gt" / "flow_occ"
    image_root = root / "hd1k_input" / "image_2"
    records: List[SampleRecord] = []
    seq_index = 0
    while True:
        flows = sorted(flow_root.glob(f"{seq_index:06d}_*.png"))
        images = sorted(image_root.glob(f"{seq_index:06d}_*.png"))
        if len(flows) == 0:
            break
        for index in range(len(flows) - 1):
            records.append(
                SampleRecord(
                    images=[str(images[index]), str(images[index + 1])],
                    target=str(flows[index]),
                    valid_mask=None,
                    occlusion=None,
                    task_type="optical_flow",
                    meta={
                        "sample_id": f"hd1k:{seq_index:06d}:{index:06d}",
                        "dataset": source.name,
                        "scene": f"{seq_index:06d}",
                    },
                )
            )
        seq_index += 1
    _require(records, f"No HD1K samples discovered under {root}.")
    return _partition_records(records, source.split, val_ratio=0.2, group_by_scene=True)


def _discover_ltem_color_domains(source: DatasetSourceConfig) -> List[SampleRecord]:
    root = Path(source.root)
    _require(root.exists(), f"Dataset root does not exist for '{source.name}': {root}")
    bundles = discover_ltem_sample_bundles(root, image_suffixes=source.image_suffixes)
    records: List[SampleRecord] = []
    for bundle in bundles:
        records.append(
            SampleRecord(
                images=[
                    bundle.under_path,
                    bundle.focus_path,
                    bundle.over_path,
                ],
                target=bundle.color_path,
                valid_mask=None,
                occlusion=None,
                task_type="ltem",
                meta={
                    "sample_id": bundle.sample_id,
                    "dataset": source.name,
                    "label_encoding": "ltem_domain_color_hue_unit_vector",
                    "input_order": ["U", "I", "O"],
                    "inner_potential": bundle.inner_potential,
                    "inner_potential_index": bundle.inner_potential_index,
                    "base_id": bundle.base_id,
                    "group_id": bundle.group_id,
                    "canonical_sample_id": bundle.canonical_sample_id,
                    "canonical_images": [
                        bundle.canonical_under_path,
                        bundle.canonical_focus_path,
                        bundle.canonical_over_path,
                    ],
                    "dmi_type": bundle.dmi_type,
                    "scene": bundle.base_id,
                },
            )
        )
    return _partition_records(records, source.split, val_ratio=0.2, group_by_scene=True)


def _discover_records(source: DatasetSourceConfig) -> List[SampleRecord]:
    manifest_path = Path(source.manifest) if source.manifest is not None and str(source.manifest).strip() != "" else None
    if source.discovery == "synthetic":
        return []
    if manifest_path is not None and manifest_path.is_file():
        return _load_manifest_records(source)
    if source.discovery == "manifest":
        raise ValueError(
            f"Manifest-based dataset '{source.name}' requires a valid manifest file, "
            f"but received: {manifest_path!s}"
        )
    if source.discovery == "auto":
        dataset_name = _normalized_dataset_name(source.name)
        if dataset_name == "flyingchairs":
            return _discover_flyingchairs(source)
        if dataset_name == "flyingthings3d":
            return _discover_flyingthings3d(source)
        if dataset_name == "sintel":
            return _discover_sintel(source)
        if dataset_name == "kitti":
            return _discover_kitti(source)
        if dataset_name == "hd1k":
            return _discover_hd1k(source)
        if dataset_name in {"ltem", "ltemfinetune", "ltemdata", "ltemcolordomains"}:
            return _discover_ltem_color_domains(source)
    raise ValueError(
        f"Could not build dataset '{source.name}'. "
        f"Expected manifest at {manifest_path} or a supported auto-discovery layout."
    )


class VectorFieldTransform:
    """Spatial transforms shared across images, target, and valid mask."""

    def __init__(self, augment: AugmentationConfig, vector_semantics: VectorSemantics, sparse_target: bool = False) -> None:
        self.augment = augment
        self.vector_semantics = vector_semantics
        self.sparse_target = sparse_target

    def _crop_params(self, height: int, width: int) -> Optional[Tuple[int, int, int, int]]:
        crop_size = self.augment.crop_size
        if crop_size is None:
            return None
        crop_h = min(crop_size[0], height)
        crop_w = min(crop_size[1], width)
        if self.augment.random_crop:
            top = 0 if height == crop_h else random.randint(0, height - crop_h)
            left = 0 if width == crop_w else random.randint(0, width - crop_w)
        else:
            top = max((height - crop_h) // 2, 0)
            left = max((width - crop_w) // 2, 0)
        return top, left, crop_h, crop_w

    def __call__(
        self,
        images: List[Tensor],
        target: Tensor,
        valid_mask: Optional[Tensor],
    ) -> Tuple[List[Tensor], Tensor, Optional[Tensor], Dict[str, Any]]:
        original_size = (int(target.shape[-2]), int(target.shape[-1]))
        current_size = original_size
        resize_info = _vector_resize_metadata(original_size, original_size, self.vector_semantics)
        resize_info["applied"] = False
        resize_info["final_size"] = [int(original_size[0]), int(original_size[1])]

        augmentation_info: Dict[str, Any] = {
            "requested_resize_to": list(self.augment.resize_to) if self.augment.resize_to is not None else None,
            "requested_crop_size": list(self.augment.crop_size) if self.augment.crop_size is not None else None,
            "random_crop_enabled": bool(self.augment.random_crop),
            "crop": None,
            "horizontal_flip_applied": False,
            "horizontal_flip_prob": float(self.augment.horizontal_flip_prob),
            "vertical_flip_applied": False,
            "vertical_flip_prob": float(self.augment.vertical_flip_prob),
            "normalize_images": bool(self.augment.normalize_images),
            "input_size": [int(original_size[0]), int(original_size[1])],
        }

        if self.augment.resize_to is not None:
            images = [_image_resize(image, self.augment.resize_to) for image in images]
            if self.sparse_target and valid_mask is not None:
                target, valid_mask = _resize_sparse_flow(target, valid_mask.float(), self.augment.resize_to, self.vector_semantics)
            else:
                target = _vector_resize(target, self.augment.resize_to, self.vector_semantics)
                if valid_mask is not None:
                    valid_mask = _mask_resize(valid_mask, self.augment.resize_to)
            current_size = (int(self.augment.resize_to[0]), int(self.augment.resize_to[1]))
            resize_info = _vector_resize_metadata(original_size, current_size, self.vector_semantics)
            resize_info["applied"] = True

        crop = self._crop_params(target.shape[-2], target.shape[-1])
        if crop is not None:
            top, left, crop_h, crop_w = crop
            crop_input_size = [int(target.shape[-2]), int(target.shape[-1])]
            images = [image[:, top : top + crop_h, left : left + crop_w] for image in images]
            target = target[:, top : top + crop_h, left : left + crop_w]
            if valid_mask is not None:
                valid_mask = valid_mask[:, top : top + crop_h, left : left + crop_w]
            current_size = (int(crop_h), int(crop_w))
            augmentation_info["crop"] = {
                "applied": True,
                "top": int(top),
                "left": int(left),
                "height": int(crop_h),
                "width": int(crop_w),
                "input_size_before_crop": crop_input_size,
                "output_size": [int(crop_h), int(crop_w)],
            }
        else:
            augmentation_info["crop"] = {
                "applied": False,
                "input_size_before_crop": [int(target.shape[-2]), int(target.shape[-1])],
                "output_size": [int(target.shape[-2]), int(target.shape[-1])],
            }

        if random.random() < self.augment.horizontal_flip_prob:
            images = [torch.flip(image, dims=(-1,)) for image in images]
            target = torch.flip(target, dims=(-1,))
            target[0] = -target[0]
            if valid_mask is not None:
                valid_mask = torch.flip(valid_mask, dims=(-1,))
            augmentation_info["horizontal_flip_applied"] = True

        if random.random() < self.augment.vertical_flip_prob:
            images = [torch.flip(image, dims=(-2,)) for image in images]
            target = torch.flip(target, dims=(-2,))
            target[1] = -target[1]
            if valid_mask is not None:
                valid_mask = torch.flip(valid_mask, dims=(-2,))
            augmentation_info["vertical_flip_applied"] = True

        if self.augment.normalize_images:
            images = [image.float() if image.dtype.is_floating_point else image.float() for image in images]
            images = [
                normalize_optical_flow_image(image)
                if self.vector_semantics != "axis_aligned_physical"
                else (image / 255.0 if image.max() > 1.0 else image)
                for image in images
            ]

        resize_info["final_size"] = [int(current_size[0]), int(current_size[1])]
        augmentation_info["final_size"] = [int(current_size[0]), int(current_size[1])]
        transform_meta = {
            "resize_info": resize_info,
            "augmentation_info": augmentation_info,
            "flow_scale_factor": dict(resize_info["flow_scale_factor"]),
        }
        return images, target.float(), valid_mask.float() if valid_mask is not None else None, transform_meta


class ManifestVectorFieldDataset(Dataset[Dict[str, Any]]):
    """Dataset backed by sample records from a manifest or known directory pattern."""

    def __init__(self, records: Sequence[SampleRecord], source: DatasetSourceConfig, augment: AugmentationConfig) -> None:
        self.records = list(records)
        self.source = source
        self.transform = VectorFieldTransform(augment, source.vector_semantics, sparse_target=source.sparse_target)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        images = [
            _load_image_tensor(Path(path), expected_channels=self.source.image_channels)
            for path in record.images
        ]
        target = None
        valid_mask = None
        if record.target is not None:
            if self.source.task_type == "ltem" and Path(record.target).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                target, inferred_mask = _load_ltem_color_target_tensor(Path(record.target))
            else:
                target, inferred_mask = _load_target_tensor(Path(record.target))
            valid_mask = inferred_mask
        _require(target is not None, f"Sample {record.meta.get('sample_id', index)} is missing target data.")
        if record.valid_mask is not None:
            valid_mask = _load_mask_tensor(Path(record.valid_mask))
        if record.occlusion is not None and self.source.use_occlusion_mask:
            noc_valid = _load_occlusion_as_noc_valid(Path(record.occlusion))
            valid_mask = noc_valid if valid_mask is None else valid_mask * noc_valid
        target, valid_mask = _sanitize_target_and_mask(target, valid_mask)
        images, target, valid_mask, transform_meta = self.transform(images, target, valid_mask)
        if valid_mask is None:
            valid_mask = torch.ones(1, target.shape[-2], target.shape[-1], dtype=target.dtype)
        else:
            valid_mask = torch.nan_to_num(valid_mask.float(), nan=0.0, posinf=0.0, neginf=0.0)
        meta = dict(record.meta)
        meta.setdefault("dataset_name", self.source.name)
        meta.setdefault("dataset", self.source.name)
        meta.setdefault("split", self.source.split)
        meta.setdefault("sample_id", record.meta.get("sample_id", f"{self.source.name}:{self.source.split}:{index:06d}"))
        meta.setdefault("vector_semantics", self.source.vector_semantics)
        meta.setdefault(
            "vector_semantics_family",
            "optical_flow" if self.source.task_type == "optical_flow" else "physical",
        )
        meta["resize_info"] = transform_meta["resize_info"]
        meta["augmentation_info"] = transform_meta["augmentation_info"]
        meta["flow_scale_factor"] = transform_meta["flow_scale_factor"]
        if valid_mask is not None and float(valid_mask.min().item()) < 1.0:
            meta.setdefault("has_invalid_target_values", True)
        if record.occlusion is not None and self.source.use_occlusion_mask:
            meta.setdefault("has_occlusion", True)
        return {
            "images": images,
            "target": target,
            "valid_mask": valid_mask,
            "task_type": record.task_type,
            "meta": meta,
        }


class SyntheticUniVecDataset(Dataset[Dict[str, Any]]):
    """Synthetic dataset used for smoke tests and pipeline validation."""

    def __init__(self, source: DatasetSourceConfig, augment: AugmentationConfig, split: str) -> None:
        self.source = source
        self.split = split
        self.length = source.synthetic_num_samples
        self.transform = VectorFieldTransform(augment, source.vector_semantics, sparse_target=source.sparse_target)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Dict[str, Any]:
        height, width = self.transform.augment.resize_to or self.transform.augment.crop_size or (64, 96)
        generator = torch.Generator().manual_seed(index + (0 if self.split == "train" else 10000))

        y = torch.linspace(-1.0, 1.0, steps=height)
        x = torch.linspace(-1.0, 1.0, steps=width)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        amplitude = 4.0 if self.source.task_type == "optical_flow" else 1.0
        target = torch.stack(
            [
                amplitude * torch.sin(math.pi * grid_x) * torch.cos(math.pi * grid_y),
                amplitude * torch.cos(math.pi * grid_x) * torch.sin(math.pi * grid_y),
            ],
            dim=0,
        )
        noise_scale = 0.05 if self.source.task_type == "ltem" else 0.2
        base = torch.stack([grid_x, grid_y], dim=0)
        if self.source.image_channels == 1:
            image_base = base[:1]
        else:
            third = (grid_x * grid_y).unsqueeze(0)
            image_base = torch.cat([base, third], dim=0)
        num_images = 2 if self.source.task_type == "optical_flow" else 3
        images: List[Tensor] = []
        for image_index in range(num_images):
            perturbation = noise_scale * torch.randn(image_base.shape, generator=generator)
            image = image_base + perturbation + 0.05 * image_index
            images.append(image.float())
        valid_mask = torch.ones(1, height, width, dtype=torch.float32)
        images, target, valid_mask, transform_meta = self.transform(images, target.float(), valid_mask)
        return {
            "images": images,
            "target": target,
            "valid_mask": valid_mask,
            "task_type": self.source.task_type,
            "meta": {
                "sample_id": f"{self.source.name}:{self.split}:{index:06d}",
                "dataset_name": self.source.name,
                "dataset": self.source.name,
                "split": self.split,
                "vector_semantics": self.source.vector_semantics,
                "vector_semantics_family": "optical_flow" if self.source.task_type == "optical_flow" else "physical",
                "resize_info": transform_meta["resize_info"],
                "augmentation_info": transform_meta["augmentation_info"],
                "flow_scale_factor": transform_meta["flow_scale_factor"],
                "synthetic": True,
            },
        }


def build_dataset(source: DatasetSourceConfig, augment: AugmentationConfig) -> Dataset[Dict[str, Any]]:
    """Instantiate one dataset source."""
    if not source.enabled:
        raise ValueError(f"Dataset source '{source.name}' is disabled and should not be built.")
    if source.discovery == "synthetic":
        return SyntheticUniVecDataset(source, augment, split=source.split)
    records = _discover_records(source)
    return ManifestVectorFieldDataset(records, source, augment)


def univec_collate(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate samples into the model's list-of-images batch contract."""
    _require(len(batch) > 0, "Cannot collate an empty batch.")
    task_type = batch[0]["task_type"]
    num_images = len(batch[0]["images"])
    for sample in batch:
        _require(sample["task_type"] == task_type, "Each batch must contain a single task_type.")
        _require(len(sample["images"]) == num_images, "Each sample in a batch must have the same number of images.")

    images = [torch.stack([sample["images"][index] for sample in batch], dim=0) for index in range(num_images)]
    target = torch.stack([sample["target"] for sample in batch], dim=0)
    valid_mask = torch.stack([sample["valid_mask"] for sample in batch], dim=0)
    meta = [sample["meta"] for sample in batch]
    return {
        "images": images,
        "target": target,
        "valid_mask": valid_mask,
        "task_type": task_type,
        "meta": meta,
    }


class SourceRampWeightedRandomSampler(Sampler[int]):
    """Source-aware sampler with per-stage-step mixture-weight ramping."""

    def __init__(
        self,
        datasets: Sequence[Dataset[Dict[str, Any]]],
        sources: Sequence[DatasetSourceConfig],
        *,
        num_samples: int,
        batch_size: int,
    ) -> None:
        if len(datasets) != len(sources):
            raise ValueError("datasets and sources must have matching lengths.")
        self.source_lengths = [int(len(dataset)) for dataset in datasets]
        self.source_offsets: List[int] = []
        offset = 0
        for length in self.source_lengths:
            self.source_offsets.append(offset)
            offset += length
        self.base_weights = [float(source.mixture_weight) for source in sources]
        self.ramp_start_scales = [float(source.mixture_weight_ramp_start_scale) for source in sources]
        self.ramp_steps = [max(int(source.mixture_weight_ramp_steps), 0) for source in sources]
        self.num_samples = int(num_samples)
        self.batch_size = max(int(batch_size), 1)
        self.stage_step_start = 0

    def set_stage_step_start(self, stage_step_start: int) -> None:
        self.stage_step_start = max(int(stage_step_start), 0)

    def _scale_for_source(self, source_index: int, stage_step: int) -> float:
        start_scale = max(float(self.ramp_start_scales[source_index]), 0.0)
        ramp_steps = self.ramp_steps[source_index]
        if ramp_steps <= 0:
            return start_scale
        progress = min(max(float(stage_step) / float(ramp_steps), 0.0), 1.0)
        return start_scale + (1.0 - start_scale) * progress

    def effective_source_weights(self, stage_step: Optional[int] = None) -> List[float]:
        resolved_step = self.stage_step_start if stage_step is None else max(int(stage_step), 0)
        return [
            max(base_weight * self._scale_for_source(index, resolved_step), 0.0)
            for index, base_weight in enumerate(self.base_weights)
        ]

    def __iter__(self):
        for sample_index in range(self.num_samples):
            stage_step = self.stage_step_start + sample_index // self.batch_size
            effective_weights = self.effective_source_weights(stage_step)
            masses = [
                weight * max(length, 0)
                for weight, length in zip(effective_weights, self.source_lengths)
            ]
            total_mass = sum(masses)
            if total_mass <= 0.0:
                masses = [float(max(length, 0)) for length in self.source_lengths]
                total_mass = sum(masses)
            if total_mass <= 0.0:
                return
            source_probs = torch.tensor(masses, dtype=torch.double)
            source_index = int(torch.multinomial(source_probs, 1, replacement=True).item())
            source_length = self.source_lengths[source_index]
            if source_length <= 0:
                continue
            local_index = int(torch.randint(source_length, (1,), dtype=torch.long).item())
            yield self.source_offsets[source_index] + local_index

    def __len__(self) -> int:
        return self.num_samples


def _has_source_weight_ramp(sources: Sequence[DatasetSourceConfig]) -> bool:
    return any(
        float(source.mixture_weight_ramp_start_scale) != 1.0 or int(source.mixture_weight_ramp_steps) > 0
        for source in sources
    )


def _build_train_sampler(stage: StageConfig, datasets: Sequence[Dataset[Dict[str, Any]]], sources: Sequence[DatasetSourceConfig]) -> Optional[Sampler[int]]:
    if stage.steps_per_epoch is None:
        return None
    num_samples = stage.steps_per_epoch * stage.batch_size
    if _has_source_weight_ramp(sources):
        return SourceRampWeightedRandomSampler(
            datasets,
            sources,
            num_samples=num_samples,
            batch_size=stage.batch_size,
        )
    sample_weights: List[float] = []
    for dataset, source in zip(datasets, sources):
        per_sample_weight = float(source.mixture_weight)
        sample_weights.extend([per_sample_weight] * len(dataset))
    return WeightedRandomSampler(torch.tensor(sample_weights, dtype=torch.double), num_samples=num_samples, replacement=True)


def _summarize_train_sources(
    stage: StageConfig,
    datasets: Sequence[Dataset[Dict[str, Any]]],
    sources: Sequence[DatasetSourceConfig],
) -> List[Dict[str, Any]]:
    total_mixture_mass = sum(float(source.mixture_weight) * max(int(len(dataset)), 1) for dataset, source in zip(datasets, sources))
    total_initial_mixture_mass = sum(
        float(source.mixture_weight)
        * max(float(source.mixture_weight_ramp_start_scale), 0.0)
        * max(int(len(dataset)), 1)
        for dataset, source in zip(datasets, sources)
    )
    total_samples_per_epoch = stage.steps_per_epoch * stage.batch_size if stage.steps_per_epoch is not None else None
    summaries: List[Dict[str, Any]] = []
    for dataset, source in zip(datasets, sources):
        dataset_length = int(len(dataset))
        mixture_weight = float(source.mixture_weight)
        ramp_start_scale = float(source.mixture_weight_ramp_start_scale)
        ramp_steps = max(int(source.mixture_weight_ramp_steps), 0)
        source_mass = mixture_weight * max(dataset_length, 1)
        initial_source_mass = source_mass * max(ramp_start_scale, 0.0)
        sampling_fraction = source_mass / total_mixture_mass if total_mixture_mass > 0.0 else 0.0
        initial_sampling_fraction = (
            initial_source_mass / total_initial_mixture_mass if total_initial_mixture_mass > 0.0 else 0.0
        )
        expected_samples_per_epoch = (
            float(total_samples_per_epoch) * sampling_fraction if total_samples_per_epoch is not None else None
        )
        initial_expected_samples_per_epoch = (
            float(total_samples_per_epoch) * initial_sampling_fraction if total_samples_per_epoch is not None else None
        )
        summaries.append(
            {
                "name": source.name,
                "task_type": source.task_type,
                "split": source.split,
                "dataset_length": dataset_length,
                "mixture_weight": mixture_weight,
                "mixture_weight_ramp_start_scale": ramp_start_scale,
                "mixture_weight_ramp_steps": ramp_steps,
                "initial_effective_mixture_weight": mixture_weight * max(ramp_start_scale, 0.0),
                "sampling_fraction": sampling_fraction,
                "initial_sampling_fraction": initial_sampling_fraction,
                "expected_samples_per_epoch": expected_samples_per_epoch,
                "initial_expected_samples_per_epoch": initial_expected_samples_per_epoch,
                "vector_semantics": source.vector_semantics,
            }
        )
    return summaries


def _select_enabled_sources(sources: Sequence[DatasetSourceConfig], split: str) -> List[DatasetSourceConfig]:
    selected: List[DatasetSourceConfig] = []
    for source in sources:
        if not source.enabled:
            continue
        selected.append(source if source.split == split else DatasetSourceConfig(**{**source.__dict__, "split": split}))
    if not selected:
        raise ValueError(f"No enabled dataset sources found for split='{split}'.")
    return selected


def build_stage_dataloaders(stage: StageConfig) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Build train and validation dataloaders for one stage."""
    train_sources = _select_enabled_sources(stage.train_sources, split="train")
    train_datasets = [build_dataset(source, stage.augment) for source in train_sources]
    train_dataset: Dataset[Dict[str, Any]]
    if len(train_datasets) == 1:
        train_dataset = train_datasets[0]
    else:
        train_dataset = ConcatDataset(train_datasets)
    train_sampler = _build_train_sampler(stage, train_datasets, train_sources)
    train_loader = DataLoader(
        train_dataset,
        batch_size=stage.batch_size,
        shuffle=stage.shuffle and train_sampler is None,
        sampler=train_sampler,
        num_workers=stage.num_workers,
        pin_memory=stage.pin_memory,
        drop_last=stage.drop_last,
        collate_fn=univec_collate,
    )
    setattr(train_loader, "train_source_summaries", _summarize_train_sources(stage, train_datasets, train_sources))
    setattr(train_loader, "has_mixed_sources", len(train_sources) > 1)
    setattr(train_loader, "sampler_type", type(train_sampler).__name__ if train_sampler is not None else None)

    if not stage.val_sources:
        return train_loader, None
    val_sources = _select_enabled_sources(stage.val_sources, split="val")
    val_augment = replace(
        stage.augment,
        random_crop=False,
        horizontal_flip_prob=0.0,
        vertical_flip_prob=0.0,
    )
    val_datasets = [build_dataset(source, val_augment) for source in val_sources]
    val_dataset = val_datasets[0] if len(val_datasets) == 1 else ConcatDataset(val_datasets)
    val_loader = DataLoader(
        val_dataset,
        batch_size=stage.batch_size,
        shuffle=False,
        num_workers=stage.num_workers,
        pin_memory=stage.pin_memory,
        drop_last=False,
        collate_fn=univec_collate,
    )
    return train_loader, val_loader

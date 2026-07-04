"""Training configuration for EviField."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple


TaskType = Literal["optical_flow", "ltem"]
VectorSemantics = Literal["image_coordinates", "axis_aligned_physical"]
DiscoveryMode = Literal["manifest", "auto", "synthetic"]
SchedulerName = Literal["cosine", "onecycle", "none"]
EvidentialMode = Literal["none", "nig", "niw", "mvder", "gaussian"]
FlowSupportAggregation = Literal["warp", "nonwarp"]
RiskProjectorFeatures = Literal[
    "covariance",
    "no_coupling",
    "strict_no_coupling",
    "evidence_only",
    "evidence_trace",
    "monotonic_evidence",
]
DEFAULT_DATASETS_ROOT = Path(os.environ.get("EVIFIELD_DATA_ROOT", "datasets"))


@dataclass
class DatasetSourceConfig:
    """Configuration for one dataset source within a training stage."""

    name: str
    task_type: TaskType
    root: str = ""
    manifest: Optional[str] = None
    split: str = "train"
    discovery: DiscoveryMode = "manifest"
    enabled: bool = True
    mixture_weight: float = 1.0
    mixture_weight_ramp_start_scale: float = 1.0
    mixture_weight_ramp_steps: int = 0
    vector_semantics: VectorSemantics = "image_coordinates"
    sparse_target: bool = False
    use_occlusion_mask: bool = False
    render_passes: Optional[Tuple[str, ...]] = None
    image_channels: int = 3
    image_suffixes: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".ppm", ".bmp", ".tif", ".tiff", ".pt", ".pth", ".npy")
    target_suffixes: Tuple[str, ...] = (".flo", ".pfm", ".png", ".pt", ".pth", ".npy", ".npz")
    synthetic_num_samples: int = 0


@dataclass
class AugmentationConfig:
    """Spatial augmentation rules shared by all samples in a stage."""

    resize_to: Optional[Tuple[int, int]] = None
    crop_size: Optional[Tuple[int, int]] = None
    random_crop: bool = True
    horizontal_flip_prob: float = 0.0
    vertical_flip_prob: float = 0.0
    normalize_images: bool = True


@dataclass
class StageConfig:
    """One curriculum stage in the training pipeline."""

    name: str
    task_type: TaskType
    epochs: int
    batch_size: int
    iters_per_scale: int
    train_sources: List[DatasetSourceConfig]
    val_sources: List[DatasetSourceConfig] = field(default_factory=list)
    augment: AugmentationConfig = field(default_factory=AugmentationConfig)
    num_workers: int = 0
    pin_memory: bool = False
    shuffle: bool = True
    drop_last: bool = False
    steps_per_epoch: Optional[int] = None
    val_steps: Optional[int] = None
    lr: Optional[float] = None
    scheduler_name: Optional[SchedulerName] = None
    scheduler_pct_start: float = 0.05
    grad_clip_norm: Optional[float] = None
    encoder_lr_scale: float = 1.0
    final_niw_weight: Optional[float] = None
    niw_warmup_ratio: Optional[float] = None


@dataclass
class OptimizerConfig:
    lr: float = 2e-4
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    grad_clip_norm: float = 0.25


@dataclass
class SchedulerConfig:
    name: SchedulerName = "cosine"
    min_lr: float = 1e-6


@dataclass
class LossConfig:
    decay: float = 0.8
    final_mean_weight: float = 1.0
    final_niw_weight: float = 5e-2
    charbonnier_eps: float = 1e-3
    niw_warmup_ratio: float = 0.1
    niw_loss_weight: Optional[float] = None
    niw_loss_warmup_steps: Optional[int] = None
    niw_scale_prior_weight: float = 0.0
    niw_scale_prior_tau: float = 2.995732273553991
    sef_weight: float = 0.0
    sef_warmup_steps: int = 0
    sef_sigma_image: float = 0.1
    sef_sigma_vector: float = 1.0
    sef_eps: float = 1e-6
    sef_use_total_only: bool = True
    sef_detach_weights: bool = True
    sef_iso_weight: float = 0.0
    sef_iso_warmup_steps: int = 0
    sef_iso_delta: float = 1.0
    sef_iso_sigma_error: float = 1.0
    sef_iso_sigma_boundary: float = 1.0
    optical_flow_uncertainty_weight: float = 1.0
    ltem_uncertainty_weight: float = 1.0
    risk_projector_loss_weight: float = 0.0
    risk_projector_warmup_steps: int = 0
    risk_projector_pairs: int = 4096
    risk_projector_margin: float = 0.02
    risk_projector_tau: float = 0.2
    enable_tail_stable_reg: bool = False
    tail_reg_weight: float = 1e-4
    tail_nu_excess_margin: float = 0.25
    tail_temperature: float = 0.05
    enable_risk_alignment: bool = False
    risk_align_score: str = "analytic_evidence"
    risk_rank_weight: float = 3e-4
    rank_temperature: float = 0.25
    risk_sample_pixels: int = 4096
    detach_mean_for_rank: bool = True


@dataclass
class RuntimeConfig:
    output_dir: str = "outputs"
    seed: int = 42
    use_amp: bool = True
    amp_init_scale: float = 65536.0
    amp_fp32_feature_prep: bool = False
    use_niw: bool = False
    use_sef: bool = False
    use_sef_iso: bool = False
    sef_grad_mode: str = "normal"
    evidential_mode: EvidentialMode = "none"
    flow_support_aggregation: FlowSupportAggregation = "warp"
    gaussian_use_base_mean: bool = False
    gaussian_use_niw_mean: bool = False
    detach_mean_for_niw: bool = False
    niw_r: float = 1.0
    niw_eps: float = 1e-6
    niw_nu_max: Optional[float] = None
    niw_nu_min: float = 3.01
    use_risk_projector: bool = False
    risk_projector_features: RiskProjectorFeatures = "covariance"
    risk_projector_head_only: bool = False
    freeze_backbone: bool = False
    freeze_mean: bool = False
    freeze_bn: bool = False
    single_gpu_debug: bool = False
    debug_max_steps: Optional[int] = None
    debug_max_epochs: Optional[int] = None
    debug_batch_size: Optional[int] = None
    debug_stop_after_stage: Optional[str] = None
    max_flow: Optional[float] = 400.0
    skip_low_valid_batch: bool = False
    stage_start_lr_scale: float = 1.0
    stage_safety_warmup: bool = False
    stage_safety_warmup_steps: int = 1000
    stage_safety_warmup_grad_clip_scale: float = 0.5
    verbose_debug_log: bool = False
    verbose_debug_log_file: Optional[str] = None
    max_anomaly_saves: Optional[int] = None
    log_every: int = 10
    checkpoint_every_stage: bool = True
    checkpoint_stage_steps: Optional[List[int]] = None


@dataclass
class TrainConfig:
    """Top-level training configuration."""

    task_type: TaskType
    experiment_name: str
    stages: List[StageConfig]
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def _rooted(path: str) -> str:
    return str(Path(path))


def _datasets_root() -> Path:
    return DEFAULT_DATASETS_ROOT


def _dataset_path(*parts: str) -> str:
    return str(_datasets_root().joinpath(*parts))


def _path_exists(path: str) -> bool:
    return Path(path).exists()


def default_optical_flow_config() -> TrainConfig:
    """Standard optical-flow curriculum with explicit C/T/S+K+H/FT stages."""

    flying_chairs_root = _dataset_path("FlyingChairs_release")
    tartanair_root = _dataset_path("TartanAir")
    flyingthings_root = _dataset_path("FlyingThings3D")
    sintel_root = _dataset_path("Sintel")
    kitti_root = _dataset_path("KITTI")
    hd1k_root = _dataset_path("HD1K")
    flow_finetune_root = _rooted("data/FlowFineTune")
    flow_finetune_train_manifest = _rooted("data/FlowFineTune/train.jsonl")
    flow_finetune_val_manifest = _rooted("data/FlowFineTune/val.jsonl")

    stage_c_train = [
        DatasetSourceConfig(
            name="FlyingChairs",
            task_type="optical_flow",
            root=flying_chairs_root,
            manifest=None,
            discovery="auto",
            enabled=_path_exists(flying_chairs_root),
            mixture_weight=1.0,
            vector_semantics="image_coordinates",
            image_channels=3,
        ),
        DatasetSourceConfig(
            name="TartanAir",
            task_type="optical_flow",
            root=tartanair_root,
            manifest=None,
            discovery="manifest",
            enabled=False and _path_exists(tartanair_root),
            mixture_weight=1.0,
            vector_semantics="image_coordinates",
            image_channels=3,
        ),
    ]
    stage_c_val = [
        replace(stage_c_train[0], split="val", manifest=None, enabled=True),
    ]

    stage_t_train = [
        DatasetSourceConfig(
            name="FlyingThings3D",
            task_type="optical_flow",
            root=flyingthings_root,
            manifest=None,
            discovery="auto",
            enabled=_path_exists(flyingthings_root),
            mixture_weight=1.0,
            vector_semantics="image_coordinates",
            image_channels=3,
        )
    ]
    stage_t_val = [
        replace(stage_t_train[0], split="val", manifest=None),
    ]

    stage_skh_train = [
        DatasetSourceConfig(
            name="Sintel",
            task_type="optical_flow",
            root=sintel_root,
            manifest=None,
            discovery="auto",
            enabled=_path_exists(sintel_root),
            mixture_weight=0.5,
            vector_semantics="image_coordinates",
            use_occlusion_mask=False,
            image_channels=3,
        ),
        DatasetSourceConfig(
            name="KITTI",
            task_type="optical_flow",
            root=kitti_root,
            manifest=None,
            discovery="auto",
            enabled=_path_exists(kitti_root),
            mixture_weight=0.25,
            vector_semantics="image_coordinates",
            sparse_target=True,
            image_channels=3,
        ),
        DatasetSourceConfig(
            name="HD1K",
            task_type="optical_flow",
            root=hd1k_root,
            manifest=None,
            discovery="auto",
            enabled=_path_exists(hd1k_root),
            mixture_weight=0.25,
            vector_semantics="image_coordinates",
            sparse_target=True,
            image_channels=3,
        ),
    ]
    stage_skh_val = [
        replace(stage_skh_train[0], split="val", manifest=None, mixture_weight=1.0),
    ]

    stage_ft_train = [
        DatasetSourceConfig(
            name="FlowFineTune",
            task_type="optical_flow",
            root=flow_finetune_root,
            manifest=flow_finetune_train_manifest,
            discovery="manifest",
            enabled=_path_exists(flow_finetune_train_manifest),
            mixture_weight=1.0,
            vector_semantics="image_coordinates",
            image_channels=3,
        )
    ]
    stage_ft_val = [
        replace(stage_ft_train[0], split="val", manifest=flow_finetune_val_manifest, enabled=_path_exists(flow_finetune_val_manifest)),
    ]

    stages: List[StageConfig] = [
        StageConfig(
            name="C",
            task_type="optical_flow",
            epochs=10,
            batch_size=4,
            iters_per_scale=2,
            train_sources=stage_c_train,
            val_sources=stage_c_val,
            augment=AugmentationConfig(
                resize_to=(384, 512),
                crop_size=(368, 496),
                random_crop=True,
                horizontal_flip_prob=0.5,
                vertical_flip_prob=0.1,
            ),
            num_workers=2,
            steps_per_epoch=1000,
            val_steps=100,
        ),
        StageConfig(
            name="T",
            task_type="optical_flow",
            epochs=10,
            batch_size=4,
            iters_per_scale=3,
            train_sources=stage_t_train,
            val_sources=stage_t_val,
            augment=AugmentationConfig(
                resize_to=(512, 768),
                crop_size=(480, 736),
                random_crop=True,
                horizontal_flip_prob=0.5,
                vertical_flip_prob=0.0,
            ),
            num_workers=2,
            steps_per_epoch=1000,
            val_steps=100,
        ),
        StageConfig(
            name="S+K+H",
            task_type="optical_flow",
            epochs=8,
            batch_size=4,
            iters_per_scale=4,
            train_sources=stage_skh_train,
            val_sources=stage_skh_val,
            augment=AugmentationConfig(
                resize_to=(448, 1024),
                crop_size=(416, 960),
                random_crop=True,
                horizontal_flip_prob=0.5,
                vertical_flip_prob=0.0,
            ),
            num_workers=2,
            steps_per_epoch=1200,
            val_steps=100,
        ),
    ]
    if any(source.enabled for source in stage_ft_train):
        stages.append(
            StageConfig(
                name="FT",
                task_type="optical_flow",
                epochs=5,
                batch_size=2,
                iters_per_scale=4,
                train_sources=stage_ft_train,
                val_sources=stage_ft_val,
                augment=AugmentationConfig(
                    resize_to=None,
                    crop_size=(512, 960),
                    random_crop=True,
                    horizontal_flip_prob=0.0,
                    vertical_flip_prob=0.0,
                ),
                num_workers=2,
                steps_per_epoch=400,
                val_steps=50,
            )
        )
    return TrainConfig(task_type="optical_flow", experiment_name="univec_edl_optical_flow", stages=stages)


def standard_optical_flow_config() -> TrainConfig:
    """Step-aligned optical-flow curriculum matching common Chairs/Things/Sintel/KITTI practice."""

    flying_chairs_root = _dataset_path("FlyingChairs_release")
    flyingthings_root = _dataset_path("FlyingThings3D")
    sintel_root = _dataset_path("Sintel")
    kitti_root = _dataset_path("KITTI")
    hd1k_root = _dataset_path("HD1K")

    chairs = DatasetSourceConfig(
        name="FlyingChairs",
        task_type="optical_flow",
        root=flying_chairs_root,
        manifest=None,
        discovery="auto",
        enabled=_path_exists(flying_chairs_root),
        mixture_weight=1.0,
        vector_semantics="image_coordinates",
        image_channels=3,
    )
    things = DatasetSourceConfig(
        name="FlyingThings3D",
        task_type="optical_flow",
        root=flyingthings_root,
        manifest=None,
        discovery="auto",
        enabled=_path_exists(flyingthings_root),
        mixture_weight=1.0,
        vector_semantics="image_coordinates",
        image_channels=3,
    )
    sintel = DatasetSourceConfig(
        name="Sintel",
        task_type="optical_flow",
        root=sintel_root,
        manifest=None,
        discovery="auto",
        enabled=_path_exists(sintel_root),
        mixture_weight=200.0,
        vector_semantics="image_coordinates",
        use_occlusion_mask=False,
        image_channels=3,
    )
    kitti = DatasetSourceConfig(
        name="KITTI",
        task_type="optical_flow",
        root=kitti_root,
        manifest=None,
        discovery="auto",
        enabled=_path_exists(kitti_root),
        mixture_weight=200.0,
        vector_semantics="image_coordinates",
        sparse_target=True,
        image_channels=3,
    )
    hd1k = DatasetSourceConfig(
        name="HD1K",
        task_type="optical_flow",
        root=hd1k_root,
        manifest=None,
        discovery="auto",
        enabled=_path_exists(hd1k_root),
        mixture_weight=5.0,
        vector_semantics="image_coordinates",
        sparse_target=True,
        image_channels=3,
    )
    things_replay = replace(things, mixture_weight=1.0, render_passes=("frames_cleanpass",))

    stages = [
        StageConfig(
            name="C",
            task_type="optical_flow",
            epochs=100,
            batch_size=10,
            iters_per_scale=2,
            train_sources=[chairs],
            val_sources=[replace(chairs, split="val")],
            augment=AugmentationConfig(
                resize_to=(384, 512),
                crop_size=(368, 496),
                random_crop=True,
                horizontal_flip_prob=0.5,
                vertical_flip_prob=0.1,
            ),
            num_workers=2,
            steps_per_epoch=1000,
            val_steps=100,
            lr=1.5e-4,
            scheduler_name="onecycle",
            scheduler_pct_start=0.15,
        ),
        StageConfig(
            name="T",
            task_type="optical_flow",
            epochs=100,
            batch_size=6,
            iters_per_scale=3,
            train_sources=[things],
            val_sources=[replace(things, split="val")],
            augment=AugmentationConfig(
                resize_to=(512, 768),
                crop_size=(480, 736),
                random_crop=True,
                horizontal_flip_prob=0.5,
                vertical_flip_prob=0.0,
            ),
            num_workers=2,
            steps_per_epoch=1000,
            val_steps=100,
            lr=1.0e-4,
            scheduler_name="onecycle",
            scheduler_pct_start=0.10,
            grad_clip_norm=0.15,
            encoder_lr_scale=0.5,
            final_niw_weight=2e-2,
            niw_warmup_ratio=0.2,
        ),
        StageConfig(
            name="S+Mix",
            task_type="optical_flow",
            epochs=100,
            batch_size=6,
            iters_per_scale=4,
            train_sources=[sintel, kitti, hd1k, things_replay],
            val_sources=[replace(sintel, split="val", mixture_weight=1.0)],
            augment=AugmentationConfig(
                resize_to=(448, 1024),
                crop_size=(416, 960),
                random_crop=True,
                horizontal_flip_prob=0.5,
                vertical_flip_prob=0.0,
            ),
            num_workers=2,
            steps_per_epoch=1000,
            val_steps=100,
            lr=1.0e-4,
            scheduler_name="onecycle",
            scheduler_pct_start=0.10,
            grad_clip_norm=0.15,
            encoder_lr_scale=0.5,
            final_niw_weight=2e-2,
            niw_warmup_ratio=0.2,
        ),
        StageConfig(
            name="K",
            task_type="optical_flow",
            epochs=50,
            batch_size=6,
            iters_per_scale=4,
            train_sources=[replace(kitti, mixture_weight=1.0)],
            val_sources=[replace(kitti, split="val", mixture_weight=1.0)],
            augment=AugmentationConfig(
                resize_to=None,
                crop_size=(320, 960),
                random_crop=True,
                horizontal_flip_prob=0.0,
                vertical_flip_prob=0.0,
            ),
            num_workers=2,
            steps_per_epoch=1000,
            val_steps=100,
            lr=1e-4,
            scheduler_name="onecycle",
            scheduler_pct_start=0.05,
        ),
    ]
    return TrainConfig(
        task_type="optical_flow",
        experiment_name="univec_edl_optical_flow_standard",
        stages=stages,
        runtime=RuntimeConfig(output_dir="outputs", seed=42, use_amp=True, log_every=100, checkpoint_every_stage=True),
    )


def standard_optical_flow_smix_niw_low_lr_config() -> TrainConfig:
    """Standard optical-flow config with only S+Mix peak LR lowered for NIW ablations."""

    config = standard_optical_flow_config()
    config.experiment_name = "univec_edl_optical_flow_standard_smix_niw_lr5e5"
    config.stages = [
        replace(stage, lr=5.0e-5) if stage.name == "S+Mix" else stage
        for stage in config.stages
    ]
    return config


def default_ltem_config() -> TrainConfig:
    """Default LTEM fine-tuning style configuration."""

    ltem_root = Path(os.environ.get("EVIFIELD_LTEM_ROOT", str(_datasets_root() / "LTEM")))
    train_source = DatasetSourceConfig(
        name="LTEMData",
        task_type="ltem",
        root=str(ltem_root),
        manifest=None,
        discovery="auto",
        enabled=ltem_root.exists(),
        mixture_weight=1.0,
        vector_semantics="axis_aligned_physical",
        image_channels=1,
    )
    val_source = replace(train_source, split="val", manifest=None)
    stage = StageConfig(
        name="FT",
        task_type="ltem",
        epochs=20,
        batch_size=4,
        iters_per_scale=4,
        train_sources=[train_source],
        val_sources=[val_source],
        augment=AugmentationConfig(
            resize_to=(256, 256),
            crop_size=(224, 224),
            random_crop=True,
            horizontal_flip_prob=0.5,
            vertical_flip_prob=0.5,
        ),
        num_workers=2,
        steps_per_epoch=400,
        val_steps=100,
    )
    return TrainConfig(task_type="ltem", experiment_name="univec_edl_ltem", stages=[stage])


def synthetic_smoke_test_config(task_type: TaskType) -> TrainConfig:
    """Small synthetic config used to validate train/eval without real datasets."""

    image_channels = 3 if task_type == "optical_flow" else 1
    vector_semantics: VectorSemantics = "image_coordinates" if task_type == "optical_flow" else "axis_aligned_physical"
    source = DatasetSourceConfig(
        name=f"Synthetic{task_type.title()}",
        task_type=task_type,
        discovery="synthetic",
        enabled=True,
        mixture_weight=1.0,
        vector_semantics=vector_semantics,
        image_channels=image_channels,
        synthetic_num_samples=16,
    )
    stage = StageConfig(
        name="SMOKE",
        task_type=task_type,
        epochs=1,
        batch_size=2,
        iters_per_scale=2,
        train_sources=[source],
        val_sources=[replace(source, split="val", synthetic_num_samples=8)],
        augment=AugmentationConfig(
            resize_to=(64, 96),
            crop_size=(64, 96),
            random_crop=False,
            horizontal_flip_prob=0.0,
            vertical_flip_prob=0.0,
        ),
        num_workers=0,
        steps_per_epoch=2,
        val_steps=1,
    )
    return TrainConfig(
        task_type=task_type,
        experiment_name=f"univec_edl_{task_type}_smoke",
        stages=[stage],
        runtime=RuntimeConfig(output_dir="outputs/smoke", seed=7, use_amp=False, log_every=1, checkpoint_every_stage=False),
    )


def get_train_config(name: str) -> TrainConfig:
    """Return one of the built-in training configurations."""

    configs: Dict[str, TrainConfig] = {
        "optical_flow": default_optical_flow_config(),
        "optical_flow_standard": standard_optical_flow_config(),
        "optical_flow_standard_smix_niw_lr5e5": standard_optical_flow_smix_niw_low_lr_config(),
        "ltem": default_ltem_config(),
        "synthetic_optical_flow": synthetic_smoke_test_config("optical_flow"),
        "synthetic_ltem": synthetic_smoke_test_config("ltem"),
    }
    if name not in configs:
        available = ", ".join(sorted(configs))
        raise ValueError(f"Unknown config '{name}'. Available configs: {available}.")
    return configs[name]

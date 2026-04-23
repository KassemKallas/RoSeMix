from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from .utils import apply_overrides, device_from_string, load_yaml


DEFAULT_NUM_CLASSES = {
    "mnist": 10,
    "fashionmnist": 10,
    "cifar10": 10,
    "transfer_cifar10": 10,
    "gtsrb": 43,
    "fake_mnist": 10,
    "fake_cifar10": 10,
}

DEFAULT_MODELS = {
    "mnist": "lenet5",
    "fashionmnist": "lenet5",
    "cifar10": "vgg19",
    "transfer_cifar10": "resnet50",
    "gtsrb": "resnet50",
    "fake_mnist": "lenet5",
    "fake_cifar10": "vgg19",
}


@dataclass
class DatasetConfig:
    name: str = "mnist"
    root: str = "data"
    download: bool = False
    num_classes: int | None = None
    finetune_fraction: float = 0.1
    max_train_samples: int | None = None
    max_test_samples: int | None = None
    max_finetune_samples: int | None = None
    fake_train_size: int = 512
    fake_test_size: int = 128


@dataclass
class ModelConfig:
    name: str | None = None
    pretrained: bool | None = None


@dataclass
class OverlayConfig:
    pattern: str = "checkerboard"
    position: str = "top_left"
    size: int = 6
    circle_thickness: int = 1


@dataclass
class WatermarkConfig:
    k: int = 2
    hash_name: str = "sha512"
    owner_key: str = "rosemix-owner-key"
    hash_image_count: int = 64
    train_trigger_size: int = 500
    test_trigger_size: int = 500
    verification_threshold: float = 25.0
    overlay: OverlayConfig = field(default_factory=OverlayConfig)


@dataclass
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 0.001
    optimizer: str = "adam"
    momentum: float = 0.9
    weight_decay: float = 0.0
    finetune_epochs: int = 15
    finetune_lr_scale: float = 0.1
    num_workers: int = 0
    device: str = "auto"
    seed: int = 42


@dataclass
class AttackConfig:
    run_finetune: bool = True
    run_pruning: bool = True
    pruning_rates: list[float] = field(
        default_factory=lambda: [0.0, 0.1, 0.2, 0.3, 0.4]
    )
    pruning_runs: int = 5
    run_dynamic_quantization: bool = True
    dynamic_quantization_dtypes: list[str] = field(
        default_factory=lambda: ["qint8", "float16"]
    )
    run_jpeg: bool = True
    jpeg_qualities: list[int] = field(default_factory=lambda: [55])
    run_usurper: bool = True
    usurper_trials: int = 50


@dataclass
class OutputConfig:
    root_dir: str = "outputs"
    experiment_name: str | None = None
    save_checkpoints: bool = True


@dataclass
class ExperimentConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    watermark: WatermarkConfig = field(default_factory=WatermarkConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    attacks: AttackConfig = field(default_factory=AttackConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    run_benign_training: bool = True
    run_watermark_training: bool = True

    def __post_init__(self) -> None:
        if self.dataset.name not in DEFAULT_NUM_CLASSES:
            raise ValueError(
                f"Unsupported dataset {self.dataset.name!r}. "
                f"Supported values: {sorted(DEFAULT_NUM_CLASSES)}"
            )
        if self.dataset.num_classes is None:
            self.dataset.num_classes = DEFAULT_NUM_CLASSES[self.dataset.name]
        if self.model.name is None:
            self.model.name = DEFAULT_MODELS[self.dataset.name]
        if self.model.pretrained is None:
            self.model.pretrained = self.dataset.name == "transfer_cifar10"
        if self.output.experiment_name is None:
            self.output.experiment_name = self.dataset.name

    @property
    def device(self) -> torch.device:
        return device_from_string(self.training.device)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_experiment_config(
    path: str | Path, overrides: list[str] | None = None
) -> ExperimentConfig:
    raw = load_yaml(path)
    if overrides:
        raw = apply_overrides(raw, overrides)
    return ExperimentConfig(
        dataset=DatasetConfig(**raw.get("dataset", {})),
        model=ModelConfig(**raw.get("model", {})),
        watermark=WatermarkConfig(
            **{
                **raw.get("watermark", {}),
                "overlay": OverlayConfig(
                    **raw.get("watermark", {}).get("overlay", {})
                ),
            }
        ),
        training=TrainingConfig(**raw.get("training", {})),
        attacks=AttackConfig(**raw.get("attacks", {})),
        output=OutputConfig(**raw.get("output", {})),
        run_benign_training=raw.get("run_benign_training", True),
        run_watermark_training=raw.get("run_watermark_training", True),
    )

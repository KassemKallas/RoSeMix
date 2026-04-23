from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn
from torchvision import models

from .config import ExperimentConfig


class LeNet5(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool2 = nn.MaxPool2d(kernel_size=2)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.view(-1, 16 * 4 * 4)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


def _build_resnet50(num_classes: int, pretrained: bool) -> nn.Module:
    weights = None
    if pretrained:
        try:
            weights = models.ResNet50_Weights.IMAGENET1K_V2
        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError(
                "Failed to resolve pretrained ResNet50 weights. "
                "If you are offline, set model.pretrained=false."
            ) from exc
    try:
        model = models.resnet50(weights=weights)
    except Exception as exc:
        raise RuntimeError(
            "Unable to load ResNet50 weights. If this environment has no cached "
            "weights, set model.pretrained=false for offline runs."
        ) from exc
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_model(config: ExperimentConfig) -> nn.Module:
    model_name = config.model.name
    num_classes = config.dataset.num_classes
    if model_name == "lenet5":
        return LeNet5(num_classes=num_classes)
    if model_name == "vgg19":
        return models.vgg19(weights=None, num_classes=num_classes)
    if model_name == "resnet50":
        return _build_resnet50(
            num_classes=num_classes, pretrained=bool(config.model.pretrained)
        )
    raise ValueError(f"Unsupported model name {model_name!r}.")


def freeze_backbone_for_finetune(model: nn.Module, model_name: str) -> None:
    if model_name == "lenet5":
        trainable_prefixes = ("fc",)
    elif model_name == "vgg19":
        trainable_prefixes = ("classifier",)
    elif model_name == "resnet50":
        trainable_prefixes = ("fc",)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported model name {model_name!r}.")

    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(trainable_prefixes)


def clone_model(model: nn.Module) -> nn.Module:
    return deepcopy(model)

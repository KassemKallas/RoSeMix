from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .config import TrainingConfig


@dataclass
class Metrics:
    loss: float
    accuracy: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def soft_target_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    return -(targets * log_probs).sum(dim=1).mean()


def _batch_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predicted = logits.argmax(dim=1)
    expected = targets.argmax(dim=1)
    return float((predicted == expected).float().mean().item() * 100.0)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Metrics:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = soft_target_cross_entropy(logits, targets)
            total_loss += float(loss.item()) * images.size(0)
            total_correct += int(
                (logits.argmax(dim=1) == targets.argmax(dim=1)).sum().item()
            )
            total_examples += int(images.size(0))

    return Metrics(
        loss=total_loss / max(1, total_examples),
        accuracy=100.0 * total_correct / max(1, total_examples),
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Metrics:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = soft_target_cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * images.size(0)
        total_correct += int(
            (logits.argmax(dim=1) == targets.argmax(dim=1)).sum().item()
        )
        total_examples += int(images.size(0))

    return Metrics(
        loss=total_loss / max(1, total_examples),
        accuracy=100.0 * total_correct / max(1, total_examples),
    )


def create_optimizer(
    model: nn.Module,
    config: TrainingConfig,
    *,
    lr_scale: float = 1.0,
    only_trainable: bool = False,
) -> torch.optim.Optimizer:
    parameters = model.parameters()
    if only_trainable:
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]

    learning_rate = config.learning_rate * lr_scale
    optimizer_name = config.optimizer.lower()
    if optimizer_name == "adam":
        return torch.optim.Adam(
            parameters, lr=learning_rate, weight_decay=config.weight_decay
        )
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            parameters,
            lr=learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer {config.optimizer!r}.")


def _resolve_score(metric_path: str, metrics: dict[str, Metrics]) -> float:
    stage_name, metric_name = metric_path.split(".", 1)
    return getattr(metrics[stage_name], metric_name)


def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    eval_loaders: dict[str, DataLoader],
    training_config: TrainingConfig,
    device: torch.device,
    selection_metric: str,
) -> dict[str, object]:
    optimizer = create_optimizer(model, training_config)
    history: list[dict[str, object]] = []
    best_score = float("-inf")
    best_state = deepcopy(model.state_dict())
    best_metrics: dict[str, Metrics] = {}
    best_epoch = 0

    for epoch in range(1, training_config.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device)
        epoch_metrics: dict[str, Metrics] = {"train": train_metrics}
        for name, loader in eval_loaders.items():
            epoch_metrics[name] = evaluate(model, loader, device)

        score = _resolve_score(selection_metric, epoch_metrics)
        secondary_score = epoch_metrics.get("test", train_metrics).accuracy
        if score > best_score or (
            score == best_score
            and secondary_score
            > best_metrics.get("test", Metrics(0.0, 0.0)).accuracy
        ):
            best_score = score
            best_state = deepcopy(model.state_dict())
            best_metrics = {name: deepcopy(value) for name, value in epoch_metrics.items()}
            best_epoch = epoch

        history.append(
            {
                "epoch": epoch,
                **{name: metrics.to_dict() for name, metrics in epoch_metrics.items()},
            }
        )

    model.load_state_dict(best_state)
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_metrics": {name: metrics.to_dict() for name, metrics in best_metrics.items()},
        "selection_metric": selection_metric,
    }


def evaluate_named_loaders(
    model: nn.Module, loaders: dict[str, DataLoader], device: torch.device
) -> dict[str, dict[str, float]]:
    return {
        name: evaluate(model, loader, device).to_dict()
        for name, loader in loaders.items()
    }

from __future__ import annotations

import io
from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from .config import TrainingConfig, WatermarkConfig
from .models import freeze_backbone_for_finetune
from .training import (
    create_optimizer,
    evaluate_named_loaders,
    train_one_epoch,
)
from .watermark import create_watermark_bundle, generate_trigger_dataset


def _average_nested_metrics(
    metrics: list[dict[str, dict[str, float]]]
) -> dict[str, dict[str, float]]:
    averaged: dict[str, dict[str, float]] = {}
    for stage_name in metrics[0]:
        averaged[stage_name] = {}
        for metric_name in metrics[0][stage_name]:
            values = [entry[stage_name][metric_name] for entry in metrics]
            averaged[stage_name][metric_name] = float(np.mean(values))
    return averaged


def apply_random_weight_pruning(model: nn.Module, pruning_rate: float) -> nn.Module:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "weight" not in name:
                continue
            mask = (torch.rand_like(parameter) > pruning_rate).float()
            parameter.mul_(mask)
    return model


def run_finetune_attack(
    model: nn.Module,
    model_name: str,
    finetune_loader: DataLoader,
    eval_loaders: dict[str, DataLoader],
    training_config: TrainingConfig,
    device: torch.device,
) -> dict[str, object]:
    finetuned_model = deepcopy(model).to(device)
    freeze_backbone_for_finetune(finetuned_model, model_name)
    optimizer = create_optimizer(
        finetuned_model,
        training_config,
        lr_scale=training_config.finetune_lr_scale,
        only_trainable=True,
    )

    history: list[dict[str, object]] = []
    for epoch in range(1, training_config.finetune_epochs + 1):
        train_metrics = train_one_epoch(
            finetuned_model, finetune_loader, optimizer, device
        )
        history.append({"epoch": epoch, "train": train_metrics.to_dict()})

    return {
        "history": history,
        "metrics": evaluate_named_loaders(finetuned_model, eval_loaders, device),
    }


def run_pruning_attack(
    model: nn.Module,
    eval_loaders: dict[str, DataLoader],
    pruning_rates: list[float],
    pruning_runs: int,
    device: torch.device,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for pruning_rate in pruning_rates:
        run_metrics: list[dict[str, dict[str, float]]] = []
        best_metrics: dict[str, dict[str, float]] | None = None
        best_score = float("-inf")

        for _ in range(pruning_runs):
            pruned_model = deepcopy(model).to(device)
            apply_random_weight_pruning(pruned_model, pruning_rate)
            metrics = evaluate_named_loaders(pruned_model, eval_loaders, device)
            run_metrics.append(metrics)
            wm_train_accuracy = metrics["watermark_train"]["accuracy"]
            if wm_train_accuracy > best_score:
                best_score = wm_train_accuracy
                best_metrics = metrics

        results.append(
            {
                "pruning_rate": pruning_rate,
                "average_metrics": _average_nested_metrics(run_metrics),
                "best_by_watermark_train": best_metrics,
            }
        )
    return results


def run_dynamic_quantization_attack(
    model: nn.Module,
    eval_loaders: dict[str, DataLoader],
    dtype_names: list[str],
) -> dict[str, dict[str, object]]:
    dtype_map = {"qint8": torch.qint8, "float16": torch.float16}
    cpu = torch.device("cpu")
    supported_engines = [engine for engine in torch.backends.quantized.supported_engines if engine != "none"]
    if torch.backends.quantized.engine == "none" and supported_engines:
        torch.backends.quantized.engine = supported_engines[0]
    results: dict[str, dict[str, object]] = {}
    for dtype_name in dtype_names:
        if dtype_name not in dtype_map:
            results[dtype_name] = {"error": f"Unsupported dtype {dtype_name!r}."}
            continue
        try:
            quantized_model = torch.quantization.quantize_dynamic(
                deepcopy(model).cpu(),
                {torch.nn.Linear},
                dtype=dtype_map[dtype_name],
            )
            results[dtype_name] = {
                "metrics": evaluate_named_loaders(quantized_model, eval_loaders, cpu)
            }
        except Exception as exc:  # pragma: no cover - depends on backend support
            results[dtype_name] = {"error": str(exc)}
    return results


def _jpeg_compress_batch(images: torch.Tensor, quality: int) -> torch.Tensor:
    compressed: list[torch.Tensor] = []
    to_pil = transforms.ToPILImage()
    to_tensor = transforms.ToTensor()
    for image in images.cpu():
        with io.BytesIO() as buffer:
            pil_image = to_pil(image)
            pil_image.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            mode = "L" if image.shape[0] == 1 else "RGB"
            compressed_image = Image.open(buffer).convert(mode)
            compressed.append(to_tensor(compressed_image))
    return torch.stack(compressed)


def evaluate_with_jpeg(
    model: nn.Module,
    loader: DataLoader,
    quality: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for images, targets in loader:
            images = _jpeg_compress_batch(images, quality).to(device)
            targets = targets.to(device)
            logits = model(images)
            log_probs = torch.nn.functional.log_softmax(logits, dim=1)
            loss = -(targets * log_probs).sum(dim=1).mean()
            total_loss += float(loss.item()) * images.size(0)
            total_correct += int(
                (logits.argmax(dim=1) == targets.argmax(dim=1)).sum().item()
            )
            total_examples += int(images.size(0))
    return {
        "loss": total_loss / max(1, total_examples),
        "accuracy": 100.0 * total_correct / max(1, total_examples),
    }


def run_jpeg_attack(
    model: nn.Module,
    eval_loaders: dict[str, DataLoader],
    qualities: list[int],
    device: torch.device,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for quality in qualities:
        results.append(
            {
                "jpeg_quality": quality,
                "metrics": {
                    name: evaluate_with_jpeg(model, loader, quality, device)
                    for name, loader in eval_loaders.items()
                },
            }
        )
    return results


def run_usurper_attack(
    model: nn.Module,
    dataset: torch.utils.data.Dataset,
    watermark_config: WatermarkConfig,
    num_classes: int,
    trials: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    accuracies: list[float] = []
    for trial_index in range(trials):
        trial_k = 2 + (trial_index % max(1, num_classes - 1))
        fake_config = replace(
            watermark_config,
            owner_key=f"{watermark_config.owner_key}-fake-{trial_index}",
            k=min(trial_k, num_classes),
        )
        fake_bundle = create_watermark_bundle(
            dataset=dataset,
            config=fake_config,
            num_classes=num_classes,
            seed=seed + 1000 + trial_index,
        )
        fake_triggers = generate_trigger_dataset(
            dataset=dataset,
            watermark_bundle=fake_bundle,
            num_samples=watermark_config.test_trigger_size,
            num_classes=num_classes,
            split="test",
        )
        fake_loader = DataLoader(fake_triggers, batch_size=batch_size, shuffle=False)
        metrics = evaluate_named_loaders(
            model, {"fake_watermark_test": fake_loader}, device
        )
        accuracies.append(metrics["fake_watermark_test"]["accuracy"])

    return {
        "accuracies": accuracies,
        "average_accuracy": float(np.mean(accuracies)) if accuracies else 0.0,
    }

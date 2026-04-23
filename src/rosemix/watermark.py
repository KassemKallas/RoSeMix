from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import OverlayConfig, WatermarkConfig
from .data import TriggerDataset, class_index_map, unique_labels


@dataclass
class WatermarkBundle:
    owner_key: str
    hash_name: str
    hash_image_count: int
    k: int
    selected_classes: list[int]
    lambda_alpha: list[float]
    mu_alpha: list[float]
    lambda_weights: list[float]
    mu_weights: list[float]
    overlay: OverlayConfig
    train_seed: int
    test_seed: int

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["overlay"] = asdict(self.overlay)
        return payload


def _tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    normalized = (
        tensor.detach().cpu().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).contiguous()
    )
    return normalized.numpy().tobytes()


def hash_image_sequence(
    images: list[torch.Tensor], owner_key: str, namespace: str, hash_name: str
) -> bytes:
    hasher = hashlib.new(hash_name)
    hasher.update(namespace.encode("utf-8"))
    hasher.update(owner_key.encode("utf-8"))
    for image in images:
        hasher.update(_tensor_to_bytes(image))
    return hasher.digest()


def seed_from_digest(digest: bytes) -> int:
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**32)


def _derive_dirichlet_from_seed(seed: int, k: int) -> tuple[list[float], list[float]]:
    rng = np.random.default_rng(seed)
    alpha = rng.uniform(0.25, 1.25, size=k)
    weights = rng.dirichlet(alpha)
    return alpha.tolist(), weights.tolist()


def _sample_key_images(
    dataset: Dataset, image_count: int, seed: int
) -> list[torch.Tensor]:
    rng = np.random.default_rng(seed)
    replace = len(dataset) < image_count
    indices = rng.choice(len(dataset), size=image_count, replace=replace)
    images: list[torch.Tensor] = []
    for index in indices.tolist():
        image, _ = dataset[int(index)]
        images.append(image.float())
    return images


def _derive_class_subset(available_labels: list[int], k: int, seed: int) -> list[int]:
    if not available_labels:
        raise ValueError(
            "No overlapping labels are available for watermark class selection."
        )
    rng = np.random.default_rng(seed)
    selected = rng.choice(
        np.array(sorted(available_labels)),
        size=min(k, len(available_labels)),
        replace=False,
    )
    return selected.tolist()


def create_watermark_bundle(
    dataset: Dataset,
    config: WatermarkConfig,
    num_classes: int,
    seed: int,
    available_labels: list[int] | None = None,
) -> WatermarkBundle:
    key_images = _sample_key_images(
        dataset=dataset, image_count=config.hash_image_count, seed=seed
    )
    lambda_digest = hash_image_sequence(
        key_images, config.owner_key, namespace="lambda", hash_name=config.hash_name
    )
    mu_digest = hash_image_sequence(
        key_images, config.owner_key, namespace="mu", hash_name=config.hash_name
    )
    class_digest = hash_image_sequence(
        key_images, config.owner_key, namespace="classes", hash_name=config.hash_name
    )

    lambda_seed = seed_from_digest(lambda_digest)
    mu_seed = seed_from_digest(mu_digest)
    class_seed = seed_from_digest(class_digest)
    train_seed = seed_from_digest(
        hash_image_sequence(
            key_images, config.owner_key, namespace="train-triggers", hash_name=config.hash_name
        )
    )
    test_seed = seed_from_digest(
        hash_image_sequence(
            key_images, config.owner_key, namespace="test-triggers", hash_name=config.hash_name
        )
    )

    if available_labels is None:
        available_labels = list(unique_labels(dataset))
    effective_k = min(config.k, len(available_labels))
    selected_classes = _derive_class_subset(available_labels, effective_k, class_seed)
    lambda_alpha, lambda_weights = _derive_dirichlet_from_seed(lambda_seed, effective_k)
    mu_alpha, mu_weights = _derive_dirichlet_from_seed(mu_seed, effective_k)

    return WatermarkBundle(
        owner_key=config.owner_key,
        hash_name=config.hash_name,
        hash_image_count=config.hash_image_count,
        k=effective_k,
        selected_classes=selected_classes,
        lambda_alpha=lambda_alpha,
        mu_alpha=mu_alpha,
        lambda_weights=lambda_weights,
        mu_weights=mu_weights,
        overlay=config.overlay,
        train_seed=train_seed,
        test_seed=test_seed,
    )


def _overlay_origin(
    height: int, width: int, size: int, position: str
) -> tuple[int, int]:
    if position == "top_left":
        return 0, 0
    if position == "top_right":
        return 0, max(0, width - size)
    if position == "bottom_left":
        return max(0, height - size), 0
    if position == "bottom_right":
        return max(0, height - size), max(0, width - size)
    raise ValueError(
        "overlay.position must be one of top_left, top_right, bottom_left, bottom_right."
    )


def apply_overlay(image: torch.Tensor, overlay: OverlayConfig) -> torch.Tensor:
    result = image.clone()
    _, height, width = result.shape
    size = min(overlay.size, height, width)
    start_y, start_x = _overlay_origin(height, width, size, overlay.position)

    if overlay.pattern == "checkerboard":
        grid_y = torch.arange(size).unsqueeze(1)
        grid_x = torch.arange(size).unsqueeze(0)
        patch = ((grid_y + grid_x) % 2).float().unsqueeze(0).expand_as(
            result[:, start_y : start_y + size, start_x : start_x + size]
        )
        result[:, start_y : start_y + size, start_x : start_x + size] = patch
        return result

    if overlay.pattern == "circle":
        center_y = start_y + size // 2
        center_x = start_x + size // 2
        radius = max(1, size // 2)
        inner_radius = max(0, radius - overlay.circle_thickness)
        for y in range(height):
            for x in range(width):
                distance_sq = (x - center_x) ** 2 + (y - center_y) ** 2
                if distance_sq <= radius**2:
                    value = 1.0 if distance_sq > inner_radius**2 else 0.0
                    result[:, y, x] = value
        return result

    raise ValueError("overlay.pattern must be either checkerboard or circle.")


def generate_trigger_dataset(
    dataset: Dataset,
    watermark_bundle: WatermarkBundle,
    num_samples: int,
    num_classes: int,
    split: str,
) -> TriggerDataset:
    class_to_indices = class_index_map(dataset)
    for class_id in watermark_bundle.selected_classes:
        if class_id not in class_to_indices:
            raise ValueError(
                f"Selected class {class_id} is missing from the dataset split."
            )

    split_seed = watermark_bundle.train_seed if split == "train" else watermark_bundle.test_seed
    rng = np.random.default_rng(split_seed)
    mixed_images: list[torch.Tensor] = []
    mixed_labels: list[torch.Tensor] = []

    for _ in range(num_samples):
        images: list[torch.Tensor] = []
        labels: list[int] = []
        for class_position, class_id in enumerate(watermark_bundle.selected_classes):
            class_candidates = class_to_indices[class_id]
            sampled_index = int(rng.choice(class_candidates))
            image, label = dataset[sampled_index]
            images.append(image.float())
            labels.append(int(label))

        mixed_image = torch.zeros_like(images[0])
        mixed_label = torch.zeros(num_classes, dtype=torch.float32)
        for coeff, image in zip(watermark_bundle.lambda_weights, images):
            mixed_image = mixed_image + float(coeff) * image
        for coeff, label in zip(watermark_bundle.mu_weights, labels):
            mixed_label[label] = mixed_label[label] + float(coeff)

        mixed_image = apply_overlay(mixed_image.clamp(0.0, 1.0), watermark_bundle.overlay)
        mixed_images.append(mixed_image.clamp(0.0, 1.0))
        mixed_labels.append(mixed_label)

    return TriggerDataset(
        images=torch.stack(mixed_images), targets=torch.stack(mixed_labels)
    )


def verify_ownership(accuracy: float, threshold: float) -> bool:
    return accuracy >= threshold

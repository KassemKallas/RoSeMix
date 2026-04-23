from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rosemix.config import OverlayConfig, WatermarkConfig
from rosemix.watermark import (
    create_watermark_bundle,
    generate_trigger_dataset,
    hash_image_sequence,
)


class ToyDataset(Dataset):
    def __init__(self) -> None:
        self.images = []
        self.labels = []
        for label in range(4):
            for instance_index in range(3):
                value = float(label + instance_index) / 10.0
                self.images.append(torch.full((1, 28, 28), value))
                self.labels.append(label)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], self.labels[index]


class WatermarkTests(unittest.TestCase):
    def test_hash_uses_all_selected_images(self) -> None:
        image_a = torch.zeros(1, 28, 28)
        image_b = torch.ones(1, 28, 28)
        image_c = torch.full((1, 28, 28), 0.5)

        digest_ab = hash_image_sequence([image_a, image_b], "owner", "lambda", "sha512")
        digest_ac = hash_image_sequence([image_a, image_c], "owner", "lambda", "sha512")

        self.assertNotEqual(digest_ab, digest_ac)

    def test_watermark_bundle_is_deterministic(self) -> None:
        dataset = ToyDataset()
        config = WatermarkConfig(
            k=2,
            owner_key="owner",
            hash_image_count=4,
            overlay=OverlayConfig(pattern="checkerboard", position="top_left", size=6),
        )
        first = create_watermark_bundle(dataset, config, num_classes=4, seed=99)
        second = create_watermark_bundle(dataset, config, num_classes=4, seed=99)

        self.assertEqual(first.selected_classes, second.selected_classes)
        self.assertEqual(first.lambda_weights, second.lambda_weights)
        self.assertEqual(first.mu_weights, second.mu_weights)

    def test_trigger_generation_returns_probability_targets(self) -> None:
        dataset = ToyDataset()
        config = WatermarkConfig(
            k=2,
            owner_key="owner",
            hash_image_count=4,
            train_trigger_size=6,
            test_trigger_size=6,
            overlay=OverlayConfig(pattern="checkerboard", position="top_left", size=6),
        )
        bundle = create_watermark_bundle(dataset, config, num_classes=4, seed=7)
        triggers = generate_trigger_dataset(
            dataset=dataset,
            watermark_bundle=bundle,
            num_samples=4,
            num_classes=4,
            split="train",
        )

        image, target = triggers[0]
        self.assertEqual(tuple(image.shape), (1, 28, 28))
        self.assertEqual(tuple(target.shape), (4,))
        self.assertAlmostEqual(float(target.sum().item()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()

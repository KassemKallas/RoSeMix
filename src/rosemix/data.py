from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, Subset, random_split
from torchvision import transforms
from torchvision.datasets import CIFAR10, FashionMNIST, FakeData, MNIST

from .config import DatasetConfig


class GTSRBFolderDataset(Dataset):
    """Loads the locally unpacked GTSRB folders used in the legacy project."""

    def __init__(self, root: str | Path, split: str) -> None:
        split_name = "Train" if split == "train" else "Test"
        base_dir = Path(root) / split_name
        if not base_dir.exists():
            raise FileNotFoundError(
                f"GTSRB split directory {base_dir} does not exist. "
                "Point dataset.root at a folder that contains Train/ and Test/."
            )

        self.transform = transforms.Compose(
            [transforms.Resize((32, 32)), transforms.ToTensor()]
        )
        self.samples: list[Path] = []
        self.targets: list[int] = []

        class_dirs = sorted(
            [
                path
                for path in base_dir.iterdir()
                if path.is_dir() and path.name.isdigit()
            ],
            key=lambda path: int(path.name),
        )
        for class_dir in class_dirs:
            class_id = int(class_dir.name)
            for image_path in sorted(class_dir.iterdir()):
                if image_path.suffix.lower() not in {".png", ".ppm", ".jpg", ".jpeg"}:
                    continue
                self.samples.append(image_path)
                self.targets.append(class_id)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = Image.open(self.samples[index]).convert("RGB")
        return self.transform(image), self.targets[index]


class OneHotDataset(Dataset):
    def __init__(self, base_dataset: Dataset, num_classes: int) -> None:
        self.base_dataset = base_dataset
        self.num_classes = num_classes

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, label = self.base_dataset[index]
        target = F.one_hot(torch.tensor(label), num_classes=self.num_classes).float()
        return image.float(), target


class TriggerDataset(Dataset):
    def __init__(self, images: torch.Tensor, targets: torch.Tensor) -> None:
        self.images = images.float()
        self.targets = targets.float()

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.targets[index]


@dataclass
class DatasetBundle:
    train: Dataset
    test: Dataset
    finetune: Dataset
    num_classes: int


def _limit_dataset(
    dataset: Dataset, max_samples: int | None, seed: int
) -> Dataset:
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:max_samples].tolist()
    return Subset(dataset, indices)


def get_targets(dataset: Dataset) -> list[int]:
    if isinstance(dataset, Subset):
        parent_targets = get_targets(dataset.dataset)
        return [parent_targets[index] for index in dataset.indices]

    for attribute in ("targets", "labels"):
        if hasattr(dataset, attribute):
            targets = getattr(dataset, attribute)
            if torch.is_tensor(targets):
                return [int(value) for value in targets.tolist()]
            return [int(value) for value in targets]

    if hasattr(dataset, "samples"):
        return [int(label) for _, label in getattr(dataset, "samples")]
    return [int(dataset[index][1]) for index in range(len(dataset))]


def _split_train_and_finetune(
    dataset: Dataset, finetune_fraction: float, seed: int
) -> tuple[Dataset, Dataset]:
    train_size = max(1, int(round((1.0 - finetune_fraction) * len(dataset))))
    finetune_size = len(dataset) - train_size
    if finetune_size == 0:
        finetune_size = 1
        train_size = len(dataset) - 1
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, finetune_size], generator=generator)


def _build_fake_dataset(config: DatasetConfig) -> DatasetBundle:
    if config.name == "fake_mnist":
        image_size = (1, 28, 28)
    else:
        image_size = (3, 32, 32)
    dataset = FakeData(
        size=config.fake_train_size + config.fake_test_size,
        image_size=image_size,
        num_classes=config.num_classes,
        transform=transforms.ToTensor(),
    )
    train_size = config.fake_train_size
    test_size = config.fake_test_size
    generator = torch.Generator().manual_seed(0)
    train_full, test = random_split(dataset, [train_size, test_size], generator=generator)
    train, finetune = _split_train_and_finetune(
        train_full, config.finetune_fraction, seed=1
    )
    return DatasetBundle(train=train, test=test, finetune=finetune, num_classes=config.num_classes)


def load_dataset_bundle(config: DatasetConfig, seed: int) -> DatasetBundle:
    if config.name in {"fake_mnist", "fake_cifar10"}:
        bundle = _build_fake_dataset(config)
    elif config.name == "mnist":
        train_full = MNIST(
            root=config.root,
            train=True,
            download=config.download,
            transform=transforms.ToTensor(),
        )
        test = MNIST(
            root=config.root,
            train=False,
            download=config.download,
            transform=transforms.ToTensor(),
        )
        train, finetune = _split_train_and_finetune(
            train_full, config.finetune_fraction, seed
        )
        bundle = DatasetBundle(train=train, test=test, finetune=finetune, num_classes=config.num_classes)
    elif config.name == "fashionmnist":
        train_full = FashionMNIST(
            root=config.root,
            train=True,
            download=config.download,
            transform=transforms.ToTensor(),
        )
        test = FashionMNIST(
            root=config.root,
            train=False,
            download=config.download,
            transform=transforms.ToTensor(),
        )
        train, finetune = _split_train_and_finetune(
            train_full, config.finetune_fraction, seed
        )
        bundle = DatasetBundle(train=train, test=test, finetune=finetune, num_classes=config.num_classes)
    elif config.name in {"cifar10", "transfer_cifar10"}:
        train_full = CIFAR10(
            root=config.root,
            train=True,
            download=config.download,
            transform=transforms.ToTensor(),
        )
        test = CIFAR10(
            root=config.root,
            train=False,
            download=config.download,
            transform=transforms.ToTensor(),
        )
        train, finetune = _split_train_and_finetune(
            train_full, config.finetune_fraction, seed
        )
        bundle = DatasetBundle(train=train, test=test, finetune=finetune, num_classes=config.num_classes)
    elif config.name == "gtsrb":
        train_full = GTSRBFolderDataset(root=config.root, split="train")
        test = GTSRBFolderDataset(root=config.root, split="test")
        train, finetune = _split_train_and_finetune(
            train_full, config.finetune_fraction, seed
        )
        bundle = DatasetBundle(train=train, test=test, finetune=finetune, num_classes=config.num_classes)
    else:  # pragma: no cover - guarded by config validation
        raise ValueError(f"Unsupported dataset {config.name!r}.")

    bundle.train = _limit_dataset(bundle.train, config.max_train_samples, seed + 11)
    bundle.test = _limit_dataset(bundle.test, config.max_test_samples, seed + 13)
    bundle.finetune = _limit_dataset(
        bundle.finetune, config.max_finetune_samples, seed + 17
    )
    return bundle


def class_index_map(dataset: Dataset) -> dict[int, list[int]]:
    mapping: dict[int, list[int]] = {}
    for index, label in enumerate(get_targets(dataset)):
        mapping.setdefault(int(label), []).append(index)
    return mapping


def unique_labels(dataset: Dataset) -> Sequence[int]:
    return sorted(set(get_targets(dataset)))

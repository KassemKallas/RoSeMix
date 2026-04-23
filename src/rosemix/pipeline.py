from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

from .attacks import (
    run_dynamic_quantization_attack,
    run_finetune_attack,
    run_jpeg_attack,
    run_pruning_attack,
    run_usurper_attack,
)
from .config import ExperimentConfig
from .data import OneHotDataset, load_dataset_bundle, unique_labels
from .models import build_model
from .reporting import write_run_report
from .training import evaluate_named_loaders, run_training
from .utils import dump_json, ensure_dir, set_seed
from .watermark import (
    create_watermark_bundle,
    generate_trigger_dataset,
    verify_ownership,
)


def _make_loader(
    dataset,
    batch_size: int,
    num_workers: int,
    *,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def _save_checkpoint(path: Path, model: torch.nn.Module, config: ExperimentConfig) -> None:
    torch.save({"state_dict": model.state_dict(), "config": config.to_dict()}, path)


def run_experiment(config: ExperimentConfig) -> dict[str, object]:
    set_seed(config.training.seed)
    device = config.device
    output_dir = ensure_dir(Path(config.output.root_dir) / config.output.experiment_name)
    checkpoint_dir = ensure_dir(output_dir / "checkpoints")

    dataset_bundle = load_dataset_bundle(config.dataset, seed=config.training.seed)
    clean_train_dataset = OneHotDataset(dataset_bundle.train, dataset_bundle.num_classes)
    clean_test_dataset = OneHotDataset(dataset_bundle.test, dataset_bundle.num_classes)
    clean_finetune_dataset = OneHotDataset(
        dataset_bundle.finetune, dataset_bundle.num_classes
    )

    watermark_bundle = create_watermark_bundle(
        dataset=dataset_bundle.train,
        config=config.watermark,
        num_classes=dataset_bundle.num_classes,
        seed=config.training.seed,
        available_labels=sorted(
            set(unique_labels(dataset_bundle.train)).intersection(
                unique_labels(dataset_bundle.test)
            )
        ),
    )
    watermark_train_dataset = generate_trigger_dataset(
        dataset=dataset_bundle.train,
        watermark_bundle=watermark_bundle,
        num_samples=config.watermark.train_trigger_size,
        num_classes=dataset_bundle.num_classes,
        split="train",
    )
    watermark_test_dataset = generate_trigger_dataset(
        dataset=dataset_bundle.test,
        watermark_bundle=watermark_bundle,
        num_samples=config.watermark.test_trigger_size,
        num_classes=dataset_bundle.num_classes,
        split="test",
    )

    benign_train_loader = _make_loader(
        clean_train_dataset,
        config.training.batch_size,
        config.training.num_workers,
        shuffle=True,
    )
    test_loader = _make_loader(
        clean_test_dataset,
        config.training.batch_size,
        config.training.num_workers,
        shuffle=False,
    )
    finetune_loader = _make_loader(
        clean_finetune_dataset,
        config.training.batch_size,
        config.training.num_workers,
        shuffle=True,
    )
    watermark_train_loader = _make_loader(
        watermark_train_dataset,
        config.training.batch_size,
        config.training.num_workers,
        shuffle=False,
    )
    watermark_test_loader = _make_loader(
        watermark_test_dataset,
        config.training.batch_size,
        config.training.num_workers,
        shuffle=False,
    )

    eval_loaders = {
        "test": test_loader,
        "watermark_train": watermark_train_loader,
        "watermark_test": watermark_test_loader,
    }

    summary: dict[str, object] = {
        "dataset": config.dataset.name,
        "num_classes": dataset_bundle.num_classes,
        "device": str(device),
        "output_dir": str(output_dir),
        "watermark_bundle": watermark_bundle.to_dict(),
        "stages": {},
    }

    if config.run_benign_training:
        benign_model = build_model(config).to(device)
        benign_result = run_training(
            model=benign_model,
            train_loader=benign_train_loader,
            eval_loaders=eval_loaders,
            training_config=config.training,
            device=device,
            selection_metric="test.accuracy",
        )
        benign_metrics = evaluate_named_loaders(benign_model, eval_loaders, device)
        summary["stages"]["benign_training"] = {
            **benign_result,
            "final_metrics": benign_metrics,
            "ownership_verified": verify_ownership(
                benign_metrics["watermark_test"]["accuracy"],
                config.watermark.verification_threshold,
            ),
        }
        if config.output.save_checkpoints:
            _save_checkpoint(checkpoint_dir / "benign.pt", benign_model, config)

    watermarked_model = None
    if config.run_watermark_training:
        watermarked_train_dataset = ConcatDataset(
            [clean_train_dataset, watermark_train_dataset]
        )
        watermarked_train_loader = _make_loader(
            watermarked_train_dataset,
            config.training.batch_size,
            config.training.num_workers,
            shuffle=True,
        )

        watermarked_model = build_model(config).to(device)
        watermarked_result = run_training(
            model=watermarked_model,
            train_loader=watermarked_train_loader,
            eval_loaders=eval_loaders,
            training_config=config.training,
            device=device,
            selection_metric="watermark_train.accuracy",
        )
        watermarked_metrics = evaluate_named_loaders(
            watermarked_model, eval_loaders, device
        )
        summary["stages"]["watermark_training"] = {
            **watermarked_result,
            "final_metrics": watermarked_metrics,
            "ownership_verified": verify_ownership(
                watermarked_metrics["watermark_test"]["accuracy"],
                config.watermark.verification_threshold,
            ),
        }
        if config.output.save_checkpoints:
            _save_checkpoint(checkpoint_dir / "watermarked.pt", watermarked_model, config)

    if watermarked_model is not None:
        if config.attacks.run_finetune:
            summary["stages"]["fine_tuning_attack"] = run_finetune_attack(
                model=watermarked_model,
                model_name=config.model.name or "",
                finetune_loader=finetune_loader,
                eval_loaders=eval_loaders,
                training_config=config.training,
                device=device,
            )

        if config.attacks.run_pruning:
            summary["stages"]["pruning_attack"] = run_pruning_attack(
                model=watermarked_model,
                eval_loaders=eval_loaders,
                pruning_rates=config.attacks.pruning_rates,
                pruning_runs=config.attacks.pruning_runs,
                device=device,
            )

        if config.attacks.run_dynamic_quantization:
            summary["stages"]["dynamic_quantization"] = run_dynamic_quantization_attack(
                model=watermarked_model,
                eval_loaders=eval_loaders,
                dtype_names=config.attacks.dynamic_quantization_dtypes,
            )

        if config.attacks.run_jpeg:
            summary["stages"]["jpeg_attack"] = run_jpeg_attack(
                model=watermarked_model,
                eval_loaders=eval_loaders,
                qualities=config.attacks.jpeg_qualities,
                device=device,
            )

        if config.attacks.run_usurper:
            summary["stages"]["usurper_attack"] = run_usurper_attack(
                model=watermarked_model,
                dataset=dataset_bundle.test,
                watermark_config=config.watermark,
                num_classes=dataset_bundle.num_classes,
                trials=config.attacks.usurper_trials,
                batch_size=config.training.batch_size,
                device=device,
                seed=config.training.seed,
            )

    dump_json(output_dir / "resolved_config.json", config.to_dict())
    dump_json(output_dir / "watermark_bundle.json", watermark_bundle.to_dict())
    dump_json(output_dir / "summary.json", summary)
    paper_metrics = write_run_report(output_dir, summary, config.to_dict())
    summary["paper_metrics"] = paper_metrics
    dump_json(output_dir / "summary.json", summary)
    return summary

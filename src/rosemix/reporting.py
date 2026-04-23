from __future__ import annotations

from pathlib import Path
from typing import Any

from .utils import dump_json


def _stage_row(stage_name: str, metrics: dict[str, dict[str, float]]) -> dict[str, Any]:
    return {
        "stage": stage_name,
        "TA": metrics["test"]["accuracy"],
        "RecTr": metrics["watermark_train"]["accuracy"],
        "RecTs": metrics["watermark_test"]["accuracy"],
    }


def build_paper_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    stages = summary.get("stages", {})

    if "benign_training" in stages:
        rows.append(
            _stage_row("BenignTraining", stages["benign_training"]["final_metrics"])
        )

    if "watermark_training" in stages:
        rows.append(
            _stage_row("WatermarkTraining", stages["watermark_training"]["final_metrics"])
        )

    if "fine_tuning_attack" in stages:
        rows.append(_stage_row("FineTuning", stages["fine_tuning_attack"]["metrics"]))

    for pruning_entry in stages.get("pruning_attack", []):
        rows.append(
            {
                "stage": f"Pruning@{pruning_entry['pruning_rate']}",
                "TA": pruning_entry["average_metrics"]["test"]["accuracy"],
                "RecTr": pruning_entry["average_metrics"]["watermark_train"]["accuracy"],
                "RecTs": pruning_entry["average_metrics"]["watermark_test"]["accuracy"],
            }
        )

    dynamic_quantization = stages.get("dynamic_quantization", {})
    for dtype_name, payload in dynamic_quantization.items():
        if "metrics" not in payload:
            continue
        rows.append(_stage_row(f"DynamicQuantization[{dtype_name}]", payload["metrics"]))

    for jpeg_entry in stages.get("jpeg_attack", []):
        rows.append(_stage_row(f"JPEG[{jpeg_entry['jpeg_quality']}]", jpeg_entry["metrics"]))

    usurper = stages.get("usurper_attack")
    return {
        "rows": rows,
        "usurper_average_accuracy": None
        if usurper is None
        else usurper.get("average_accuracy"),
    }


def _format_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No stage metrics recorded._\n"

    header = "| Stage | TA | RecTr | RecTs |\n|---|---:|---:|---:|\n"
    lines = []
    for row in rows:
        lines.append(
            f"| {row['stage']} | {row['TA']:.2f} | {row['RecTr']:.2f} | {row['RecTs']:.2f} |"
        )
    return header + "\n".join(lines) + "\n"


def write_run_report(
    output_dir: str | Path, summary: dict[str, Any], resolved_config: dict[str, Any]
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    paper_metrics = build_paper_metrics(summary)
    dump_json(output_dir / "paper_metrics.json", paper_metrics)

    markdown_parts = [
        "# RoSe-Mix Run Report",
        "",
        f"- Dataset: `{summary['dataset']}`",
        f"- Device: `{summary['device']}`",
        f"- Effective watermark k: `{summary['watermark_bundle']['k']}`",
        f"- Selected watermark classes: `{summary['watermark_bundle']['selected_classes']}`",
        "",
        "## Paper-Style Metrics",
        "",
        _format_table(paper_metrics["rows"]),
    ]

    usurper_avg = paper_metrics.get("usurper_average_accuracy")
    if usurper_avg is not None:
        markdown_parts.extend(
            [
                "## Usurper",
                "",
                f"- Average fake-key recovery accuracy: `{usurper_avg:.2f}`",
                "",
            ]
        )

    markdown_parts.extend(
        [
            "## Key Config",
            "",
            f"- Model: `{resolved_config['model']['name']}`",
            f"- Epochs: `{resolved_config['training']['epochs']}`",
            f"- Batch size: `{resolved_config['training']['batch_size']}`",
            f"- Trigger train/test sizes: "
            f"`{resolved_config['watermark']['train_trigger_size']}` / "
            f"`{resolved_config['watermark']['test_trigger_size']}`",
            f"- Hash image count: `{resolved_config['watermark']['hash_image_count']}`",
            "",
        ]
    )

    (output_dir / "REPORT.md").write_text("\n".join(markdown_parts), encoding="utf-8")
    return paper_metrics

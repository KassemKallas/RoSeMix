from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rosemix.reporting import build_paper_metrics


class ReportingTests(unittest.TestCase):
    def test_build_paper_metrics_extracts_stage_rows(self) -> None:
        summary = {
            "stages": {
                "benign_training": {
                    "final_metrics": {
                        "test": {"accuracy": 70.52},
                        "watermark_train": {"accuracy": 0.0},
                        "watermark_test": {"accuracy": 1.2},
                    }
                },
                "watermark_training": {
                    "final_metrics": {
                        "test": {"accuracy": 78.0},
                        "watermark_train": {"accuracy": 100.0},
                        "watermark_test": {"accuracy": 96.8},
                    }
                },
                "fine_tuning_attack": {
                    "metrics": {
                        "test": {"accuracy": 78.0},
                        "watermark_train": {"accuracy": 100.0},
                        "watermark_test": {"accuracy": 96.8},
                    }
                },
                "usurper_attack": {"average_accuracy": 15.0},
            }
        }

        report = build_paper_metrics(summary)

        self.assertEqual(report["rows"][0]["stage"], "BenignTraining")
        self.assertEqual(report["rows"][1]["stage"], "WatermarkTraining")
        self.assertEqual(report["rows"][2]["stage"], "FineTuning")
        self.assertEqual(report["usurper_average_accuracy"], 15.0)


if __name__ == "__main__":
    unittest.main()

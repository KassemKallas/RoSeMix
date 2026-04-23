from __future__ import annotations

import argparse
import json

from .config import load_experiment_config
from .pipeline import run_experiment


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a RoSe-Mix experiment from a YAML configuration file."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a YAML config file under configs/ or a custom path.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override config values with dotted.path=value, e.g. training.epochs=1",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    config = load_experiment_config(args.config, overrides=args.set)
    summary = run_experiment(config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

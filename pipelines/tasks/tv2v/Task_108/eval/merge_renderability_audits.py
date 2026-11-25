#!/usr/bin/env python3
"""Strictly merge resumable Task 108 renderability-audit checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.generate import candidate_config_paths, load_config
from src.pipeline.renderability import (
    merge_renderability_checkpoints,
    write_report_atomic,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge complete, non-conflicting Task 108 renderability checkpoints"
    )
    parser.add_argument("--population-audit", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PIPELINE_ROOT / "config")
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pinned_configs = [
        load_config(path) for path in candidate_config_paths(args.config)
    ]
    report = merge_renderability_checkpoints(
        inputs=args.input,
        population_audit=args.population_audit,
        pinned_configs=pinned_configs,
    )
    write_report_atomic(args.output, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

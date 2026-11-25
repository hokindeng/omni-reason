#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import DATASET_REVISION, SOURCE_PLAN  # noqa: E402
from src.pipeline.pipeline import generate, preflight  # noqa: E402


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("--preflight", action="store_true")
    value.add_argument("--raw-root", default=f"/opt/task641/raw/{DATASET_REVISION}")
    value.add_argument("--source-plan", default=str(SOURCE_PLAN))
    value.add_argument("--rights-manifest", default="/opt/task641/rights.jsonl")
    value.add_argument("--output", default="/opt/task641/output")
    value.add_argument("--report", default="/opt/task641/generation-audit.json")
    value.add_argument("--num-samples", type=int)
    value.add_argument("--sample-id", action="append", default=[])
    return value


if __name__ == "__main__":
    args = parser().parse_args()
    if args.preflight:
        preflight(args)
    else:
        generate(args, REPOSITORY_ROOT)

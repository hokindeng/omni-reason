#!/usr/bin/env python3
"""Generate deterministic Task 255 samples from a local nuScenes data root."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit
from src.pipeline.pipeline import generate, inventory_document
from src.pipeline.source import load_nuscenes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataroot",
        type=Path,
        default=Path(os.environ.get("NUSCENES_DATAROOT", "/data/nuscenes")),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("TV2V_OUTPUT_DIR", str(TASK_ROOT / "data"))),
    )
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--inventory-json", type=Path)
    parser.add_argument(
        "--report",
        type=Path,
        help="write the exact generation/resume result as JSON without overwriting",
    )
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.allow_dirty:
        commit = args.pipeline_commit or subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()
    else:
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if args.pipeline_commit and args.pipeline_commit != commit:
            raise SystemExit("--pipeline-commit differs from clean HEAD")
    ordinals = [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    if args.inventory_json:
        document = inventory_document(load_nuscenes(args.dataroot))
        args.inventory_json.parent.mkdir(parents=True, exist_ok=True)
        args.inventory_json.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    result = generate(
        dataroot=args.dataroot,
        output_root=args.output_dir,
        commit=commit,
        ordinals=ordinals,
        num_samples=args.num_samples,
    )
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if args.report.exists():
            if args.report.read_text(encoding="utf-8") != payload:
                raise FileExistsError(f"refusing to overwrite different report: {args.report}")
        else:
            args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()

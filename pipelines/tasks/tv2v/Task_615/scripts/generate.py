#!/usr/bin/env python3
"""Generate or safely resume canonical Task 615 samples."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import resolve_clean_commit
from src.pipeline import GenerateOptions, PipelineError, generate_dataset
from src.pipeline.config import GATE_B_ORDINALS
from src.pipeline.source import SourceError
from src.pipeline.transform import TransformError


def current_commit() -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinal", action="append", type=int, default=[])
    parser.add_argument("--gate-b", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--expected-commit")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        if args.gate_b and (args.num_samples is not None or args.ordinal):
            raise PipelineError(
                "--gate-b is mutually exclusive with --num-samples/--ordinal"
            )
        commit = (
            resolve_clean_commit(REPOSITORY_ROOT) if args.formal else current_commit()
        )
        if args.expected_commit is not None and commit != args.expected_commit:
            raise PipelineError("--expected-commit differs from the producing HEAD")
        summary = generate_dataset(
            args.census,
            GenerateOptions(
                raw_root=args.raw_root,
                output_root=args.output_root,
                expected_commit=commit,
                source_inventory=args.source_inventory,
                num_samples=args.num_samples,
                ordinals=GATE_B_ORDINALS if args.gate_b else tuple(args.ordinal),
                formal=args.formal,
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe,
            ),
        )
        if args.report is not None:
            if args.report.exists():
                raise PipelineError(f"refusing to overwrite report: {args.report}")
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    except (
        OSError,
        ValueError,
        PipelineError,
        TransformError,
        SourceError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
        zipfile.BadZipFile,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

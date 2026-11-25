#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline import JHMDBSource, PipelineConfig, TaskPipeline


def indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(sorted({int(item) for item in value.split(",")}))
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not result or min(result) < 0:
        raise argparse.ArgumentTypeError("indices must be non-negative")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Task 381 background-bokeh samples"
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(os.environ.get("TASK381_RAW_ROOT", ROOT / "raw")),
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--sample-indices", type=indices)
    selection.add_argument("--num-samples", type=int)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--allow-partial-source", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")

    config = PipelineConfig(
        raw_root=args.raw_root.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY,
        formal=args.formal,
        allow_partial_source=args.allow_partial_source,
    )
    pipeline = TaskPipeline(
        config, JHMDBSource(config.raw_root, config.allow_partial_source)
    )
    candidates, inventory = pipeline.inventory()
    by_index = {candidate.index: candidate for candidate in candidates}
    if args.sample_indices is not None:
        missing = sorted(set(args.sample_indices) - set(by_index))
        if missing:
            raise ValueError(f"unknown sample indices: {missing}")
        selected = tuple(by_index[index] for index in args.sample_indices)
    elif args.num_samples is not None:
        selected = candidates[: args.num_samples]
    else:
        selected = candidates
    if args.audit_only:
        selected = ()
    report = {
        "schema": "task381-run/1",
        "inventory": inventory,
        "execution": {
            "formal": args.formal,
            "dirty": pipeline.dirty,
            "commit": pipeline.commit,
            "selected_indices": [candidate.index for candidate in selected],
            "selected_sample_ids": [candidate.sample_id for candidate in selected],
        },
    }
    if not args.audit_only:
        report["results"] = pipeline.generate(selected)
    payload = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        BrokenPipeError,
        FileExistsError,
        FileNotFoundError,
        KeyError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

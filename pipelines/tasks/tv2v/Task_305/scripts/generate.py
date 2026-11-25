#!/usr/bin/env python3
"""Generate deterministic Task 305 samples from a frozen source inventory."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import TaskPipeline


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def write_new(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("/tmp/task305-dl3dv-raw"))
    parser.add_argument(
        "--cache-root", type=Path, default=Path("/tmp/task305-dl3dv-cache")
    )
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("/tmp/task305-output"))
    parser.add_argument(
        "--num-samples",
        type=positive_int,
        help="local-smoke only; formal stages use their policy-bound scope",
    )
    parser.add_argument(
        "--ordinal-start",
        type=int,
        help="Full only: inclusive first ordinal for a deterministic shard",
    )
    parser.add_argument(
        "--ordinal-stop",
        type=int,
        help="Full only: exclusive final ordinal for a deterministic shard",
    )
    parser.add_argument("--expected-commit")
    parser.add_argument(
        "--source-family",
        dest="source_families",
        action="append",
        choices=("tartanair_v2", "dl3dv_10k"),
        help=(
            "repeatable source filter; formal selection still requires every "
            "source-specific admission prerequisite"
        ),
    )
    parser.add_argument(
        "--stage",
        choices=(
            "local-smoke",
            "gate-b",
            "validation",
            "full",
            "gate-c",
            "publication",
            "final",
        ),
        default="local-smoke",
        help=(
            "source-policy stage; every stage except local-smoke fails closed "
            "on missing policy or admission evidence"
        ),
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    settings = {
        "raw_root": args.raw_root.resolve(),
        "cache_root": args.cache_root.resolve(),
        "source_inventory": (
            args.source_inventory.resolve()
            if args.source_inventory is not None
            else (args.raw_root / "source_inventory.json").resolve()
        ),
        "output_root": args.output_root.resolve(),
        "num_samples": args.num_samples,
        "ordinal_start": args.ordinal_start,
        "ordinal_stop": args.ordinal_stop,
        "expected_commit": args.expected_commit,
        "formal": True,
        "allow_synthetic": False,
        "stage": args.stage,
        "source_families": args.source_families,
    }
    result = TaskPipeline(settings).run()
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.report is not None:
        write_new(args.report.resolve(), payload)
    print(payload, end="")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

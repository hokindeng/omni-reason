#!/usr/bin/env python3
"""Generate canonical Task_406 samples in deterministic candidate order."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.generator import config  # noqa: E402
from src.generator.generator import generate_candidates  # noqa: E402


def _repository_root() -> Path:
    result = subprocess.run(
        ["git", "-C", str(TASK_ROOT), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return Path(result.stdout.strip())


def _parse_indices(value: str) -> list[int]:
    try:
        indices = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "candidate indices must be comma-separated integers"
        ) from exc
    if not indices:
        raise argparse.ArgumentTypeError("candidate index list cannot be empty")
    if indices != sorted(set(indices)):
        raise argparse.ArgumentTypeError("candidate indices must be unique and ascending")
    return indices


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=TASK_ROOT / "data" / "generated")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--candidate-indices", type=_parse_indices)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="development-only; forbidden for sealed Validation or Full generation",
    )
    parser.add_argument(
        "--shallow-media-check",
        action="store_true",
        help="development-only structural check; formal runs require complete decode",
    )
    args = parser.parse_args()
    if args.num_samples is not None:
        if not 1 <= args.num_samples <= config.MAX_CANDIDATES:
            parser.error(f"--num-samples must be in 1..{config.MAX_CANDIDATES}")
        indices = list(range(args.num_samples))
    elif args.candidate_indices is not None:
        indices = list(args.candidate_indices)
    else:
        indices = list(range(config.MAX_CANDIDATES))

    report = generate_candidates(
        indices,
        output_root=args.output_root,
        repository_root=_repository_root(),
        allow_dirty=args.allow_dirty,
        deep_media=not args.shallow_media_check,
    )
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

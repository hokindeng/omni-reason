#!/usr/bin/env python3
"""Audit all 1,440 logical candidates without rendering media."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator.audit import scan_candidate_pool  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("formal", "preview"), default="formal")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = scan_candidate_pool(args.profile)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        destination = Path(args.output)
        if destination.exists():
            raise ValueError(f"refusing to overwrite existing output: {destination}")
        destination.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

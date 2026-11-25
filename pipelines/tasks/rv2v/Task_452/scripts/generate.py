#!/usr/bin/env python3
"""Generate formal Task 452 Validation samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT)]

from src.output import generate_validation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--selection", type=Path, default=TASK_ROOT / "design" / "gate_b_selection.json")
    args = parser.parse_args()
    result = generate_validation(TASK_ROOT, args.output_root, args.selection, args.commit)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

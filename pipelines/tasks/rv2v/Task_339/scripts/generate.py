#!/usr/bin/env python3
"""Task 339 formal-Validation generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT)]

from src.pipeline import generate_validation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root", type=Path, required=True,
        help="Root containing the frozen dataset paths declared by the selection",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--selection",
        type=Path,
        default=TASK_ROOT / "design" / "gate_b_full_scope_selection_v5.json",
    )
    parser.add_argument(
        "--source-inventory",
        type=Path,
        default=TASK_ROOT / "source_manifests" / "2026-08-28_full-source-inventory.json",
    )
    args = parser.parse_args()
    result = generate_validation(
        repository_root=REPOSITORY_ROOT,
        task_root=TASK_ROOT,
        source_root=args.source_root,
        output_root=args.output_root,
        selection_path=args.selection,
        source_inventory_path=args.source_inventory,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

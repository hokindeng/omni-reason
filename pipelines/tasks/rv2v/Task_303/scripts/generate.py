#!/usr/bin/env python3
"""Task 303 plan and local formal-Validation generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import build_plan, generate_validation, read_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Task 303 RV2V pipeline")
    parser.add_argument("--manifest", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--generate-validation", action="store_true")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--ego-source", type=Path)
    parser.add_argument("--exo-source", type=Path)
    parser.add_argument("--annotation", type=Path)
    parser.add_argument(
        "--selection", type=Path,
        default=TASK_ROOT / "design" / "gate_b_selection.json",
    )
    args = parser.parse_args()
    if args.plan_only:
        result = build_plan(read_manifest(args.manifest))
    else:
        required = ["output_root", "ego_source", "exo_source", "annotation"]
        missing = [name for name in required if getattr(args, name) is None]
        if missing:
            parser.error("generation requires: " + ", ".join("--" + name.replace("_", "-") for name in missing))
        result = generate_validation(
            repository_root=REPOSITORY_ROOT,
            output_root=args.output_root,
            ego_source=args.ego_source,
            exo_source=args.exo_source,
            annotation_path=args.annotation,
            selection_path=args.selection,
            raw_manifest=read_manifest(args.manifest),
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

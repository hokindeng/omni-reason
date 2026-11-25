#!/usr/bin/env python3
"""Generate local Task 256 samples from a validated inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.catalog import catalog, load_inventory  # noqa: E402
from src.pipeline.sample_io import generate_candidate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--av2-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--candidate-index", action="append", type=int)
    parser.add_argument("--commit", help="testing only; formal runs resolve clean HEAD")
    parser.add_argument("--skip-raw-audit", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inventory = load_inventory(args.inventory)
    candidates = catalog(
        inventory,
        annotation_root=args.annotation_root,
        av2_root=args.av2_root,
    )
    selected = set(args.candidate_index or range(len(candidates)))
    if not selected.issubset(set(range(len(candidates)))):
        raise ValueError("candidate index falls outside inventory")
    commit = args.commit or resolve_clean_commit(REPOSITORY_ROOT)
    rows = []
    for candidate in candidates:
        if candidate.candidate_index not in selected:
            continue
        rows.append(
            generate_candidate(
                candidate,
                output_root=args.output_root,
                commit=commit,
                verify_raw=not args.skip_raw_audit,
            )
        )
    report = {
        "schema": "task256-local-generation-report/1",
        "commit": commit,
        "inventory_digest": inventory["inventory_digest"],
        "sample_count": len(rows),
        "samples": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report), "sample_count": len(rows)}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate selected Task 398 four-file samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(TASK_ROOT))

from core.base import assert_clean_worktree, resolve_clean_commit  # noqa: E402
from src.pipeline.annotations import build_candidates, candidates_by_index  # noqa: E402
from src.pipeline.pipeline import generate_sample  # noqa: E402


def _source_inventory(
    path: Path | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if path is None:
        return {}, {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "task-398-source-inventory/1":
        raise ValueError("source inventory schema is not canonical")
    sources = {item["source_name"]: item for item in payload.get("sources", [])}
    annotations = {
        item["name"]: item for item in payload.get("annotations", [])
    }
    if len(sources) != len(payload.get("sources", [])):
        raise ValueError("source inventory contains duplicate source names")
    return sources, annotations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--index", type=int, action="append", default=[])
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    candidates, inventory = build_candidates(args.labels_root)
    indices = list(args.index)
    if args.selection:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        if selection.get("schema_version") != "task-398-gate-b-selection/1":
            raise ValueError("selection schema is not canonical")
        if selection.get("candidate_inventory_sha256") != inventory[
            "candidate_inventory_sha256"
        ]:
            raise ValueError("selection is bound to another candidate inventory")
        indices.extend(int(item["index"]) for item in selection.get("samples", []))
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("generation indices must be non-empty and unique")
    if args.formal:
        assert_clean_worktree(REPOSITORY_ROOT)
        if resolve_clean_commit(REPOSITORY_ROOT) != args.expected_commit:
            raise ValueError("formal generation commit differs from clean HEAD")
        if args.selection is None or args.source_inventory is None:
            raise ValueError("formal generation requires selection and source inventory")
    sources, annotations = _source_inventory(args.source_inventory)
    indexed_candidates = candidates_by_index(candidates)
    results = []
    for index in indices:
        candidate = indexed_candidates.get(index)
        if candidate is None:
            raise ValueError(f"candidate index is not eligible: {index}")
        results.append(
            generate_sample(
                candidate,
                raw_root=args.raw_root,
                output_root=args.output_root,
                expected_commit=args.expected_commit,
                source_record=sources.get(candidate.source_name),
                annotation_records=annotations or None,
                formal=args.formal,
            )
        )
    print(
        json.dumps(
            {
                "status": "PASS",
                "candidate_inventory_sha256": inventory[
                    "candidate_inventory_sha256"
                ],
                "result_count": len(results),
                "results": results,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

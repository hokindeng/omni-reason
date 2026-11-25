#!/usr/bin/env python3
"""Generate Task 586 samples from staged How2Sign continuous videos."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    generate_candidate,
    load_candidates,
    load_source_inventory,
    select_candidates,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-index", type=int, action="append", default=[])
    parser.add_argument("--expected-commit")
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()

    if args.formal:
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if not args.expected_commit:
            raise SystemExit("--formal requires --expected-commit")
        if commit != args.expected_commit:
            raise SystemExit(f"clean commit {commit} != expected {args.expected_commit}")
    else:
        commit = args.expected_commit or "0" * 40
    candidates, candidate_inventory_sha256 = load_candidates(args.candidate_inventory)
    selected = select_candidates(
        candidates,
        num_samples=args.num_samples,
        selected_indexes=args.sample_index,
    )
    sources, source_inventory_sha256 = load_source_inventory(args.source_inventory)
    results = []
    for candidate in selected:
        key = (candidate.split, candidate.video_id)
        if key not in sources:
            raise ValueError(f"source inventory does not stage {key}")
        source = sources[key]
        if (
            source["upstream_archive_path"] != candidate.source_archive_path
            or int(source["upstream_archive_size"]) != candidate.source_archive_size
            or source["upstream_archive_git_oid"] != candidate.source_archive_git_oid
            or source["upstream_member"] != candidate.source_member
            or int(source["upstream_member_size"]) != candidate.source_member_size
            or source["upstream_member_crc32"] != candidate.source_member_crc32
        ):
            raise ValueError(f"staged source provenance mismatch: {key}")
        source_path = Path(source["local_path"])
        if not source_path.is_file() or source_path.stat().st_size != int(source["size"]):
            raise ValueError(f"staged source missing or size mismatch: {source_path}")
        results.append(
            generate_candidate(
                candidate,
                source=source,
                source_path=source_path,
                output_root=args.output_root,
                commit=commit,
                candidate_inventory_sha256=candidate_inventory_sha256,
                source_inventory_sha256=source_inventory_sha256,
            )
        )
    audit = {
        "schema_version": "task586-generation-audit/1",
        "task_id": "Task_586",
        "pipeline_commit": commit,
        "formal": args.formal,
        "candidate_inventory_sha256": candidate_inventory_sha256,
        "source_inventory_sha256": source_inventory_sha256,
        "requested_indexes": [candidate.index for candidate in selected],
        "sample_count": len(results),
        "state_counts": dict(Counter(result["state"] for result in results)),
        "samples": results,
    }
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "sample_count": len(results),
                "state_counts": audit["state_counts"],
                "audit": str(args.audit_output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

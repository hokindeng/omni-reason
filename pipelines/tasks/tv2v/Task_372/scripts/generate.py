#!/usr/bin/env python3
"""Generate deterministic Task 372 four-file V2V samples."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = next(
    parent for parent in (ROOT, *ROOT.parents) if (parent / ".git").exists()
)
sys.path.insert(0, str(ROOT))

from core.base import assert_clean_worktree  # noqa: E402
from src.pipeline.catalog import catalog, load_inventory, select_candidates  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.render import render_candidate  # noqa: E402
from src.pipeline.sample_io import (  # noqa: E402
    atomic_publish_local,
    build_metadata,
    temporary_sample_directory,
    validate_sample,
    write_control_files,
)
from src.pipeline.sources import SourceArchiveCache  # noqa: E402


def current_commit(*, formal: bool) -> str:
    if formal:
        assert_clean_worktree(REPOSITORY_ROOT)
    commit = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()
    if len(commit) != 40:
        raise ValueError("generation commit must be a full Git SHA")
    return commit


def parse_indices(value: str | None) -> list[int] | None:
    if value is None:
        return None
    if not value.strip():
        raise ValueError("--candidate-indices cannot be empty")
    return [int(item) for item in value.split(",")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path(os.environ.get("TASK372_INVENTORY", ROOT / "config" / "official-inventory.json")),
    )
    parser.add_argument(
        "--raw-root",
        default=os.environ.get("TASK372_RAW_ROOT", DEFAULT_CONFIG.raw_s3_prefix),
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "output")
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--candidate-indices")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()

    commit = current_commit(formal=args.formal)
    inventory = load_inventory(
        args.inventory,
        require_complete=args.formal,
        require_raw_identity=args.formal,
    )
    candidates = select_candidates(
        catalog(inventory),
        num_samples=args.num_samples,
        candidate_indices=parse_indices(args.candidate_indices),
    )
    generated: list[str] = []
    skipped: list[str] = []
    with SourceArchiveCache(args.raw_root, work_root=args.work_root) as sources:
        for candidate in candidates:
            destination = args.output_root / candidate.sample_id
            if destination.exists():
                validate_sample(
                    destination,
                    expected_candidate=candidate,
                    expected_commit=commit,
                )
                skipped.append(candidate.sample_id)
                print(json.dumps({"sample_id": candidate.sample_id, "status": "SKIPPED"}))
                continue
            image_archive, depth_archive = sources.pair(candidate)
            with temporary_sample_directory(args.output_root, candidate.sample_id) as temporary_name:
                temporary = Path(temporary_name)
                stats = render_candidate(
                    candidate,
                    image_archive,
                    depth_archive,
                    temporary,
                )
                metadata = build_metadata(candidate, stats, commit=commit)
                write_control_files(temporary, metadata)
                validate_sample(
                    temporary,
                    expected_candidate=candidate,
                    expected_commit=commit,
                )
                atomic_publish_local(temporary, destination)
            generated.append(candidate.sample_id)
            print(json.dumps({"sample_id": candidate.sample_id, "status": "GENERATED"}))

    audit = {
        "schema": "task372-generation-audit/1",
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
        },
        "pipeline_commit": commit,
        "inventory_digest": inventory["inventory_digest"],
        "selected_count": len(candidates),
        "generated_count": len(generated),
        "skipped_count": len(skipped),
        "generated_sample_ids": generated,
        "skipped_sample_ids": skipped,
        "status": "PASS",
    }
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

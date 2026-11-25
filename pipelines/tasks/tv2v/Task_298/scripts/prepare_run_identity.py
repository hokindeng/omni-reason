#!/usr/bin/env python3
"""Prepare Task 298's content-addressed formal run identity before S3 publication."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from seal_run_manifest import (
    REPOSITORY_ROOT,
    ROOT,
    build_config,
    build_identity,
    generation_run_id,
    load_candidate_inventory,
    load_ordinals,
    repository_relative,
    sha256_file,
    validate_annotation_scope,
)

from core import resolve_clean_commit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("gate-b", "gate-c"), required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--ordinals-json", required=True, type=Path)
    parser.add_argument("--annotation-manifest", required=True, type=Path)
    parser.add_argument("--candidate-inventory", required=True, type=Path)
    parser.add_argument("--dependency-lock", default=ROOT / "requirements.lock.txt", type=Path)
    parser.add_argument("--source-inventory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite run identity: {args.output}")
    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        raise ValueError("pipeline_commit_invalid")
    if resolve_clean_commit(REPOSITORY_ROOT) != args.pipeline_commit:
        raise RuntimeError("live clean checkout differs from pipeline_commit")
    ordinal_rel = repository_relative(args.ordinals_json, args.pipeline_commit, "ordinals_json")
    annotation_rel = repository_relative(
        args.annotation_manifest, args.pipeline_commit, "annotation_manifest"
    )
    candidate_inventory_rel = repository_relative(
        args.candidate_inventory, args.pipeline_commit, "candidate_inventory"
    )
    repository_relative(args.dependency_lock, args.pipeline_commit, "dependency_lock")
    ordinals = load_ordinals(args.ordinals_json)
    annotation = json.loads(args.annotation_manifest.read_text(encoding="utf-8"))
    candidate_inventory_value = json.loads(
        args.candidate_inventory.read_text(encoding="utf-8")
    )
    candidates = load_candidate_inventory(args.candidate_inventory)
    source_inventory = json.loads(args.source_inventory.read_text(encoding="utf-8"))
    validate_annotation_scope(
        args.stage, args.ordinals_json, annotation, ordinals, candidates
    )
    if list(candidates) != ordinals:
        raise ValueError("candidate_inventory_order_differs_from_ordinals")
    if (
        source_inventory.get("schema") != "tv2v-source-inventory/1"
        or source_inventory.get("task_id") != "Task_298"
        or source_inventory.get("pipeline_commit") != args.pipeline_commit
        or int(source_inventory.get("object_count", 0)) < 1
        or int(source_inventory.get("payload_bytes", 0)) < 1
    ):
        raise ValueError("source_inventory_invalid")
    config = build_config(
        args.stage,
        ordinal_rel,
        sha256_file(args.ordinals_json),
        len(ordinals),
        annotation_rel,
        sha256_file(args.annotation_manifest),
        annotation,
        candidate_inventory_rel,
        sha256_file(args.candidate_inventory),
        candidate_inventory_value["inventory_digest"],
        len(candidates),
    )
    identity = build_identity(
        args.stage,
        args.pipeline_commit,
        ordinal_rel,
        annotation_rel,
        candidate_inventory_rel,
        args.dependency_lock,
        args.source_inventory,
        config,
    )
    value = {
        "identity": identity,
        "config": config,
        "generation_run_id": generation_run_id({"identity": identity}),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(value, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

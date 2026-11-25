#!/usr/bin/env python3
"""Audit Task 502 outputs against exact paired TartanAir RGB/depth frames."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core import validate_sample, write_json_create_only
from src.pipeline.config import (
    load_config,
    load_quality_screen,
    load_source_index,
    load_source_manifest,
)
from src.pipeline.media import audit_sample_media
from src.pipeline.pipeline import validate_task_record
from src.pipeline.source import (
    candidate_plan_records,
    cleanup_materialized_sources,
    discover_candidates,
    load_raw_manifest,
    materialize_sources,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=TASK_ROOT / "config" / "sample.json",
    )
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument(
        "--raw-manifest",
        type=Path,
        help="Sealed Raw S3 object manifest produced by scripts/stage_raw.py.",
    )
    parser.add_argument(
        "--allow-unverified-raw-root",
        action="store_true",
        help="Permit a local fixture/source for diagnostic audit only.",
    )
    parser.add_argument(
        "--prune-raw-cache",
        action="store_true",
        help="Remove each formal Raw archive pair cache after its samples pass.",
    )
    parser.add_argument(
        "--raw-cache",
        type=Path,
        default=Path("/tmp/tv2v-task502-raw-cache"),
    )
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.raw_root is not None and not args.allow_unverified_raw_root:
        raise ValueError(
            "--raw-root is diagnostic-only and requires "
            "--allow-unverified-raw-root; formal audit must verify the pinned "
            "S3 VersionIds and archive sizes/SHA-256"
        )
    if args.raw_root is None and args.allow_unverified_raw_root:
        raise ValueError("--allow-unverified-raw-root requires --raw-root")
    if args.raw_root is not None and args.prune_raw_cache:
        raise ValueError("--prune-raw-cache cannot remove a diagnostic --raw-root")
    if args.raw_manifest is None:
        raise ValueError("audit requires --raw-manifest to bind exact Raw object IDs")
    config = load_config(args.config)
    source_manifest = load_source_manifest(config, args.config)
    source_index = load_source_index(config, args.config, source_manifest)
    quality_screen = load_quality_screen(config, args.config)
    raw_manifest = load_raw_manifest(
        args.raw_manifest,
        source_manifest,
        source_manifest_sha256=config["source_manifest_sha256"],
    )
    population = candidate_plan_records(
        source_manifest,
        config,
        source_index,
        quality_screen,
    )
    plans_by_id = {record["sample_id"]: record for record in population}
    sample_dirs = sorted(path for path in args.sample_root.iterdir() if path.is_dir())
    if not sample_dirs:
        raise ValueError("sample root contains no sample directories")
    sample_plans: dict[tuple[str, str], list[tuple[Path, dict[str, object]]]] = {}
    for sample_dir in sample_dirs:
        plan = plans_by_id.get(sample_dir.name)
        if plan is None:
            raise ValueError(f"unexpected Task 502 sample: {sample_dir.name}")
        key = (str(plan["environment"]), str(plan["difficulty"]))
        sample_plans.setdefault(key, []).append((sample_dir, plan))
    results_by_id: dict[str, dict[str, object]] = {}
    seen: set[str] = set()
    fingerprints: set[str] = set()
    for pair in source_manifest["archive_pairs"]:
        key = (pair["environment"], pair["difficulty"])
        planned = sample_plans.get(key)
        if not planned:
            continue
        sources = materialize_sources(
            source_manifest,
            raw_manifest=raw_manifest,
            raw_root=args.raw_root,
            raw_cache=args.raw_cache,
            pair_keys={key},
        )
        try:
            candidates = discover_candidates(
                sources,
                config,
                source_index,
                quality_screen,
                candidate_indices={int(plan["index"]) for _, plan in planned},
            )
            by_id = {candidate.sample_id: candidate for candidate in candidates}
            for sample_dir, _ in planned:
                candidate = by_id[sample_dir.name]
                record = validate_sample(
                    sample_dir,
                    expected_commit=args.expected_commit,
                )
                validate_task_record(
                    record,
                    candidate,
                    config,
                    expected_commit=args.expected_commit,
                )
                fingerprint = record["metadata"]["identity"]["sample_fingerprint"]
                if fingerprint in fingerprints:
                    raise ValueError("duplicate Task 502 sample fingerprint")
                fingerprints.add(fingerprint)
                seen.add(sample_dir.name)
                results_by_id[sample_dir.name] = {
                    "sample_id": sample_dir.name,
                    "candidate_index": candidate.index,
                    "depth_content": record["metadata"]["optional"]["depth_content"],
                    "media": audit_sample_media(
                        candidate,
                        config,
                        sample_dir,
                    ),
                    "files": record["files"],
                    "status": "PASS",
                }
        finally:
            if args.prune_raw_cache:
                cleanup_materialized_sources(
                    sources,
                    raw_cache=args.raw_cache,
                    prune_archives=True,
                )
    results = [results_by_id[sample_dir.name] for sample_dir in sample_dirs]
    report = {
        "schema": "task502-audit-report/1",
        "expected_commit": args.expected_commit,
        "source_verification": (
            "unverified-local-diagnostic"
            if args.raw_root is not None
            else "pinned-raw-s3-version-size-sha256"
        ),
        "sample_count": len(results),
        "unique_sample_ids": len(seen),
        "unique_fingerprints": len(fingerprints),
        "results": results,
        "status": "PASS",
    }
    write_json_create_only(args.report, report)
    print(json.dumps({"status": "PASS", "samples": len(results)}, indent=2))


if __name__ == "__main__":
    main()

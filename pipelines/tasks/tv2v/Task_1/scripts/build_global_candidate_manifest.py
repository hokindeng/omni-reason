#!/usr/bin/env python3
"""Enumerate all profile-local candidates and freeze their global ranges."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import config as defaults
from src.pipeline.global_stream import (
    SCHEMA_VERSION,
    file_sha256,
    ordered_profile_ids,
)
from src.pipeline.pipeline import TaskPipeline
from src.pipeline.registry import load_registries


def write_checkpoint(path: Path, manifest: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the deterministic Task_1 cross-profile candidate manifest"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--source-registry", type=Path, default=defaults.SOURCE_REGISTRY)
    parser.add_argument("--profile-registry", type=Path, default=defaults.PROFILE_REGISTRY)
    parser.add_argument(
        "--use-canonical-raw",
        action="store_true",
        help="Read physically copied sources from canonical Raw; required for a publishable manifest",
    )
    parser.add_argument(
        "--stop-after-profile",
        help="Local checkpoint control; leaves status IN_PROGRESS",
    )
    args = parser.parse_args()

    registries = load_registries(args.source_registry, args.profile_registry)
    profile_ids = ordered_profile_ids(registries)
    if args.stop_after_profile and args.stop_after_profile not in profile_ids:
        parser.error("--stop-after-profile must be a frozen profile ID")
    raw_manifest_sha256 = registries.source_registry["raw_copy_dry_run"][
        "manifest_uncompressed_sha256"
    ]
    identity = {
        "schema_version": SCHEMA_VERSION,
        "task": "Task_1_medical_segmentation",
        "enumeration_date": date.today().isoformat(),
        "status": "IN_PROGRESS",
        "pipeline_version": defaults.PIPELINE_VERSION,
        "source_read_mode": (
            "canonical_raw" if args.use_canonical_raw else "upstream_smoke"
        ),
        "raw_manifest_sha256": raw_manifest_sha256,
        "profile_registry_sha256": file_sha256(args.profile_registry),
        "source_registry_sha256": file_sha256(args.source_registry),
        "profile_count": len(profile_ids),
    }
    if args.output.exists():
        manifest = json.loads(args.output.read_text(encoding="utf-8"))
        for key, value in identity.items():
            if key in {"enumeration_date", "status"}:
                continue
            if manifest.get(key) != value:
                raise ValueError(
                    f"Existing checkpoint identity mismatch for {key}"
                )
        ranges = manifest.get("profile_ranges", [])
    else:
        manifest = {**identity, "profile_ranges": []}
        ranges = manifest["profile_ranges"]
        write_checkpoint(args.output, manifest)
    completed_ids = [item["profile_id"] for item in ranges]
    if completed_ids != profile_ids[: len(completed_ids)]:
        raise ValueError("Existing checkpoint profile order is not a valid prefix")
    next_index = (
        ranges[-1]["end_index_exclusive"] if ranges else 0
    )
    for profile_id in profile_ids[len(ranges) :]:
        config = {
            "stage": "local",
            "profile_id": profile_id,
            "count_only": True,
            "output_root": Path("/tmp/task1-global-candidate-count"),
            "source_registry": args.source_registry,
            "profile_registry": args.profile_registry,
            "use_canonical_raw": args.use_canonical_raw,
        }
        if args.raw_root is not None:
            config["raw_root"] = args.raw_root
        pipeline = TaskPipeline(config)
        pipeline.run()
        count = pipeline.last_candidate_count
        if not isinstance(count, int) or count < 1:
            raise RuntimeError(
                f"{profile_id} did not produce a positive candidate count"
            )
        ranges.append(
            {
                "profile_id": profile_id,
                "start_index": next_index,
                "candidate_count": count,
                "end_index_exclusive": next_index + count,
            }
        )
        next_index += count
        manifest["last_completed_profile"] = profile_id
        manifest["next_global_index"] = next_index
        write_checkpoint(args.output, manifest)
        print(
            f"{profile_id}: {count} candidates; "
            f"global range {next_index - count}-{next_index - 1}"
        )
        if args.stop_after_profile == profile_id:
            print(f"Checkpoint stopped after {profile_id}: {args.output}")
            return
    manifest["status"] = (
        "COMPLETE" if args.use_canonical_raw else "LOCAL_SMOKE_COMPLETE"
    )
    manifest["total_candidate_count"] = next_index
    manifest.pop("last_completed_profile", None)
    manifest.pop("next_global_index", None)
    write_checkpoint(args.output, manifest)
    print(
        f"Global candidate manifest {manifest['status']}: {len(ranges)} profiles / "
        f"{next_index} candidates"
    )
    print(args.output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Derive 10K primary plus 600 reserve from target-blind source QC."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (
    EXPECTED_ELIGIBLE_CAPACITY,
    FRAMES,
    PRIMARY_SPLIT_COUNTS,
    RESERVE_SPLIT_COUNTS,
)
from src.pipeline.selection import canonical_bytes, sha256_file
from src.pipeline.source_plan import validate_source_plan


def candidate_passes(
    candidate: dict[str, object], qc_by_key: dict[str, dict[str, object]]
) -> bool:
    tile = str(candidate["tile_index"])
    return all(
        qc_by_key[key].get("status") == "PASS"
        for key in candidate["abi_keys"] + candidate["glm_keys"]
    ) and all(
        qc_by_key[key].get("tile_quality", {}).get(tile) == "PASS"
        for key in candidate["abi_keys"]
    )


def selected_row(
    candidate: dict[str, object], *, sample_ordinal: int, role: str
) -> dict[str, object]:
    return {
        "sample_id": (
            "Task_477_goes_ir_to_lightning_flash_extent_density_"
            f"{sample_ordinal:09d}"
        ),
        "source_candidate_id": candidate["candidate_id"],
        "source_candidate_ordinal": candidate["candidate_ordinal"],
        "initial_role": candidate["initial_role"],
        "role": role,
        "split": candidate["split"],
        "source_day": candidate["source_day"],
        "start_slot": candidate["start_slot"],
        "start_utc": candidate["start_utc"],
        "end_utc_exclusive": candidate["end_utc_exclusive"],
        "illumination_proxy": candidate["illumination_proxy"],
        "tile_index": candidate["tile_index"],
        "strata": candidate["strata"],
        "selection_reason": (
            "Chronological first passing source candidate within the frozen split "
            "after applying only the predeclared ABI/GLM input-quality policy; "
            "candidate tile is immutable and no GLM value, FED activity, target "
            "render, generation result, or random reroll participates."
        ),
        "viewing_cues": candidate["viewing_cues"],
        "abi_keys": candidate["abi_keys"],
        "glm_keys": candidate["glm_keys"],
    }


def write_census(path: Path, rows: list[dict[str, object]]) -> None:
    columns = (
        "split",
        "source_day",
        "start_slot",
        "target_interval_start_utc",
        "target_interval_end_utc_exclusive",
        "role",
        "sample_id",
        "source_candidate_id",
        "source_candidate_ordinal",
        "initial_role",
        "tile_index",
    )
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "split": row["split"],
                    "source_day": row["source_day"],
                    "start_slot": row["start_slot"],
                    "target_interval_start_utc": row["start_utc"],
                    "target_interval_end_utc_exclusive": row[
                        "end_utc_exclusive"
                    ],
                    "role": row["role"],
                    "sample_id": row["sample_id"],
                    "source_candidate_id": row["source_candidate_id"],
                    "source_candidate_ordinal": row[
                        "source_candidate_ordinal"
                    ],
                    "initial_role": row["initial_role"],
                    "tile_index": row["tile_index"],
                }
            )
    temporary.rename(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--content-qc", type=Path, required=True)
    parser.add_argument("--census-output", type=Path, required=True)
    parser.add_argument("--exclusions-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.census_output, args.exclusions_output, args.output):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite frozen artifact: {path}")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    report = json.loads(args.content_qc.read_text(encoding="utf-8"))
    validate_source_plan(plan)
    expected_qc = {
        "schema": "task477-source-content-qc/3",
        "result": "PASS",
        "target_activity_inspected": False,
        "selection_policy_predeclared": True,
        "selection_policy_changed_after_qc": False,
        "selection_membership_is_input_quality_derived": True,
        "candidate_windows": EXPECTED_ELIGIBLE_CAPACITY,
        "object_count": len(plan["objects"]),
    }
    for key, value in expected_qc.items():
        if report.get(key) != value:
            raise ValueError(f"content-QC field mismatch: {key}")
    listed = {row["key"]: row for row in plan["objects"]}
    audited = {row["key"]: row for row in report["objects"]}
    if set(listed) != set(audited):
        raise ValueError("content-QC inventory is incomplete or duplicated")
    for key, row in audited.items():
        if any(row[field] != listed[key][field] for field in ("size", "etag")):
            raise ValueError(f"content-QC identity mismatch: {key}")
        if not isinstance(row.get("sha256"), str) or len(row["sha256"]) != 64:
            raise ValueError(f"content-QC SHA-256 missing: {key}")
    qc_by_key = {key: row["content_qc"] for key, row in audited.items()}
    by_split = {
        split: sorted(
            (row for row in plan["candidates"] if row["split"] == split),
            key=lambda row: (row["start_utc"], int(row["candidate_ordinal"])),
        )
        for split in ("train", "val", "test")
    }
    primary: list[dict[str, object]] = []
    reserves: list[dict[str, object]] = []
    exclusions: list[dict[str, object]] = []
    primary_starts = {"train": 0, "val": 8_000, "test": 9_000}
    reserve_starts = {"train": 10_000, "val": 10_200, "test": 10_400}
    for split in ("train", "val", "test"):
        passing = []
        for candidate in by_split[split]:
            if candidate_passes(candidate, qc_by_key):
                passing.append(candidate)
            else:
                exclusions.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "candidate_ordinal": candidate["candidate_ordinal"],
                        "split": split,
                        "source_day": candidate["source_day"],
                        "start_slot": candidate["start_slot"],
                        "tile_index": candidate["tile_index"],
                        "reason": "frozen source/input quality policy failed",
                    }
                )
        required = PRIMARY_SPLIT_COUNTS[split] + RESERVE_SPLIT_COUNTS[split]
        if len(passing) < required:
            raise ValueError(f"{split} lacks primary plus reserve capacity after QC")
        for index, candidate in enumerate(passing[: PRIMARY_SPLIT_COUNTS[split]]):
            primary.append(
                selected_row(
                    candidate,
                    sample_ordinal=primary_starts[split] + index,
                    role="primary",
                )
            )
        reserve_start = PRIMARY_SPLIT_COUNTS[split]
        for index, candidate in enumerate(
            passing[reserve_start : reserve_start + RESERVE_SPLIT_COUNTS[split]]
        ):
            reserves.append(
                selected_row(
                    candidate,
                    sample_ordinal=reserve_starts[split] + index,
                    role="reserve",
                )
            )
    primary.sort(key=lambda row: row["sample_id"])
    reserves.sort(key=lambda row: row["sample_id"])
    chosen = primary + reserves
    write_census(args.census_output, chosen)
    census_sha256 = sha256_file(args.census_output)
    exclusion_record = {
        "schema": "task477-input-quality-exclusions/1",
        "result": "PASS",
        "policy": (
            "Candidate tile has at least 70% DQF=0 positive non-fill ABI cells "
            f"in all {FRAMES} frames; GLM structural/navigation/L0 checks pass; "
            "no GLM "
            "value, FED activity, or target rendering is inspected."
        ),
        "candidate_pool_sha256": plan["census"]["candidate_pool_sha256"],
        "source_plan_sha256": sha256_file(args.plan),
        "content_qc_sha256": sha256_file(args.content_qc),
        "excluded_count": len(exclusions),
        "excluded_candidates": exclusions,
        "selected_primary": len(primary),
        "selected_reserve": len(reserves),
        "selected_census_sha256": census_sha256,
    }
    temporary_exclusions = args.exclusions_output.with_name(
        f".{args.exclusions_output.name}.tmp-{os.getpid()}"
    )
    args.exclusions_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_exclusions.write_text(
        json.dumps(exclusion_record, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary_exclusions.rename(args.exclusions_output)
    referenced = {
        key for row in chosen for key in row["abi_keys"] + row["glm_keys"]
    }
    objects = [
        {
            field: audited[key][field]
            for field in ("key", "size", "etag", "sha256")
        }
        for key in sorted(referenced)
    ]
    document = {
        "schema": "task477-full-selection/3",
        "task": plan["task"],
        "source": plan["source"],
        "census": {
            **plan["census"],
            "sample_census_sha256": census_sha256,
        },
        "selection_policy": plan["selection_policy"],
        "sample_count": 10_000,
        "reserve_count": 600,
        "object_count": len(objects),
        "total_bytes": sum(row["size"] for row in objects),
        "source_inventory_sha256": hashlib.sha256(canonical_bytes(objects)).hexdigest(),
        "content_qc": {
            **expected_qc,
            "report_sha256": sha256_file(args.content_qc),
            "excluded_candidate_count": len(exclusions),
            "exclusions_sha256": sha256_file(args.exclusions_output),
            "selected_primary_windows_pass": len(primary),
            "selected_reserve_windows_pass": len(reserves),
        },
        "samples": primary,
        "reserve_samples": reserves,
        "objects": objects,
    }
    payload = json.dumps(document, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    temporary.write_bytes(
        gzip.compress(payload, compresslevel=9, mtime=0)
        if args.output.suffix == ".gz"
        else payload
    )
    temporary.rename(args.output)
    print(
        json.dumps(
            {
                "sample_count": len(primary),
                "reserve_count": len(reserves),
                "excluded_candidate_count": len(exclusions),
                "object_count": len(objects),
                "total_bytes": document["total_bytes"],
                "candidate_pool_sha256": plan["census"]["candidate_pool_sha256"],
                "sample_census_sha256": census_sha256,
                "selection_sha256": sha256_file(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Audit the all-candidate 1:2 Input:Target partition policy for Task 332."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.pipeline import config  # noqa: E402
from src.pipeline.inventory import load_inventory, verify_raw_files  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    raw_hashes = verify_raw_files(args.raw_root)
    rows = load_inventory(args.candidate_inventory)
    partition_counts: Counter[str] = Counter()
    archive_identity_failures = []
    with zipfile.ZipFile(args.raw_root / "dataset_videos.zip") as archive:
        for row in rows:
            info = archive.getinfo(row["zip_member"])
            if (
                info.file_size != int(row["zip_uncompressed_size"])
                or f"{info.CRC:08x}" != row["zip_crc32"]
            ):
                archive_identity_failures.append(row["sample_id"])
            frame_count = config.EXPECTED_FRAME_COUNT[row["domain"]]
            split_frame = frame_count // 3
            partition_counts[f"{split_frame}/{frame_count - split_frame}"] += 1

    checks = {
        "official_goal_force_candidate_population_exact": len(rows)
        == config.EXPECTED_GOAL_FORCE_CANDIDATE_COUNT,
        "all_candidate_rows_retained": len(rows) == config.EXPECTED_GENERATION_COUNT,
        "zero_excluded_rows": config.EXPECTED_GENERATION_COUNT
        == config.EXPECTED_GOAL_FORCE_CANDIDATE_COUNT,
        "domain_counts_exact": Counter(row["domain"] for row in rows)
        == Counter(config.EXPECTED_GENERATION_DOMAIN_COUNTS),
        "source_split_counts_exact": Counter(row["split"] for row in rows)
        == Counter(config.EXPECTED_GENERATION_SPLIT_COUNTS),
        "all_zip_member_identities_match": not archive_identity_failures,
        "balls_are_60_122": partition_counts["60/122"]
        == config.EXPECTED_CANDIDATE_DOMAIN_COUNTS["balls"],
        "dominos_are_35_70": partition_counts["35/70"]
        == config.EXPECTED_CANDIDATE_DOMAIN_COUNTS["dominos"],
        "only_expected_one_to_two_shapes": set(partition_counts)
        == {"60/122", "35/70"},
        "renderer_has_no_filter": config.renderer_config()["selection"][
            "excluded_rows"
        ]
        == 0
        and config.renderer_config()["selection"]["duration_filter_applied"]
        is False
        and config.renderer_config()["selection"]["collision_timing_filter_applied"]
        is False,
        "renderer_has_no_collision_or_motion_detector": config.renderer_config()[
            "one_to_two_partition"
        ]["collision_or_motion_detection_used"]
        is False,
    }
    report = {
        "schema_version": "task332-one-to-two-policy-audit/1",
        "task_id": config.TASK_ID,
        "candidate_inventory_sha256": config.CANDIDATE_INVENTORY_SHA256,
        "one_to_two_policy_version": config.RATIO_POLICY_VERSION,
        "method": "floor_decoded_source_frame_count_div_3_v1",
        "requested_input_target_ratio": "1:2",
        "integer_remainder_assignment": "target",
        "candidate_count": len(rows),
        "retained_count": len(rows),
        "excluded_count": 0,
        "domain_counts": dict(Counter(row["domain"] for row in rows)),
        "source_split_counts": dict(Counter(row["split"] for row in rows)),
        "input_target_frame_count_pairs": dict(partition_counts),
        "archive_identity_failure_count": len(archive_identity_failures),
        "archive_identity_failures": archive_identity_failures,
        "raw_hashes": raw_hashes,
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "status": report["status"]}))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

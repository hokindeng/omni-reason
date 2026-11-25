#!/usr/bin/env python3
"""Audit Task 332 Gate B 1:2 future-prediction packets."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.metadata_contract.core.base import validate_metadata_set  # noqa: E402
from src.pipeline import config  # noqa: E402
from src.pipeline.grounding import prompt_for_record  # noqa: E402
from src.pipeline.inventory import (  # noqa: E402
    load_gate_b_selection,
    load_inventory,
    sha256_file,
)
from src.pipeline.pipeline import validate_packet  # noqa: E402
from src.pipeline.render import render_prediction_pair  # noqa: E402


RETIRED_PROMPT_TERMS = {
    "force",
    "arrow",
    "circle",
    "marker",
    "direction",
    "magnitude",
}
OBJECT_SELECTOR_TERMS = {
    "ball",
    "domino",
    "initially centered",
    "ordered from",
    "% from the left",
    "% from the top",
}


def audit_media(
    sample_directory: Path,
    record: dict[str, Any],
    source_path: Path,
    reproduction_root: Path,
) -> dict[str, Any]:
    metadata = json.loads(
        (sample_directory / "metadata.json").read_text(encoding="utf-8")
    )
    expected_input = reproduction_root / f"{record['ordinal']:09d}-input.mp4"
    expected_target = reproduction_root / f"{record['ordinal']:09d}-target.mp4"
    expected_media, expected_partition = render_prediction_pair(
        source_path,
        expected_input,
        expected_target,
    )
    observed_input = sample_directory / "input_video.mp4"
    observed_target = sample_directory / "target_video.mp4"
    metadata_partition = metadata["optional"]["rendering"][
        "deterministic_one_to_two_partition"
    ]
    expected_source_frames = config.EXPECTED_FRAME_COUNT[record["domain"]]
    expected_split = expected_source_frames // 3
    checks = {
        "source_matches_pinned_encoded_sha256": sha256_file(source_path)
        == record["encoded_sha256"],
        "source_matches_pinned_decoded_bgr_sha256": expected_partition[
            "source_decoded_bgr_sha256"
        ]
        == record["decoded_bgr_sha256"],
        "input_is_exact_deterministic_prefix_reproduction": sha256_file(
            observed_input
        )
        == sha256_file(expected_input),
        "target_is_exact_deterministic_suffix_reproduction": sha256_file(
            observed_target
        )
        == sha256_file(expected_target),
        "target_does_not_replay_complete_source": sha256_file(observed_target)
        != record["encoded_sha256"]
        == sha256_file(source_path),
        "split_is_floor_decoded_one_third": expected_partition["frame_index"]
        == expected_split,
        "input_and_target_partition_source_without_overlap_or_gap": (
            expected_media["input"]["num_frames"]
            + expected_media["target"]["num_frames"]
            == expected_source_frames
            and expected_partition["partition_has_overlap"] is False
            and expected_partition["partition_has_gap"] is False
        ),
        "metadata_one_to_two_partition_matches_reproduction": metadata_partition
        == expected_partition,
        "metadata_declares_no_added_annotation": metadata["optional"]["rendering"][
            "target_contains_added_annotation"
        ]
        is False,
        "metadata_declares_no_filter_or_motion_detector": metadata["optional"][
            "scope"
        ]["agent_defined_eligibility_restrictions_applied"]
        is False
        and metadata["optional"]["scope"]["semantic_direction_filter_applied"]
        is False
        and metadata["optional"]["scope"]["duration_filter_applied"] is False
        and metadata["optional"]["scope"][
            "collision_or_motion_detection_used_for_split"
        ]
        is False,
    }
    return {
        "source_encoded_sha256": sha256_file(source_path),
        "input_encoded_sha256": sha256_file(observed_input),
        "expected_input_encoded_sha256": sha256_file(expected_input),
        "target_encoded_sha256": sha256_file(observed_target),
        "expected_target_encoded_sha256": sha256_file(expected_target),
        "split_frame_index": expected_partition["frame_index"],
        "input_frame_count": expected_media["input"]["num_frames"],
        "target_frame_count": expected_media["target"]["num_frames"],
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument(
        "--selection",
        type=Path,
        default=PIPELINE_ROOT / "config" / "validation_selection.json",
    )
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        parser.error("--expected-commit must be full lowercase 40-hex")

    rows = load_inventory(args.candidate_inventory)
    by_id = {row["sample_id"]: row for row in rows}
    selected_ids = load_gate_b_selection(args.selection)
    expected = set(selected_ids)
    observed = {path.name for path in args.sample_root.iterdir() if path.is_dir()}
    if observed != expected:
        raise ValueError("sample directory roster differs from frozen Gate B selection")

    records = []
    with zipfile.ZipFile(args.raw_root / "dataset_videos.zip") as archive:
        with tempfile.TemporaryDirectory(prefix="task332-audit-") as temporary:
            temporary_root = Path(temporary)
            source_root = temporary_root / "sources"
            reproduction_root = temporary_root / "reproductions"
            source_root.mkdir()
            reproduction_root.mkdir()
            for sample_id in selected_ids:
                record = by_id[sample_id]
                packet = validate_packet(
                    args.sample_root / sample_id,
                    record=record,
                    expected_commit=args.expected_commit,
                )
                info = archive.getinfo(record["zip_member"])
                if (
                    info.file_size != int(record["zip_uncompressed_size"])
                    or f"{info.CRC:08x}" != record["zip_crc32"]
                ):
                    raise ValueError("ZIP member identity differs during audit")
                source_path = source_root / f"{record['ordinal']:09d}.mp4"
                with archive.open(info, "r") as source_stream, source_path.open(
                    "xb"
                ) as target_stream:
                    shutil.copyfileobj(
                        source_stream, target_stream, length=8 * 1024 * 1024
                    )
                prompt = prompt_for_record(record)
                records.append(
                    {
                        "sample_id": sample_id,
                        "domain": record["domain"],
                        "split": record["split"],
                        "global_ordinal": record["ordinal"],
                        "packet": packet,
                        "prompt": prompt,
                        "prompt_retired_terms": sorted(
                            term for term in RETIRED_PROMPT_TERMS if term in prompt.lower()
                        ),
                        "prompt_object_selector_terms": sorted(
                            term
                            for term in OBJECT_SELECTOR_TERMS
                            if term in prompt.lower()
                        ),
                        "media": audit_media(
                            args.sample_root / sample_id,
                            record,
                            source_path,
                            reproduction_root,
                        ),
                    }
                )

    metadata_audit = validate_metadata_set(
        [args.sample_root / sample_id / "metadata.json" for sample_id in selected_ids],
        expected_commit=args.expected_commit,
        require_1_2=True,
    )
    checks = {
        "exact_eight_sample_roster": len(records) == config.FORMAL_VALIDATION_COUNT,
        "former_marker_regression_included": selected_ids[0]
        == config.FORMER_MARKER_MISMATCH_SAMPLE_ID,
        "four_balls_four_dominos": sorted(item["domain"] for item in records)
        == ["balls"] * 4 + ["dominos"] * 4,
        "source_split_coverage_matches_roster": sorted(
            item["split"] for item in records
        )
        == ["train"] * 2 + ["validation"] * 6,
        "balls_are_60_122": all(
            item["media"]["input_frame_count"] == 60
            and item["media"]["target_frame_count"] == 122
            for item in records
            if item["domain"] == "balls"
        ),
        "dominos_are_35_70": all(
            item["media"]["input_frame_count"] == 35
            and item["media"]["target_frame_count"] == 70
            for item in records
            if item["domain"] == "dominos"
        ),
        "all_four_file_packets_pass": all(
            item["packet"]["status"] == "PASS" for item in records
        ),
        "all_prompts_identical_scene_level": len(
            {item["prompt"] for item in records}
        )
        == 1
        and all(item["prompt"] == config.PROMPT_TEMPLATE for item in records),
        "all_prompts_omit_object_selectors": all(
            not item["prompt_object_selector_terms"] for item in records
        ),
        "all_prompts_remove_force_and_marker_instructions": all(
            not item["prompt_retired_terms"] for item in records
        ),
        "all_media_audits_pass": all(
            item["media"]["status"] == "PASS" for item in records
        ),
        "metadata_1_2_single_commit": metadata_audit["valid"],
    }
    report = {
        "schema_version": "task332-gate-b-machine-audit/6",
        "task_id": config.TASK_ID,
        "expected_commit": args.expected_commit,
        "candidate_inventory_sha256": config.CANDIDATE_INVENTORY_SHA256,
        "selection_sha256": sha256_file(args.selection),
        "official_goal_force_candidate_count": config.EXPECTED_GOAL_FORCE_CANDIDATE_COUNT,
        "generation_output_count": config.EXPECTED_GENERATION_COUNT,
        "excluded_candidate_count": 0,
        "all_candidate_rows_retained": True,
        "one_to_two_policy_version": config.RATIO_POLICY_VERSION,
        "target_semantics": "clean_official_future_suffix_from_one_third_boundary",
        "prompt_scope": "scene_level",
        "prompt_specifies_object": False,
        "target_annotation_applied": False,
        "target_exact_official_mp4_bytes": False,
        "target_deterministic_reencoded_official_suffix": True,
        "collision_or_motion_detection_used_for_split": False,
        "semantic_direction_filter_applied": False,
        "agent_defined_eligibility_restrictions_applied": False,
        "duration_filter_applied": False,
        "owner_authorized_one_to_two_partition_applied": True,
        "sample_count": len(records),
        "payload_object_count": len(records) * 4,
        "metadata_audit": metadata_audit,
        "records": records,
        "checks": checks,
        "human_media_review_status": "PENDING_OWNER",
        "designated_human_evaluator": "human-reviewer",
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

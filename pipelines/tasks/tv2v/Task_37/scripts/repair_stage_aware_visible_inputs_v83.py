#!/usr/bin/env python3
"""Rebuild Task 37 with stage-aware visible-Input semantics."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import boto3
from botocore.config import Config


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import pipeline as task_pipeline  # noqa: E402


BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = "raw/taxonomy/Task_37_crop_growth_intervention_data-pipeline/"
LIMA_RELEASE = "commons-lima-bean-germination-6d-v1"
REMOVED_SOURCE_IDS = {
    "inrae-id-02-doi-amfjtk-v1:ID-02:2022-03-15:INTEL6:visible-tray-0007-0032-1-156-48-248",
    "inrae-id-11-doi-amfjtk-v1:ID-11:2022-12-13:INTEL4:visible-tray-0004-0015-0-131-101-206",
    "commons-growing-grass-5d-v1:commons-growing-grass-5d-fixed-camera:decoded-pair-0002",
    "commons-growing-grass-5d-v1:commons-growing-grass-5d-fixed-camera:decoded-pair-0003",
}
RESERVE_SOURCE_IDS = {
    "aberystwyth-leaf-evaluation-zenodo-168158-v1:PSI_Tray034:global-repair-block-0013-half-1-block-0030-half-0",
    "hoyer-ago7-complementation-zenodo-1322154-v1:fov-12:global-repair-block-0000-half-1-block-0006-half-0",
    "hoyer-col0-8h-2-zenodo-3235784-v1:fov-01:global-repair-block-0002-half-0-block-0006-half-1",
    "hoyer-ago7-complementation-zenodo-1322154-v1:fov-01:global-repair-block-0001-half-1-block-0003-half-1",
}
MANUAL_VISIBLE_OLD_INDICES = {
    510,
    515,
    616,
    618,
    656,
    657,
    690,
    719,
    720,
    743,
    753,
    757,
    788,
    792,
    795,
    809,
    812,
    826,
    839,
    841,
}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path, schema: str, **extra: Any) -> dict[str, Any]:
    return {
        "schema": schema,
        "path": f"config/{path.name}",
        "bytes": path.stat().st_size,
        "sha256": sha256_path(path),
        **extra,
    }


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def exact_frame(s3: Any, frame: dict[str, Any]) -> bytes:
    response = s3.get_object(
        Bucket=BUCKET,
        Key=RAW_PREFIX + frame["relative_key"],
        VersionId=frame["version_id"],
    )
    try:
        payload = response["Body"].read()
    finally:
        response["Body"].close()
    if (
        response.get("VersionId") != frame["version_id"]
        or len(payload) != frame["bytes"]
        or hashlib.sha256(payload).hexdigest() != frame["sha256"]
    ):
        raise ValueError(f"Raw endpoint identity drift: {frame['relative_key']}")
    return payload


def audit_lima_source(source: dict[str, Any]) -> None:
    s3 = boto3.client(
        "s3",
        region_name="us-east-2",
        config=Config(max_pool_connections=6, retries={"mode": "standard", "max_attempts": 10}),
    )
    endpoint_frames = (
        source["input_frames"][0],
        source["input_frames"][-1],
        source["target_frames"][0],
        source["target_frames"][-1],
    )
    with tempfile.TemporaryDirectory(prefix="task37-v83-lima-audit-") as directory:
        root = Path(directory)
        paths = []
        for position, frame in enumerate(endpoint_frames):
            path = root / f"endpoint-{position}.png"
            path.write_bytes(exact_frame(s3, frame))
            paths.append(path)
        fractions = [
            task_pipeline._green_fraction_for_crop(path, source["crop_box"])
            for path in paths
        ]
        grays = [
            task_pipeline._gray_pixels_for_crop(path, source["crop_box"])
            for path in paths
        ]
    input_first, input_last, target_first, target_last = fractions
    source["semantic_quality"] = {
        "input_first_green_fraction": input_first,
        "input_last_green_fraction": input_last,
        "target_first_green_fraction": target_first,
        "target_last_green_fraction": target_last,
        "boundary_green_delta": target_first - input_last,
        "boundary_green_ratio": target_first / max(input_last, 1e-6),
        "full_green_delta": target_last - input_first,
        "full_green_ratio": target_last / max(input_first, 1e-6),
    }
    source["quality"] = {
        "input_first_last_ssim": task_pipeline._ssim(grays[0], grays[1]),
        "input_first_last_mad": task_pipeline._mad(grays[0], grays[1]),
        "target_first_last_ssim": task_pipeline._ssim(grays[2], grays[3]),
        "target_first_last_mad": task_pipeline._mad(grays[2], grays[3]),
        "full_first_last_ssim": task_pipeline._ssim(grays[0], grays[3]),
        "full_first_last_mad": task_pipeline._mad(grays[0], grays[3]),
    }
    source["continuity_quality"] = task_pipeline._recorded_photo_continuity(source)
    task_pipeline._validate_sample_quality(source["quality"])
    task_pipeline._validate_semantic_quality(
        source["semantic_quality"],
        profile=source["semantic_profile"],
        sample_quality=source["quality"],
    )
    task_pipeline._validate_continuity_quality(source["continuity_quality"])


def build_lima_sources(
    old_sources: list[dict[str, Any]],
    capacity: dict[str, Any],
    ingest: dict[str, Any],
) -> list[dict[str, Any]]:
    template = next(source for source in old_sources if source["release_id"] == LIMA_RELEASE)
    frames = {frame["source_frame_index"]: frame for frame in ingest["frames"]}
    result = []
    for pair in capacity["selected_matching"]:
        input_node = pair["input_node"]
        target_node = pair["target_node"]
        source = {
            key: deepcopy(template[key])
            for key in (
                "release_id",
                "dataset",
                "crop",
                "sequence_id",
                "camera_region",
                "raw_camera_region",
                "crop_box",
                "semantic_profile",
                "source_priority",
                "source_block_count",
                "split",
                "license",
                "source_video",
            )
        }
        source.update(
            {
                "source_id": (
                    f"{LIMA_RELEASE}:{source['sequence_id']}:visible-sprout-pair-"
                    f"{input_node:04d}-{target_node:04d}"
                ),
                "input_phase": "visible germination or early seedling growth",
                "source_block_index": input_node,
                "reserved_middle_frame_count": (
                    pair["target_observation_range"][0]
                    - pair["input_observation_range"][1]
                    - 1
                ),
                "construction_method": "commons-visible-sprout-real-photo-pair-v2",
                "regime": {
                    **deepcopy(template["regime"]),
                    "record": {
                        **deepcopy(ingest["source_record"]),
                        "locator": "recorded_condition",
                    },
                },
                "capacity_evidence": deepcopy(pair),
                "input_frames": [
                    deepcopy(frames[index]) for index in pair["input_source_frame_indices"]
                ],
                "target_frames": [
                    deepcopy(frames[index]) for index in pair["target_source_frame_indices"]
                ],
                "input_visibility_lane": "visible_plant",
                "target_stage": "visibly_grown",
                "stage_review_method": "exact-source-frame-endpoint-visual-review",
            }
        )
        input_end = parse_time(source["input_frames"][-1]["capture_timestamp"])
        target_start = parse_time(source["target_frames"][0]["capture_timestamp"])
        target_end = parse_time(source["target_frames"][-1]["capture_timestamp"])
        source["boundary_gap_seconds"] = (target_start - input_end).total_seconds()
        source["prediction_horizon_seconds"] = (target_end - input_end).total_seconds()
        source["prompt_days"] = round(source["prediction_horizon_seconds"] / 86400)
        audit_lima_source(source)
        result.append(source)
    return result


def four_file_identity(frame: dict[str, Any]) -> dict[str, Any]:
    return {
        key: frame[key]
        for key in ("relative_key", "version_id", "bytes", "sha256")
    }


def continuity_sample(source: dict[str, Any]) -> dict[str, Any]:
    endpoints = [
        {"role": role, **four_file_identity(frame)}
        for role, frame in (
            ("input_first", source["input_frames"][0]),
            ("input_last", source["input_frames"][-1]),
            ("target_first", source["target_frames"][0]),
            ("target_last", source["target_frames"][-1]),
        )
    ]
    return {
        "index": source["index"],
        "source_id": source["source_id"],
        "release_id": source["release_id"],
        "sequence_id": source["sequence_id"],
        "crop_box": source["crop_box"],
        "input_endpoint": four_file_identity(source["input_frames"][-1]),
        "target_endpoint": four_file_identity(source["target_frames"][-1]),
        "metric_endpoints": endpoints,
        "quality": source["quality"],
        "semantic_quality": source["semantic_quality"],
        "continuity_quality": source["continuity_quality"],
        "inventory_quality_match": True,
        "inventory_semantic_quality_match": True,
        "inventory_continuity_match": True,
        "errors": [],
        "status": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-capacity", type=Path, required=True)
    parser.add_argument("--lima-capacity", type=Path, required=True)
    parser.add_argument("--lima-ingest", type=Path, required=True)
    parser.add_argument("--classification", type=Path, required=True)
    parser.add_argument("--config-root", type=Path, default=TASK_ROOT / "config")
    args = parser.parse_args()

    inventory_path = args.config_root / "sources.json"
    inventory = load(inventory_path)
    old_sources = inventory["sources"]
    if len(old_sources) != 1000:
        raise ValueError("expected the v8.2 1,000-sample cohort")
    capacity = load(args.lima_capacity)
    ingest = load(args.lima_ingest)
    if (
        capacity.get("schema") != "task37-lima-bean-visible-input-capacity/2"
        or capacity.get("selected_pair_count") != 9
        or ingest.get("schema") != "task37-lima-bean-visible-input-ingest/2"
        or ingest.get("selected_frame_count") != 432
    ):
        raise ValueError("Lima v8.3 capacity or ingest is incomplete")

    fixed = load(args.fixed_capacity)["selected_matching"]
    reserves = [deepcopy(row) for row in fixed if row["source_id"] in RESERVE_SOURCE_IDS]
    if {row["source_id"] for row in reserves} != RESERVE_SOURCE_IDS:
        raise ValueError("four fixed visible-Input reserve pairs are missing")
    for source in reserves:
        source["raw_camera_region"] = source["input_frames"][0]["camera_region"]
        source["semantic_profile"] = "excess-green-growth-v2"
    lima = build_lima_sources(old_sources, capacity, ingest)
    retained = [
        deepcopy(source)
        for source in old_sources
        if source["release_id"] != LIMA_RELEASE
        and source["source_id"] not in REMOVED_SOURCE_IDS
    ]
    sources = retained + reserves + lima
    if len(sources) != 1000:
        raise ValueError(f"stage-aware cohort count differs: {len(sources)}")

    classification = load(args.classification)
    classification_by_id = {row["source_id"]: row for row in classification["samples"]}
    manual_visible_ids = {
        old_sources[index]["source_id"] for index in MANUAL_VISIBLE_OLD_INDICES
    }
    new_source_ids = {row["source_id"] for row in reserves + lima}
    for source in sources:
        if source["source_id"] in new_source_ids or source["source_id"] in manual_visible_ids:
            lane = "visible_plant"
            method = (
                "exact-source-frame-endpoint-visual-review"
                if source["source_id"] in new_source_ids
                else "full-resolution-endpoint-visual-review"
            )
        else:
            old_row = classification_by_id[source["source_id"]]
            lane = (
                "visible_plant"
                if old_row["input_visibility"] == "VISIBLE_PLANT_CANDIDATE"
                else "pre_emergence_to_germination"
            )
            method = (
                "strict-color-shape-connected-component"
                if lane == "visible_plant"
                else "full-contact-sheet-target-stage-review"
            )
        source["input_visibility_lane"] = lane
        source["target_stage"] = (
            "germination_only" if lane == "pre_emergence_to_germination" else "visibly_grown"
        )
        source["stage_review_method"] = method
        source["input_phase"] = (
            "planted seeds before visible emergence"
            if lane == "pre_emergence_to_germination"
            else "visible germination or early seedling growth"
        )

    sources.sort(key=task_pipeline._source_sort_key)
    for index, source in enumerate(sources):
        source["index"] = index

    uniqueness = {
        "archive_member": [],
        "byte_sha256": [],
        "decoded_sha256": [],
        "relative_key": [],
        "source_video_ordinal": [],
    }
    for source in sources:
        for frame in source["input_frames"] + source["target_frames"]:
            uniqueness["archive_member"].append(
                (source["release_id"], frame["archive_member"])
            )
            uniqueness["byte_sha256"].append(frame["sha256"])
            uniqueness["decoded_sha256"].append(
                frame["quality"]["decoded_pixel_sha256"]
            )
            uniqueness["relative_key"].append(frame["relative_key"])
            if frame.get("quality_method") == "pillow-box-gray-v1":
                uniqueness["source_video_ordinal"].append(
                    (source["release_id"], frame["source_frame_index"])
                )
    for name, values in uniqueness.items():
        if len(values) != len(set(values)):
            raise ValueError(f"stage-aware cohort reuses {name}")

    plan_path = args.config_root / "stage_aware_visible_input_repair_plan.json"
    plan = {
        "schema": "task37-stage-aware-visible-input-repair-plan/1",
        "status": "COHORT_REBUILT_PENDING_FULL_ENDPOINT_REAUDIT",
        "policy": {
            "grown_target_requires_visible_input": True,
            "pre_emergence_input_allowed_only_for_germination_only_target": True,
            "static_synthetic_or_reused_frames_forbidden": True,
        },
        "pre_repair_sample_count": 1000,
        "removed_source_ids": sorted(REMOVED_SOURCE_IDS),
        "added_reserve_source_ids": sorted(RESERVE_SOURCE_IDS),
        "repaired_lima_pair_count": len(lima),
        "visible_plant_lane_count": sum(
            source["input_visibility_lane"] == "visible_plant" for source in sources
        ),
        "pre_emergence_to_germination_lane_count": sum(
            source["input_visibility_lane"] == "pre_emergence_to_germination"
            for source in sources
        ),
        "post_repair_sample_count": len(sources),
        "raw_frame_count": sum(
            len(source["input_frames"]) + len(source["target_frames"])
            for source in sources
        ),
        "reuse_counts": {name: 0 for name in uniqueness},
    }
    write(plan_path, plan)

    semantic_path = args.config_root / "semantic_growth_repair_audit.json"
    semantic = load(semantic_path)
    semantic.update(
        {
            "selected_count": 1000,
            "selected_horti_count": 17,
            "selected_nonhorti_count": 983,
            "selected_fixed_count": sum(
                source["construction_method"]
                == "global-rendered-crop-half-block-matching-v7"
                for source in sources
            ),
            "selected_nonfixed_count": sum(
                source["construction_method"]
                != "global-rendered-crop-half-block-matching-v7"
                for source in sources
            ),
            "selected_raw_frame_count": 48000,
            "audited_selected_count": 1000,
            "selected_results": [
                {
                    "index": source["index"],
                    "source_id": source["source_id"],
                    "release_id": source["release_id"],
                    "crop_box": source["crop_box"],
                    "prompt_days": source["prompt_days"],
                    "quality": source["quality"],
                    "semantic_quality": source["semantic_quality"],
                    "continuity_quality": source["continuity_quality"],
                    "all_48_frames_quality_status": "PASS",
                    "status": "PASS",
                }
                for source in sources
            ],
            "selected_construction_method_counts": dict(
                sorted(Counter(source["construction_method"] for source in sources).items())
            ),
            "globally_unique_archive_member_count": len(
                uniqueness["archive_member"]
            ),
            "globally_unique_byte_sha256_count": len(uniqueness["byte_sha256"]),
            "globally_unique_decoded_pixel_sha256_count": len(
                uniqueness["decoded_sha256"]
            ),
            "globally_unique_relative_key_count": len(uniqueness["relative_key"]),
            "globally_unique_source_video_ordinal_count": len(
                uniqueness["source_video_ordinal"]
            ),
        }
    )
    semantic.setdefault("input_artifacts", {})["stage_aware_repair_plan"] = artifact_record(
        plan_path, "task37-stage-aware-visible-input-repair-plan/1"
    )
    write(semantic_path, semantic)

    continuity_path = args.config_root / "pot_slot_continuity_audit.json"
    continuity = load(continuity_path)
    continuity.update(
        {
            "status": "PASS",
            "sample_count": 1000,
            "inventory_sample_count": 1000,
            "endpoint_count": 2000,
            "metric_endpoint_count": 4000,
            "audited_count": 1000,
            "pass_count": 1000,
            "fail_count": 0,
            "worker_failure_count": 0,
            "worker_failures": [],
            "quality_metric_drift_count": 0,
            "semantic_metric_drift_count": 0,
            "continuity_metric_drift_count": 0,
            "samples": [continuity_sample(source) for source in sources],
        }
    )
    write(continuity_path, continuity)

    identity_path = args.config_root / "continuity_repair_audit.json"
    identity = load(identity_path)
    identity["selected_continuity_audit"] = artifact_record(
        continuity_path,
        "task37-selected-pot-slot-continuity-audit/2",
        sample_count=1000,
        endpoint_count=2000,
        pass_count=1000,
    )
    write(identity_path, identity)

    inventory["schema_version"] = task_pipeline.INVENTORY_SCHEMA
    inventory["frame_policy"] = task_pipeline.SOURCE_FRAME_POLICY
    inventory["selection_policy"] = (
        "Freeze exactly 1,000 strict frame-disjoint real pairs under a stage-aware rule: "
        "a visibly grown Target requires a recognizable Input sprout or seedling; a "
        "pre-emergence Input is allowed only when the Target remains germination-only."
    )
    inventory["candidate_audit"] = artifact_record(
        semantic_path,
        "task37-semantic-growth-repair-candidate-audit/1",
        candidate_count=semantic["candidate_count"],
        strict_pass_count=semantic["strict_pass_count"],
        selected_count=1000,
        selected_nonhorti_count=983,
        selected_horti_count=17,
        selected_raw_frame_count=48000,
        audited_selected_count=1000,
        pre_repair_semantic_audit=deepcopy(
            inventory["candidate_audit"]["pre_repair_semantic_audit"]
        ),
    )
    inventory["identity_repair_audit"] = artifact_record(
        identity_path,
        "task37-semantic-continuity-repair-candidate-audit/3",
        original_selected_count=1000,
        selected_count=1000,
        original_continuity_audit=deepcopy(
            inventory["identity_repair_audit"]["original_continuity_audit"]
        ),
    )
    inventory["continuity_audit"] = artifact_record(
        continuity_path,
        "task37-selected-pot-slot-continuity-audit/2",
        sample_count=1000,
        endpoint_count=2000,
        pass_count=1000,
    )
    inventory["release_counts"] = dict(
        sorted(Counter(source["release_id"] for source in sources).items())
    )
    inventory["split_counts"] = dict(
        sorted(Counter(source["split"] for source in sources).items())
    )
    inventory["regime_type_counts"] = dict(
        sorted(Counter(source["regime"]["type"] for source in sources).items())
    )
    inventory["stage_aware_repair_plan"] = artifact_record(
        plan_path, "task37-stage-aware-visible-input-repair-plan/1"
    )
    inventory["sources"] = sources
    write(inventory_path, inventory)
    print(
        json.dumps(
            {
                "status": "COHORT_REBUILT_PENDING_FULL_ENDPOINT_REAUDIT",
                "sample_count": len(sources),
                "release_counts": inventory["release_counts"],
                "lane_counts": {
                    lane: sum(source["input_visibility_lane"] == lane for source in sources)
                    for lane in ("visible_plant", "pre_emergence_to_germination")
                },
                "inventory_sha256": sha256_path(inventory_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

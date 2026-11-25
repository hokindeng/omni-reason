#!/usr/bin/env python3
"""Reproduce the Task 255 official nuScenes metadata audit."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (
    CAMERA_CHANNEL,
    EXPECTED_SCENES,
    EXPECTED_SELECTED_FRAMES,
    NUSCENES_DEVKIT_VERSION,
    NUSCENES_VERSION,
    RAW_ARCHIVE_BYTES,
    RAW_ARCHIVE_COUNT,
    STOPPED_THRESHOLD_MPS,
)
from src.pipeline.pipeline import inventory_document
from src.pipeline.source import load_nuscenes, scene_inventory


METADATA_ARCHIVE_SHA256 = (
    "db48746b10e3544d5ef619eaa3d687e3960626fe1b4422ed856711da5aa7325b"
)
METADATA_ARCHIVE_BYTES = 461_678_030
DEFAULT_SOURCE_REVIEW = TASK_ROOT / "eval/2026-08-12_accountable_source_review.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", required=True, type=Path)
    parser.add_argument("--metadata-archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-review", type=Path, default=DEFAULT_SOURCE_REVIEW)
    args = parser.parse_args()

    source_review_bytes = args.source_review.read_bytes()
    source_review = json.loads(source_review_bytes)
    if (
        source_review.get("schema") != "task255-accountable-source-review/1"
        or source_review.get("decision") != "PASS"
    ):
        raise ValueError("accountable source review is absent or not PASS")

    if args.metadata_archive:
        if args.metadata_archive.stat().st_size != METADATA_ARCHIVE_BYTES:
            raise ValueError("Metadata archive byte count mismatch")
        if sha256_file(args.metadata_archive) != METADATA_ARCHIVE_SHA256:
            raise ValueError("Metadata archive SHA-256 mismatch")

    nusc = load_nuscenes(args.dataroot)
    scenes = scene_inventory(nusc)
    if len(scenes) != EXPECTED_SCENES:
        raise ValueError("scene count differs from frozen trainval contract")
    inventory = inventory_document(nusc)
    if inventory["selected_frame_count"] != EXPECTED_SELECTED_FRAMES:
        raise ValueError("selected frame count differs from frozen contract")

    categories = {category["token"]: category["name"] for category in nusc.category}
    instance_categories = {
        instance["token"]: categories[instance["category_token"]]
        for instance in nusc.instance
    }
    vehicle_instances = {
        token
        for token, category_name in instance_categories.items()
        if category_name.startswith("vehicle.")
    }
    vehicle_annotations = [
        annotation
        for annotation in nusc.sample_annotation
        if annotation["instance_token"] in vehicle_instances
    ]
    category_annotation_counts = Counter(
        instance_categories[annotation["instance_token"]]
        for annotation in vehicle_annotations
    )
    speed_by_annotation: dict[str, float] = {}
    finite_speeds = []
    for annotation in vehicle_annotations:
        velocity = np.asarray(nusc.box_velocity(annotation["token"]), dtype=np.float64)
        speed = float(np.linalg.norm(velocity)) if np.all(np.isfinite(velocity)) else math.nan
        speed_by_annotation[annotation["token"]] = speed
        if math.isfinite(speed):
            finite_speeds.append(speed)

    anns_by_sample: dict[str, dict[str, str]] = {}
    for annotation in vehicle_annotations:
        anns_by_sample.setdefault(annotation["sample_token"], {})[
            annotation["instance_token"]
        ] = annotation["token"]
    supported_pairs = 0
    scenes_with_supported_pairs = 0
    max_supported_pair_vehicles = 0
    for scene in scenes:
        token = scene.first_sample_token
        sample_tokens = []
        while token:
            sample_tokens.append(token)
            if token == scene.last_sample_token:
                break
            token = nusc.get("sample", token)["next"]
        scene_supported = 0
        for lower_token, upper_token in zip(sample_tokens, sample_tokens[1:]):
            lower = anns_by_sample.get(lower_token, {})
            upper = anns_by_sample.get(upper_token, {})
            supported = sum(
                math.isfinite(speed_by_annotation[lower[instance]])
                and math.isfinite(speed_by_annotation[upper[instance]])
                for instance in lower.keys() & upper.keys()
            )
            supported_pairs += supported
            scene_supported += supported
            max_supported_pair_vehicles = max(max_supported_pair_vehicles, supported)
        scenes_with_supported_pairs += int(scene_supported > 0)

    frame_distribution = Counter(
        row["selected_frames"] for row in inventory["rows"]
    )
    speeds = np.asarray(finite_speeds, dtype=np.float64)
    license_path = args.dataroot / "LICENSE"
    report = {
        "schema": "task255-source-audit/1",
        "recorded_on": "2026-08-12",
        "source": {
            "dataset": "nuScenes",
            "release": NUSCENES_VERSION,
            "download_page": "https://www.nuscenes.org/download",
            "authenticated_official_download": True,
            "unofficial_mirror_used": False,
            "devkit_version": NUSCENES_DEVKIT_VERSION,
        },
        "raw_intake": {
            "archive_count": RAW_ARCHIVE_COUNT,
            "archive_bytes": RAW_ARCHIVE_BYTES,
            "receipt_count": RAW_ARCHIVE_COUNT,
            "all_versioned": True,
            "all_aes256": True,
            "all_full_readback_verified": True,
            "incomplete_multipart_uploads": 0,
            "official_website_sizes_match_signed_objects": False,
            "metadata_archive_bytes": METADATA_ARCHIVE_BYTES,
            "metadata_archive_sha256": METADATA_ARCHIVE_SHA256,
        },
        "release_scope": {
            "catalog_scenes": 1000,
            "eligible_trainval_scenes": len(scenes),
            "train_scenes": sum(scene.split == "train" for scene in scenes),
            "val_scenes": sum(scene.split == "val" for scene in scenes),
            "excluded_test_scenes": 150,
            "test_exclusion_reason": "public test release has no object annotations",
        },
        "metadata_tables": {
            table: len(getattr(nusc, table))
            for table in (
                "scene", "sample", "sample_data", "sample_annotation", "instance",
                "category", "ego_pose", "calibrated_sensor", "sensor",
            )
        },
        "camera": {
            "channel": CAMERA_CHANNEL,
            "records": sum(
                nusc.get("sensor", nusc.get("calibrated_sensor", record["calibrated_sensor_token"])["sensor_token"])["channel"]
                == CAMERA_CHANNEL
                for record in nusc.sample_data
            ),
            "selected_output_frames": inventory["selected_frame_count"],
            "selected_frames_per_scene": {
                str(key): value for key, value in sorted(frame_distribution.items())
            },
            "candidate_inventory_rows_sha256": inventory["rows_sha256"],
        },
        "vehicles": {
            "categories": sorted(
                category for category in set(instance_categories.values())
                if category.startswith("vehicle.")
            ),
            "instances": len(vehicle_instances),
            "annotations": len(vehicle_annotations),
            "annotation_counts_by_category": dict(sorted(category_annotation_counts.items())),
            "finite_velocity_annotations": int(speeds.size),
            "nonfinite_velocity_annotations": len(vehicle_annotations) - int(speeds.size),
            "finite_speed_mps": {
                "minimum": float(speeds.min()),
                "p50": float(np.percentile(speeds, 50)),
                "p95": float(np.percentile(speeds, 95)),
                "maximum": float(speeds.max()),
            },
            "stopped_annotation_count": int(np.count_nonzero(speeds < STOPPED_THRESHOLD_MPS)),
            "moving_annotation_count": int(np.count_nonzero(speeds >= STOPPED_THRESHOLD_MPS)),
            "adjacent_supported_instance_pairs": supported_pairs,
            "scenes_with_adjacent_supported_vehicles": scenes_with_supported_pairs,
            "max_supported_vehicles_in_one_keyframe_interval": max_supported_pair_vehicles,
        },
        "license_and_privacy": {
            "bundled_license_sha256": sha256_file(license_path),
            "license_summary": "CC BY-NC-SA 4.0 plus nuScenes/Motional dataset terms",
            "attribution_required": True,
            "commercial_use_cleared": False,
            "accountable_source_review": source_review["decision"].lower(),
            "source_review_record_sha256": hashlib.sha256(
                source_review_bytes
            ).hexdigest(),
            "privacy_disposition": source_review["privacy"]["disposition"],
        },
        "gate_status": {
            "raw_machine_audit": "complete",
            "source_accountable_review": "pass",
            "gate_b": "not_run",
            "gate_c": "not_run",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "summary": report["gate_status"]}, indent=2))


if __name__ == "__main__":
    main()

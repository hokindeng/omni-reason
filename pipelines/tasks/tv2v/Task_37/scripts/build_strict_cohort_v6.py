#!/usr/bin/env python3
"""Freeze the exact Task 37 v6 crown-locked 1,000-sample cohort and its audits."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

import boto3
from botocore.config import Config


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import pipeline as task_pipeline  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    MAX_HORTI_INPUT_FIRST_GREEN_FRACTION,
    MAX_INPUT_FIRST_GREEN_FRACTION,
    MAX_BLACK_FRACTION,
    MAX_GERMPRED_ADJACENT_CENTER_SHIFT,
    MAX_MEAN_LUMA,
    MAX_WHITE_FRACTION,
    MAX_GERMPRED_INPUT_GERMINATED_COUNT,
    MIN_ENDPOINT_GREEN_DELTA,
    MIN_FULL_GREEN_DELTA,
    MIN_FULL_GREEN_RATIO,
    MIN_GERMPRED_ANNOTATION_AREA_RATIO,
    MIN_GERMPRED_TARGET_GERMINATED_COUNT,
    MIN_MEAN_LUMA,
    MIN_PROMPT_DAYS,
    RAW_PREFIX,
)
from src.pipeline.continuity import (  # noqa: E402
    CONTINUITY_SCHEMA,
    FIXED_CROWN_RADIUS,
    FIXED_CROWN_SEARCH_RADIUS_X,
    FIXED_CROWN_SEARCH_RADIUS_Y,
    MIN_INPUT_GREEN_HITS,
    MIN_FIXED_CROWN_INPUT_GREEN_HITS,
    MIN_FIXED_CROWN_TARGET_GREEN_HITS,
    MIN_TARGET_GREEN_HITS,
    MIN_TARGET_GREEN_RETENTION,
    PROFILE_ANCHOR_METHOD,
    PROFILE_MATCH_RADIUS,
    profile_for_release,
)


BUCKET = "__OMNI_TV2V_BUCKET__"
PREFIX = RAW_PREFIX.removeprefix("s3://__OMNI_TV2V_BUCKET__/")
NODE = re.compile(r"visible-node-(\d{4})$")

COMMONS_SPECS: dict[str, dict[str, Any]] = {
    "commons-arabidopsis-growth-chamber-11d-v1": {
        "capacity_id": "arabidopsis-11d",
        "dataset": "Close-up Arabidopsis growth-chamber time lapse",
        "crop": "Arabidopsis",
        "condition": "standard fluorescent growth-chamber lighting",
        "regime_type": "controlled_lighting",
        "license": "Creative Commons Attribution 3.0 Unported (CC BY 3.0)",
        "official_url": "https://commons.wikimedia.org/wiki/File:Close-up_of_an_Arabidopsis_thaliana_growing_in_a_Growth_chamber_study_(time-lapse_video).webm",
        "crop_box": [0, 0, 512, 288],
        "semantic_profile": "excess-green-growth-v2",
        "source_priority": 18,
    },
    "commons-growing-grass-5d-v1": {
        "capacity_id": "growing-grass-5d",
        "dataset": "Growing grass five-day time lapse",
        "crop": "grass",
        "condition": "controlled cellar lighting",
        "regime_type": "controlled_lighting",
        "license": "Public domain",
        "official_url": "https://commons.wikimedia.org/wiki/File:Growing_grass_(flicker_not_removed).ogv",
        "crop_box": [0, 0, 512, 288],
        "semantic_profile": "excess-green-growth-v2",
        "source_priority": 19,
    },
    "commons-lentil-sprouting-5d-v1": {
        "capacity_id": "lentil-5d",
        "dataset": "Lentil sprouting five-day time lapse",
        "crop": "lentil",
        "condition": "the recorded indoor sprouting conditions",
        "regime_type": "germination_conditions",
        "license": "Creative Commons Attribution 2.0 Generic (CC BY 2.0)",
        "official_url": "https://commons.wikimedia.org/wiki/File:Lentil_sprouting_time_lapse-XorAOcaaIk4.webm",
        "crop_box": [0, 0, 240, 288],
        "semantic_profile": "excess-green-growth-v2",
        "source_priority": 20,
    },
    "commons-mung-bean-germination-10d-v1": {
        "capacity_id": "mung-bean-10d",
        "dataset": "Mung bean germination ten-day time lapse",
        "crop": "mung bean",
        "condition": "the recorded indoor germination conditions",
        "regime_type": "germination_conditions",
        "license": "Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)",
        "official_url": "https://commons.wikimedia.org/wiki/File:Mung_bean_germination.ogv",
        "crop_box": [0, 0, 512, 288],
        "semantic_profile": "side-view-germination-visual-change-v1",
        "source_priority": 21,
    },
    "commons-lawn-germination-3d-v1": {
        "capacity_id": "lawn-germination-3d",
        "dataset": "Lawn three-day germination time lapse",
        "crop": "grass",
        "condition": "the recorded germination conditions",
        "regime_type": "germination_conditions",
        "license": "Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)",
        "official_url": "https://commons.wikimedia.org/wiki/File:Lawn_Time-Lapse.gif",
        "crop_box": [0, 0, 512, 288],
        "semantic_profile": "excess-green-growth-v2",
        "source_priority": 22,
    },
}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path, *, schema: str) -> dict[str, Any]:
    return {
        "schema": schema,
        "path": f"config/{path.name}",
        "bytes": path.stat().st_size,
        "sha256": sha256_path(path),
    }


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def node_number(value: str) -> int:
    match = NODE.search(value)
    if match is None:
        raise ValueError(f"invalid visible node identity: {value}")
    return int(match.group(1))


def deterministic_split(release_id: str, sequence_id: str) -> str:
    bucket = int(hashlib.sha256(f"{release_id}:{sequence_id}".encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 8 else "val" if bucket == 8 else "test"


def enrich_common_fields(source: dict[str, Any]) -> dict[str, Any]:
    input_frames = source["input_frames"]
    target_frames = source["target_frames"]
    source["raw_camera_region"] = input_frames[0]["camera_region"]
    source.setdefault("crop_box", [0, 0, 512, 288])
    source.setdefault("semantic_profile", "excess-green-growth-v2")
    source.setdefault("input_phase", "germination or early seedling growth")
    input_end = parse_time(input_frames[-1]["capture_timestamp"])
    target_start = parse_time(target_frames[0]["capture_timestamp"])
    target_end = parse_time(target_frames[-1]["capture_timestamp"])
    source["boundary_gap_seconds"] = (target_start - input_end).total_seconds()
    source["prediction_horizon_seconds"] = (target_end - input_end).total_seconds()
    source["prompt_days"] = round(source["prediction_horizon_seconds"] / 86400)
    return source


def build_inrae(
    rows: list[dict[str, Any]], base: dict[str, Any]
) -> list[dict[str, Any]]:
    by_release: dict[str, dict[str, Any]] = {}
    sequence_splits: dict[tuple[str, str], str] = {}
    for source in base["sources"]:
        by_release.setdefault(source["release_id"], source)
        sequence_splits[(source["release_id"], source["sequence_id"])] = source["split"]
    sequence_blocks: dict[str, int] = defaultdict(int)
    for row in rows:
        sequence_blocks[row["sequence_id"]] = max(
            sequence_blocks[row["sequence_id"]], node_number(row["target_node_id"]) + 1
        )
    result = []
    for row in rows:
        release_id = row["release_id"]
        template = by_release[release_id]
        input_number = node_number(row["input_node_id"])
        target_number = node_number(row["target_node_id"])
        crop_box = list(row["crop_box"])
        source = {
            "source_id": (
                f"{release_id}:{row['sequence_id']}:visible-tray-"
                f"{input_number:04d}-{target_number:04d}-"
                f"{crop_box[0]}-{crop_box[1]}-{crop_box[2]}-{crop_box[3]}"
            ),
            "release_id": release_id,
            "dataset": template["dataset"],
            "crop": template["crop"],
            "sequence_id": row["sequence_id"],
            "camera_region": (
                f"{row['sequence_id']}:fixed-crop-"
                f"{crop_box[0]}-{crop_box[1]}-{crop_box[2]}-{crop_box[3]}"
            ),
            "crop_box": crop_box,
            "input_phase": "germination or early seedling growth",
            "semantic_profile": "excess-green-growth-v2",
            "source_priority": template["source_priority"],
            "source_block_index": input_number,
            "source_block_count": sequence_blocks[row["sequence_id"]],
            "reserved_middle_frame_count": max(0, (target_number - input_number - 1) * 24),
            "construction_method": "inrae-visible-tray-region-matching-v1",
            "split": sequence_splits.get(
                (release_id, row["sequence_id"]),
                deterministic_split(release_id, row["sequence_id"]),
            ),
            "regime": deepcopy(template["regime"]),
            "license": template["license"],
            "input_frames": deepcopy(row["input_frames"]),
            "target_frames": deepcopy(row["target_frames"]),
            "capacity_evidence": {
                "input_node_id": row["input_node_id"],
                "target_node_id": row["target_node_id"],
                "tray_quality": row["tray_quality"],
            },
        }
        result.append(enrich_common_fields(source))
    return result


def build_commons(
    capacity: dict[str, Any],
    ingest: dict[str, Any],
    record_object: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    capacities = {item["source_id"]: item for item in capacity["sources"]}
    ingests = {item["release_id"]: item for item in ingest["releases"]}
    sources = []
    releases = []
    for release_id, spec in COMMONS_SPECS.items():
        source_capacity = capacities[spec["capacity_id"]]
        source_ingest = ingests[release_id]
        frame_by_index = {
            frame["source_frame_index"]: frame for frame in source_ingest["frames"]
        }
        source_video = {
            **source_ingest["source_video"],
            "decoded_frame_count": source_ingest["decoded_frame_count"],
            "capture_clock": source_ingest["capture_clock"],
        }
        releases.append(
            {
                "release_id": release_id,
                "dataset": spec["dataset"],
                "official_url": spec["official_url"],
                "license": spec["license"],
                "archive": deepcopy(source_ingest["source_video"]),
            }
        )
        for pair_index, pair in enumerate(source_capacity["pairs"]):
            input_indices = list(range(pair["input_frame_range"][0], pair["input_frame_range"][1] + 1))
            target_indices = list(range(pair["target_frame_range"][0], pair["target_frame_range"][1] + 1))
            if len(input_indices) != 24 or len(target_indices) != 24:
                raise ValueError("Commons pair does not contain 24+24 frames")
            crop_box = list(spec["crop_box"])
            sequence_id = source_ingest["frames"][0]["sequence_id"]
            source = {
                "source_id": f"{release_id}:{sequence_id}:decoded-pair-{pair_index:04d}",
                "release_id": release_id,
                "dataset": spec["dataset"],
                "crop": spec["crop"],
                "sequence_id": sequence_id,
                "camera_region": (
                    f"{sequence_id}:fixed-crop-"
                    f"{crop_box[0]}-{crop_box[1]}-{crop_box[2]}-{crop_box[3]}"
                ),
                "crop_box": crop_box,
                "input_phase": "germination or early seedling growth",
                "semantic_profile": spec["semantic_profile"],
                "source_priority": spec["source_priority"],
                "source_block_index": pair_index,
                "source_block_count": source_capacity["complete_24_frame_node_count"],
                "reserved_middle_frame_count": target_indices[0] - input_indices[-1] - 1,
                "construction_method": "commons-disjoint-decoded-frame-pair-v1",
                "split": "train",
                "regime": {
                    "type": spec["regime_type"],
                    "prompt_summary": spec["condition"],
                    "record": {
                        **deepcopy(record_object),
                        "locator": f"records.{release_id}.recorded_condition",
                    },
                },
                "license": spec["license"],
                "source_video": source_video,
                "input_frames": [deepcopy(frame_by_index[index]) for index in input_indices],
                "target_frames": [deepcopy(frame_by_index[index]) for index in target_indices],
            }
            sources.append(enrich_common_fields(source))
    return sources, releases


def build_lima(
    capacity: dict[str, Any], ingest: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    frame_by_index = {
        frame["source_frame_index"]: frame for frame in ingest["frames"]
    }
    source_video = {
        **deepcopy(ingest["source_video"]),
        "decoded_frame_count": ingest["decoded_frame_count"],
        "capture_clock": deepcopy(ingest["capture_clock"]),
    }
    release = {
        "release_id": ingest["release_id"],
        "dataset": "Lima bean germination six-day time lapse",
        "official_url": "https://commons.wikimedia.org/wiki/File:Lima_Bean_Time_Lapse.webm",
        "license": "Creative Commons Attribution 3.0 Unported (CC BY 3.0)",
        "archive": deepcopy(ingest["source_video"]),
    }
    sources = []
    for pair_index, pair in enumerate(capacity["selected_matching"]):
        input_indices = pair["input_source_frame_indices"]
        target_indices = pair["target_source_frame_indices"]
        if len(input_indices) != 24 or len(target_indices) != 24:
            raise ValueError("Lima pair does not contain 24+24 real observations")
        sequence_id = "commons-lima-bean-6d-fixed-camera"
        source = {
            "source_id": (
                f"{ingest['release_id']}:{sequence_id}:real-photo-pair-{pair_index:04d}"
            ),
            "release_id": ingest["release_id"],
            "dataset": release["dataset"],
            "crop": "Lima bean",
            "sequence_id": sequence_id,
            "camera_region": f"{sequence_id}:full-frame",
            "crop_box": [0, 0, 512, 288],
            "input_phase": "germination or early seedling growth",
            "semantic_profile": "side-view-germination-visual-change-v1",
            "source_priority": 23,
            "source_block_index": pair["input_node"],
            "source_block_count": capacity["complete_24_observation_node_count"],
            "reserved_middle_frame_count": (
                pair["target_observation_range"][0]
                - pair["input_observation_range"][1]
                - 1
            ),
            "construction_method": "commons-distinct-real-photo-observation-pair-v1",
            "split": "train",
            "regime": {
                "type": "germination_conditions",
                "prompt_summary": "the recorded germination conditions",
                "record": {
                    **deepcopy(ingest["source_record"]),
                    "locator": "recorded_condition",
                },
            },
            "license": release["license"],
            "source_video": source_video,
            "capacity_evidence": deepcopy(pair),
            "input_frames": [deepcopy(frame_by_index[index]) for index in input_indices],
            "target_frames": [deepcopy(frame_by_index[index]) for index in target_indices],
        }
        sources.append(enrich_common_fields(source))
    return sources, [release]


def build_germpred(
    capacity: dict[str, Any], ingest: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ingest_by_sequence = {row["sequence_id"]: row for row in ingest["sequences"]}
    capacity_by_sequence = {
        row["sequence_id"]: row
        for row in capacity["rows"]
        if row["status"] == "PASS"
    }
    selected_ids = capacity["selected_sequence_ids"]
    if set(selected_ids) != set(ingest_by_sequence) or set(selected_ids) != set(
        capacity_by_sequence
    ):
        raise ValueError("GermPred selected sequence identity differs")
    release = {
        "release_id": ingest["release_id"],
        "dataset": "GermPred: A dataset for germination prediction",
        "official_url": "https://data.mendeley.com/datasets/4wkt6thgp6/2",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "archive": deepcopy(ingest["archive"]),
    }
    sources = []
    for sequence_id in selected_ids:
        sequence = ingest_by_sequence[sequence_id]
        frame_by_order = {frame["capture_order"]: frame for frame in sequence["frames"]}
        input_frames = [deepcopy(frame_by_order[index]) for index in range(0, 24)]
        target_frames = [deepcopy(frame_by_order[index]) for index in range(73, 97)]
        source = {
            "source_id": (
                f"{ingest['release_id']}:{sequence_id}:annotated-frames-0001-0024-0074-0097"
            ),
            "release_id": ingest["release_id"],
            "dataset": release["dataset"],
            "crop": "pearl millet",
            "sequence_id": sequence_id,
            "camera_region": f"{sequence_id}:full-petri-dish",
            "crop_box": [0, 0, 512, 288],
            "input_phase": "germination or early seedling growth",
            "semantic_profile": "annotation-germination-growth-v1",
            "source_priority": 24,
            "source_block_index": 0,
            "source_block_count": 2,
            "reserved_middle_frame_count": 49,
            "construction_method": "mendeley-germpred-annotated-sequence-v1",
            "split": deterministic_split(ingest["release_id"], sequence_id),
            "regime": {
                "type": "germination_conditions",
                "prompt_summary": "water-sprayed petri-dish germination conditions",
                "record": {
                    **deepcopy(ingest["source_record"]),
                    "locator": "recorded_condition",
                },
            },
            "license": release["license"],
            "capacity_evidence": deepcopy(capacity_by_sequence[sequence_id]),
            "input_frames": input_frames,
            "target_frames": target_frames,
        }
        sources.append(enrich_common_fields(source))
    return sources, [release]


def get_exact_frame(s3: Any, frame: dict[str, Any]) -> bytes:
    response = s3.get_object(
        Bucket=BUCKET,
        Key=PREFIX + frame["relative_key"],
    )
    try:
        if response.get("VersionId") != frame["version_id"]:
            raise ValueError("Raw frame VersionId drift")
        data = response["Body"].read()
    finally:
        response["Body"].close()
    if len(data) != frame["bytes"] or hashlib.sha256(data).hexdigest() != frame["sha256"]:
        raise ValueError("Raw frame exact identity drift")
    return data


def audit_source(source: dict[str, Any]) -> tuple[str, dict[str, Any], list[str]]:
    s3 = boto3.client(
        "s3",
        region_name="us-east-2",
        config=Config(max_pool_connections=6, retries={"max_attempts": 10, "mode": "standard"}),
    )
    endpoint_frames = [
        source["input_frames"][0],
        source["input_frames"][-1],
        source["target_frames"][0],
        source["target_frames"][-1],
    ]
    with tempfile.TemporaryDirectory(prefix="task37-v6-audit-") as directory:
        root = Path(directory)
        paths = []
        for position, frame in enumerate(endpoint_frames):
            path = root / f"endpoint-{position}{Path(frame['relative_key']).suffix}"
            path.write_bytes(get_exact_frame(s3, frame))
            paths.append(path)
        crop_box = source["crop_box"]
        fractions = [task_pipeline._green_fraction_for_crop(path, crop_box) for path in paths]
        input_first, input_last, target_first, target_last = fractions
        semantic = {
            "input_first_green_fraction": input_first,
            "input_last_green_fraction": input_last,
            "target_first_green_fraction": target_first,
            "target_last_green_fraction": target_last,
            "boundary_green_delta": target_first - input_last,
            "boundary_green_ratio": target_first / max(input_last, 1e-6),
            "full_green_delta": target_last - input_first,
            "full_green_ratio": target_last / max(input_first, 1e-6),
        }
        grays = [task_pipeline._gray_pixels_for_crop(path, crop_box) for path in paths]
        quality = {
            "input_first_last_ssim": task_pipeline._ssim(grays[0], grays[1]),
            "input_first_last_mad": task_pipeline._mad(grays[0], grays[1]),
            "target_first_last_ssim": task_pipeline._ssim(grays[2], grays[3]),
            "target_first_last_mad": task_pipeline._mad(grays[2], grays[3]),
            "full_first_last_ssim": task_pipeline._ssim(grays[0], grays[3]),
            "full_first_last_mad": task_pipeline._mad(grays[0], grays[3]),
        }
        profile = profile_for_release(source["release_id"])
        if profile == "commons-continuous-fixed-camera":
            continuity = task_pipeline._continuous_video_continuity(source)
        elif profile == "commons-recorded-photo-fixed-camera":
            continuity = task_pipeline._recorded_photo_continuity(source)
        elif profile == "mendeley-annotated-petri-dish":
            continuity = task_pipeline._germpred_annotation_continuity(source)
        else:
            continuity = task_pipeline._measure_cropped_continuity(
                paths[1], paths[3], crop_box=crop_box, profile=profile
            )
    result = {
        "quality": quality,
        "semantic_quality": semantic,
        "continuity_quality": continuity,
    }
    validation_errors = []
    validators = (
        lambda: task_pipeline._validate_sample_quality(quality),
        lambda: task_pipeline._validate_semantic_quality(
            semantic,
            profile=source["semantic_profile"],
            sample_quality=quality,
            horti=source["release_id"].startswith("horti-"),
        ),
        lambda: task_pipeline._validate_continuity_quality(continuity),
    )
    for validator in validators:
        try:
            validator()
        except ValueError as error:
            validation_errors.append(str(error))
    return source["source_id"], result, validation_errors


def exact_artifact(path: Path) -> dict[str, Any]:
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_path(path)}


def invalid_frame_quality(source: dict[str, Any]) -> list[dict[str, Any]]:
    invalid = []
    for role in ("input_frames", "target_frames"):
        for frame in source[role]:
            quality = frame.get("quality", {})
            if (
                not MIN_MEAN_LUMA <= quality.get("mean_luma", -1) <= MAX_MEAN_LUMA
                or not 0 <= quality.get("black_fraction", -1) <= MAX_BLACK_FRACTION
                or not 0 <= quality.get("white_fraction", -1) <= MAX_WHITE_FRACTION
            ):
                invalid.append(
                    {
                        "role": role,
                        "archive_member": frame.get("archive_member"),
                        "capture_timestamp": frame.get("capture_timestamp"),
                        "quality": quality,
                    }
                )
    return invalid


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-inventory", type=Path, required=True)
    parser.add_argument("--horti-inventory", type=Path, required=True)
    parser.add_argument("--fixed-capacity", type=Path, required=True)
    parser.add_argument("--inrae-capacity", type=Path, required=True)
    parser.add_argument("--inrae-ingest", type=Path, required=True)
    parser.add_argument("--commons-capacity", type=Path, required=True)
    parser.add_argument("--commons-ingest", type=Path, required=True)
    parser.add_argument("--commons-record-object", type=Path, required=True)
    parser.add_argument("--lima-capacity", type=Path, required=True)
    parser.add_argument("--lima-ingest", type=Path, required=True)
    parser.add_argument("--germpred-capacity", type=Path, required=True)
    parser.add_argument("--germpred-ingest", type=Path, required=True)
    parser.add_argument("--pre-identity-audit", type=Path, required=True)
    parser.add_argument(
        "--exclude-source-ids",
        type=Path,
        help="Optional JSON list (or object with source_ids) of exact candidates to reject.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-catalog-object", type=Path)
    parser.add_argument("--dataset-card-object", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--reuse-selected-results",
        type=Path,
        help="Exact prior selected-results audit for the identical candidate identities.",
    )
    args = parser.parse_args()

    base = load(args.base_inventory)
    horti_base = load(args.horti_inventory)
    fixed = load(args.fixed_capacity)
    inrae_capacity = load(args.inrae_capacity)
    inrae_ingest = load(args.inrae_ingest)
    commons_capacity = load(args.commons_capacity)
    commons_ingest = load(args.commons_ingest)
    commons_record_object = load(args.commons_record_object)
    lima_capacity = load(args.lima_capacity)
    lima_ingest = load(args.lima_ingest)
    germpred_capacity = load(args.germpred_capacity)
    germpred_ingest = load(args.germpred_ingest)
    legacy_pre_identity = load(args.pre_identity_audit)
    excluded_source_ids: set[str] = set()
    if args.exclude_source_ids:
        exclusion_value = load(args.exclude_source_ids)
        exclusion_rows = (
            exclusion_value.get("source_ids", [])
            if isinstance(exclusion_value, dict)
            else exclusion_value
        )
        if not isinstance(exclusion_rows, list) or not all(
            isinstance(value, str) for value in exclusion_rows
        ):
            raise ValueError("exclude-source-ids must be a JSON string list")
        excluded_source_ids = set(exclusion_rows)
    if fixed.get("status") != "PASS" or fixed.get("matched_count") != len(
        fixed.get("selected_matching", [])
    ):
        raise ValueError("fixed-region strict capacity is incomplete")
    if (
        inrae_ingest.get("status") not in {"PASS", "PARTIAL"}
        or inrae_ingest.get("selected_pair_count")
        != len(inrae_ingest.get("selected_matching", []))
        or inrae_ingest.get("attempted_pair_count")
        != inrae_ingest.get("selected_pair_count")
        + inrae_ingest.get("failed_pair_count", 0)
    ):
        raise ValueError("INRAE strict ingest is incomplete")
    if (
        commons_capacity.get("status") != "PASS"
        or commons_capacity.get("fail_count") != 0
        or commons_capacity.get("selected_pair_count")
        != commons_capacity.get("pass_count")
    ):
        raise ValueError("Commons strict capacity is incomplete")
    if (
        commons_ingest.get("status") != "PASS"
        or commons_ingest.get("selected_frame_count")
        != commons_capacity.get("selected_raw_frame_count")
    ):
        raise ValueError("Commons lossless frame ingest is incomplete")
    if (
        lima_capacity.get("status") != "PASS"
        or lima_capacity.get("selected_pair_count") != 9
        or lima_ingest.get("status") != "PASS"
        or lima_ingest.get("selected_frame_count") != 9 * 48
    ):
        raise ValueError("Lima strict capacity or lossless ingest is incomplete")
    if (
        germpred_capacity.get("status") != "PASS"
        or germpred_capacity.get("selected_sequence_count") < 25
        or germpred_ingest.get("status") != "PASS"
        or germpred_ingest.get("selected_sequence_count")
        != germpred_capacity.get("selected_sequence_count")
        or germpred_ingest.get("selected_frame_count")
        != germpred_capacity.get("selected_raw_frame_count")
    ):
        raise ValueError("GermPred strict capacity or selected-frame ingest is incomplete")

    horti = [
        enrich_common_fields(
            {
                **deepcopy(source),
                "crop_box": [0, 0, 512, 288],
                "semantic_profile": "excess-green-growth-v2",
            }
        )
        for source in horti_base["sources"]
        if source["release_id"].startswith("horti-")
    ]
    fixed_candidates = [
        enrich_common_fields(
            {
                **deepcopy(source),
                "semantic_profile": "excess-green-growth-v2",
            }
        )
        for source in fixed["selected_matching"]
    ]
    fixed_candidates.sort(key=task_pipeline._source_sort_key)
    inrae = build_inrae(inrae_ingest["selected_matching"], base)
    commons, commons_releases = build_commons(
        commons_capacity, commons_ingest, commons_record_object
    )
    lima, lima_releases = build_lima(lima_capacity, lima_ingest)
    germpred, germpred_releases = build_germpred(
        germpred_capacity, germpred_ingest
    )
    quality_rejections = []
    quality_valid_groups = []
    for group in (horti, fixed_candidates, inrae, commons, lima, germpred):
        valid = []
        for source in group:
            invalid = invalid_frame_quality(source)
            if invalid:
                quality_rejections.append(
                    {
                        "source_id": source["source_id"],
                        "release_id": source["release_id"],
                        "invalid_frame_count": len(invalid),
                        "invalid_frames": invalid,
                    }
                )
            else:
                valid.append(source)
        quality_valid_groups.append(valid)
    horti, fixed_candidates, inrae, commons, lima, germpred = quality_valid_groups
    all_candidate_source_ids = {
        source["source_id"]
        for source in horti + fixed_candidates + inrae + commons + lima + germpred
    }
    inactive_exclusions = excluded_source_ids - all_candidate_source_ids
    fixed_candidates = [
        source for source in fixed_candidates if source["source_id"] not in excluded_source_ids
    ]
    inrae = [source for source in inrae if source["source_id"] not in excluded_source_ids]
    commons = [source for source in commons if source["source_id"] not in excluded_source_ids]
    lima = [source for source in lima if source["source_id"] not in excluded_source_ids]
    germpred = [
        source for source in germpred if source["source_id"] not in excluded_source_ids
    ]
    horti = [source for source in horti if source["source_id"] not in excluded_source_ids]
    fixed_needed = (
        1000
        - len(horti)
        - len(inrae)
        - len(commons)
        - len(lima)
        - len(germpred)
    )
    if fixed_needed < 0 or fixed_needed > len(fixed_candidates):
        raise ValueError(
            "strict capacities cannot form 1,000 samples: "
            f"horti={len(horti)} inrae={len(inrae)} commons={len(commons)} "
            f"lima={len(lima)} germpred={len(germpred)} "
            f"fixed_needed={fixed_needed} fixed_available={len(fixed_candidates)}"
        )
    fixed_sources = fixed_candidates[:fixed_needed]
    sources = horti + fixed_sources + inrae + commons + lima + germpred
    composition = (
        len(horti),
        len(fixed_sources),
        len(inrae),
        len(commons),
        len(lima),
        len(germpred),
        len(sources),
    )
    if len(sources) != 1000:
        raise ValueError(
            "strict cohort composition differs from 1,000: "
            f"observed={composition}"
        )

    print("auditing exact endpoint media for 1,000 selected sources", flush=True)
    metrics: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    if args.reuse_selected_results:
        prior_rows = load(args.reuse_selected_results).get("selected_results", [])
        prior = {row["source_id"]: row for row in prior_rows if row.get("status") == "PASS"}
        expected = {source["source_id"] for source in sources}
        if set(prior) != expected or len(prior_rows) != 1000:
            raise ValueError("reused selected-results identities differ from the exact cohort")
        for source_id, row in prior.items():
            metrics[source_id] = {
                "quality": row["quality"],
                "semantic_quality": row["semantic_quality"],
                "continuity_quality": row["continuity_quality"],
            }
        print("reused=1000/1000 exact selected-result identities", flush=True)
    else:
      with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(audit_source, source): source["source_id"] for source in sources}
        for done, future in enumerate(as_completed(futures), 1):
            expected_source_id = futures[future]
            try:
                source_id, result, validation_errors = future.result()
            except Exception as error:  # noqa: BLE001 - emit exact failed identity before fail-closed exit
                failures.append(
                    {
                        "source_id": expected_source_id,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
                print(
                    f"audit-failed source_id={expected_source_id} "
                    f"error={type(error).__name__}: {error}",
                    flush=True,
                )
            else:
                if source_id != expected_source_id:
                    raise ValueError("audit worker returned the wrong source identity")
                metrics[source_id] = result
                if validation_errors:
                    failures.append(
                        {
                            "source_id": source_id,
                            "error_type": "ValidationError",
                            "error": "; ".join(validation_errors),
                            "quality": result["quality"],
                            "semantic_quality": result["semantic_quality"],
                            "continuity_quality": result["continuity_quality"],
                        }
                    )
                    print(
                        f"audit-failed source_id={source_id} "
                        f"error={'; '.join(validation_errors)}",
                        flush=True,
                    )
            if done % 25 == 0 or done == len(futures):
                print(
                    f"audited={done}/{len(futures)} failures={len(failures)}",
                    flush=True,
                )
    audited_selected_count = len(metrics)
    if failures:
        failure_path = args.output_root / "endpoint_audit_failures.json"
        args.output_root.mkdir(parents=True, exist_ok=True)
        write_json(
            failure_path,
            {
                "schema": "task37-strict-endpoint-audit-failures/1",
                "status": "FAIL",
                "audited_count": len(sources),
                "failure_count": len(failures),
                "failures": failures,
            },
        )
        raise ValueError(
            f"strict endpoint audit found {len(failures)} failures; see {failure_path}"
        )
    for source in sources:
        source.update(metrics[source["source_id"]])

    sources.sort(key=task_pipeline._source_sort_key)
    for index, source in enumerate(sources):
        source["index"] = index

    raw_keys: set[tuple[str, str]] = set()
    relative_keys: set[tuple[str, str]] = set()
    raw_hashes: set[str] = set()
    decoded_hashes: set[str] = set()
    ordinals: set[tuple[str, int]] = set()
    for source in sources:
        for frame in source["input_frames"] + source["target_frames"]:
            identities = (
                (source["release_id"], frame["archive_member"]),
                (source["release_id"], frame["relative_key"]),
            )
            if identities[0] in raw_keys or identities[1] in relative_keys:
                raise ValueError("cross-sample Raw frame identity reuse")
            if frame["sha256"] in raw_hashes:
                raise ValueError("cross-sample byte-identical frame reuse")
            decoded = frame["quality"]["decoded_pixel_sha256"]
            if decoded in decoded_hashes:
                raise ValueError("cross-sample decoded-identical frame reuse")
            raw_keys.add(identities[0])
            relative_keys.add(identities[1])
            raw_hashes.add(frame["sha256"])
            decoded_hashes.add(decoded)
            if frame.get("quality_method") == "pillow-box-gray-v1":
                ordinal = (source["release_id"], frame["source_frame_index"])
                if ordinal in ordinals:
                    raise ValueError("cross-sample source-video ordinal reuse")
                ordinals.add(ordinal)
    if not all(len(value) == 48000 for value in (raw_keys, relative_keys, raw_hashes, decoded_hashes)):
        raise ValueError("strict cohort does not contain 48,000 unique real frames")

    semantic_policy = {
        "minimum_prompt_days": MIN_PROMPT_DAYS,
        "maximum_input_first_green_fraction": MAX_INPUT_FIRST_GREEN_FRACTION,
        "maximum_horti_input_first_green_fraction": MAX_HORTI_INPUT_FIRST_GREEN_FRACTION,
        "minimum_full_green_delta": MIN_FULL_GREEN_DELTA,
        "minimum_full_green_ratio": MIN_FULL_GREEN_RATIO,
        "minimum_endpoint_green_delta": MIN_ENDPOINT_GREEN_DELTA,
        "maximum_germpred_input_germinated_count": MAX_GERMPRED_INPUT_GERMINATED_COUNT,
        "minimum_germpred_target_germinated_count": MIN_GERMPRED_TARGET_GERMINATED_COUNT,
        "minimum_germpred_annotation_area_ratio": MIN_GERMPRED_ANNOTATION_AREA_RATIO,
        "maximum_germpred_adjacent_center_shift": MAX_GERMPRED_ADJACENT_CENTER_SHIFT,
        "ranking": (
            "maximum-cardinality frame-disjoint selection under all hard floors, then maximum "
            "visible-growth score within each fixed-camera sequence; freeze in source/sequence/time order"
        ),
    }
    fixed_candidate_count = int(fixed["candidate_count"])
    fixed_strict_count = int(fixed["strict_candidate_count"])
    commons_candidate_count = int(commons_capacity["candidate_count"])
    commons_strict_count = int(commons_capacity["pass_count"])
    lima_candidate_count = int(lima_capacity["strict_candidate_count"])
    lima_strict_count = int(lima_capacity["selected_pair_count"])
    germpred_candidate_count = int(germpred_capacity["candidate_sequence_count"])
    germpred_strict_count = int(germpred_capacity["selected_sequence_count"])
    candidate_count = (
        fixed_candidate_count
        + int(inrae_capacity["semantic_edge_count"])
        + commons_candidate_count
        + lima_candidate_count
        + germpred_candidate_count
        + len(horti)
    )
    strict_pass_count = (
        fixed_strict_count
        + int(inrae_capacity["strict_edge_count"])
        + commons_strict_count
        + lima_strict_count
        + germpred_strict_count
        + len(horti)
        - len(quality_rejections)
    )
    selected_results = [
        {
            "index": source["index"],
            "source_id": source["source_id"],
            "release_id": source["release_id"],
            "crop_box": source["crop_box"],
            "prompt_days": source["prompt_days"],
            "quality": source["quality"],
            "semantic_quality": source["semantic_quality"],
            "continuity_quality": source["continuity_quality"],
            "status": "PASS",
            "all_48_frames_quality_status": "PASS",
        }
        for source in sources
    ]
    config_root = args.output_root / "config"
    config_root.mkdir(parents=True, exist_ok=True)
    pre_semantic_record = base["candidate_audit"]["pre_repair_semantic_audit"]
    pre_semantic_source = args.base_inventory.parent.parent / pre_semantic_record["path"]
    pre_semantic_destination = config_root / Path(pre_semantic_record["path"]).name
    shutil.copy2(pre_semantic_source, pre_semantic_destination)
    if (
        pre_semantic_destination.stat().st_size != pre_semantic_record["bytes"]
        or sha256_path(pre_semantic_destination) != pre_semantic_record["sha256"]
    ):
        raise ValueError("copied pre-repair semantic audit identity differs")
    semantic_path = config_root / "semantic_growth_repair_audit.json"
    semantic_audit = {
        "schema": "task37-semantic-growth-repair-candidate-audit/1",
        "status": "PASS",
        "candidate_count": candidate_count,
        "strict_pass_count": strict_pass_count,
        "selected_count": 1000,
        "selected_nonhorti_count": 983,
        "selected_horti_count": 17,
        "selected_raw_frame_count": 48000,
        "audited_selected_count": audited_selected_count,
        "full_frame_quality_policy": {
            "scope": "all 48 selected real observations in every candidate pair",
            "minimum_mean_luma": MIN_MEAN_LUMA,
            "maximum_mean_luma": MAX_MEAN_LUMA,
            "maximum_black_fraction": MAX_BLACK_FRACTION,
            "maximum_white_fraction": MAX_WHITE_FRACTION,
            "rejected_source_count": len(quality_rejections),
        },
        "full_frame_quality_rejections": quality_rejections,
        "globally_unique_archive_member_count": len(raw_keys),
        "globally_unique_relative_key_count": len(relative_keys),
        "globally_unique_byte_sha256_count": len(raw_hashes),
        "globally_unique_decoded_pixel_sha256_count": len(decoded_hashes),
        "globally_unique_source_video_ordinal_count": len(ordinals),
        "semantic_policy": semantic_policy,
        "pre_repair_semantic_audit": deepcopy(base["candidate_audit"]["pre_repair_semantic_audit"]),
        "input_artifacts": {
            "fixed_region_capacity": exact_artifact(args.fixed_capacity),
            "inrae_capacity": exact_artifact(args.inrae_capacity),
            "inrae_selected_frame_ingest": exact_artifact(args.inrae_ingest),
            "commons_capacity": exact_artifact(args.commons_capacity),
            "commons_lossless_frame_ingest": exact_artifact(args.commons_ingest),
            "lima_capacity": exact_artifact(args.lima_capacity),
            "lima_lossless_frame_ingest": exact_artifact(args.lima_ingest),
            "germpred_capacity": exact_artifact(args.germpred_capacity),
            "germpred_selected_frame_ingest": exact_artifact(args.germpred_ingest),
            **(
                {"excluded_source_ids": exact_artifact(args.exclude_source_ids)}
                if args.exclude_source_ids
                else {}
            ),
        },
        "excluded_source_ids": sorted(excluded_source_ids),
        "historical_exclusions_absent_from_rebuilt_capacity": sorted(inactive_exclusions),
        "selected_construction_method_counts": dict(
            sorted(Counter(source["construction_method"] for source in sources).items())
        ),
        "selected_results": selected_results,
    }
    write_json(semantic_path, semantic_audit)

    pre_identity_path = config_root / "pre_repair_identity_continuity_audit.json"
    if (
        legacy_pre_identity.get("sample_count") != 1000
        or legacy_pre_identity.get("endpoint_count") != 2000
        or legacy_pre_identity.get("fail_count") != 224
    ):
        raise ValueError("legacy pre-repair identity audit summary drifted")
    pre_identity_audit = {
        "schema": "task37-full-pot-plant-identity-audit/2",
        "status": "FAIL",
        "sample_count": 1000,
        "endpoint_count": 2000,
        "pass_count": legacy_pre_identity["pass_count"],
        "fail_count": legacy_pre_identity["fail_count"],
        "legacy_source_audit": exact_artifact(args.pre_identity_audit),
        "results": legacy_pre_identity["results"],
    }
    write_json(pre_identity_path, pre_identity_audit)
    pre_identity_record = artifact_record(
        pre_identity_path, schema="task37-full-pot-plant-identity-audit/2"
    )
    pre_identity_record.update({"sample_count": 1000, "endpoint_count": 2000, "fail_count": 224})

    identity_path = config_root / "continuity_repair_audit.json"
    identity_audit = {
        "schema": "task37-semantic-continuity-repair-candidate-audit/3",
        "status": "PASS",
        "original_inventory_sha256": sha256_path(args.base_inventory),
        "original_selected_count": 1000,
        "original_continuity_fail_count": 224,
        "original_continuity_audit": deepcopy(pre_identity_record),
        "selected_count": 1000,
        "selected_continuity_pass_count": 1000,
        "selected_raw_frame_count": 48000,
        "selection_composition": {
            "retained_horti": len(horti),
            "strict_hoyer_aberystwyth": len(fixed_sources),
            "strict_inrae": len(inrae),
            "strict_commons": len(commons),
            "strict_lima_bean": len(lima),
            "strict_germpred_pearl_millet": len(germpred),
        },
        "failure_policy": (
            "exclude every mature-Input, insufficient-growth, static, synthetic, interpolated, "
            "frame-reusing, pot-added, pot-removed, pot-moved, or visible-Input-region-missing pair"
        ),
        "input_artifacts": semantic_audit["input_artifacts"],
    }
    write_json(identity_path, identity_audit)

    continuity_path = config_root / "pot_slot_continuity_audit.json"
    continuity_audit = {
        "schema": "task37-selected-pot-slot-continuity-audit/2",
        "status": "PASS",
        "sample_count": 1000,
        "endpoint_count": 2000,
        "pass_count": 1000,
        "samples": [
            {
                "index": source["index"],
                "source_id": source["source_id"],
                "input_endpoint": {
                    key: source["input_frames"][-1][key]
                    for key in ("relative_key", "version_id", "bytes", "sha256")
                },
                "target_endpoint": {
                    key: source["target_frames"][-1][key]
                    for key in ("relative_key", "version_id", "bytes", "sha256")
                },
                "continuity_quality": source["continuity_quality"],
            }
            for source in sources
        ],
    }
    write_json(continuity_path, continuity_audit)

    semantic_record = artifact_record(
        semantic_path, schema="task37-semantic-growth-repair-candidate-audit/1"
    )
    semantic_record.update(
        {
            "candidate_count": candidate_count,
            "strict_pass_count": strict_pass_count,
            "selected_count": 1000,
            "selected_nonhorti_count": 983,
            "selected_horti_count": 17,
            "selected_raw_frame_count": 48000,
            "audited_selected_count": audited_selected_count,
            "pre_repair_semantic_audit": deepcopy(
                base["candidate_audit"]["pre_repair_semantic_audit"]
            ),
        }
    )
    identity_record = artifact_record(
        identity_path, schema="task37-semantic-continuity-repair-candidate-audit/3"
    )
    identity_record.update(
        {
            "original_selected_count": 1000,
            "selected_count": 1000,
            "original_continuity_audit": deepcopy(pre_identity_record),
        }
    )
    continuity_record = artifact_record(
        continuity_path, schema="task37-selected-pot-slot-continuity-audit/2"
    )
    continuity_record.update({"sample_count": 1000, "endpoint_count": 2000, "pass_count": 1000})

    releases = (
        [deepcopy(item) for item in base["source_releases"]]
        + commons_releases
        + lima_releases
        + germpred_releases
    )
    source_catalog = (
        load(args.source_catalog_object) if args.source_catalog_object else deepcopy(base["source_catalog"])
    )
    dataset_card = (
        load(args.dataset_card_object) if args.dataset_card_object else deepcopy(base["dataset_card"])
    )
    historical = deepcopy(base.get("historical_records", []))
    for record in (base.get("source_catalog"), base.get("dataset_card")):
        if isinstance(record, dict) and record not in historical:
            historical.append(deepcopy(record))
    continuity_policy = {
        "schema": CONTINUITY_SCHEMA,
        "endpoint_pair": "final Input capture to final Target capture",
        "scope": "all 1,000 selected samples",
        "selection": (
            "fixed plant/pot identity evidence for tray sources, single-versioned-video "
            "observation continuity for Commons sources, and stable per-seed annotation "
            "identity within one fixed GermPred petri-dish sequence"
        ),
        "profile_match_radius": PROFILE_MATCH_RADIUS,
        "profile_anchor_method": PROFILE_ANCHOR_METHOD,
        "minimum_input_green_hits": MIN_INPUT_GREEN_HITS,
        "minimum_target_green_hits": MIN_TARGET_GREEN_HITS,
        "minimum_target_green_retention": MIN_TARGET_GREEN_RETENTION,
        "fixed_crown_search_radius_x": FIXED_CROWN_SEARCH_RADIUS_X,
        "fixed_crown_search_radius_y": FIXED_CROWN_SEARCH_RADIUS_Y,
        "fixed_crown_radius": FIXED_CROWN_RADIUS,
        "minimum_fixed_crown_input_green_hits": MIN_FIXED_CROWN_INPUT_GREEN_HITS,
        "minimum_fixed_crown_target_green_hits": MIN_FIXED_CROWN_TARGET_GREEN_HITS,
    }
    inventory = {
        "schema_version": task_pipeline.INVENTORY_SCHEMA,
        "status": "frozen",
        "task": {"id": "Task_37", "name": "crop_growth_intervention"},
        "raw_prefix": RAW_PREFIX,
        "frame_policy": task_pipeline.SOURCE_FRAME_POLICY,
        "expected_count": 1000,
        "target_count": 1000,
        "selected_raw_frame_count": 48000,
        "candidate_count": candidate_count,
        "selection_policy": (
            "Freeze exactly 1,000 strict frame-disjoint real pairs: early Input, visibly larger "
            "Target, at least two days, exact fixed-camera crop, and zero missing, added, removed, "
            "or moved occupied plant/pot regions."
        ),
        "semantic_policy": semantic_policy,
        "continuity_policy": continuity_policy,
        "candidate_audit": semantic_record,
        "identity_repair_audit": identity_record,
        "continuity_audit": continuity_record,
        "source_catalog": source_catalog,
        "dataset_card": dataset_card,
        "historical_records": historical,
        "release_counts": dict(sorted(Counter(source["release_id"] for source in sources).items())),
        "split_counts": dict(sorted(Counter(source["split"] for source in sources).items())),
        "regime_type_counts": dict(
            sorted(Counter(source["regime"]["type"] for source in sources).items())
        ),
        "source_releases": releases,
        "sources": sources,
    }
    inventory_path = config_root / "sources.json"
    write_json(inventory_path, inventory)
    loaded = task_pipeline._load_inventory(inventory_path)
    print(
        json.dumps(
            {
                "status": "PASS",
                "sample_count": len(loaded["sources"]),
                "selected_raw_frame_count": len(raw_keys),
                "release_counts": inventory["release_counts"],
                "split_counts": inventory["split_counts"],
                "candidate_count": candidate_count,
                "strict_pass_count": strict_pass_count,
                "inventory_bytes": inventory_path.stat().st_size,
                "inventory_sha256": sha256_path(inventory_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

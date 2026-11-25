"""Frozen Task 502 TartanAir configuration and source-contract validation."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

TASK_ID = "Task_502"
TASK_NAME = "tartanair_depth_heatmap_overlay_editing"
SOURCE_DATASET = "TartanAir v1"
SAMPLE_PREFIX = f"{TASK_ID}_{TASK_NAME}_"
FULL_SHA256 = re.compile(r"^[0-9a-f]{64}$")
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
EXPECTED_RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_502_tartanair_depth_heatmap_overlay_editing_data-pipeline/"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {
        "pipeline_version",
        "source_manifest_file",
        "source_manifest_sha256",
        "source_index_file",
        "source_index_sha256",
        "quality_screen_file",
        "quality_screen_sha256",
        "source_split",
        "fps",
        "frames_per_sample",
        "window_stride_frames",
        "expected_archive_pairs",
        "expected_trajectories",
        "expected_source_frames",
        "expected_source_candidate_count",
        "expected_candidate_count",
        "depth_unit",
        "valid_depth_min_m",
        "valid_depth_max_m",
        "palette_stops_m",
        "palette_colors_rgb",
        "overlay_opacity",
        "invalid_depth_behavior",
        "video_codec",
        "pixel_format",
        "crf",
        "preset",
        "threads",
        "prompt",
    }
    if set(config) != required:
        missing = sorted(required - set(config))
        extra = sorted(set(config) - required)
        raise ValueError(f"config keys differ; missing={missing}, extra={extra}")
    if config["pipeline_version"] != "0.2.2":
        raise ValueError("Task 502 TartanAir pipeline version must be 0.2.2")
    if (
        config["source_manifest_file"],
        config["source_index_file"],
        config["quality_screen_file"],
        config["source_split"],
        config["fps"],
        config["frames_per_sample"],
        config["window_stride_frames"],
        config["expected_archive_pairs"],
        config["expected_trajectories"],
        config["expected_source_frames"],
        config["expected_source_candidate_count"],
        config["depth_unit"],
    ) != (
        "source_archives.json",
        "source_index.json",
        "quality_screen_summary.json",
        "tartanair-v1-easy-hard-left",
        10,
        120,
        60,
        36,
        369,
        306637,
        4565,
        "metre",
    ):
        raise ValueError("Task 502 TartanAir population contract is frozen")
    for field in (
        "source_manifest_sha256",
        "source_index_sha256",
        "quality_screen_sha256",
    ):
        if not isinstance(config[field], str) or not FULL_SHA256.fullmatch(
            config[field]
        ):
            raise ValueError(f"config.{field} must be a lowercase SHA-256")
    if (
        not isinstance(config["expected_candidate_count"], int)
        or isinstance(config["expected_candidate_count"], bool)
        or not 0 < config["expected_candidate_count"] < 4565
    ):
        raise ValueError("Task 502 retained candidate count is malformed")
    for field in (
        "valid_depth_min_m",
        "valid_depth_max_m",
        "overlay_opacity",
    ):
        if isinstance(config[field], bool) or float(config[field]) <= 0:
            raise ValueError(f"config.{field} must be positive")
    if not 0 < config["overlay_opacity"] < 1:
        raise ValueError("overlay opacity must be inside (0, 1)")
    stops = config["palette_stops_m"]
    colors = config["palette_colors_rgb"]
    if (
        not isinstance(stops, list)
        or not isinstance(colors, list)
        or len(stops) != len(colors)
        or len(stops) < 2
        or stops != sorted(stops)
        or len(set(stops)) != len(stops)
    ):
        raise ValueError("palette stops/colors are malformed")
    if (
        stops[0] != config["valid_depth_min_m"]
        or stops[-1] != config["valid_depth_max_m"]
        or colors[0] != [255, 0, 0]
        or colors[-1] != [0, 0, 255]
    ):
        raise ValueError("Task 502 palette must be fixed near-red/far-blue")
    if any(
        not isinstance(color, list)
        or len(color) != 3
        or any(
            not isinstance(channel, int)
            or isinstance(channel, bool)
            or not 0 <= channel <= 255
            for channel in color
        )
        for color in colors
    ):
        raise ValueError("palette colors must be RGB uint8 triples")
    if config["invalid_depth_behavior"] != "preserve-rgb":
        raise ValueError("invalid TartanAir depth must preserve the RGB frame")
    if (
        config["video_codec"],
        config["pixel_format"],
        config["crf"],
        config["preset"],
        config["threads"],
    ) != ("libx264", "yuv420p", 12, "medium", 1):
        raise ValueError("Task 502 codec contract is frozen")
    if not isinstance(config["prompt"], str) or not config["prompt"].strip():
        raise ValueError("Task 502 prompt must be non-empty")
    if config["prompt"] != config["prompt"].strip():
        raise ValueError("Task 502 prompt must not contain outer whitespace")
    return config


def load_quality_screen(
    config: dict[str, Any],
    config_path: str | Path,
) -> dict[str, Any]:
    """Load the exhaustive preflight and validate its exact exclusion decision."""
    path = Path(config_path).parent / config["quality_screen_file"]
    if _sha256(path) != config["quality_screen_sha256"]:
        raise ValueError("quality screen summary SHA-256 differs")
    screen = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema",
        "status",
        "purpose",
        "pipeline_commit",
        "pipeline_version",
        "raw_manifest_sha256",
        "source_candidate_count",
        "measured_sample_count",
        "screen_error_count",
        "retained_sample_count",
        "excluded_sample_count",
        "thresholds",
        "metric_distribution",
        "excluded",
        "pair_reports",
        "completed_at",
    }
    if set(screen) != required:
        raise ValueError("quality screen summary fields differ")
    if (
        screen["schema"],
        screen["status"],
        screen["purpose"],
        screen["pipeline_commit"],
        screen["pipeline_version"],
        screen["raw_manifest_sha256"],
    ) != (
        "task502-quality-screen-summary/1",
        "PASS",
        "engineering-preflight-no-publication",
        "2e52302bba8e8dadbf53f08741a8cf215f243941",
        "0.2.1",
        "c7620e1f39392b87dd0d1fdfb74aef1cfb56090c400771b986b9b0694854cb3a",
    ):
        raise ValueError("quality screen identity differs")
    excluded_count = (
        config["expected_source_candidate_count"]
        - config["expected_candidate_count"]
    )
    if (
        screen["source_candidate_count"],
        screen["measured_sample_count"],
        screen["screen_error_count"],
        screen["retained_sample_count"],
        screen["excluded_sample_count"],
    ) != (
        config["expected_source_candidate_count"],
        config["expected_source_candidate_count"],
        0,
        config["expected_candidate_count"],
        excluded_count,
    ):
        raise ValueError("quality screen census differs")
    expected_thresholds = {
        "input_source_mae_max": 8.0,
        "target_expected_mae_max": 12.0,
        "target_expected_mae_mean": 8.0,
        "invalid_target_input_mae_max": 10.0,
        "valid_target_input_mae_min": 4.0,
    }
    if screen["thresholds"] != expected_thresholds:
        raise ValueError("quality screen thresholds differ")
    exclusions = screen["excluded"]
    if not isinstance(exclusions, list) or len(exclusions) != excluded_count:
        raise ValueError("quality screen exclusion count differs")
    allowed_reasons = {
        "input_source_mae_max>8",
        "target_expected_mae_max>12",
        "target_expected_mae_mean>8",
        "invalid_target_input_mae_max>10",
        "valid_target_input_mae_min<4",
    }
    observed_indices: list[int] = []
    for row in exclusions:
        if set(row) != {
            "index",
            "sample_id",
            "source_id",
            "reasons",
            "media_audit",
            "depth_content",
        }:
            raise ValueError("quality screen exclusion fields differ")
        index = row["index"]
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < config["expected_source_candidate_count"]
            or row["sample_id"] != f"{SAMPLE_PREFIX}{index:09d}"
            or not isinstance(row["source_id"], str)
            or not row["source_id"]
            or not isinstance(row["reasons"], list)
            or not row["reasons"]
            or len(row["reasons"]) != len(set(row["reasons"]))
            or not set(row["reasons"]).issubset(allowed_reasons)
            or not isinstance(row["media_audit"], dict)
            or not isinstance(row["depth_content"], dict)
        ):
            raise ValueError("quality screen exclusion is malformed")
        metrics = row["media_audit"]
        observed_reasons = []
        if metrics.get("input_source_mae_max", float("-inf")) > 8.0:
            observed_reasons.append("input_source_mae_max>8")
        if metrics.get("target_expected_mae_max", float("-inf")) > 12.0:
            observed_reasons.append("target_expected_mae_max>12")
        if metrics.get("target_expected_mae_mean", float("-inf")) > 8.0:
            observed_reasons.append("target_expected_mae_mean>8")
        if metrics.get("invalid_target_input_mae_max", float("-inf")) > 10.0:
            observed_reasons.append("invalid_target_input_mae_max>10")
        if metrics.get("valid_target_input_mae_min", float("inf")) < 4.0:
            observed_reasons.append("valid_target_input_mae_min<4")
        if row["reasons"] != observed_reasons:
            raise ValueError("quality screen exclusion reasons differ from metrics")
        observed_indices.append(index)
    if observed_indices != sorted(set(observed_indices)):
        raise ValueError("quality screen exclusions must be unique and sorted")
    pair_reports = screen["pair_reports"]
    if (
        not isinstance(pair_reports, list)
        or [row.get("ordinal") for row in pair_reports] != list(range(36))
        or sum(row.get("candidate_count", -1) for row in pair_reports)
        != config["expected_source_candidate_count"]
        or sum(row.get("measured_count", -1) for row in pair_reports)
        != config["expected_source_candidate_count"]
        or any(row.get("error_count") != 0 for row in pair_reports)
        or any(
            not isinstance(row.get("sha256"), str)
            or not FULL_SHA256.fullmatch(row["sha256"])
            for row in pair_reports
        )
    ):
        raise ValueError("quality screen pair-report coverage differs")
    return screen


def load_source_manifest(
    config: dict[str, Any],
    config_path: str | Path,
) -> dict[str, Any]:
    path = Path(config_path).parent / config["source_manifest_file"]
    if _sha256(path) != config["source_manifest_sha256"]:
        raise ValueError("source archive manifest SHA-256 differs")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema",
        "dataset",
        "dataset_version",
        "provider",
        "license",
        "origin_repository",
        "origin_revision",
        "origin_base_url",
        "raw_s3_prefix",
        "archive_pairs",
    }
    if set(manifest) != required:
        raise ValueError("source archive manifest fields differ")
    if (
        manifest["schema"],
        manifest["dataset"],
        manifest["dataset_version"],
        manifest["provider"],
        manifest["license"],
        manifest["origin_repository"],
        manifest["raw_s3_prefix"],
    ) != (
        "task502-tartanair-origin-manifest/1",
        "TartanAir",
        "v1",
        "CMU AirLab",
        "CC-BY-4.0",
        "theairlabcmu/tartanair",
        EXPECTED_RAW_PREFIX,
    ):
        raise ValueError("source archive manifest identity differs")
    if not FULL_COMMIT.fullmatch(manifest["origin_revision"]):
        raise ValueError("origin_revision must be a full commit")
    expected_base = (
        "https://huggingface.co/datasets/theairlabcmu/tartanair/resolve/"
        f"{manifest['origin_revision']}/"
    )
    if manifest["origin_base_url"] != expected_base:
        raise ValueError("origin_base_url is not revision-pinned")
    pairs = manifest["archive_pairs"]
    if not isinstance(pairs, list) or len(pairs) != config["expected_archive_pairs"]:
        raise ValueError("source archive pair count differs")
    observed_order: list[tuple[str, str]] = []
    paths: set[str] = set()
    for pair in pairs:
        if set(pair) != {"environment", "difficulty", "image", "depth"}:
            raise ValueError("source archive pair fields differ")
        key = (pair["environment"], pair["difficulty"])
        observed_order.append(key)
        if (
            not isinstance(pair["environment"], str)
            or re.fullmatch(r"[a-z0-9_]+", pair["environment"]) is None
            or pair["difficulty"] not in {"Easy", "Hard"}
        ):
            raise ValueError("TartanAir difficulty must be Easy or Hard")
        for role, filename in (
            ("image", "image_left.zip"),
            ("depth", "depth_left.zip"),
        ):
            record = pair[role]
            if set(record) != {"path", "bytes", "sha256"}:
                raise ValueError("source archive record fields differ")
            expected_path = f"{pair['environment']}/{pair['difficulty']}/{filename}"
            if record["path"] != expected_path or record["path"] in paths:
                raise ValueError("source archive path differs or is duplicated")
            paths.add(record["path"])
            if (
                not isinstance(record["bytes"], int)
                or record["bytes"] <= 0
                or not isinstance(record["sha256"], str)
                or not FULL_SHA256.fullmatch(record["sha256"])
            ):
                raise ValueError("source archive identity is incomplete")
    if observed_order != sorted(observed_order) or len(set(observed_order)) != len(
        observed_order
    ):
        raise ValueError("source archive pairs must be unique and sorted")
    return manifest


def load_source_index(
    config: dict[str, Any],
    config_path: str | Path,
    source_manifest: dict[str, Any],
) -> dict[str, Any]:
    path = Path(config_path).parent / config["source_index_file"]
    if _sha256(path) != config["source_index_sha256"]:
        raise ValueError("source index SHA-256 differs")
    index = json.loads(path.read_text(encoding="utf-8"))
    if set(index) != {
        "schema",
        "frames_per_sample",
        "stride_frames",
        "trajectories",
        "origin_revision",
    }:
        raise ValueError("source index fields differ")
    if (
        index["schema"],
        index["frames_per_sample"],
        index["stride_frames"],
        index["origin_revision"],
    ) != (
        "task502-tartanair-source-index/1",
        config["frames_per_sample"],
        config["window_stride_frames"],
        source_manifest["origin_revision"],
    ):
        raise ValueError("source index identity differs")
    required = {
        "environment",
        "difficulty",
        "trajectory",
        "first_frame",
        "last_frame",
        "frame_count",
        "frame_id_sha256",
        "candidate_count",
    }
    rows = index["trajectories"]
    if not isinstance(rows, list):
        raise TypeError("source index trajectories must be a list")
    order: list[tuple[str, str, str]] = []
    for row in rows:
        if set(row) != required:
            raise ValueError("source trajectory index fields differ")
        order.append((row["environment"], row["difficulty"], row["trajectory"]))
        if (
            row["difficulty"] not in {"Easy", "Hard"}
            or re.fullmatch(r"P\d{3}", row["trajectory"]) is None
            or not all(
                isinstance(row[field], int) and not isinstance(row[field], bool)
                for field in (
                    "first_frame",
                    "last_frame",
                    "frame_count",
                    "candidate_count",
                )
            )
            or row["first_frame"] < 0
            or row["frame_count"] != row["last_frame"] - row["first_frame"] + 1
            or row["candidate_count"]
            != max(
                0,
                (row["frame_count"] - config["frames_per_sample"])
                // config["window_stride_frames"]
                + 1,
            )
            or not FULL_SHA256.fullmatch(row["frame_id_sha256"])
        ):
            raise ValueError("source trajectory index values differ")
    if order != sorted(order) or len(set(order)) != len(order):
        raise ValueError("source trajectory index must be unique and sorted")
    if (
        len(rows),
        sum(row["frame_count"] for row in rows),
        sum(row["candidate_count"] for row in rows),
    ) != (
        config["expected_trajectories"],
        config["expected_source_frames"],
        config["expected_source_candidate_count"],
    ):
        raise ValueError("source trajectory totals differ")
    pair_keys = {
        (pair["environment"], pair["difficulty"])
        for pair in source_manifest["archive_pairs"]
    }
    if {(row["environment"], row["difficulty"]) for row in rows} != pair_keys:
        raise ValueError("source index/archive pair coverage differs")
    return index

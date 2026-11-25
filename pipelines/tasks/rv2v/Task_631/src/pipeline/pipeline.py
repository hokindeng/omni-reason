"""Deterministic AV2 seven-camera-history plus map Reference to future BEV."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import cv2
from pyarrow import feather

from core.base import (
    TaskSample,
    compute_sample_fingerprint,
    reference_asset,
    validate_sample,
    video_metadata,
    write_sample,
)
from src.pipeline.geometry import (
    BEV_SIZE,
    CATEGORY_RGB_HEX,
    METERS_PER_PIXEL,
    ORIGIN_PIXEL,
    load_map,
    render_future_frame,
    render_map_reference,
)
from src.pipeline.mosaic import CAMERAS, MOSAIC_HEIGHT, MOSAIC_WIDTH, render_mosaic

TASK_ID = "Task_631"
TASK_NAME = "av2_multiview_rgb_and_map_to_future_3d_scene_evolution"
PIPELINE_VERSION = "0.2.0"
FPS = 10
PAST_FRAMES = 50
FUTURE_FRAMES = 20
TOTAL_FRAMES = PAST_FRAMES + FUTURE_FRAMES
EXPECTED_CANDIDATES = 1697
CATEGORY_LEGEND = "; ".join(f"{key}={value}" for key, value in CATEGORY_RGB_HEX.items())
PROMPT = (
    "Predict the immediately following two seconds of scene evolution as a 10 FPS dynamic "
    "bird's-eye-view video. Input contains the preceding five seconds from all seven synchronized "
    "AV2 ring cameras. Reference provides the static t=0 BEV map in the exact Target coordinate "
    "frame: +x is upward, +y is leftward, and the white anchor is the final-Input ego pose. "
    "Preserve the Reference map exactly and predict the future cyan ego footprint plus every "
    "future actor footprint, heading, and causal in-Target trail. Do not copy dynamic objects from "
    "Reference because Reference contains none; do not infer, add, remove, or relabel map elements "
    "or actors. Target is 512 by 512 at 0.25 metres per pixel and spans approximately 96 metres "
    "forward, 32 metres backward, and 64 metres to each side. Actor colours use this exact "
    "category-to-RGB legend: "
    + CATEGORY_LEGEND
    + "."
)


def table_rows(path: Path) -> list[dict]:
    return feather.read_table(path).to_pylist()


def _flatten_camera_windows(windows: list[dict]) -> dict[int, int]:
    ordered = sorted(windows, key=lambda item: int(item["frames"][0][1]))
    frames = [(int(image), int(annotation)) for window in ordered for image, annotation in window["frames"]]
    if len(frames) != len(windows) * 20:
        raise ValueError("Task 628 source window is not exactly 20 frames")
    result = {annotation: image for image, annotation in frames}
    if len(result) != len(frames):
        raise ValueError("Task 628 source camera timeline contains duplicate annotations")
    return result


def candidate_windows(raw_root: Path, inventory: Path, map_root: Path | None = None) -> list[dict]:
    with gzip.open(inventory, "rt", encoding="utf-8") as source:
        manifest = json.load(source)
    if manifest.get("schema") != "task628-full-av2-candidate-inventory/1":
        raise ValueError("unsupported Task 628 candidate inventory")
    if int(manifest.get("candidate_count", -1)) != 41810:
        raise ValueError("Task 628 candidate census differs from the sealed inventory")

    split_order = {"train": 0, "val": 1}
    candidates: list[dict] = []
    for entry in sorted(manifest["logs"], key=lambda item: (split_order[item["split"]], item["log"])):
        by_camera: dict[str, list[dict]] = defaultdict(list)
        for window in entry["windows"]:
            by_camera[str(window["camera"])].append(window)
        if set(by_camera) != set(CAMERAS):
            raise ValueError(f"incomplete seven-camera inventory for {entry['log']}")
        flattened = {
            camera: _flatten_camera_windows(by_camera[camera])
            for camera in CAMERAS
        }
        common_timeline = sorted(set.intersection(*(set(flattened[camera]) for camera in CAMERAS)))
        runs: list[list[int]] = []
        run_start = 0
        for boundary in range(1, len(common_timeline) + 1):
            if (
                boundary == len(common_timeline)
                or common_timeline[boundary] - common_timeline[boundary - 1] > 150_000_000
            ):
                runs.append(common_timeline[run_start:boundary])
                run_start = boundary
        for run in runs:
            for start in range(0, len(run) - TOTAL_FRAMES + 1, TOTAL_FRAMES):
                timeline = run[start : start + TOTAL_FRAMES]
                if any(right <= left for left, right in pairwise(timeline)):
                    raise ValueError("shared annotation timeline is not strictly increasing")
                log_dir = raw_root / entry["split"] / entry["log"]
                resolved_map_root = map_root or raw_root
                past_by_camera = {}
                for camera in CAMERAS:
                    past_by_camera[camera] = [
                        (
                            log_dir / "sensors" / "cameras" / camera / f"{flattened[camera][timestamp]}.jpg",
                            flattened[camera][timestamp],
                            timestamp,
                        )
                        for timestamp in timeline[:PAST_FRAMES]
                    ]
                candidates.append(
                    {
                        "split": entry["split"],
                        "log": entry["log"],
                        "log_dir": log_dir,
                        "map_dir": resolved_map_root / entry["split"] / entry["log"] / "map",
                        "past_by_camera": past_by_camera,
                        "future_timestamps_ns": timeline[PAST_FRAMES:],
                        "reference_timestamp_ns": timeline[PAST_FRAMES - 1],
                    }
                )
    if len(candidates) != EXPECTED_CANDIDATES:
        raise ValueError(f"derived Task 631 census differs: {len(candidates)}")
    return candidates


def start_encoder(path: Path, width: int, height: int) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _finish_encoder(encoder: subprocess.Popen) -> None:
    if encoder.stdin is None or encoder.stderr is None:
        raise RuntimeError("ffmpeg pipe was not created")
    encoder.stdin.close()
    error = encoder.stderr.read().decode(errors="replace")
    if encoder.wait() != 0:
        raise RuntimeError(f"ffmpeg encoding failed: {error}")


def _validate_relationship(directory: Path) -> None:
    input_media = video_metadata(directory / "input_video.mp4")
    target_media = video_metadata(directory / "target_video.mp4")
    if (
        int(input_media["width"]),
        int(input_media["height"]),
        int(input_media["num_frames"]),
    ) != (MOSAIC_WIDTH, MOSAIC_HEIGHT, PAST_FRAMES):
        raise ValueError("Task 631 Input must be 1920x1080 with 50 frames")
    if (
        int(target_media["width"]),
        int(target_media["height"]),
        int(target_media["num_frames"]),
    ) != (BEV_SIZE, BEV_SIZE, FUTURE_FRAMES):
        raise ValueError("Task 631 Target must be 512x512 with 20 frames")
    if any(abs(float(item["fps"]) - FPS) > 0.01 for item in (input_media, target_media)):
        raise ValueError("Task 631 Input and Target must be 10 FPS")


def encode_candidate(
    candidate: dict,
    output: Path,
    sample_id: str,
    commit: str,
    raw_uri: str,
) -> dict:
    sample_dir = output / sample_id
    if sample_dir.exists():
        validate_sample(sample_dir, commit)
        _validate_relationship(sample_dir)
        return {"sample_id": sample_id, "skipped": True}

    log_dir = candidate["log_dir"]
    annotations_by_ts: dict[int, list[dict]] = defaultdict(list)
    for row in table_rows(log_dir / "annotations.feather"):
        annotations_by_ts[int(row["timestamp_ns"])].append(row)
    poses = {
        int(row["timestamp_ns"]): row
        for row in table_rows(log_dir / "city_SE3_egovehicle.feather")
    }
    reference_timestamp = int(candidate["reference_timestamp_ns"])
    if reference_timestamp not in poses:
        raise ValueError("missing t=0 ego pose")
    for timestamp in candidate["future_timestamps_ns"]:
        if timestamp not in poses or timestamp not in annotations_by_ts:
            raise ValueError(f"missing future pose or annotation timestamp: {timestamp}")

    static_map = load_map(candidate["map_dir"])
    reference_frame = render_map_reference(static_map, poses[reference_timestamp])
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{sample_id}-media-", dir=output) as temporary:
        temporary_dir = Path(temporary)
        input_path = temporary_dir / "input_video.mp4"
        target_path = temporary_dir / "target_video.mp4"
        reference_path = temporary_dir / "t0_static_map.png"
        if not cv2.imwrite(str(reference_path), reference_frame):
            raise ValueError("failed to encode static map Reference")
        input_encoder = start_encoder(input_path, MOSAIC_WIDTH, MOSAIC_HEIGHT)
        target_encoder = start_encoder(target_path, BEV_SIZE, BEV_SIZE)
        visible_counts: list[int] = []
        trails: dict[str, list] = {}
        try:
            for frame_index in range(PAST_FRAMES):
                images = {
                    camera: candidate["past_by_camera"][camera][frame_index][0]
                    for camera in CAMERAS
                }
                mosaic = render_mosaic(images)
                if input_encoder.stdin is None:
                    raise RuntimeError("Input ffmpeg pipe was not created")
                input_encoder.stdin.write(mosaic.tobytes())
            for timestamp in candidate["future_timestamps_ns"]:
                target, count = render_future_frame(
                    reference_frame,
                    poses[timestamp],
                    annotations_by_ts[timestamp],
                    poses[reference_timestamp],
                    trails,
                )
                visible_counts.append(count)
                if target_encoder.stdin is None:
                    raise RuntimeError("Target ffmpeg pipe was not created")
                target_encoder.stdin.write(target.tobytes())
        finally:
            _finish_encoder(input_encoder)
            _finish_encoder(target_encoder)

        media_facts = {"input": video_metadata(input_path), "target": video_metadata(target_path)}
        source_id = (
            f"{candidate['log']}/seven-ring-cameras/"
            f"past-{candidate['past_by_camera'][CAMERAS[0]][0][2]}-{reference_timestamp}/"
            f"future-{candidate['future_timestamps_ns'][0]}-{candidate['future_timestamps_ns'][-1]}"
        )
        source = {
            "dataset": "Argoverse 2 Sensor Dataset",
            "split": candidate["split"],
            "sample_id": source_id,
            "uri": raw_uri,
        }
        optional = {
            "cameras": list(CAMERAS),
            "mosaic_layout": "three-front-top-four-perimeter-bottom",
            "mosaic_resolution": [MOSAIC_WIDTH, MOSAIC_HEIGHT],
            "past_image_timestamps_ns_by_camera": {
                camera: [item[1] for item in candidate["past_by_camera"][camera]]
                for camera in CAMERAS
            },
            "past_annotation_timestamps_ns": [
                item[2] for item in candidate["past_by_camera"][CAMERAS[0]]
            ],
            "future_annotation_timestamps_ns": candidate["future_timestamps_ns"],
            "prediction_reference_timestamp_ns": reference_timestamp,
            "reference_semantics": "t0-static-map-only-no-dynamic-actors",
            "reference_frame": "final-past-ego-fixed",
            "bev_size_px": BEV_SIZE,
            "meters_per_pixel": METERS_PER_PIXEL,
            "bev_origin_pixel_xy": list(ORIGIN_PIXEL),
            "bev_extent_metres": {"forward": 96, "backward": 32, "left": 64, "right": 64},
            "category_rgb": CATEGORY_RGB_HEX,
            "visible_future_actors_per_frame": visible_counts,
        }
        media = {
            role: {"file": f"{role}_video.mp4", **media_facts[role]}
            for role in ("input", "target")
        }
        metadata = {
            "schema_version": "1.0",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
            "source": source,
            "media": media,
            "reference": {"directory": "reference", "assets": [reference_asset(reference_path)]},
            "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        destination, skipped = write_sample(
            TaskSample(sample_id, input_path, target_path, reference_path, PROMPT, metadata),
            output,
        )
    _validate_relationship(destination)
    return {
        "sample_id": sample_id,
        "skipped": skipped,
        "visible_future_actors": sum(visible_counts),
    }

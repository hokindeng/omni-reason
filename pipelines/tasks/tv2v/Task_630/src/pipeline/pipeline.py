"""Deterministic AV2 RGB-to-dynamic-LiDAR geometry pipeline."""

from __future__ import annotations

from collections import defaultdict
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
import pyarrow.feather as feather

from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline.geometry import DYNAMIC_CATEGORIES, draw_legend_hud, render_lidar_geometry

TASK_ID = "Task_630"
TASK_NAME = "av2_rgb_to_dynamic_lidar_geometry"
PIPELINE_VERSION = "0.2.0"
WINDOW_FRAMES = 50
FPS = 10
MIN_PROJECTED_POINTS_PER_FRAME = 100
RAW_MANIFEST_VERSION_ID = "INYzcIjHK5mq0rU6eLTJpG6j1rzfUHMj"
PROMPT = (
    "Transform this 5-second, 50-frame driving video into a synchronized sparse 3D geometry "
    "video. For each RGB frame, output a black frame containing only sensor-measured LiDAR dots "
    "that line up with the same visible roads, curbs, buildings, vehicles, and other surfaces. "
    "Follow the legend embedded in the Input HUD: color each dot by camera distance on the same "
    "fixed 1-to-80-meter TURBO scale, from purple/blue nearby through green/yellow to orange/red "
    "far away. Keep ordinary static returns as plain depth-colored dots. For a moving traffic "
    "actor, place a magenta halo around its real depth-colored dots and draw a short cyan arrow "
    "in its measured direction of motion. Preserve all 50 frames, the exact camera viewpoint, "
    "resolution, order, and 10 FPS timing. Keep the output genuinely sparse: never invent dots, "
    "fill gaps or surfaces, interpolate missing measurements, or create a dense depth map."
)
EXPECTED_SAMPLE_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


class CandidateIneligible(ValueError):
    """A candidate lacks enough synchronized visible LiDAR geometry."""


def table_rows(path: Path) -> list[dict]:
    return feather.read_table(path).to_pylist()


def video_metadata(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    observed = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(observed.values()) <= 0:
        raise ValueError(f"invalid media properties: {path}: {observed}")
    return observed


def validate_sample(directory: Path, expected_commit: str) -> None:
    files = {item.name for item in directory.iterdir() if not item.name.startswith(".")}
    if files != EXPECTED_SAMPLE_FILES:
        raise ValueError(f"invalid four-file sample: {directory}: {sorted(files)}")
    if any((directory / name).stat().st_size == 0 for name in EXPECTED_SAMPLE_FILES):
        raise ValueError(f"empty sample file: {directory}")
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("sample prompt differs from the canonical Task 630 prompt")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=directory.name, expected_commit=expected_commit, require_1_2=True)
    observed_media = {}
    for role in ("input", "target"):
        observed = video_metadata(directory / f"{role}_video.mp4")
        observed_media[role] = observed
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(observed[key]) != int(declared[key]):
                raise ValueError(f"{role} {key} mismatch")
        if abs(float(observed["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} fps mismatch")
    if observed_media["input"] != observed_media["target"]:
        raise ValueError("Input and Target media properties differ")
    if observed_media["input"]["num_frames"] != WINDOW_FRAMES or abs(observed_media["input"]["fps"] - FPS) > 0.01:
        raise ValueError("Task 630 formal media must be 50 frames at 10 FPS")


def candidate_windows(raw_root: Path, inventory: Path) -> list[dict]:
    opener = gzip.open if inventory.suffix == ".gz" else open
    with opener(inventory, "rt", encoding="utf-8") as source:
        manifest = json.load(source)
    if manifest.get("schema") not in {
        "task629-av2-5s-candidate-inventory/1",
        "task630-av2-lidar-5s-candidate-inventory/1",
    }:
        raise ValueError("expected a verified AV2 50-frame candidate inventory")
    if manifest.get("window_frames") != WINDOW_FRAMES or manifest.get("fps") != FPS:
        raise ValueError("candidate inventory must describe 50 frames at 10 FPS")
    candidates = []
    for entry in manifest["logs"]:
        log_dir = raw_root / entry["split"] / entry["log"]
        for window in entry["windows"]:
            frames = []
            for image_timestamp, lidar_timestamp in window["frames"]:
                frames.append(
                    {
                        "image": log_dir / "sensors" / "cameras" / window["camera"] / f"{image_timestamp}.jpg",
                        "lidar": log_dir / "sensors" / "lidar" / f"{lidar_timestamp}.feather",
                        "image_timestamp_ns": int(image_timestamp),
                        "lidar_timestamp_ns": int(lidar_timestamp),
                    }
                )
            if len(frames) != WINDOW_FRAMES:
                raise ValueError("incomplete 50-frame candidate")
            candidates.append({"split": entry["split"], "log_dir": log_dir,
                               "camera": window["camera"], "frames": frames})
    if len(candidates) != manifest["candidate_count"]:
        raise ValueError("candidate count differs from inventory")
    return candidates


def start_encoder(path: Path, width: int, height: int) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "1",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _lidar_points(path: Path) -> np.ndarray:
    table = feather.read_table(path, columns=["x", "y", "z"])
    return np.column_stack([table[column].to_numpy(zero_copy_only=False) for column in ("x", "y", "z")])


def encode_window(candidate: dict, output: Path, sample_id: str, commit: str | None, raw_uri: str) -> dict:
    log_dir = candidate["log_dir"]
    camera = candidate["camera"]
    intrinsics = next(row for row in table_rows(log_dir / "calibration/intrinsics.feather")
                      if row["sensor_name"] == camera)
    extrinsics = {row["sensor_name"]: row for row in table_rows(
        log_dir / "calibration/egovehicle_SE3_sensor.feather")}
    camera_pose = extrinsics[camera]
    poses = {int(row["timestamp_ns"]): row for row in table_rows(log_dir / "city_SE3_egovehicle.feather")}
    annotations_by_timestamp: defaultdict[int, list[dict]] = defaultdict(list)
    tracks: defaultdict[str, list[dict]] = defaultdict(list)
    for row in table_rows(log_dir / "annotations.feather"):
        timestamp = int(row["timestamp_ns"])
        annotations_by_timestamp[timestamp].append(row)
        tracks[row["track_uuid"]].append(row)
    for rows in tracks.values():
        rows.sort(key=lambda row: int(row["timestamp_ns"]))

    frames = candidate["frames"]
    first = cv2.imread(str(frames[0]["image"]), cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"unreadable image: {frames[0]['image']}")
    height, width = first.shape[:2]
    if (width, height) != (int(intrinsics["width_px"]), int(intrinsics["height_px"])):
        raise ValueError("image resolution differs from official camera calibration")
    sample_dir = output / sample_id
    if sample_dir.exists():
        if commit:
            validate_sample(sample_dir, commit)
        return {"sample_id": sample_id, "skipped": True}

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{sample_id}-", dir=output) as temporary:
        temporary_dir = Path(temporary) / sample_id
        temporary_dir.mkdir()
        input_path = temporary_dir / "input_video.mp4"
        target_path = temporary_dir / "target_video.mp4"
        input_encoder = start_encoder(input_path, width, height)
        target_encoder = start_encoder(target_path, width, height)
        counts: defaultdict[str, list[int]] = defaultdict(list)
        try:
            for frame in frames:
                image = cv2.imread(str(frame["image"]), cv2.IMREAD_COLOR)
                lidar_timestamp = frame["lidar_timestamp_ns"]
                image_timestamp = frame["image_timestamp_ns"]
                if image is None or image.shape[:2] != (height, width):
                    raise ValueError(f"invalid source image: {frame['image']}")
                if not frame["lidar"].is_file():
                    raise ValueError(f"missing synchronized LiDAR frame: {frame['lidar']}")
                if lidar_timestamp not in poses or image_timestamp not in poses:
                    raise ValueError("candidate frame lacks an official ego pose")
                target, frame_counts = render_lidar_geometry(
                    _lidar_points(frame["lidar"]),
                    annotations_by_timestamp[lidar_timestamp], tracks, poses, lidar_timestamp,
                    poses[image_timestamp], camera_pose, intrinsics, width, height,
                )
                for key, value in frame_counts.items():
                    counts[key].append(value)
                draw_legend_hud(image)
                input_encoder.stdin.write(image.tobytes())
                target_encoder.stdin.write(target.tobytes())
        finally:
            for encoder in (input_encoder, target_encoder):
                encoder.stdin.close()
                error = encoder.stderr.read().decode(errors="replace")
                if encoder.wait() != 0:
                    raise RuntimeError(f"ffmpeg encoding failed: {error}")
        if min(counts["projected_points"], default=0) < MIN_PROJECTED_POINTS_PER_FRAME:
            raise CandidateIneligible(
                f"{sample_id} has fewer than {MIN_PROJECTED_POINTS_PER_FRAME} visible returns in a frame"
            )

        (temporary_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        source = {
            "dataset": "Argoverse 2 Sensor Dataset",
            "split": candidate["split"],
            "sample_id": (
                f"{log_dir.name}/{camera}/"
                f"{frames[0]['lidar_timestamp_ns']}-{frames[-1]['lidar_timestamp_ns']}"
            ),
            "uri": raw_uri,
        }
        optional = {
            "camera": camera,
            "image_timestamps_ns": [frame["image_timestamp_ns"] for frame in frames],
            "lidar_timestamps_ns": [frame["lidar_timestamp_ns"] for frame in frames],
            "window_frames": WINDOW_FRAMES,
            "window_seconds": WINDOW_FRAMES / FPS,
            "depth_color_scale": "opencv-turbo-camera-z-1m-to-80m-v1",
            "input_hud": "target-encoding-legend-v1",
            "dynamic_rule": "official-dynamic-category-causal-center-speed-at-least-0.5mps-v1",
            "dynamic_categories": sorted(DYNAMIC_CATEGORIES),
            "dynamic_point_style": "magenta-halo-depth-center-v1",
            "flow_arrow_style": "cyan-half-second-ground-velocity-v1",
            "raw_manifest_version_id": RAW_MANIFEST_VERSION_ID,
            "projected_points_per_frame": counts["projected_points"],
            "dynamic_points_per_frame": counts["dynamic_points"],
            "dynamic_actors_per_frame": counts["dynamic_actors"],
            "flow_arrows_per_frame": counts["flow_arrows"],
        }
        info = {
            "sample_id": sample_id,
            "source": source,
            "media": {"input": video_metadata(input_path), "target": video_metadata(target_path)},
            "optional": optional,
        }
        if commit:
            media = {role: {"file": f"{role}_video.mp4", **info["media"][role]}
                     for role in ("input", "target")}
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": source,
                "media": media,
                "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
            (temporary_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            validate_sample(temporary_dir, commit)
        else:
            info["status"] = "LOCAL_PROTOTYPE_NOT_GATE_EVIDENCE"
            (temporary_dir / "prototype.json").write_text(json.dumps(info, indent=2) + "\n")
        shutil.move(str(temporary_dir), str(sample_dir))
    return {
        "sample_id": sample_id,
        "skipped": False,
        "projected_points": int(sum(counts["projected_points"])),
        "dynamic_points": int(sum(counts["dynamic_points"])),
        "dynamic_actor_frames": int(sum(counts["dynamic_actors"])),
    }

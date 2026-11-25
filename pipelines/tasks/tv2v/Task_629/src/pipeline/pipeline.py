"""Deterministic AV2 actor motion-state visualization pipeline."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import pyarrow.feather as feather

from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline.geometry import (ACTOR_CATEGORIES, MIN_VISIBLE_TRAIL_PIXELS, LabelCapacityExceeded,
                                   ClipState, draw_ego_hud, ego_speed_mps, draw_motion_state)

TASK_ID = "Task_629"
TASK_NAME = "av2_actor_motion_state_visualization"
PIPELINE_VERSION = "0.4.0"
WINDOW_FRAMES = 50
FPS = 10
STOP_THRESHOLD_MPS = 0.5
MIN_SPEED_LABELED_ACTOR_FRAMES = 10
RAW_MANIFEST_VERSION_ID = "INYzcIjHK5mq0rU6eLTJpG6j1rzfUHMj"
PROMPT = (
    "Preserve this 5-second driving video, its camera view, resolution, 50 frames at 10 FPS, "
    "and the bottom EGO SPEED HUD (the camera vehicle's ground speed in km/h). Use the video "
    "up to each current frame and this HUD to estimate visible traffic actors' motion relative "
    "to the fixed ground, not relative to the moving camera or their previous screen positions. "
    "Overlay each visible actor's current center, ground-relative past trajectory, approximate "
    "ground speed in m/s, STOPPED below 0.5 m/s or MOVING otherwise, and facing direction. "
    "Assign clip-local IDs 01, 02, ... in first-appearance order; for simultaneous arrivals "
    "use left-to-right center order (then top-to-bottom). Cycle colors cyan, orange, magenta, "
    "green, yellow, light blue in that ID order. Keep IDs and colors across frames and confidently "
    "matched reappearances; repeated colors are distinguished by IDs and gray leader lines. "
    "Use the same color for an actor's ID badge, card stripe, center ring and trail. Colors "
    "indicate identity only, never class, speed or state. Start history at the first visible "
    "frame within this clip and accumulate it to the current frame, not a sliding time window. "
    "Compensate camera motion so past ground-relative positions are viewed from the current "
    "camera. A stationary actor must not acquire a long trail just because the camera moves. "
    "Draw colored lines with a black outline and white-centered history beads, ending at a "
    "hollow current-position ring; trails have no arrowheads. Do not use pre-clip or future "
    "history, invent hidden positions, or connect across missing/occluded intervals. Do not "
    "lengthen near-zero trails; omit those shorter than 8 visible pixels. Show no overlays "
    "for fully hidden actors. Keep readable black-backed information cards separate from "
    "motion paths, avoiding overlaps; associate each with its numbered actor using a thin "
    "gray line. Show facing as a fixed-length white arrow exclusively inside the HDG area "
    "of the card: facing is not necessarily the direction of travel, and arrow length does "
    "not encode speed. Prefix speed with ~ to indicate an estimate. At first appearance "
    "or after an observation gap, show N/A UNKNOWN until consecutive observations support "
    "speed; use HDG N/A if facing cannot be resolved. Maintain identities through crossings "
    "without merging actors or joining their trails. Include a concise symbol legend. "
    "Do not draw 3D boxes or change the underlying scene."
)
EXPECTED_SAMPLE_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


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
        raise ValueError("sample prompt differs from the canonical Task 629 prompt")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=directory.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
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
    if observed_media["input"]["num_frames"] != WINDOW_FRAMES or abs(
        float(observed_media["input"]["fps"]) - FPS
    ) > 0.01:
        raise ValueError("Task 629 formal media must be 50 frames at 10 FPS")


class CandidateIneligible(ValueError):
    """The temporal window lacks enough valid actor history for this task."""


def table_rows(path: Path) -> list[dict]:
    return feather.read_table(path).to_pylist()


def nearest(sorted_values: list[int], value: int) -> int:
    index = bisect_left(sorted_values, value)
    candidates = sorted_values[max(0, index - 1):index + 1]
    return min(candidates, key=lambda item: (abs(item - value), item))


def candidate_windows(
    raw_root: Path, frames_per_sample: int = WINDOW_FRAMES, inventory: Path | None = None
) -> list[dict]:
    if frames_per_sample != WINDOW_FRAMES:
        raise ValueError("Task 629 requires exactly 50 frames (5 seconds at 10 FPS)")
    images_by_log_camera: defaultdict[tuple[str, str], list[Path]] = defaultdict(list)
    if inventory:
        if inventory.suffix == ".gz":
            with gzip.open(inventory, "rt", encoding="utf-8") as source:
                manifest = json.load(source)
        else:
            manifest = json.loads(inventory.read_text(encoding="utf-8"))
        if manifest.get("schema") != "task629-av2-5s-candidate-inventory/1":
            raise ValueError("expected a Task 629 50-frame candidate inventory")
        if manifest.get("window_frames") != WINDOW_FRAMES:
            raise ValueError("candidate inventory window length differs from Task 629")
        candidates = []
        for entry in manifest["logs"]:
            log_dir = raw_root / entry["split"] / entry["log"]
            for window in entry["windows"]:
                frames = [
                    (
                        log_dir / "sensors" / "cameras" / window["camera"] / f"{image_ts}.jpg",
                        int(image_ts),
                        int(annotation_ts),
                    )
                    for image_ts, annotation_ts in window["frames"]
                ]
                if len(frames) != WINDOW_FRAMES:
                    raise ValueError("incomplete 50-frame window in candidate inventory")
                candidates.append(
                    {
                        "log_dir": log_dir,
                        "camera": window["camera"],
                        "frames": frames,
                        "split": entry["split"],
                    }
                )
        if len(candidates) != manifest["candidate_count"]:
            raise ValueError("candidate count differs from inventory")
        return candidates

    candidates = []
    for split in ("train", "val"):
        split_root = raw_root / split
        if not split_root.exists():
            continue
        for log_dir in sorted(path for path in split_root.iterdir() if path.is_dir()):
            annotations = table_rows(log_dir / "annotations.feather")
            annotation_timestamps = sorted({int(row["timestamp_ns"]) for row in annotations})
            camera_root = log_dir / "sensors" / "cameras"
            for camera_dir in sorted(path for path in camera_root.iterdir() if path.is_dir() and path.name.startswith("ring_")):
                paired = []
                for image in sorted(camera_dir.glob("*.jpg"), key=lambda path: int(path.stem)):
                    image_ts = int(image.stem)
                    annotation_ts = nearest(annotation_timestamps, image_ts)
                    if abs(image_ts - annotation_ts) <= 50_000_000:
                        paired.append((image, image_ts, annotation_ts))
                by_annotation = {}
                for pair in paired:
                    key = pair[2]
                    if key not in by_annotation or abs(pair[1] - key) < abs(by_annotation[key][1] - key):
                        by_annotation[key] = pair
                ordered = sorted(by_annotation.values(), key=lambda pair: pair[2])
                runs: list[list[tuple[Path, int, int]]] = []
                current: list[tuple[Path, int, int]] = []
                for pair in ordered:
                    if current and pair[2] - current[-1][2] > 150_000_000:
                        runs.append(current)
                        current = []
                    current.append(pair)
                if current:
                    runs.append(current)
                for run in runs:
                    for start in range(0, len(run) - WINDOW_FRAMES + 1, WINDOW_FRAMES):
                        candidates.append(
                            {
                                "log_dir": log_dir,
                                "camera": camera_dir.name,
                                "frames": run[start:start + WINDOW_FRAMES],
                                "split": split,
                            }
                        )
    return candidates


def start_encoder(path: Path, width: int, height: int) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(FPS),
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def encode_window(
    candidate: dict, output: Path, sample_id: str, commit: str | None, raw_uri: str
) -> dict:
    log_dir = candidate["log_dir"]
    camera = candidate["camera"]
    intrinsics = next(
        row for row in table_rows(log_dir / "calibration/intrinsics.feather")
        if row["sensor_name"] == camera
    )
    sensor_pose = next(
        row for row in table_rows(log_dir / "calibration/egovehicle_SE3_sensor.feather")
        if row["sensor_name"] == camera
    )
    poses = {
        int(row["timestamp_ns"]): row
        for row in table_rows(log_dir / "city_SE3_egovehicle.feather")
    }
    annotations_by_timestamp: defaultdict[int, list[dict]] = defaultdict(list)
    tracks: defaultdict[str, list[dict]] = defaultdict(list)
    for row in table_rows(log_dir / "annotations.feather"):
        timestamp = int(row["timestamp_ns"])
        annotations_by_timestamp[timestamp].append(row)
        tracks[row["track_uuid"]].append(row)
    for rows in tracks.values():
        rows.sort(key=lambda row: int(row["timestamp_ns"]))

    frames = candidate["frames"]
    if len(frames) != WINDOW_FRAMES:
        raise ValueError("Task 629 sample is not exactly 50 frames")
    first = cv2.imread(str(frames[0][0]), cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"unreadable image: {frames[0][0]}")
    height, width = first.shape[:2]
    if (width, height) != (intrinsics["width_px"], intrinsics["height_px"]):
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
        visible_counts: list[int] = []
        speed_counts: list[int] = []
        trail_counts: list[int] = []
        occluded_counts: list[int] = []
        ego_speeds: list[float | None] = []
        clip_state = ClipState()
        try:
            for image_path, image_timestamp, annotation_timestamp in frames:
                frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if frame is None or frame.shape[:2] != (height, width):
                    raise ValueError(f"invalid source frame: {image_path}")
                if image_timestamp not in poses or annotation_timestamp not in poses:
                    raise ValueError("candidate frame lacks an official ego pose")
                ego_speed = ego_speed_mps(poses, image_timestamp)
                frame = draw_ego_hud(frame, ego_speed)
                target, counts = draw_motion_state(
                    frame,
                    annotations_by_timestamp[annotation_timestamp],
                    tracks,
                    poses,
                    annotation_timestamp,
                    poses[image_timestamp],
                    sensor_pose,
                    intrinsics,
                    clip_state,
                    STOP_THRESHOLD_MPS,
                )
                visible_counts.append(counts["visible"])
                speed_counts.append(counts["speed"])
                trail_counts.append(counts["trailed"])
                occluded_counts.append(counts["occluded"])
                ego_speeds.append(None if ego_speed is None else round(ego_speed, 6))
                input_encoder.stdin.write(frame.tobytes())
                target_encoder.stdin.write(target.tobytes())
        except LabelCapacityExceeded as error:
            raise CandidateIneligible(f'{sample_id}: {error}') from error
        finally:
            for encoder in (input_encoder, target_encoder):
                encoder.stdin.close()
                error = encoder.stderr.read().decode(errors="replace")
                if encoder.wait() != 0:
                    raise RuntimeError(f"ffmpeg encoding failed: {error}")

        if sum(speed_counts) < MIN_SPEED_LABELED_ACTOR_FRAMES or sum(trail_counts) < MIN_SPEED_LABELED_ACTOR_FRAMES:
            raise CandidateIneligible(
                f"{sample_id} has insufficient actor history: "
                f"speed_frames={sum(speed_counts)}, trail_frames={sum(trail_counts)}"
            )
        (temporary_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        source = {
            "dataset": "Argoverse 2 Sensor Dataset",
            "split": candidate["split"],
            "sample_id": f"{log_dir.name}/{camera}/{frames[0][2]}-{frames[-1][2]}",
            "uri": raw_uri,
        }
        optional = {
            "camera": camera,
            "image_timestamps_ns": [item[1] for item in frames],
            "annotation_timestamps_ns": [item[2] for item in frames],
            "window_frames": WINDOW_FRAMES,
            "window_seconds": WINDOW_FRAMES / FPS,
            "trail_style_version": "clip-visible-ground-history-v4",
            "heading_style": "white-fixed-length-screen-direction-arrow-in-HDG-card",
            "label_font_scale": 1.15,
            "minimum_visible_trail_pixels": MIN_VISIBLE_TRAIL_PIXELS,
            "stop_threshold_mps": STOP_THRESHOLD_MPS,
            "identity_color_version": "first-visible-order-six-colors-v1",
            "actor_category_version": "av2-dynamic-actor-set-v1",
            "actor_categories": sorted(ACTOR_CATEGORIES),
            "raw_manifest_version_id": RAW_MANIFEST_VERSION_ID,
            "visible_actors_per_frame": visible_counts,
            "speed_labeled_actors_per_frame": speed_counts,
            "trailed_actors_per_frame": trail_counts,
            "occlusion_filtered_actors_per_frame": occluded_counts,
            "ego_speed_mps_per_frame": ego_speeds,
            "clip_actor_count": len(clip_state.identities),
        }
        info = {
            "sample_id": sample_id,
            "source": source,
            "media": {
                "input": video_metadata(input_path),
                "target": video_metadata(target_path),
            },
            "optional": optional,
        }
        if commit:
            media = {
                role: {"file": f"{role}_video.mp4", **info["media"][role]}
                for role in ("input", "target")
            }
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
        "visible_actor_frames": sum(visible_counts),
        "speed_labeled_actor_frames": sum(speed_counts),
        "trailed_actor_frames": sum(trail_counts),
    }

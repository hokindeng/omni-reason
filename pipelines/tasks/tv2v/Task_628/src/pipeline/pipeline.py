"""Deterministic AV2 Sensor cuboid overlay pipeline."""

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

from core.base import canonical_fingerprint, validate_sample, video_metadata
from src.pipeline.geometry import CATEGORY_COLOR_LEGEND, draw_cuboids

TASK_ID = "Task_628"
TASK_NAME = "av2_3d_cuboid_annotation"
PIPELINE_VERSION = "0.2.0"
PROMPT = (
    "Keep the original driving scene, frame order, frame rate, and resolution unchanged. "
    "For every official Argoverse 2 Sensor 3D cuboid annotation that has a valid projection "
    "in the current ring-camera view, overlay the complete camera-projected cuboid as a "
    "2-pixel anti-aliased wireframe. Preserve the annotation's 3D position, dimensions, "
    "orientation, category, and frame timestamp; do not infer, add, remove, relabel, fill, "
    "or otherwise alter objects. Clip wireframe edges at the 0.1 m camera near plane and "
    "the image boundary. Use this exact category-to-RGB color legend: "
    + CATEGORY_COLOR_LEGEND
    + ". Frames with no valid projected cuboids must retain the original scene unchanged "
    "apart from video encoding."
)


def table_rows(path: Path) -> list[dict]:
    return feather.read_table(path).to_pylist()


def nearest(sorted_values: list[int], value: int) -> int:
    index = bisect_left(sorted_values, value)
    candidates = sorted_values[max(0, index - 1): index + 1]
    return min(candidates, key=lambda item: (abs(item - value), item))


def candidate_windows(raw_root: Path, frames_per_sample: int, inventory: Path | None = None) -> list[dict]:
    images_by_log_camera = defaultdict(list)
    if inventory:
        if inventory.suffix == ".gz":
            with gzip.open(inventory, "rt", encoding="utf-8") as source:
                manifest = json.load(source)
        else:
            manifest = json.loads(inventory.read_text(encoding="utf-8"))
        if manifest.get("schema") == "task628-full-av2-candidate-inventory/1":
            if frames_per_sample != 20:
                raise ValueError("the frozen complete AV2 candidate inventory uses 20-frame windows")
            candidates = []
            for entry in manifest["logs"]:
                log_dir = raw_root / entry["split"] / entry["log"]
                for window in entry["windows"]:
                    camera = window["camera"]
                    frames = [
                        (log_dir / "sensors" / "cameras" / camera / f"{image_ts}.jpg",
                         image_ts, annotation_ts)
                        for image_ts, annotation_ts in window["frames"]
                    ]
                    if len(frames) != 20:
                        raise ValueError("incomplete window in frozen candidate inventory")
                    candidates.append({"log_dir": log_dir, "camera": camera,
                                       "frames": frames, "split": entry["split"]})
            if len(candidates) != manifest["candidate_count"]:
                raise ValueError("complete AV2 candidate count differs from inventory")
            return candidates
        split = raw_root.name
        for entry in manifest["objects"]:
            parts = entry["relative_key"].split("/")
            if len(parts) == 6 and parts[0] == split and parts[2:4] == ["sensors", "cameras"] and parts[5].endswith(".jpg"):
                images_by_log_camera[(parts[1], parts[4])].append(raw_root.joinpath(*parts[1:]))
    candidates = []
    log_dirs = (
        [raw_root / log for log in sorted({key[0] for key in images_by_log_camera})]
        if inventory else sorted(path for path in raw_root.iterdir() if path.is_dir())
    )
    for log_dir in log_dirs:
        annotations = table_rows(log_dir / "annotations.feather")
        annotation_timestamps = sorted({int(row["timestamp_ns"]) for row in annotations})
        camera_dirs = (
            [log_dir / "sensors" / "cameras" / camera for camera in sorted({key[1] for key in images_by_log_camera if key[0] == log_dir.name})]
            if inventory else sorted((log_dir / "sensors" / "cameras").iterdir())
        )
        for camera_dir in camera_dirs:
            if not inventory and not camera_dir.is_dir():
                continue
            paired = []
            images = images_by_log_camera[(log_dir.name, camera_dir.name)] if inventory else camera_dir.glob("*.jpg")
            for image in sorted(images, key=lambda path: int(path.stem)):
                image_ts = int(image.stem)
                annotation_ts = nearest(annotation_timestamps, image_ts)
                if abs(image_ts - annotation_ts) <= 50_000_000:
                    paired.append((image, image_ts, annotation_ts))
            # AV2 images are 20 Hz, while official cuboids are 10 Hz. Keep one
            # nearest image per annotation timestamp, then split at source gaps.
            by_annotation = {}
            for pair in paired:
                key = pair[2]
                if key not in by_annotation or abs(pair[1] - key) < abs(by_annotation[key][1] - key):
                    by_annotation[key] = pair
            ordered = sorted(by_annotation.values(), key=lambda pair: pair[2])
            runs = []
            current = []
            for pair in ordered:
                if current and pair[2] - current[-1][2] > 150_000_000:
                    runs.append(current)
                    current = []
                current.append(pair)
            if current:
                runs.append(current)
            for run in runs:
                for start in range(0, len(run) - frames_per_sample + 1, frames_per_sample):
                    window = run[start:start + frames_per_sample]
                    candidates.append({
                        "log_dir": log_dir,
                        "camera": camera_dir.name,
                        "frames": window,
                        "split": raw_root.name,
                    })
    return candidates


def start_encoder(path: Path, width: int, height: int, fps: int) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
         "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps),
         "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def encode_window(candidate: dict, output: Path, sample_id: str, commit: str | None, raw_uri: str | None) -> dict:
    log_dir = candidate["log_dir"]
    camera = candidate["camera"]
    intrinsics = next(row for row in table_rows(log_dir / "calibration/intrinsics.feather") if row["sensor_name"] == camera)
    sensor_pose = next(row for row in table_rows(log_dir / "calibration/egovehicle_SE3_sensor.feather") if row["sensor_name"] == camera)
    poses = {int(row["timestamp_ns"]): row for row in table_rows(log_dir / "city_SE3_egovehicle.feather")}
    annotations_by_ts = defaultdict(list)
    for row in table_rows(log_dir / "annotations.feather"):
        annotations_by_ts[int(row["timestamp_ns"])].append(row)
    frames = candidate["frames"]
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
        input_encoder = start_encoder(input_path, width, height, 10)
        target_encoder = start_encoder(target_path, width, height, 10)
        counts = []
        try:
            for image_path, image_ts, annotation_ts in frames:
                frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if frame is None or frame.shape[:2] != (height, width):
                    raise ValueError(f"invalid source frame: {image_path}")
                target, count = draw_cuboids(
                    frame, annotations_by_ts[annotation_ts], poses[annotation_ts],
                    poses[image_ts], sensor_pose, intrinsics,
                )
                counts.append(count)
                input_encoder.stdin.write(frame.tobytes())
                target_encoder.stdin.write(target.tobytes())
        finally:
            for encoder in (input_encoder, target_encoder):
                encoder.stdin.close()
                error = encoder.stderr.read().decode(errors="replace")
                if encoder.wait() != 0:
                    raise RuntimeError(f"ffmpeg encoding failed: {error}")
        (temporary_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        source = {
            "dataset": "Argoverse 2 Sensor Dataset",
            "split": candidate["split"],
            "sample_id": f"{log_dir.name}/{camera}/{frames[0][2]}-{frames[-1][2]}",
            "uri": raw_uri or f"s3://argoverse/datasets/av2/sensor/{candidate['split']}/{log_dir.name}/",
        }
        optional = {
            "camera": camera,
            "image_timestamps_ns": [item[1] for item in frames],
            "annotation_timestamps_ns": [item[2] for item in frames],
            "category_color_version": "av2-category-hsv-v2-explicit-legend",
        }
        info = {
            "sample_id": sample_id,
            "source": source,
            "visible_cuboids_per_frame": counts,
            "media": {
                "input": video_metadata(input_path),
                "target": video_metadata(target_path),
            },
        }
        if commit:
            media = {
                role: {"file": f"{role}_video.mp4", **info["media"][role]}
                for role in ("input", "target")
            }
            metadata = {
                "schema_version": "1.2", "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": source, "media": media,
                "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
                "optional": optional, "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = canonical_fingerprint(metadata)
            (temporary_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            validate_sample(temporary_dir, commit)
        else:
            info["status"] = "LOCAL_PROTOTYPE_NOT_GATE_EVIDENCE"
            info["optional"] = optional
            (temporary_dir / "prototype.json").write_text(json.dumps(info, indent=2) + "\n")
        shutil.move(str(temporary_dir), str(sample_dir))
    return {"sample_id": sample_id, "skipped": False, "visible_cuboids": sum(counts)}

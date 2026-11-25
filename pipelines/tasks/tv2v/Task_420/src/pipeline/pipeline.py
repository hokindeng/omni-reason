from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
import zipfile
from pathlib import Path

import cv2
import yaml

from core import compute_sample_fingerprint, validate_sample
from .config import FPS, HEIGHT, NUM_FRAMES, PIPELINE_VERSION, PROMPT, TASK_ID, TASK_NAME, WIDTH
from .event_data import EventStore, rgb_to_event_view


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_create_only(archive_path: Path, member: str, destination: Path):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    if partial.exists():
        raise RuntimeError(f"stale create-only extraction partial: {partial}")
    with zipfile.ZipFile(archive_path) as archive, archive.open(member) as source, partial.open("xb") as target:
        while True:
            block = source.read(8 * 1024 * 1024)
            if not block:
                break
            target.write(block)
        target.flush()
        os.fsync(target.fileno())
    os.rename(partial, destination)


def calibration_matrices(calibration_zip: Path):
    with zipfile.ZipFile(calibration_zip) as archive:
        calibration = yaml.safe_load(archive.read("cam_to_cam.yaml"))
    event_matrix = calibration["intrinsics"]["camRect0"]["camera_matrix"]
    frame_matrix = calibration["intrinsics"]["camRect1"]["camera_matrix"]
    if calibration["intrinsics"]["camRect0"]["resolution"] != [640, 480]:
        raise ValueError("unexpected rectified event resolution")
    if calibration["intrinsics"]["camRect1"]["resolution"] != [1440, 1080]:
        raise ValueError("unexpected rectified RGB resolution")
    return event_matrix, frame_matrix


class VideoEncoder:
    def __init__(self, path: Path):
        if path.exists():
            raise FileExistsError(path)
        self.path = path
        self.process = subprocess.Popen(
            [
                "ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo",
                "-pix_fmt", "bgr24", "-s:v", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
                "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "1", "-n", str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, frame):
        self.process.stdin.write(frame.tobytes())

    def close(self):
        self.process.stdin.close()
        return_code = self.process.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path} with {return_code}")


class DSECPipeline:
    def __init__(self, *, selection_path: Path, raw_root: Path, cache_root: Path, output_root: Path, expected_commit: str):
        selection_bytes = selection_path.read_bytes()
        self.selection = json.loads(selection_bytes)
        self.raw_root = raw_root
        self.cache_root = cache_root
        self.output_root = output_root
        self.expected_commit = expected_commit
        self.raw_manifest = json.loads((raw_root / "raw_manifest.json").read_text())
        self.raw_sequences = {(item["split"], item["sequence"]): item for item in self.raw_manifest["sequences"]}
        if self.selection.get("schema") not in {
            "task420-dsec-pilot-selection/1",
            "task420-dsec-full-selection/1",
        }:
            raise ValueError("unsupported Task 420 selection schema")
        if self.selection["selected_count"] != len(self.selection["windows"]):
            raise ValueError("selection count does not match windows")
        if self.selection["source_sequence_count"] != len(self.selection["raw_sequences"]):
            raise ValueError("selection sequence count does not match Raw records")
        if len({window["candidate_id"] for window in self.selection["windows"]}) != self.selection["selected_count"]:
            raise ValueError("selection contains duplicate candidate IDs")
        if self.raw_manifest["selected_window_count"] < self.selection["selected_count"]:
            raise ValueError("retained Raw does not cover the selection")
        if self.raw_manifest.get("schema") == "task420-dsec-raw-manifest/2":
            selection_sha256 = hashlib.sha256(selection_bytes).hexdigest()
            if self.raw_manifest.get("selection_sha256") != selection_sha256:
                raise ValueError("Full Raw manifest is bound to a different selection")
        if not {
            (window["split"], window["sequence"])
            for window in self.selection["windows"]
        }.issubset(self.raw_sequences):
            raise ValueError("retained Raw is missing a selected sequence")
        self.order_field = (
            "sample_order"
            if self.selection.get("schema") == "task420-dsec-full-selection/1"
            else "pilot_order"
        )
        orders = [window.get(self.order_field) for window in self.selection["windows"]]
        if not all(isinstance(order, int) for order in orders) or sorted(orders) != list(range(self.selection["selected_count"])):
            raise ValueError(f"selection {self.order_field} values must be contiguous from zero")

    def sequence_assets(self, split: str, sequence: str):
        manifest = self.raw_sequences[(split, sequence)]
        root = self.raw_root / split / sequence
        events_zip = root / manifest["events_left"]["local_file"]
        calibration_zip = root / manifest["calibration"]["local_file"]
        if sha256_file(events_zip) != manifest["events_left"]["sha256"]:
            raise ValueError("events archive digest mismatch")
        cache = self.cache_root / split / sequence
        events_h5 = cache / "events.h5"
        rectify_h5 = cache / "rectify_map.h5"
        extract_create_only(events_zip, "events.h5", events_h5)
        extract_create_only(events_zip, "rectify_map.h5", rectify_h5)
        event_matrix, frame_matrix = calibration_matrices(calibration_zip)
        timestamps = [int(line) for line in (root / manifest["image_timestamps"]["local_file"]).read_text().splitlines() if line.strip()]
        return manifest, root, events_h5, rectify_h5, event_matrix, frame_matrix, timestamps

    def selected_windows(self, num_samples: int | None = None):
        selected_count = self.selection["selected_count"]
        if num_samples is None:
            num_samples = selected_count
        if num_samples < 1 or num_samples > selected_count:
            raise ValueError(f"num_samples must be between 1 and {selected_count}")
        return sorted(
            self.selection["windows"], key=lambda item: item[self.order_field]
        )[:num_samples]

    def generate(self, num_samples: int | None = None):
        windows = self.selected_windows(num_samples)
        self.output_root.mkdir(parents=True, exist_ok=True)
        current_key = None
        store = None
        assets = None
        audit_records = []
        try:
            for window in windows:
                key = (window["split"], window["sequence"])
                if key != current_key:
                    if store is not None:
                        store.close()
                    assets = self.sequence_assets(*key)
                    store = EventStore(assets[2], assets[3])
                    current_key = key
                audit_records.append(self.generate_one(window, store, assets))
        finally:
            if store is not None:
                store.close()
        return audit_records

    def generate_one(self, window, store: EventStore, assets):
        manifest, raw_sequence_root, _, _, event_matrix, frame_matrix, timestamps = assets
        order = window[self.order_field]
        sample_id = f"{TASK_ID}_{TASK_NAME}_{order:09d}"
        sample_dir = self.output_root / sample_id
        if sample_dir.exists():
            metadata = validate_sample(sample_dir, expected_commit=self.expected_commit)
            return {"sample_id": sample_id, "status": "valid_existing", "event_statistics": metadata["optional"]["event_statistics"]}
        build_dir = self.output_root / f".{sample_id}.building.{uuid.uuid4().hex}"
        build_dir.mkdir(parents=False, exist_ok=False)
        input_encoder = VideoEncoder(build_dir / "input_video.mp4")
        target_encoder = VideoEncoder(build_dir / "target_video.mp4")
        event_statistics = []
        image_indices = window.get(
            "image_indices",
            range(window["start_frame"], window["end_frame_exclusive"]),
        )
        for frame_index in image_indices:
            image_path = raw_sequence_root / "images_rectified_left" / f"{frame_index:06d}.png"
            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (1080, 1440):
                raise ValueError(f"invalid RGB frame: {image_path}")
            input_frame = rgb_to_event_view(frame, event_matrix, frame_matrix)
            target_frame, stats = store.render_interval(timestamps[frame_index], timestamps[frame_index + 1])
            input_encoder.write(input_frame)
            target_encoder.write(target_frame)
            event_statistics.append(stats)
        input_encoder.close()
        target_encoder.close()
        (build_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        optional = {
            "source_sequence": window["sequence"],
            "source_frame_start": window["start_frame"],
            "source_frame_end_exclusive": window["end_frame_exclusive"],
            "source_start_timestamp_us": window["start_timestamp_us"],
            "source_end_timestamp_us": window["end_timestamp_us"],
            "event_statistics": {
                "raw_event_count": sum(item["raw_event_count"] for item in event_statistics),
                "rectified_event_count": sum(item["rectified_event_count"] for item in event_statistics),
                "active_pixel_frame_count": sum(item["active_pixel_count"] for item in event_statistics),
                "positive_event_count": sum(item["positive_event_count"] for item in event_statistics),
                "negative_event_count": sum(item["negative_event_count"] for item in event_statistics),
            },
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": "DSEC",
                "split": window["split"],
                "sample_id": window["candidate_id"],
                "uri": f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{TASK_ID}_{TASK_NAME}_data-pipeline/{window['split']}/{window['sequence']}/{manifest['events_left']['local_file']}",
            },
            "media": {
                "input": {"file": "input_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": NUM_FRAMES},
                "target": {"file": "target_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": NUM_FRAMES},
            },
            "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": self.expected_commit},
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        (build_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        validate_sample(build_dir, expected_commit=self.expected_commit, expected_sample_id=sample_id)
        os.rename(build_dir, sample_dir)
        return {"sample_id": sample_id, "status": "generated", "event_statistics": optional["event_statistics"]}


# Kept as an import-compatible alias for the approved Gate B command line.
DSECPilotPipeline = DSECPipeline

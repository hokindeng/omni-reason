from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .contract import (
    CLIP_FRAMES,
    CONTEXT_MARGIN,
    DATASET_RELEASE,
    INPUT_FRAMES,
    OUTPUT_SIZE,
    PANEL_SIZE,
    PIPELINE_VERSION,
    PROMPT,
    SAMPLE_REVISION,
    SOURCE_FPS,
    input_left_indexes,
    offset_for,
    shifted_indexes,
    target_indexes,
    target_positions_in_input,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode_all(path: Path) -> list[np.ndarray]:
    path = path.resolve()
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if len(frames) != 81:
        raise ValueError(f"{path}: expected 81 frames, observed {len(frames)}")
    return frames


def normalized(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, PANEL_SIZE, interpolation=cv2.INTER_AREA)


def encode(frames: list[np.ndarray], path: Path, *, expected_frames: int) -> None:
    if len(frames) != expected_frames:
        raise ValueError("wrong demo frame count")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="task474-frames-") as temp:
        temp_path = Path(temp)
        for index, frame in enumerate(frames):
            if not cv2.imwrite(str(temp_path / f"{index:03d}.png"), frame):
                raise RuntimeError("failed to write intermediate frame")
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "15",
            "-i",
            str(temp_path / "%03d.png"),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv444p",
            "-threads",
            "1",
            "-g",
            str(expected_frames),
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            str(path),
        ]
        subprocess.run(command, check=True)


def build_demo(
    scene_path: str, start: int, source_root: Path, output_dir: Path
) -> dict:
    source_root = source_root.resolve()
    output_dir = output_dir.resolve()
    left_path = source_root / scene_path / "cam_00_rgb.mp4"
    right_path = source_root / scene_path / "cam_01_rgb.mp4"
    left = decode_all(left_path)
    right = decode_all(right_path)
    offset = offset_for(scene_path, start)
    target_frame_indexes = target_indexes(start)
    input_cam_00_indexes = input_left_indexes(start)
    input_right_indexes = shifted_indexes(start, offset)
    identity = {
        "dataset_release": DATASET_RELEASE,
        "sample_repo_revision": SAMPLE_REVISION,
        "pipeline_version": PIPELINE_VERSION,
        "scene_path": scene_path,
        "window_start": start,
        "offset": offset,
    }
    identity_sha256 = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    target_frames = [
        np.hstack((normalized(left[i]), normalized(right[i])))
        for i in target_frame_indexes
    ]
    input_frames = [
        np.hstack((normalized(left[i]), normalized(right[j])))
        for i, j in zip(input_cam_00_indexes, input_right_indexes, strict=True)
    ]
    output_dir.mkdir(parents=True, exist_ok=False)
    input_video = output_dir / "input_video.mp4"
    target_video = output_dir / "target_video.mp4"
    encode(input_frames, input_video, expected_frames=INPUT_FRAMES)
    encode(target_frames, target_video, expected_frames=CLIP_FRAMES)
    (output_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
    metadata = {
        "schema": "task474-gate-a-demo/1",
        "gate_a_only": True,
        "scene_path": scene_path,
        "window_start": start,
        "input_cam_00_indexes": list(input_cam_00_indexes),
        "input_cam_01_indexes": list(input_right_indexes),
        "target_indexes": list(target_frame_indexes),
        "target_cam_00_positions_in_input": list(
            range(CONTEXT_MARGIN, CONTEXT_MARGIN + CLIP_FRAMES)
        ),
        "target_cam_01_positions_in_input": list(
            target_positions_in_input(start, offset)
        ),
        "offset": offset,
        "dataset_release": DATASET_RELEASE,
        "sample_repo_revision": SAMPLE_REVISION,
        "pipeline_version": PIPELINE_VERSION,
        "identity_sha256": identity_sha256,
        "source_sha256": {
            "cam_00_rgb.mp4": sha256_file(left_path),
            "cam_01_rgb.mp4": sha256_file(right_path),
        },
        "media": {
            "width": OUTPUT_SIZE[0],
            "height": OUTPUT_SIZE[1],
            "fps": SOURCE_FPS,
            "input_frames": INPUT_FRAMES,
            "target_frames": CLIP_FRAMES,
        },
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata

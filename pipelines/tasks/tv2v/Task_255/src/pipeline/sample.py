"""Task 255 four-file publishing and stricter media-contract validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import cv2

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    FPS,
    MODALITY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
    VIDEO_OUTPUT_PIXEL_FORMAT,
    canonical_sample_id,
)
from .video import probe_video_encoding


FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
OPTIONAL_KEYS = [
    "scene_name",
    "log_token",
    "location",
    "selected_frames",
    "selected_frame_identity_sha256",
]
NO_VISIBLE_OVERLAY_KEY = "no_visible_overlay"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
SAMPLE_ID = re.compile(
    rf"^{re.escape(TASK_ID)}_{re.escape(TASK_NAME)}_([0-9]{{9}})$"
)


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    task: Mapping[str, Any]
    source: Mapping[str, Any]
    pipeline: Mapping[str, Any]
    optional: Mapping[str, Any]


def sample_fingerprint(
    task: Mapping[str, Any], source: Mapping[str, Any], optional: Mapping[str, Any]
) -> str:
    return compute_sample_fingerprint(
        {"task": dict(task), "source": dict(source), "optional": dict(optional)}
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"could not open video: {path}")
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = 0
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            frame_count += 1
    finally:
        capture.release()
    if frame_count <= 0 or width <= 0 or height <= 0 or fps <= 0:
        raise ValueError(f"could not decode frames: {path}")
    return {
        "file": path.name,
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": frame_count,
    }


def _validate_task_fields(metadata: dict[str, Any]) -> None:
    sample_id_match = SAMPLE_ID.fullmatch(metadata["sample_id"])
    if sample_id_match is None:
        raise ValueError(
            "metadata.sample_id must use the canonical Task 255 nine-digit ordinal"
        )
    try:
        expected_sample_id = canonical_sample_id(int(sample_id_match.group(1)))
    except ValueError as exc:
        raise ValueError("metadata.sample_id ordinal is outside the Task 255 range") from exc
    if metadata["sample_id"] != expected_sample_id:
        raise ValueError("metadata.sample_id is not canonical")
    if metadata["task"] != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": MODALITY,
    }:
        raise ValueError("metadata.task differs from the frozen Task 255 identity")
    source = metadata["source"]
    if source["dataset"] != "nuScenes" or source["split"] not in {"train", "val"}:
        raise ValueError("metadata.source dataset/split is invalid")
    if source["uri"] != RAW_PREFIX:
        raise ValueError("metadata.source.uri differs from the versioned Raw release")
    if metadata["pipeline"]["name"] != PIPELINE_NAME:
        raise ValueError("metadata.pipeline.name differs from Task 255")
    if metadata["pipeline"]["version"] != PIPELINE_VERSION:
        raise ValueError("metadata.pipeline.version differs from Task 255")
    optional = metadata["optional"]
    optional_keys = list(optional)
    if optional_keys not in (
        OPTIONAL_KEYS,
        [*OPTIONAL_KEYS, NO_VISIBLE_OVERLAY_KEY],
    ):
        raise ValueError("metadata.optional must contain only stable Task 255 scene facts")
    if NO_VISIBLE_OVERLAY_KEY in optional and optional[NO_VISIBLE_OVERLAY_KEY] is not True:
        raise ValueError("metadata.optional.no_visible_overlay must equal true when present")
    if not isinstance(optional["selected_frames"], int) or optional["selected_frames"] <= 0:
        raise ValueError("metadata.optional.selected_frames must be positive")
    if not SHA256.fullmatch(optional["selected_frame_identity_sha256"]):
        raise ValueError("selected-frame identity must be lowercase SHA-256")
    if not all(
        isinstance(optional[key], str) and optional[key]
        for key in ("scene_name", "log_token", "location")
    ):
        raise ValueError("Task 255 scene identity fields must be non-empty strings")


def validate_sample(
    directory: Path,
    expected_commit: str | None = None,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    if any((directory / name).stat().st_size <= 0 for name in FILES):
        raise ValueError("required sample file is empty")
    prompt_bytes = (directory / "prompt.txt").read_bytes()
    if prompt_bytes != (PROMPT + "\n").encode("utf-8"):
        raise ValueError("prompt bytes differ from the frozen task prompt")

    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    sample_id = expected_sample_id or directory.name
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    _validate_task_fields(metadata)

    probes = {}
    for role in ("input", "target"):
        path = directory / f"{role}_video.mp4"
        observed = probe_video(path)
        if observed != metadata["media"][role]:
            raise ValueError(f"decoded {role} media differs from Metadata")
        encoding = probe_video_encoding(path)
        if (
            encoding["codec"] != "h264"
            or encoding["pixel_format"] != VIDEO_OUTPUT_PIXEL_FORMAT
            or "libx264" not in encoding["encoder"]
            or "libx264rgb" in encoding["encoder"]
            or encoding["has_audio"]
        ):
            raise ValueError(
                f"{role} is not browser-compatible lossless-YUV libx264 without audio"
            )
        probes[role] = observed
    if probes["input"] != {
        **probes["target"],
        "file": "input_video.mp4",
    }:
        raise ValueError("Input and Target timing or geometry differs")
    if probes["input"]["fps"] != FPS:
        raise ValueError("Task 255 videos must be exactly 10 FPS")
    input_path = directory / "input_video.mp4"
    target_path = directory / "target_video.mp4"
    byte_identical = (
        input_path.stat().st_size == target_path.stat().st_size
        and sha256_file(input_path) == sha256_file(target_path)
    )
    no_visible_overlay = metadata["optional"].get(NO_VISIBLE_OVERLAY_KEY) is True
    if byte_identical != no_visible_overlay:
        if byte_identical:
            raise ValueError(
                "byte-identical Input/Target requires no_visible_overlay=true"
            )
        raise ValueError(
            "no_visible_overlay=true requires byte-identical Input/Target"
        )
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata = validate_sample(destination, str(sample.pipeline["commit"]))
        fingerprint = sample_fingerprint(sample.task, sample.source, sample.optional)
        if metadata["identity"]["sample_fingerprint"] != fingerprint:
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        return "skipped", destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_bytes((sample.prompt + "\n").encode("utf-8"))
        input_media = probe_video(temporary / "input_video.mp4")
        target_media = probe_video(temporary / "target_video.mp4")
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample.sample_id,
            "task": dict(sample.task),
            "source": dict(sample.source),
            "media": {"input": input_media, "target": target_media},
            "pipeline": dict(sample.pipeline),
            "optional": dict(sample.optional),
            "identity": {
                "sample_fingerprint": sample_fingerprint(
                    sample.task, sample.source, sample.optional
                )
            },
        }
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        validate_sample(temporary, str(sample.pipeline["commit"]), sample.sample_id)
        os.rename(temporary, destination)
        return "written", destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

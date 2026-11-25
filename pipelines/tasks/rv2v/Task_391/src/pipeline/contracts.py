"""RV2V media encoding, five-part publication, and task validation."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core import (
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)
from . import config

CANONICAL_ENTRIES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_frames(
    camera_root: Path,
    frame_ids: tuple[int, ...],
    output: Path,
) -> None:
    if not frame_ids or tuple(range(frame_ids[0], frame_ids[-1] + 1)) != frame_ids:
        raise ValueError("encoding requires one contiguous frame interval")
    for frame in frame_ids:
        if not (camera_root / f"color_{frame:06d}.jpg").is_file():
            raise FileNotFoundError(f"missing RGB frame {frame:06d} in {camera_root}")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-start_number",
        str(frame_ids[0]),
        "-i",
        str(camera_root / "color_%06d.jpg"),
        "-frames:v",
        str(len(frame_ids)),
        "-vf",
        f"scale={config.WIDTH}:{config.HEIGHT}:flags=lanczos,setsar=1",
        "-r",
        str(config.FPS),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-movflags",
        "+faststart",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        str(output),
    ]
    subprocess.run(command, check=True)


def probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"{path.name} must contain exactly one video stream")
    stream = streams[0]
    numerator, denominator = str(stream["avg_frame_rate"]).split("/", 1)
    fps = float(numerator) / float(denominator)
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "num_frames": int(stream["nb_read_frames"]),
    }


def _decoded_quality(path: Path, *, require_motion: bool) -> dict[str, float]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    capture.release()
    if not frames:
        raise ValueError(f"{path.name} decodes to no frames")
    selected = frames[:: max(1, len(frames) // 8)]
    contrast = float(np.mean([np.std(frame) for frame in selected]))
    motion = (
        float(
            np.mean(
                [
                    np.mean(cv2.absdiff(first, second))
                    for first, second in zip(selected, selected[1:])
                ]
            )
        )
        if len(selected) > 1
        else 0.0
    )
    if contrast < config.MIN_RGB_CONTRAST:
        raise ValueError(f"{path.name} is effectively blank")
    if require_motion and motion < 0.15:
        raise ValueError(f"{path.name} is effectively frozen")
    return {"mean_spatial_std": contrast, "sampled_mean_absdiff": motion}


def _reference_asset(path: Path) -> dict[str, Any]:
    probe = probe_video(path)
    return {
        "path": config.REFERENCE_PATH,
        "mime_type": "video/mp4",
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "properties": {
            key: probe[key] for key in ("width", "height", "fps", "num_frames")
        },
    }


def validate_sample(
    sample_root: Path,
    *,
    expected_commit: str,
    expected_prompt: str | None = None,
    expected_sample_id: str | None = None,
    expected_selection_sha256: str | None = None,
    expected_generation_run_id: str | None = None,
    expected_run_registration_sha256: str | None = None,
) -> dict[str, Any]:
    names = {item.name for item in sample_root.iterdir()}
    if names != CANONICAL_ENTRIES:
        raise ValueError(
            f"sample entries differ from canonical five-part set: {sorted(names)}"
        )
    sample_id = expected_sample_id or sample_root.name
    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=expected_commit,
    )
    contract_report = validate_sample_directory(
        sample_root, expected_commit=expected_commit
    )
    if contract_report["reference_object_count"] != 1:
        raise ValueError("Task_391 requires exactly one Reference video")
    reference_asset = metadata["reference"]["assets"][0]
    if (
        reference_asset["path"] != config.REFERENCE_PATH
        or reference_asset["mime_type"] != "video/mp4"
    ):
        raise ValueError("Reference path or MIME type drift")

    prompt = (sample_root / "prompt.txt").read_text(encoding="utf-8")
    if not prompt or prompt.endswith("\n"):
        raise ValueError("prompt must be non-empty UTF-8 without a trailing newline")
    if expected_prompt is not None and prompt != expected_prompt:
        raise ValueError("prompt bytes differ from deterministic prompt")
    if metadata["optional"]["language_grounding"]["prompt"] != prompt:
        raise ValueError("metadata language-grounding prompt differs from prompt.txt")
    if (
        expected_selection_sha256 is not None
        and metadata["optional"].get("gate_b_selection_sha256")
        != expected_selection_sha256
    ):
        raise ValueError("metadata Gate B selection digest differs")
    if (
        expected_generation_run_id is not None
        and metadata["optional"].get("generation_run_id")
        != expected_generation_run_id
    ):
        raise ValueError("metadata generation run ID differs")
    if (
        expected_run_registration_sha256 is not None
        and metadata["optional"].get("gate_b_run_registration_sha256")
        != expected_run_registration_sha256
    ):
        raise ValueError("metadata Gate B run registration digest differs")

    media_paths = {
        "input": sample_root / "input_video.mp4",
        "target": sample_root / "target_video.mp4",
        "reference": sample_root / config.REFERENCE_PATH,
    }
    expected_frames = {
        "input": config.INPUT_FRAMES,
        "target": config.TARGET_FRAMES,
        "reference": config.REFERENCE_FRAMES,
    }
    media_report: dict[str, Any] = {}
    for role, path in media_paths.items():
        observed = probe_video(path)
        declared = (
            metadata["media"][role]
            if role in ("input", "target")
            else reference_asset["properties"]
        )
        comparable = {
            key: declared[key] for key in ("width", "height", "fps", "num_frames")
        }
        if observed != comparable:
            raise ValueError(f"{role} media does not agree with metadata")
        if observed["num_frames"] != expected_frames[role] or observed["num_frames"] >= 81:
            raise ValueError(f"{role} must contain the frozen sub-81 frame count")
        media_report[role] = {
            **observed,
            **_decoded_quality(path, require_motion=role == "target"),
            "sha256": sha256_file(path),
        }
    if media_report["input"]["sha256"] == media_report["target"]["sha256"]:
        raise ValueError("target is accidentally byte-identical to input")
    if media_report["input"]["sha256"] == media_report["reference"]["sha256"]:
        raise ValueError("Reference must be a genuinely different camera view")

    pairing = metadata["optional"]["reference_pairing"]
    if pairing["primary_camera_serial"] == pairing["reference_camera_serial"]:
        raise ValueError("Reference camera must differ from primary camera")
    if pairing["reference_frame_ids"] != metadata["optional"]["temporal_boundary"]["input_frame_ids"]:
        raise ValueError("Reference must use the exact Input source-frame interval")
    boundary = metadata["optional"]["temporal_boundary"]
    if boundary["input_frame_ids"][-1] + 1 != boundary["target_frame_ids"][0]:
        raise ValueError("input and target source intervals are not adjacent")
    if set(boundary["input_frame_ids"]) & set(boundary["target_frame_ids"]):
        raise ValueError("input and target source intervals overlap")
    return {
        "schema": "task-391-rv2v-sample-validation/1",
        "sample_id": sample_id,
        "valid": True,
        "contract": contract_report,
        "media": media_report,
        "metadata_sha256": sha256_file(sample_root / "metadata.json"),
        "prompt_sha256": sha256_file(sample_root / "prompt.txt"),
    }


def publish_sample(
    output_root: Path,
    *,
    sample_id: str,
    camera_root: Path,
    reference_camera_root: Path,
    input_frame_ids: tuple[int, ...],
    target_frame_ids: tuple[int, ...],
    prompt: str,
    metadata: dict[str, Any],
    commit: str,
) -> tuple[str, dict[str, Any]]:
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / sample_id
    if destination.exists():
        report = validate_sample(
            destination,
            expected_commit=commit,
            expected_prompt=prompt,
            expected_selection_sha256=metadata["optional"].get(
                "gate_b_selection_sha256"
            ),
            expected_generation_run_id=metadata["optional"].get(
                "generation_run_id"
            ),
            expected_run_registration_sha256=metadata["optional"].get(
                "gate_b_run_registration_sha256"
            ),
        )
        return "skipped-valid", report
    temporary_container = output_root / f".{sample_id}.tmp-{uuid.uuid4().hex}"
    temporary = temporary_container / sample_id
    temporary.mkdir(parents=True)
    try:
        reference_root = temporary / "reference"
        reference_root.mkdir()
        reference_path = temporary / config.REFERENCE_PATH
        encode_frames(camera_root, input_frame_ids, temporary / "input_video.mp4")
        encode_frames(camera_root, target_frame_ids, temporary / "target_video.mp4")
        encode_frames(reference_camera_root, input_frame_ids, reference_path)
        record = copy.deepcopy(metadata)
        record["reference"] = {
            "directory": "reference",
            "assets": [_reference_asset(reference_path)],
        }
        record["identity"]["sample_fingerprint"] = compute_sample_fingerprint(record)
        (temporary / "prompt.txt").write_text(prompt, encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        report = validate_sample(
            temporary,
            expected_commit=commit,
            expected_prompt=prompt,
            expected_sample_id=sample_id,
            expected_selection_sha256=record["optional"].get(
                "gate_b_selection_sha256"
            ),
            expected_generation_run_id=record["optional"].get(
                "generation_run_id"
            ),
            expected_run_registration_sha256=record["optional"].get(
                "gate_b_run_registration_sha256"
            ),
        )
        if destination.exists():
            raise FileExistsError(f"concurrent sample collision: {destination}")
        os.replace(temporary, destination)
        return "generated", report
    finally:
        if temporary_container.exists():
            shutil.rmtree(temporary_container)

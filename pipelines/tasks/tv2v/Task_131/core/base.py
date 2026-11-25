"""Metadata Contract v1.1 and an atomic local four-file sample writer."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


EXPECTED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
TOP_LEVEL_ORDER = [
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
]


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    metadata: dict[str, Any]


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    payload = json.dumps(
        logical_identity,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fps(value: str) -> float:
    numerator, denominator = value.split("/", 1)
    return float(numerator) / float(denominator)


def read_video_metadata(path: Path) -> dict[str, int | float]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(completed.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected one video stream: {path}")
    stream = streams[0]
    result = {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _fps(stream["r_frame_rate"]),
        "num_frames": int(stream["nb_frames"]),
    }
    if min(result.values()) <= 0:
        raise ValueError(f"Invalid video metadata: {path}: {result}")
    return result


def validate_metadata(metadata: dict[str, Any], sample_id: str) -> None:
    if list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use the canonical v1.1 top-level order")
    if metadata["schema_version"] != "1.1":
        raise ValueError("metadata.schema_version must equal 1.1")
    if metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal the sample directory name")

    task = metadata["task"]
    if list(task) != ["id", "name", "modality"]:
        raise ValueError("metadata.task must use id/name/modality order")
    if task["modality"] != "v2v":
        raise ValueError("metadata.task.modality must equal v2v")
    expected_pattern = (
        rf"{re.escape(task['id'])}_{re.escape(task['name'])}_\d{{9}}"
    )
    if not re.fullmatch(expected_pattern, sample_id):
        raise ValueError("sample_id does not match task identity")

    source = metadata["source"]
    if list(source) != ["dataset", "split", "sample_id", "uri"]:
        raise ValueError("metadata.source must use canonical order")
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith("s3://"):
        raise ValueError("metadata.source.uri must identify canonical Raw S3")

    media = metadata["media"]
    if list(media) != ["input", "target"]:
        raise ValueError("metadata.media must contain input then target")
    media_order = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = media[role]
        if list(item) != media_order:
            raise ValueError(f"metadata.media.{role} must use canonical order")
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        if min(
            int(item["width"]),
            int(item["height"]),
            float(item["fps"]),
            int(item["num_frames"]),
        ) <= 0:
            raise ValueError(f"metadata.media.{role} has invalid values")

    pipeline = metadata["pipeline"]
    if list(pipeline) != ["name", "version"] or not all(pipeline.values()):
        raise ValueError("metadata.pipeline must contain name/version")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = metadata["identity"]
    if list(identity) != ["sample_fingerprint"]:
        raise ValueError("metadata.identity must contain only sample_fingerprint")
    fingerprint = identity["sample_fingerprint"]
    if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("metadata identity fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("metadata identity fingerprint mismatch")


def validate_sample(destination: Path) -> None:
    destination = Path(destination)
    files = {
        path.name
        for path in destination.iterdir()
        if not path.name.startswith(".")
    }
    if files != EXPECTED_FILES:
        raise ValueError(f"Invalid four-file sample: {destination}: {sorted(files)}")
    if any((destination / name).stat().st_size <= 0 for name in EXPECTED_FILES):
        raise ValueError(f"Empty sample file: {destination}")
    prompt = (destination / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip() or prompt != prompt.strip() + "\n":
        raise ValueError("prompt.txt must contain one normalized trailing newline")
    metadata = json.loads(
        (destination / "metadata.json").read_text(encoding="utf-8")
    )
    validate_metadata(metadata, destination.name)
    for role in ("input", "target"):
        observed = read_video_metadata(destination / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(observed[key]) != int(declared[key]):
                raise ValueError(f"{role} {key} mismatch")
        if abs(float(observed["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} fps mismatch")


def write_sample(sample: TaskSample, output_root: Path) -> Path:
    output_root = Path(output_root)
    destination = output_root / sample.sample_id
    if destination.exists():
        validate_sample(destination)
        return destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary_parent = Path(
        tempfile.mkdtemp(prefix=f".{sample.sample_id}-", dir=output_root)
    )
    temporary = temporary_parent / sample.sample_id
    temporary.mkdir()
    try:
        shutil.copy2(sample.input_video, temporary / "input_video.mp4")
        shutil.copy2(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(
            sample.prompt.strip() + "\n",
            encoding="utf-8",
        )
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(temporary)
        temporary.rename(destination)
        temporary_parent.rmdir()
    except Exception:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        raise
    return destination

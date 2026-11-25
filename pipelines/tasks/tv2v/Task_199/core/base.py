"""Task-agnostic four-file writer and Metadata 1.2 validator."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
SAMPLE_ID = re.compile(r"^[A-Za-z]+_[0-9]+_[a-z0-9_]+_[0-9]{9}$")
TOP_LEVEL_ORDER = [
    "schema_version", "sample_id", "task", "source", "media", "pipeline",
    "optional", "identity",
]


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_fingerprint(
    task: Mapping[str, Any], source: Mapping[str, Any], optional: Mapping[str, Any]
) -> str:
    return hashlib.sha256(
        canonical_json({"task": task, "source": source, "optional": optional})
    ).hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames,nb_frames,pix_fmt,codec_name,time_base,start_time,duration",
        "-of", "json", str(path),
    ]
    streams = json.loads(subprocess.check_output(command, text=True)).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    numerator, denominator = rate.split("/", 1)
    if int(denominator) == 0:
        raise ValueError(f"invalid frame rate: {path}")
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    if not frames or frames == "N/A":
        raise ValueError(f"could not count frames: {path}")
    return {
        "file": path.name,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": int(numerator) / int(denominator),
        "num_frames": int(frames),
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
        "time_base": stream.get("time_base"),
        "start_time": float(stream.get("start_time", 0.0)),
        "duration": float(stream.get("duration", 0.0)),
    }


def _require_exact_keys(
    value: Any, keys: list[str], field: str
) -> Mapping[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"metadata.{field} canonical keys/order mismatch")
    return value


def validate_metadata(
    metadata: Mapping[str, Any], expected_sample_id: str, expected_commit: str | None
) -> None:
    _require_exact_keys(metadata, TOP_LEVEL_ORDER, "top-level")
    if metadata["schema_version"] != "1.2":
        raise ValueError("formal samples require Metadata 1.2")
    if metadata["sample_id"] != expected_sample_id or not SAMPLE_ID.fullmatch(expected_sample_id):
        raise ValueError("metadata.sample_id mismatch")
    task = _require_exact_keys(metadata["task"], ["id", "name", "modality"], "task")
    if task["modality"] != "v2v" or not task["id"] or not task["name"]:
        raise ValueError("invalid task identity")
    source = _require_exact_keys(
        metadata["source"], ["dataset", "split", "sample_id", "uri"], "source"
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("invalid source identity")
    if not source["uri"].startswith("s3://"):
        raise ValueError("pipeline source URI must use s3://")
    media = _require_exact_keys(metadata["media"], ["input", "target"], "media")
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_exact_keys(media[role], media_keys, f"media.{role}")
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"noncanonical {role} file")
        if min(item["width"], item["height"], item["fps"], item["num_frames"]) <= 0:
            raise ValueError(f"invalid {role} media value")
    pipeline = _require_exact_keys(
        metadata["pipeline"], ["name", "version", "commit"], "pipeline"
    )
    if not FULL_COMMIT.fullmatch(str(pipeline["commit"])):
        raise ValueError("pipeline.commit must be a full lowercase SHA")
    if expected_commit and pipeline["commit"] != expected_commit:
        raise ValueError("pipeline.commit does not bind the producing commit")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_exact_keys(
        metadata["identity"], ["sample_fingerprint"], "identity"
    )
    expected_fingerprint = canonical_fingerprint(task, source, metadata["optional"])
    if identity["sample_fingerprint"] != expected_fingerprint:
        raise ValueError("sample fingerprint mismatch")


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


def validate_sample(
    directory: Path,
    expected_commit: str | None = None,
    expected_sample_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    if any((directory / name).stat().st_size == 0 for name in FILES):
        raise ValueError("required file is empty")
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip() or not prompt.endswith("\n"):
        raise ValueError("Prompt must be non-empty UTF-8 ending in one newline")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, expected_sample_id or directory.name, expected_commit)
    probes: dict[str, dict[str, Any]] = {}
    for role in ("input", "target"):
        observed = probe_video(directory / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata")
        if abs(observed["fps"] - float(declared["fps"])) > 1e-9:
            raise ValueError(f"{role} FPS differs from metadata")
        probes[role] = observed
    return metadata, probes


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata, _ = validate_sample(destination, str(sample.pipeline["commit"]))
        fingerprint = canonical_fingerprint(sample.task, sample.source, sample.optional)
        if metadata["identity"]["sample_fingerprint"] != fingerprint:
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != sample.prompt.rstrip() + "\n":
            raise ValueError(f"existing Prompt collision: {sample.sample_id}")
        return "skipped", destination

    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(sample.prompt.rstrip() + "\n", encoding="utf-8")
        input_media = probe_video(temporary / "input_video.mp4")
        target_media = probe_video(temporary / "target_video.mp4")
        media_keys = ("file", "width", "height", "fps", "num_frames")
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample.sample_id,
            "task": dict(sample.task),
            "source": dict(sample.source),
            "media": {
                "input": {key: input_media[key] for key in media_keys},
                "target": {key: target_media[key] for key in media_keys},
            },
            "pipeline": dict(sample.pipeline),
            "optional": dict(sample.optional),
            "identity": {
                "sample_fingerprint": canonical_fingerprint(
                    sample.task, sample.source, sample.optional
                )
            },
        }
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        validate_sample(temporary, str(sample.pipeline["commit"]), sample.sample_id)
        os.rename(temporary, destination)
        return "written", destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

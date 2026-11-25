"""Task-agnostic four-file and Metadata 1.2 helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
EMPTY_ANNOTATION_SHA256 = hashlib.sha256(b"[]").hexdigest()


def declares_identity_target_negative(metadata: Mapping[str, Any]) -> bool:
    """Return whether metadata proves that an unchanged Target is intentional."""
    optional = metadata.get("optional")
    if not isinstance(optional, Mapping):
        return False
    summary = optional.get("annotation_summary")
    if not isinstance(summary, Mapping):
        return False
    zero_fields = (
        "unique_vehicle_tracks",
        "annotated_vehicle_frames",
        "stationary_annotations",
        "moving_annotations",
        "overlay_pixels",
    )
    if any(
        not isinstance(summary.get(field), int)
        or isinstance(summary.get(field), bool)
        or summary[field] != 0
        for field in zero_fields
    ):
        return False
    official_vehicle_projections = summary.get("official_vehicle_projections")
    ignored_distant_vehicle_projections = summary.get(
        "ignored_distant_vehicle_projections"
    )
    ignored_overlapping_vehicle_projections = summary.get(
        "ignored_overlapping_vehicle_projections"
    )
    if (
        not isinstance(official_vehicle_projections, int)
        or isinstance(official_vehicle_projections, bool)
        or official_vehicle_projections < 0
        or not isinstance(ignored_distant_vehicle_projections, int)
        or isinstance(ignored_distant_vehicle_projections, bool)
        or ignored_distant_vehicle_projections < 0
        or not isinstance(ignored_overlapping_vehicle_projections, int)
        or isinstance(ignored_overlapping_vehicle_projections, bool)
        or ignored_overlapping_vehicle_projections < 0
        or ignored_distant_vehicle_projections
        + ignored_overlapping_vehicle_projections
        != official_vehicle_projections
    ):
        return False
    return (
        summary.get("has_rendered_vehicle_annotations") is False
        and summary.get("speed_source_counts") == {}
        and summary.get("annotation_sha256") == EMPTY_ANNOTATION_SHA256
    )


@lru_cache(maxsize=1)
def canonical_metadata_validator() -> Callable[..., None]:
    """Load the repository's authoritative Metadata 1.2 validator."""
    repository_root = Path(__file__).resolve().parents[1] / "_release_vendor"
    module_path = repository_root / "metadata_contract/core/base.py"
    if not module_path.is_file():
        raise RuntimeError(f"canonical Metadata validator is missing: {module_path}")
    spec = importlib.util.spec_from_file_location(
        "task252_canonical_metadata_contract", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the canonical Metadata validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_metadata


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_fingerprint(
    task: Mapping[str, Any], source: Mapping[str, Any], optional: Mapping[str, Any]
) -> str:
    return hashlib.sha256(
        canonical_json({"task": task, "source": source, "optional": optional})
    ).hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        stream = next(reader)
        frame_count = sum(1 for _ in reader)
    finally:
        reader.close()
    if frame_count <= 0:
        raise ValueError(f"could not decode frames: {path}")
    width, height = stream["size"]
    return {
        "file": path.name,
        "width": int(width),
        "height": int(height),
        "fps": float(stream["fps"]),
        "num_frames": frame_count,
        "codec": str(stream.get("codec", "")).split(" ", 1)[0],
        "pixel_format": str(stream.get("pix_fmt", "")).split("(", 1)[0],
    }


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
) -> dict[str, Any]:
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    if any((directory / name).stat().st_size == 0 for name in FILES):
        raise ValueError("required file is empty")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    canonical_metadata_validator()(
        metadata,
        sample_id=expected_sample_id or directory.name,
        expected_commit=expected_commit,
        require_1_2=True,
        canonical_order=True,
    )
    expected_order = [
        "schema_version", "sample_id", "task", "source", "media", "pipeline",
        "optional", "identity",
    ]
    if list(metadata) != expected_order:
        raise ValueError("metadata canonical presentation order mismatch")
    if metadata["schema_version"] != "1.2":
        raise ValueError("formal samples require Metadata 1.2")
    if metadata["sample_id"] != (expected_sample_id or directory.name):
        raise ValueError("Metadata sample identity mismatch")
    commit = metadata["pipeline"]["commit"]
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("pipeline.commit must be a full lowercase SHA")
    if expected_commit and commit != expected_commit:
        raise ValueError("pipeline.commit does not bind the producing commit")
    expected_fingerprint = canonical_fingerprint(
        metadata["task"], metadata["source"], metadata["optional"]
    )
    if metadata["identity"]["sample_fingerprint"] != expected_fingerprint:
        raise ValueError("sample fingerprint mismatch")
    probes: dict[str, dict[str, Any]] = {}
    for role, filename in (("input", "input_video.mp4"), ("target", "target_video.mp4")):
        observed = probe_video(directory / filename)
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata")
        if abs(observed["fps"] - float(declared["fps"])) > 1e-9:
            raise ValueError(f"{role} FPS differs from metadata")
        if not observed["codec"].startswith("h264") or observed["pixel_format"] != "yuv420p":
            raise ValueError(f"{role} must be H.264/yuv420p")
        probes[role] = observed
    for key in ("width", "height", "fps", "num_frames"):
        if probes["input"][key] != probes["target"][key]:
            raise ValueError(f"Input/Target {key} mismatch")
    media_are_identical = (directory / "input_video.mp4").read_bytes() == (
        directory / "target_video.mp4"
    ).read_bytes()
    if media_are_identical and not declares_identity_target_negative(metadata):
        raise ValueError("Input and annotated Target must differ")
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata = validate_sample(destination, str(sample.pipeline["commit"]))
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
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        validate_sample(temporary, str(sample.pipeline["commit"]), sample.sample_id)
        os.rename(temporary, destination)
        return "written", destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

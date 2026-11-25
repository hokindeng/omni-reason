"""Atomic five-part RV2V writer backed by canonical Metadata 1.0 validation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.append(str(REPOSITORY_ROOT))

from reference.metadata_contract.core.base import (  # noqa: E402
    compute_sample_fingerprint,
    validate_sample_directory,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        stream = next(reader)
    finally:
        reader.close()
    frames, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    width, height = stream["size"]
    return {
        "file": path.name,
        "width": width,
        "height": height,
        "fps": float(stream["fps"]),
        "num_frames": frames,
        "codec": str(stream.get("codec", "")).split(" ", 1)[0],
        "pixel_format": str(stream.get("pix_fmt", "")).split("(", 1)[0],
    }


def _reference_properties(path: Path, mime_type: str) -> dict[str, Any]:
    if mime_type.startswith("video/"):
        observed = probe_video(path)
        return {key: observed[key] for key in ("width", "height", "fps", "num_frames")}
    if mime_type.startswith("image/"):
        with Image.open(path) as image:
            return {"width": image.width, "height": image.height}
    return {}


def reference_inventory(
    references: Mapping[str, Path],
) -> list[dict[str, Any]]:
    assets = []
    for relative, source in sorted(references.items()):
        if not relative.startswith("reference/"):
            raise ValueError("Reference destination must be under reference/")
        suffix = source.suffix.lower()
        mime_type = {".mp4": "video/mp4", ".png": "image/png"}.get(suffix)
        if mime_type is None:
            raise ValueError(f"unsupported Reference media type: {suffix}")
        assets.append({
            "path": relative,
            "mime_type": mime_type,
            "bytes": source.stat().st_size,
            "sha256": sha256_file(source),
            "properties": _reference_properties(source, mime_type),
        })
    if not assets:
        raise ValueError("RV2V sample requires a non-empty Reference inventory")
    return assets


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    references: Mapping[str, Path]
    task: Mapping[str, Any]
    source: Mapping[str, Any]
    pipeline: Mapping[str, Any]
    optional: Mapping[str, Any]


def _metadata_for(sample: TaskSample, root: Path) -> dict[str, Any]:
    media = {}
    for role in ("input", "target"):
        observed = probe_video(root / f"{role}_video.mp4")
        media[role] = {
            key: observed[key]
            for key in ("file", "width", "height", "fps", "num_frames")
        }
    references = {
        relative: root / relative
        for relative in sorted(sample.references)
    }
    metadata = {
        "schema_version": "1.0",
        "sample_id": sample.sample_id,
        "task": dict(sample.task),
        "source": dict(sample.source),
        "media": media,
        "reference": {
            "directory": "reference",
            "assets": reference_inventory(references),
        },
        "pipeline": dict(sample.pipeline),
        "optional": dict(sample.optional),
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def validate_sample(
    directory: Path,
    expected_commit: str | None = None,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    validate_sample_directory(directory, expected_commit=expected_commit)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if expected_sample_id is not None and metadata["sample_id"] != expected_sample_id:
        raise ValueError("sample directory identity differs")
    if not (directory / "prompt.txt").read_text(encoding="utf-8").strip():
        raise ValueError("Prompt must be non-empty")
    probes = {
        role: probe_video(directory / f"{role}_video.mp4")
        for role in ("input", "target")
    }
    for role, observed in probes.items():
        declared = metadata["media"][role]
        if any(
            observed[key] != declared[key]
            for key in ("file", "width", "height", "num_frames")
        ) or abs(observed["fps"] - declared["fps"]) > 1e-9:
            raise ValueError(f"{role} media metadata differs")
        if not observed["codec"].startswith("h264") or observed["pixel_format"] != "yuv420p":
            raise ValueError(f"{role} must be H.264/yuv420p")
    for asset in metadata["reference"]["assets"]:
        path = directory / asset["path"]
        if asset["mime_type"].startswith("video/"):
            observed = probe_video(path)
            if any(observed[key] != asset["properties"][key] for key in ("width", "height", "num_frames")):
                raise ValueError(f"Reference video properties differ: {asset['path']}")
            if abs(observed["fps"] - asset["properties"]["fps"]) > 1e-9:
                raise ValueError(f"Reference video FPS differs: {asset['path']}")
            if not observed["codec"].startswith("h264") or observed["pixel_format"] != "yuv420p":
                raise ValueError(f"Reference video must be H.264/yuv420p: {asset['path']}")
        elif asset["mime_type"].startswith("image/"):
            with Image.open(path) as image:
                if {
                    "width": image.width,
                    "height": image.height,
                } != asset["properties"]:
                    raise ValueError(f"Reference image properties differ: {asset['path']}")
    if (directory / "input_video.mp4").read_bytes() == (directory / "target_video.mp4").read_bytes():
        raise ValueError("Input and Target must differ")
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata = validate_sample(destination, str(sample.pipeline["commit"]))
        prompt = (destination / "prompt.txt").read_text(encoding="utf-8")
        if prompt != sample.prompt.rstrip() + "\n":
            raise ValueError("existing sample Prompt differs")
        expected_assets = reference_inventory(sample.references)
        if metadata["reference"]["assets"] != expected_assets:
            raise ValueError("existing sample Reference inventory differs")
        expected = dict(metadata)
        expected["task"] = dict(sample.task)
        expected["source"] = dict(sample.source)
        expected["optional"] = dict(sample.optional)
        if metadata["identity"]["sample_fingerprint"] != compute_sample_fingerprint(expected):
            raise ValueError("existing sample identity collision")
        return "skipped", destination

    output_root.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    temporary = staging_root / sample.sample_id
    temporary.mkdir()
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(sample.prompt.rstrip() + "\n", encoding="utf-8")
        for relative, source in sorted(sample.references.items()):
            target = temporary / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        metadata = _metadata_for(sample, temporary)
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        validate_sample(temporary, str(sample.pipeline["commit"]), sample.sample_id)
        os.rename(temporary, destination)
        staging_root.rmdir()
        return "written", destination
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise

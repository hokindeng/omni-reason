"""Atomic five-part RV2V sample writer with exact resume validation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .base import compute_sample_fingerprint, validate_sample_directory

REFERENCE_PATH = "reference/overflow_status_example.mp4"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: Path, *, file: str | None = None) -> dict[str, Any]:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        stream = next(reader)
        decoded = sum(1 for _ in reader)
    finally:
        reader.close()
    width, height = map(int, stream["size"])
    fps = float(stream["fps"])
    codec = str(stream.get("codec", "")).split(" ", 1)[0]
    pixel_format = str(stream.get("pix_fmt", "")).split("(", 1)[0]
    if min(width, height, fps, decoded) <= 0:
        raise ValueError(f"invalid or partially decoded video: {path}")
    if not codec.startswith("h264") or pixel_format != "yuv420p":
        raise ValueError(
            f"video must be H.264/yuv420p, got {codec}/{pixel_format}: {path}"
        )
    return {
        "file": file or path.name,
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": decoded,
    }


def _reference_asset(path: Path) -> dict[str, Any]:
    media = probe_video(path)
    return {
        "path": REFERENCE_PATH,
        "mime_type": "video/mp4",
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "properties": {
            key: media[key] for key in ("width", "height", "fps", "num_frames")
        },
    }


def validate_sample(
    directory: Path,
    expected_commit: str,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    validate_sample_directory(directory, expected_commit=expected_commit)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if expected_sample_id is not None and metadata["sample_id"] != expected_sample_id:
        raise ValueError("metadata.sample_id differs from expected sample")
    observed = {
        role: probe_video(
            directory / f"{role}_video.mp4", file=f"{role}_video.mp4"
        )
        for role in ("input", "target")
    }
    if observed != metadata["media"]:
        raise ValueError("Input/Target media facts differ from metadata")
    for key in ("width", "height", "fps", "num_frames"):
        if observed["input"][key] != observed["target"][key]:
            raise ValueError(f"Input/Target {key} mismatch")
    reference = directory / REFERENCE_PATH
    if metadata["reference"]["assets"] != [_reference_asset(reference)]:
        raise ValueError("Reference media facts differ from metadata")
    if (directory / "input_video.mp4").read_bytes() == (
        directory / "target_video.mp4"
    ).read_bytes():
        raise ValueError("Input and Target bytes must differ")
    return metadata


def _materialize_metadata(
    metadata: dict[str, Any],
    input_video: Path,
    target_video: Path,
    reference_video: Path,
) -> None:
    metadata["media"] = {
        "input": probe_video(input_video, file="input_video.mp4"),
        "target": probe_video(target_video, file="target_video.mp4"),
    }
    metadata["reference"] = {
        "directory": "reference",
        "assets": [_reference_asset(reference_video)],
    }
    metadata["identity"] = {
        "sample_fingerprint": compute_sample_fingerprint(metadata)
    }


def write_sample(
    output_root: Path,
    sample_id: str,
    input_video: Path,
    target_video: Path,
    reference_video: Path,
    prompt: str,
    metadata: dict[str, Any],
) -> tuple[str, Path]:
    normalized_prompt = prompt.rstrip() + "\n"
    _materialize_metadata(metadata, input_video, target_video, reference_video)
    destination = output_root / sample_id
    if destination.exists():
        observed = validate_sample(
            destination, metadata["pipeline"]["commit"], sample_id
        )
        media_match = all(
            sha256_file(destination / relative) == sha256_file(source)
            for relative, source in (
                ("input_video.mp4", input_video),
                ("target_video.mp4", target_video),
                (REFERENCE_PATH, reference_video),
            )
        )
        if (
            observed != metadata
            or not media_match
            or (destination / "prompt.txt").read_text(encoding="utf-8")
            != normalized_prompt
        ):
            raise FileExistsError(
                f"existing sample differs; refusing overwrite: {sample_id}"
            )
        return "skipped", destination

    output_root.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{sample_id}.", dir=output_root)
    )
    temporary = temporary_root / sample_id
    try:
        temporary.mkdir()
        (temporary / "reference").mkdir()
        shutil.copyfile(input_video, temporary / "input_video.mp4")
        shutil.copyfile(target_video, temporary / "target_video.mp4")
        shutil.copyfile(reference_video, temporary / REFERENCE_PATH)
        (temporary / "prompt.txt").write_text(normalized_prompt, encoding="utf-8")
        _materialize_metadata(
            metadata,
            temporary / "input_video.mp4",
            temporary / "target_video.mp4",
            temporary / REFERENCE_PATH,
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        validate_sample(temporary, metadata["pipeline"]["commit"], sample_id)
        os.rename(temporary, destination)
        temporary_root.rmdir()
        return "written", destination
    except Exception:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise

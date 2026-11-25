"""Four-file sample creation, validation, and atomic local publication."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .catalog import Candidate
from .config import DEFAULT_CONFIG, PipelineConfig
from .render import RenderStats


CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def probe_video(path: Path) -> dict[str, Any]:
    executable = shutil.which("ffprobe")
    if executable is None:
        from imageio_ffmpeg import count_frames_and_secs, read_frames

        reader = read_frames(str(path), pix_fmt="rgb24")
        metadata = next(reader)
        decoded_frames = sum(1 for _frame in reader)
        counted_frames, _seconds = count_frames_and_secs(str(path))
        if decoded_frames != counted_frames:
            raise ValueError(f"complete decode/count mismatch: {path}")
        return {
            "width": int(metadata["size"][0]),
            "height": int(metadata["size"][1]),
            "fps": float(metadata["fps"]),
            "num_frames": int(counted_frames),
            "codec_name": str(metadata["codec"]).split()[0],
            "profile": None,
            "pix_fmt": str(metadata["pix_fmt"]).split("(", 1)[0],
        }
    result = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout)["streams"]
    video = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if len(video) != 1 or audio:
        raise ValueError(f"sample media must contain one video and no audio: {path}")
    stream = video[0]
    rate = Fraction(stream["avg_frame_rate"])
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(rate),
        "num_frames": int(stream["nb_frames"]),
        "codec_name": stream.get("codec_name"),
        "profile": stream.get("profile"),
        "pix_fmt": stream.get("pix_fmt"),
    }


def build_metadata(
    candidate: Candidate,
    stats: RenderStats,
    *,
    commit: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    media_item = {
        "width": config.width,
        "height": config.height,
        "fps": config.fps,
        "num_frames": candidate.num_frames,
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": config.modality,
        },
        "source": {
            "dataset": config.source_dataset,
            "split": str(candidate.source_row["motion"]),
            "sample_id": candidate.source_id,
            "uri": candidate.source_uri(config),
        },
        "media": {
            "input": {"file": "input_video.mp4", **media_item},
            "target": {"file": "target_video.mp4", **media_item},
        },
        "pipeline": {
            "name": config.pipeline_name,
            "version": config.pipeline_version,
            "commit": commit,
        },
        "optional": stats.optional_dict(candidate),
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def write_control_files(
    directory: Path,
    metadata: dict[str, Any],
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    (directory / "prompt.txt").write_bytes(config.prompt.encode("utf-8"))
    (directory / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def validate_sample(
    directory: str | Path,
    *,
    expected_candidate: Candidate,
    expected_commit: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    path = Path(directory)
    observed = {item.name for item in path.iterdir() if item.is_file()}
    if observed != CANONICAL_FILES:
        raise ValueError(f"sample must contain exactly four canonical files: {path}")
    for name in CANONICAL_FILES:
        if (path / name).stat().st_size <= 0:
            raise ValueError(f"sample contains an empty file: {path / name}")
    if (path / "prompt.txt").read_bytes() != config.prompt.encode("utf-8"):
        raise ValueError("Prompt bytes do not match the frozen task Prompt")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_candidate.sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["source"]["sample_id"] != expected_candidate.source_id:
        raise ValueError("sample source identity does not match candidate")
    optional = metadata["optional"]
    if (
        optional["candidate_index"] != expected_candidate.candidate_index
        or optional["segment_index"] != expected_candidate.segment_index
        or optional["first_frame_id"] != expected_candidate.frame_ids[0]
        or optional["last_frame_id"] != expected_candidate.frame_ids[-1]
    ):
        raise ValueError("sample candidate/window identity drift")
    probes = {
        role: probe_video(path / f"{role}_video.mp4")
        for role in ("input", "target")
    }
    for role, probe in probes.items():
        if (
            probe["width"],
            probe["height"],
            probe["fps"],
            probe["num_frames"],
            probe["codec_name"],
            probe["pix_fmt"],
        ) != (
            config.width,
            config.height,
            config.fps,
            expected_candidate.num_frames,
            "h264",
            config.video_pixel_format,
        ):
            raise ValueError(f"{role} media contract mismatch: {probe}")
        declared = metadata["media"][role]
        if any(declared[name] != probe[name] for name in ("width", "height", "fps", "num_frames")):
            raise ValueError(f"{role} metadata/media mismatch")
    return {"metadata": metadata, "media": probes}


def atomic_publish_local(temporary: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing sample: {destination}")
    os.replace(temporary, destination)


def temporary_sample_directory(output_root: Path, sample_id: str) -> tempfile.TemporaryDirectory[str]:
    output_root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(
        prefix=f".{sample_id}.",
        suffix=".tmp",
        dir=output_root,
    )

"""Package BurstFlicker-S frame windows into deterministic paired V2V samples."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    DATASET_NAME,
    DATASET_VERSION,
    ENCODE_CRF,
    ENCODE_PRESET,
    NATIVE_HEIGHT,
    NATIVE_WIDTH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PRESENTATION_FPS,
    PROMPT,
    RAW_PREFIX,
    SOURCE_SPLIT,
    TASK_ID,
    TASK_NAME,
    WINDOW_LENGTH,
)
from .inventory import Candidate, inventory, inventory_digest, select_ordinals

FOUR_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def _concat_line(path: Path) -> str:
    return "file '" + str(path.resolve()).replace("'", "'\\''") + "'\n"


def _video_filter(candidate: Candidate) -> str:
    filters = [
        f"fps={PRESENTATION_FPS}",
        f"scale={NATIVE_WIDTH}:{NATIVE_HEIGHT}:force_original_aspect_ratio=decrease:flags=lanczos",
        f"pad={NATIVE_WIDTH}:{NATIVE_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black",
        "setsar=1",
    ]
    if candidate.orientation == "clockwise_90":
        filters.append("transpose=clock")
    filters.append("format=yuv420p")
    return ",".join(filters)


def _encode(frames: tuple[Path, ...], output: Path, candidate: Candidate) -> None:
    if len(frames) != WINDOW_LENGTH:
        raise ValueError("encoder requires exactly six frames")
    with tempfile.NamedTemporaryFile("w", suffix=".ffconcat", encoding="utf-8") as manifest:
        manifest.write("ffconcat version 1.0\n")
        for frame in frames:
            manifest.write(_concat_line(frame))
            manifest.write(f"duration {1 / PRESENTATION_FPS:.12f}\n")
        manifest.write(_concat_line(frames[-1]))
        manifest.flush()
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                manifest.name,
                "-frames:v",
                str(WINDOW_LENGTH),
                "-an",
                "-vf",
                _video_filter(candidate),
                "-c:v",
                "libx264",
                "-preset",
                ENCODE_PRESET,
                "-crf",
                str(ENCODE_CRF),
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                "-g",
                str(WINDOW_LENGTH),
                "-keyint_min",
                str(WINDOW_LENGTH),
                "-sc_threshold",
                "0",
                "-movflags",
                "+faststart",
                "-video_track_timescale",
                "90000",
                "-map_metadata",
                "-1",
                str(output),
            ],
            check=True,
        )


def _probe(path: Path) -> dict[str, Any]:
    payload = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_read_frames,nb_frames,pix_fmt,codec_name",
                "-of",
                "json",
                str(path),
            ],
            text=True,
        )
    )
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    stream = streams[0]
    numerator, denominator = stream["r_frame_rate"].split("/", 1)
    frames = stream.get("nb_frames") or stream.get("nb_read_frames")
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
    }


def _stream_types(path: Path) -> list[str]:
    payload = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "json",
                str(path),
            ],
            text=True,
        )
    )
    return [str(stream.get("codec_type")) for stream in payload.get("streams", [])]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_sample(
    directory: Path,
    expected_commit: str,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    names = {path.name for path in directory.iterdir()}
    if names != FOUR_FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    if any((directory / name).stat().st_size == 0 for name in FOUR_FILES):
        raise ValueError("required file is empty")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or directory.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    probes = {role: _probe(directory / f"{role}_video.mp4") for role in ("input", "target")}
    for role, observed in probes.items():
        if _stream_types(directory / f"{role}_video.mp4") != ["video"]:
            raise ValueError(f"{role} must contain exactly one video stream and no audio")
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata")
        if abs(observed["fps"] - float(declared["fps"])) > 1e-9:
            raise ValueError(f"{role} fps differs from metadata")
        if observed["codec"] != "h264" or observed["pixel_format"] != "yuv420p":
            raise ValueError(f"{role} must be browser-safe H.264 yuv420p")
        if observed["num_frames"] != WINDOW_LENGTH or observed["fps"] != PRESENTATION_FPS:
            raise ValueError(f"{role} must be six frames at the declared 6 FPS")
    for key in ("width", "height", "fps", "num_frames"):
        if probes["input"][key] != probes["target"][key]:
            raise ValueError(f"Input/Target {key} mismatch")
    expected_geometry = (
        (NATIVE_HEIGHT, NATIVE_WIDTH)
        if metadata["optional"]["orientation_transform"] == "clockwise_90"
        else (NATIVE_WIDTH, NATIVE_HEIGHT)
    )
    if (probes["input"]["width"], probes["input"]["height"]) != expected_geometry:
        raise ValueError("video geometry does not match the declared orientation")
    if _sha256(directory / "input_video.mp4") == _sha256(directory / "target_video.mp4"):
        raise ValueError("Input and Target videos must differ")
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("Prompt mismatch")
    return metadata


def _write_sample(
    candidate: Candidate,
    output_root: Path,
    sample_id: str,
    commit: str,
    source_inventory_sha256: str,
) -> str:
    task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
    source = {
        "dataset": DATASET_NAME,
        "split": SOURCE_SPLIT,
        "sample_id": candidate.source_sample_id,
        "uri": (
            f"{RAW_PREFIX}/BurstFlicker/BurstFlicker-S/"
            f"train-resize/input/{candidate.source_id}/"
        ),
    }
    optional = {
        "dataset_version": DATASET_VERSION,
        "source_sequence_id": candidate.source_id,
        "window_start_zero_based": candidate.window_start,
        "source_frame_names": [path.name for path in candidate.input_frames],
        "source_frame_sha256": list(candidate.input_sha256),
        "clean_gt_filename": candidate.clean_gt.name,
        "clean_gt_sha256": candidate.clean_gt_sha256,
        "source_record_sha256": candidate.source_record_sha256,
        "source_inventory_sha256": source_inventory_sha256,
        "orientation_transform": candidate.orientation,
        "band_axis": candidate.band_axis,
        "target_construction": "publisher clean GT frame repeated for six frames",
        "presentation_fps": PRESENTATION_FPS,
    }
    destination = output_root / sample_id
    if destination.exists():
        metadata = _validate_sample(destination, commit)
        expected = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": task,
            "source": source,
            "media": metadata["media"],
            "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        expected["identity"]["sample_fingerprint"] = compute_sample_fingerprint(expected)
        if metadata["identity"] != expected["identity"]:
            raise ValueError(f"existing sample identity collision: {sample_id}")
        return "skipped"

    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=output_root))
    try:
        input_video = temporary / "input_video.mp4"
        target_video = temporary / "target_video.mp4"
        _encode(candidate.input_frames, input_video, candidate)
        _encode(tuple(candidate.clean_gt for _ in range(WINDOW_LENGTH)), target_video, candidate)
        input_probe = _probe(input_video)
        target_probe = _probe(target_video)
        media_keys = ("file", "width", "height", "fps", "num_frames")
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": task,
            "source": source,
            "media": {
                "input": {key: input_probe[key] for key in media_keys},
                "target": {key: target_probe[key] for key in media_keys},
            },
            "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        _validate_sample(temporary, commit, sample_id)
        os.rename(temporary, destination)
        return "written"
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def generate(
    source_root: Path,
    output_root: Path,
    commit: str,
    generation_scope: str,
    *,
    ordinals: list[int] | None = None,
    num_samples: int | None = None,
    inventory_json: Path | None = None,
) -> dict[str, Any]:
    result = inventory(source_root)
    digest = inventory_digest(result.document)
    selected = select_ordinals(len(result.candidates), generation_scope, ordinals, num_samples)
    if inventory_json is not None:
        inventory_json.parent.mkdir(parents=True, exist_ok=True)
        inventory_json.write_text(
            json.dumps(result.document, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    counts = {"written": 0, "skipped": 0}
    sample_ids: list[str] = []
    for ordinal in selected:
        candidate = result.candidates[ordinal]
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal + 1:09d}"
        status = _write_sample(candidate, output_root, sample_id, commit, digest)
        counts[status] += 1
        sample_ids.append(sample_id)
    return {
        "schema": "task441-generation-summary/1",
        "generation_scope": generation_scope,
        "candidate_count": len(result.candidates),
        "expected_full_samples": len(result.candidates),
        "selected_count": len(selected),
        "written": counts["written"],
        "skipped": counts["skipped"],
        "source_inventory_sha256": digest,
        "sample_ids": sample_ids,
    }

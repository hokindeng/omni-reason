from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Union

import numpy as np
from PIL import Image

from core.base import (
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)

from .config import (
    FPS,
    MARKER_COLOR_RGB,
    MARKER_OUTLINE_RGB,
    MARKER_OUTLINE_WIDTH,
    MODALITY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEXT,
    QUERY_MODE,
    REFERENCE_PATH,
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
    canonical_sample_id,
    marker_radius,
)
from .media import probe_mp4, write_mp4
from .render import render_query_frame, render_target_frames
from .source import sha256_file
from .tapvid import TrackCandidate, visible_pixel_centers


ROOT_ENTRIES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference",
}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_rgb(frames: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(tuple(frames.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(np.ascontiguousarray(frames).tobytes())
    return digest.hexdigest()


def _reference_bytes(candidate: TrackCandidate) -> bytes:
    centers = visible_pixel_centers(candidate)
    marked = render_query_frame(candidate.frames[0], centers[0])
    output = io.BytesIO()
    Image.fromarray(marked).save(
        output,
        format="PNG",
        optimize=False,
        compress_level=9,
    )
    return output.getvalue()


def _media(role: str, candidate: TrackCandidate) -> dict[str, Any]:
    height, width = candidate.frames.shape[1:3]
    return {
        "file": f"{role}_video.mp4",
        "width": int(width),
        "height": int(height),
        "fps": FPS,
        "num_frames": int(candidate.frames.shape[0]),
    }


def _semantic_optional(candidate: TrackCandidate) -> dict[str, Any]:
    centers = visible_pixel_centers(candidate)
    height, width = candidate.frames.shape[1:3]
    radius = marker_radius(width, height)
    return {
        "candidate_ordinal": candidate.ordinal,
        "dataset_order": 0 if candidate.example.spec.key == "davis" else 1,
        "source_video_order": candidate.example.video_order,
        "source_video_id": candidate.example.source_video_id,
        "source_track_index": candidate.track_index,
        "query_mode": QUERY_MODE,
        "source_query_frame": candidate.source_query_frame,
        "output_query_frame": 0,
        "source_frame_count": int(candidate.example.frames.shape[0]),
        "output_frame_count": int(candidate.frames.shape[0]),
        "source_rgb_sha256": _sha256_rgb(candidate.frames),
        "raw_archive": {
            "uri": candidate.example.spec.archive_uri,
            "bytes": candidate.example.spec.archive_bytes,
            "sha256": candidate.example.spec.archive_sha256,
            "version_id": candidate.example.spec.archive_version_id,
        },
        "coordinate_contract": {
            "source_space": "normalized_xy",
            "pixel_mapping": "half_up(value_times_extent)_then_clip",
            "visible_pixel_centers": centers,
        },
        "visibility_contract": {
            "source_flag": "occluded",
            "visible_when": "occluded=false",
            "occluded": [bool(value) for value in candidate.occluded],
            "marker_on_occluded_frames": False,
        },
        "render_contract": {
            "history": "none",
            "connect_across_occlusion": False,
            "inner_rgb": list(MARKER_COLOR_RGB),
            "outer_rgb": list(MARKER_OUTLINE_RGB),
            "radius_px": radius,
            "outline_width_px": MARKER_OUTLINE_WIDTH,
        },
    }


def _expected_metadata(
    candidate: TrackCandidate,
    commit: str,
    reference_bytes: bytes,
    input_sha256: str,
    target_sha256: str,
) -> dict[str, Any]:
    sample_id = canonical_sample_id(candidate.ordinal)
    height, width = candidate.frames.shape[1:3]
    optional = _semantic_optional(candidate)
    optional["input_video_sha256"] = input_sha256
    optional["target_video_sha256"] = target_sha256
    metadata = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": MODALITY},
        "source": {
            "dataset": f"{SOURCE_DATASET}/{candidate.example.spec.key}",
            "split": candidate.example.spec.split,
            "sample_id": candidate.sample_source_id,
            "uri": candidate.example.spec.archive_uri,
        },
        "media": {
            "input": _media("input", candidate),
            "target": _media("target", candidate),
        },
        "reference": {
            "directory": "reference",
            "assets": [
                {
                    "path": REFERENCE_PATH,
                    "mime_type": "image/png",
                    "bytes": len(reference_bytes),
                    "sha256": _sha256_bytes(reference_bytes),
                    "properties": {"width": int(width), "height": int(height)},
                }
            ],
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _require_video_digests(directory: Path, metadata: dict[str, Any]) -> None:
    optional = metadata["optional"]
    for role in ("input", "target"):
        field = f"{role}_video_sha256"
        declared = optional.get(field)
        observed = sha256_file(directory / f"{role}_video.mp4")
        if declared != observed:
            raise ValueError(f"{role} video SHA-256 differs from Metadata")
    if optional["input_video_sha256"] == optional["target_video_sha256"]:
        raise ValueError("Input and Target video bytes must differ")


def _require_media_contract(directory: Path, metadata: dict[str, Any]) -> None:
    probes: dict[str, dict[str, Any]] = {}
    for role in ("input", "target"):
        probe = probe_mp4(directory / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for field in ("width", "height", "num_frames"):
            if probe[field] != declared[field]:
                raise ValueError(f"{role} video {field} differs from Metadata")
        if abs(probe["fps"] - float(declared["fps"])) > 1e-9:
            raise ValueError(f"{role} video FPS differs from Metadata")
        expected_duration = declared["num_frames"] / float(declared["fps"])
        if abs(probe["duration_seconds"] - expected_duration) > 1.0 / float(
            declared["fps"]
        ):
            raise ValueError(f"{role} video duration differs from Metadata")
        if probe["codec"] != "h264":
            raise ValueError(f"{role} video must use H.264")
        if not str(probe["pixel_format"]).startswith("yuv420p"):
            raise ValueError(f"{role} video must use browser-compatible yuv420p")
        if probe["rotation"] != 0:
            raise ValueError(f"{role} video must not carry rotation metadata")
        probes[role] = probe
    comparable = ("width", "height", "fps", "num_frames", "duration_seconds")
    if any(probes["input"][field] != probes["target"][field] for field in comparable):
        raise ValueError("Input and Target media timelines or geometry differ")


def validate_sample(
    directory: str | Path,
    *,
    expected_commit: str,
    expected_candidate: TrackCandidate | None = None,
    probe_media: bool = True,
) -> dict[str, Any]:
    root = Path(directory)
    if {path.name for path in root.iterdir()} != ROOT_ENTRIES:
        raise ValueError("sample root does not match the five-part RV2V contract")
    validate_sample_directory(root, expected_commit=expected_commit)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=root.name,
        expected_commit=expected_commit,
    )
    if (root / "prompt.txt").read_text(encoding="utf-8") != PROMPT_TEXT + "\n":
        raise ValueError("Prompt differs from the exact Task 322 contract")
    assets = metadata["reference"]["assets"]
    if (
        len(assets) != 1
        or assets[0]["path"] != REFERENCE_PATH
        or assets[0]["mime_type"] != "image/png"
    ):
        raise ValueError("sample must declare exactly reference/query_frame.png")
    _require_video_digests(root, metadata)
    if probe_media:
        _require_media_contract(root, metadata)
    if expected_candidate is not None:
        expected_sample_id = canonical_sample_id(expected_candidate.ordinal)
        if root.name != expected_sample_id:
            raise ValueError("existing sample uses a different candidate ordinal")
        expected_reference = _reference_bytes(expected_candidate)
        if (root / REFERENCE_PATH).read_bytes() != expected_reference:
            raise ValueError("query-frame Reference differs from the source candidate")
        expected_semantics = _semantic_optional(expected_candidate)
        observed_semantics = {
            key: value
            for key, value in metadata["optional"].items()
            if key not in {"input_video_sha256", "target_video_sha256"}
        }
        if observed_semantics != expected_semantics:
            raise ValueError("existing sample semantics collide with the source candidate")
        expected_source = {
            "dataset": (
                f"{SOURCE_DATASET}/{expected_candidate.example.spec.key}"
            ),
            "split": expected_candidate.example.spec.split,
            "sample_id": expected_candidate.sample_source_id,
            "uri": expected_candidate.example.spec.archive_uri,
        }
        if metadata["source"] != expected_source:
            raise ValueError("existing sample source identity differs")
        expected_media = {
            "input": _media("input", expected_candidate),
            "target": _media("target", expected_candidate),
        }
        if metadata["media"] != expected_media:
            raise ValueError("existing sample media declaration differs")
    return metadata


VideoWriter = Callable[[np.ndarray, Union[str, Path], float], None]


def write_sample(
    candidate: TrackCandidate,
    output_root: str | Path,
    commit: str,
    *,
    video_writer: VideoWriter = write_mp4,
    probe_media: bool = True,
) -> tuple[str, Path]:
    destination_root = Path(output_root)
    sample_id = canonical_sample_id(candidate.ordinal)
    destination = destination_root / sample_id
    if destination.exists():
        validate_sample(
            destination,
            expected_commit=commit,
            expected_candidate=candidate,
            probe_media=probe_media,
        )
        return "skipped", destination

    frames = np.ascontiguousarray(candidate.frames)
    centers = visible_pixel_centers(candidate)
    target_frames = render_target_frames(frames, centers)
    reference_bytes = _reference_bytes(candidate)

    destination_root.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(prefix=".task322-rv2v.", dir=destination_root)
    )
    temporary = staging_root / sample_id
    temporary.mkdir()
    try:
        video_writer(frames, temporary / "input_video.mp4", FPS)
        video_writer(target_frames, temporary / "target_video.mp4", FPS)
        reference_root = temporary / "reference"
        reference_root.mkdir()
        (temporary / REFERENCE_PATH).write_bytes(reference_bytes)
        (temporary / "prompt.txt").write_text(PROMPT_TEXT + "\n", encoding="utf-8")
        input_sha256 = sha256_file(temporary / "input_video.mp4")
        target_sha256 = sha256_file(temporary / "target_video.mp4")
        metadata = _expected_metadata(
            candidate,
            commit,
            reference_bytes,
            input_sha256,
            target_sha256,
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(
            temporary,
            expected_commit=commit,
            expected_candidate=candidate,
            probe_media=probe_media,
        )
        os.rename(temporary, destination)
        staging_root.rmdir()
        return "written", destination
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise


def _validate_selection(
    num_samples: int | None,
    ordinals: list[int] | None,
) -> tuple[int | None, set[int] | None]:
    if num_samples is not None and ordinals is not None:
        raise ValueError("num_samples and ordinals are mutually exclusive")
    if num_samples is not None and (
        isinstance(num_samples, bool) or num_samples < 0
    ):
        raise ValueError("num_samples must be non-negative")
    if ordinals is None:
        return num_samples, None
    if ordinals != sorted(ordinals) or len(ordinals) != len(set(ordinals)):
        raise ValueError("candidate ordinals must be sorted and unique")
    if any(isinstance(value, bool) or value < 0 for value in ordinals):
        raise ValueError("candidate ordinals must be non-negative integers")
    return None, set(ordinals)


def generate(
    candidates: Iterable[TrackCandidate],
    output_root: str | Path,
    commit: str,
    *,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    video_writer: VideoWriter = write_mp4,
    probe_media: bool = True,
) -> dict[str, Any]:
    first_n, requested = _validate_selection(num_samples, ordinals)
    written = skipped = selected = 0
    observed_ordinals: list[int] = []
    for candidate in candidates:
        include = requested is None or candidate.ordinal in requested
        if first_n is not None:
            include = candidate.ordinal < first_n
            if candidate.ordinal >= first_n:
                break
        elif requested and candidate.ordinal > max(requested):
            break
        if not include:
            continue
        status, _ = write_sample(
            candidate,
            output_root,
            commit,
            video_writer=video_writer,
            probe_media=probe_media,
        )
        selected += 1
        observed_ordinals.append(candidate.ordinal)
        if status == "written":
            written += 1
        else:
            skipped += 1
    if requested is not None and set(observed_ordinals) != requested:
        missing = sorted(requested - set(observed_ordinals))
        raise ValueError(f"requested candidate ordinals were not found: {missing}")
    if first_n is not None and selected != first_n:
        raise ValueError(
            f"source produced only {selected} eligible candidates for first-N {first_n}"
        )
    return {
        "schema": "task322-generation-result/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "selected": selected,
        "written": written,
        "skipped": skipped,
        "ordinals": observed_ordinals,
    }

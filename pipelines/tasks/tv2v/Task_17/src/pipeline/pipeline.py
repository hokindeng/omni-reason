"""Deterministic SimB train/test HDF5 to canonical TV2V conversion."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import h5py
import numpy as np

from core.base import (
    SampleExistsError,
    TaskSample,
    archive_existing_sample,
    media_info,
    sample_fingerprint,
    temporary_directory,
    validate_pipeline_commit,
    validate_sample,
    write_sample,
)
from src.pipeline.config import (
    BALLS_PER_FRAME,
    BALL_STATE_COMPONENTS,
    DATASET_DIRECTORY,
    INPUT_FRAME_START,
    INPUT_FRAME_STOP,
    OUTPUT_FPS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_URI_PREFIX,
    RAW_SPLIT_SAMPLE_COUNTS,
    SOURCE_CHANNELS,
    SOURCE_DATASET,
    SOURCE_FRAMES,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    TARGET_FRAME_START,
    TARGET_FRAME_STOP,
    TASK_ID,
    TASK_NAME,
    canonical_sample_id,
    canonicalize_splits,
)


class SourceFormatError(ValueError):
    """Raised when a supplied SimB file is not the documented train/test layout."""


@dataclass(frozen=True)
class Candidate:
    split: str
    source_index: int
    source_path: Path
    source_uri: str


@dataclass
class GenerationSummary:
    candidates: int = 0
    generated: int = 0
    skipped: int = 0
    failed: int = 0


def _find_dataset(handle: h5py.File, key: str) -> h5py.Dataset:
    """Find a named array in ordinary HDF5 or in a hickle-created nested group."""

    direct_paths = (key, f"data/{key}", f"root/{key}")
    for path in direct_paths:
        if path in handle and isinstance(handle[path], h5py.Dataset):
            return handle[path]

    matches: list[h5py.Dataset] = []

    def visitor(name: str, value: object) -> None:
        # Hickle v5 stores a mapping item as data/'X'/data (the inner ``data``
        # dataset holds the array), while some older files use data/"X". Match
        # either representation without assuming that the HDF5 leaf is the
        # original mapping key.
        if not isinstance(value, h5py.Dataset):
            return
        components = [component.strip("'\"") for component in name.split("/")]
        if components[-1] == key or key in components[:-1]:
            matches.append(value)

    handle.visititems(visitor)
    if len(matches) != 1:
        available: list[str] = []

        def list_datasets(name: str, value: object) -> None:
            if isinstance(value, h5py.Dataset):
                available.append(name)

        handle.visititems(list_datasets)
        raise SourceFormatError(
            f"could not uniquely find '{key}' in {handle.filename}; available datasets: {available}"
        )
    return matches[0]


def _split_path(raw_root: Path, split: str) -> Path:
    path = Path(raw_root) / f"{split}.hkl"
    if not path.is_file():
        raise FileNotFoundError(f"expected SimB {split}.hkl under raw root: {path}")
    return path


def split_count(source_path: Path, split: str) -> int:
    with h5py.File(source_path, "r") as handle:
        source_frames = _find_dataset(handle, "X")
        if source_frames.ndim != 5:
            raise SourceFormatError(f"{source_path}: X must be N×T×H×W×C, got {source_frames.shape}")
        if tuple(source_frames.shape[1:]) != (
            SOURCE_FRAMES,
            SOURCE_HEIGHT,
            SOURCE_WIDTH,
            SOURCE_CHANNELS,
        ):
            raise SourceFormatError(
                f"{source_path}: expected X shape N×100×64×64×3, got {source_frames.shape}"
            )
        count = int(source_frames.shape[0])
        expected_count = RAW_SPLIT_SAMPLE_COUNTS[split]
        if count != expected_count:
            raise SourceFormatError(
                f"{source_path}: expected {expected_count} canonical {split} sequences, got {count}"
            )
        return count


def candidates_from_raw(
    raw_root: Path,
    splits: Sequence[str],
    *,
    raw_uri_prefix: str = RAW_URI_PREFIX,
) -> list[Candidate]:
    selected_splits = canonicalize_splits(list(splits))
    candidates: list[Candidate] = []
    for split in selected_splits:
        source_path = _split_path(raw_root, split)
        source_uri = f"{raw_uri_prefix.rstrip('/')}/{source_path.name}"
        for source_index in range(split_count(source_path, split)):
            candidates.append(
                Candidate(
                    split=split,
                    source_index=source_index,
                    source_path=source_path,
                    source_uri=source_uri,
                )
            )
    return candidates


def _array_to_json(value: np.ndarray | np.generic | Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _collision_frames(annotation: np.ndarray) -> list[int]:
    """Derive frame indices without discarding the original annotation stored in metadata."""

    values = np.asarray(annotation)
    if values.ndim == 0:
        frame = int(values.item())
        return [frame] if 0 <= frame < SOURCE_FRAMES else []
    if values.ndim == 1 and values.shape[0] == SOURCE_FRAMES:
        return [index for index, value in enumerate(values) if bool(value)]
    if values.ndim > 1 and values.shape[0] == SOURCE_FRAMES:
        return [index for index in range(SOURCE_FRAMES) if bool(np.any(values[index]))]
    flattened = values.reshape(-1)
    if np.issubdtype(flattened.dtype, np.integer) and np.all((0 <= flattened) & (flattened < SOURCE_FRAMES)):
        return sorted({int(value) for value in flattened})
    return []


def _load_candidate(candidate: Candidate) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(candidate.source_path, "r") as handle:
        frames = np.asarray(_find_dataset(handle, "X")[candidate.source_index])
        ball_state = np.asarray(_find_dataset(handle, "y")[candidate.source_index])
        collision_flags = np.asarray(_find_dataset(handle, "colf")[candidate.source_index])
    if frames.shape != (SOURCE_FRAMES, SOURCE_HEIGHT, SOURCE_WIDTH, SOURCE_CHANNELS):
        raise SourceFormatError(
            f"{candidate.source_path} item {candidate.source_index}: expected 100×64×64×3 frames, got {frames.shape}"
        )
    if ball_state.shape != (SOURCE_FRAMES, BALLS_PER_FRAME, len(BALL_STATE_COMPONENTS)):
        raise SourceFormatError(
            f"{candidate.source_path} item {candidate.source_index}: y must be "
            f"100×{BALLS_PER_FRAME}×{len(BALL_STATE_COMPONENTS)} ball state values, got {ball_state.shape}"
        )
    if collision_flags.shape != (SOURCE_FRAMES,):
        raise SourceFormatError(
            f"{candidate.source_path} item {candidate.source_index}: colf must be 100 per-frame flags, got {collision_flags.shape}"
        )
    if not np.isfinite(ball_state).all():
        raise SourceFormatError(f"{candidate.source_path} item {candidate.source_index}: y contains non-finite state values")
    if collision_flags.dtype != np.bool_:
        raise SourceFormatError(
            f"{candidate.source_path} item {candidate.source_index}: colf must be boolean, got {collision_flags.dtype}"
        )
    return _as_rgb_uint8(frames), ball_state, collision_flags


def _as_rgb_uint8(frames: np.ndarray) -> np.ndarray:
    if frames.dtype == np.uint8:
        return frames
    converted = np.asarray(frames, dtype=np.float32)
    if converted.size == 0 or not np.isfinite(converted).all():
        raise SourceFormatError("source frame array contains no finite RGB pixels")
    if float(converted.min()) >= 0.0 and float(converted.max()) <= 1.0:
        converted *= 255.0
    return np.clip(np.rint(converted), 0, 255).astype(np.uint8)


def _encode_h264(frames: np.ndarray, destination: Path) -> None:
    height, width = frames.shape[1:3]
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(OUTPUT_FPS),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        f"scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:flags=neighbor",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    try:
        subprocess.run(command, input=frames.tobytes(), check=True, capture_output=True)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg with libx264 is required on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffmpeg failed to encode {destination.name}: {exc.stderr.decode().strip()}") from exc


def _sample_metadata(
    candidate: Candidate,
    sample_id: str,
    ball_state: np.ndarray,
    collision_flags: np.ndarray,
    input_media: Mapping[str, Any],
    target_media: Mapping[str, Any],
    pipeline_commit: str,
) -> dict[str, Any]:
    optional = {
        "annotations": {
            "per_frame_ball_state": _array_to_json(ball_state),
            "per_frame_collision_flags": _array_to_json(collision_flags.astype(bool)),
            "collision_frames": _collision_frames(collision_flags),
        },
    }
    input_declared = {
        "file": "input_video.mp4",
        "width": input_media["width"],
        "height": input_media["height"],
        "fps": input_media["fps"],
        "num_frames": input_media["num_frames"],
    }
    target_declared = {
        "file": "target_video.mp4",
        "width": target_media["width"],
        "height": target_media["height"],
        "fps": target_media["fps"],
        "num_frames": target_media["num_frames"],
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": candidate.split,
            "sample_id": f"{candidate.split}:{candidate.source_index:06d}",
            "uri": candidate.source_uri,
        },
        "media": {"input": input_declared, "target": target_declared},
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": validate_pipeline_commit(pipeline_commit),
        },
        "optional": optional,
        "identity": {},
    }
    metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
    return metadata


def _is_finite_number(value: object) -> bool:
    """Return whether a JSON annotation value is a finite non-boolean number."""

    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _source_identity(metadata: Mapping[str, Any], sample_directory: Path) -> tuple[str, int, str]:
    """Validate and return the canonical SimB Raw split/index/URI for one sample."""

    source = metadata.get("source")
    if not isinstance(source, Mapping):
        raise SourceFormatError(f"{sample_directory.name}: metadata.source must be an object")
    if source.get("dataset") != SOURCE_DATASET:
        raise SourceFormatError(f"{sample_directory.name}: metadata.source.dataset must be {SOURCE_DATASET!r}")
    split = source.get("split")
    if split not in RAW_SPLIT_SAMPLE_COUNTS:
        raise SourceFormatError(f"{sample_directory.name}: source.split must be train or test, got {split!r}")
    source_identifier = source.get("sample_id")
    if not isinstance(source_identifier, str):
        raise SourceFormatError(f"{sample_directory.name}: source.sample_id must be a canonical string")
    source_split, separator, source_index_text = source_identifier.partition(":")
    if (
        source_split != split
        or not separator
        or len(source_index_text) != 6
        or not source_index_text.isdecimal()
    ):
        raise SourceFormatError(
            f"{sample_directory.name}: source.sample_id must use source.split plus a six-digit source index"
        )
    source_index = int(source_index_text)
    if source_identifier != f"{split}:{source_index:06d}":
        raise SourceFormatError(f"{sample_directory.name}: source.sample_id must use a zero-padded source index")
    try:
        sample_id = canonical_sample_id(split, source_index)
    except ValueError as exc:
        raise SourceFormatError(f"{sample_directory.name}: {exc}") from exc
    if metadata.get("sample_id") != sample_id or sample_directory.name != sample_id:
        raise SourceFormatError(f"{sample_directory.name}: expected canonical sample ID {sample_id}")
    expected_uri = f"{RAW_URI_PREFIX}/{split}.hkl"
    source_uri = source.get("uri")
    if source_uri != expected_uri:
        raise SourceFormatError(f"{sample_directory.name}: source.uri must identify {expected_uri}")
    return split, source_index, source_uri


def validate_task17_sample(
    sample_directory: Path,
    *,
    expected_candidate: Candidate | None = None,
    expected_pipeline_commit: str | None = None,
) -> None:
    """Validate the complete Task 17 contract, optionally binding a sample to its candidate.

    This is intentionally shared by resume and the standalone dataset verifier. A sample that is
    structurally canonical but refers to a different Raw record must never be silently skipped.
    """

    sample_directory = Path(sample_directory)
    measured = validate_sample(sample_directory, expected_pipeline_commit=expected_pipeline_commit)
    metadata = json.loads((sample_directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("task") != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise SourceFormatError(f"{sample_directory.name}: metadata.task does not declare Task 17 V2V")
    pipeline = metadata.get("pipeline")
    if not isinstance(pipeline, Mapping) or pipeline.get("name") != PIPELINE_NAME or pipeline.get("version") != PIPELINE_VERSION:
        raise SourceFormatError(
            f"{sample_directory.name}: metadata.pipeline must identify {PIPELINE_NAME} {PIPELINE_VERSION}"
        )
    validate_pipeline_commit(pipeline.get("commit"))
    if (sample_directory / "prompt.txt").read_text(encoding="utf-8").strip() != PROMPT:
        raise SourceFormatError(f"{sample_directory.name}: prompt.txt does not match the Task 17 prompt")
    for role in ("input", "target"):
        info = measured[role]
        if (info["width"], info["height"], info["num_frames"]) != (OUTPUT_WIDTH, OUTPUT_HEIGHT, 50):
            raise SourceFormatError(f"{sample_directory.name}: {role} is not a 50-frame 256×256 clip")
        if abs(float(info["fps"]) - OUTPUT_FPS) > 0.01:
            raise SourceFormatError(f"{sample_directory.name}: {role} is not encoded at {OUTPUT_FPS} fps")
    optional = metadata.get("optional", {})
    if not isinstance(optional, Mapping):
        raise SourceFormatError(f"{sample_directory.name}: metadata.optional must be an object")
    if "temporal_split" in optional:
        raise SourceFormatError(
            f"{sample_directory.name}: fixed K=50 temporal split belongs to task documentation, not metadata.optional"
        )
    annotations = optional.get("annotations")
    if not isinstance(annotations, Mapping):
        raise SourceFormatError(f"{sample_directory.name}: metadata.optional.annotations must be an object")
    if "per_frame_ball_bounding_boxes" in annotations:
        raise SourceFormatError(f"{sample_directory.name}: Raw y must not be labeled as bounding boxes")
    ball_state = annotations.get("per_frame_ball_state")
    if not isinstance(ball_state, list) or len(ball_state) != SOURCE_FRAMES:
        raise SourceFormatError(f"{sample_directory.name}: metadata must preserve 100 per-frame ball states")
    for frame in ball_state:
        if not isinstance(frame, list) or len(frame) != BALLS_PER_FRAME:
            raise SourceFormatError(f"{sample_directory.name}: per-frame ball state must have three balls")
        for state in frame:
            if not isinstance(state, list) or len(state) != len(BALL_STATE_COMPONENTS):
                raise SourceFormatError(f"{sample_directory.name}: each ball state must have four components")
            if not all(_is_finite_number(value) for value in state):
                raise SourceFormatError(f"{sample_directory.name}: ball-state components must be finite numbers")
    collision_flags = annotations.get("per_frame_collision_flags")
    if (
        not isinstance(collision_flags, list)
        or len(collision_flags) != SOURCE_FRAMES
        or any(type(flag) is not bool for flag in collision_flags)
    ):
        raise SourceFormatError(f"{sample_directory.name}: collision flags must be 100 booleans")
    expected_collision_frames = [index for index, flag in enumerate(collision_flags) if flag]
    collision_frames = annotations.get("collision_frames")
    if (
        not isinstance(collision_frames, list)
        or any(type(index) is not int for index in collision_frames)
        or collision_frames != expected_collision_frames
    ):
        raise SourceFormatError(f"{sample_directory.name}: collision_frames must exactly derive from collision flags")
    split, source_index, source_uri = _source_identity(metadata, sample_directory)
    if expected_candidate is not None and (
        (split, source_index, source_uri)
        != (expected_candidate.split, expected_candidate.source_index, expected_candidate.source_uri)
    ):
        raise SourceFormatError(
            f"{sample_directory.name}: existing sample does not match current candidate "
            f"{expected_candidate.split}:{expected_candidate.source_index:06d}"
        )


def generate(
    raw_root: Path,
    output_root: Path,
    *,
    splits: Sequence[str] = ("train", "test"),
    raw_uri_prefix: str = RAW_URI_PREFIX,
    num_samples: int | None = None,
    selected_sample_ids: Sequence[str] | None = None,
    pipeline_commit: str | None = None,
    overwrite: bool = False,
    fail_fast: bool = False,
) -> GenerationSummary:
    """Generate the first deterministic candidates and safely resume completed outputs."""

    selected_splits = canonicalize_splits(list(splits))
    candidates = candidates_from_raw(Path(raw_root), selected_splits, raw_uri_prefix=raw_uri_prefix)
    producing_commit = validate_pipeline_commit(pipeline_commit)
    if selected_sample_ids is not None:
        if num_samples is not None:
            raise ValueError("--num-samples cannot be combined with an explicit sample selection")
        requested = tuple(selected_sample_ids)
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("explicit sample selection must contain one or more unique canonical sample IDs")
        available = {canonical_sample_id(item.split, item.source_index): item for item in candidates}
        unknown = sorted(set(requested) - set(available))
        if unknown:
            raise ValueError(f"explicit sample selection contains unknown IDs: {unknown}")
        # The selection notation never changes output order: selected records retain the
        # task's canonical train-then-test/source-index ordering.
        selected = set(requested)
        candidates = [item for item in candidates if canonical_sample_id(item.split, item.source_index) in selected]
    if num_samples is not None:
        if num_samples <= 0:
            raise ValueError("--num-samples must be a positive integer")
        candidates = candidates[:num_samples]

    output_root = Path(output_root)
    dataset_root = output_root / DATASET_DIRECTORY
    summary = GenerationSummary(candidates=len(candidates))
    for candidate in candidates:
        sample_id = canonical_sample_id(candidate.split, candidate.source_index)
        output_directory = dataset_root / sample_id
        if output_directory.exists():
            try:
                validate_task17_sample(
                    output_directory,
                    expected_candidate=candidate,
                    expected_pipeline_commit=producing_commit,
                )
            except Exception as exc:
                if not overwrite:
                    raise SampleExistsError(
                        f"existing sample is invalid and will not be replaced without --overwrite: {output_directory} ({exc})"
                    ) from exc
                archive_existing_sample(output_directory, output_root / "archive")
            else:
                summary.skipped += 1
                continue
        try:
            frames, ball_state, collision_flags = _load_candidate(candidate)
            with temporary_directory("task17-simb-") as temp_root_string:
                temp_root = Path(temp_root_string)
                input_path = temp_root / "input.mp4"
                target_path = temp_root / "target.mp4"
                _encode_h264(frames[INPUT_FRAME_START:INPUT_FRAME_STOP], input_path)
                _encode_h264(frames[TARGET_FRAME_START:TARGET_FRAME_STOP], target_path)
                metadata = _sample_metadata(
                    candidate,
                    sample_id,
                    ball_state,
                    collision_flags,
                    media_info(input_path),
                    media_info(target_path),
                    producing_commit,
                )
                write_sample(
                    TaskSample(prompt=PROMPT, input_video=input_path, target_video=target_path, metadata=metadata),
                    output_directory,
                )
            validate_task17_sample(
                output_directory,
                expected_candidate=candidate,
                expected_pipeline_commit=producing_commit,
            )
            summary.generated += 1
        except Exception:
            summary.failed += 1
            if fail_fast:
                raise
    return summary


def parse_splits(value: str) -> tuple[str, ...]:
    requested = tuple(part.strip() for part in value.split(",") if part.strip())
    return canonicalize_splits(list(requested))


def parse_sample_ids(value: str) -> tuple[str, ...]:
    """Parse a canonical-ID selection without allowing it to define output order."""

    requested = tuple(part.strip() for part in value.split(",") if part.strip())
    if not requested:
        raise ValueError("--sample-ids must contain at least one canonical Task 17 sample ID")
    if len(set(requested)) != len(requested):
        raise ValueError("--sample-ids must not repeat a sample ID")
    return requested

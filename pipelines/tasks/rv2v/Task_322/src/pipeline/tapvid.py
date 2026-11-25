from __future__ import annotations

import io
import math
import pickle
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
from PIL import Image

from .config import COORDINATE_TOLERANCE, DatasetSpec
from .source import require_nonempty_test_archive, verify_archive


@dataclass(frozen=True)
class VideoExample:
    spec: DatasetSpec
    source_video_id: str
    video_order: int
    frames: np.ndarray
    points: np.ndarray
    occluded: np.ndarray


@dataclass(frozen=True)
class TrackCandidate:
    ordinal: int
    example: VideoExample
    track_index: int
    source_query_frame: int

    @property
    def sample_source_id(self) -> str:
        return (
            f"{self.example.spec.key}/{self.example.source_video_id}/"
            f"track_{self.track_index:06d}"
        )

    @property
    def frames(self) -> np.ndarray:
        return self.example.frames[self.source_query_frame :]

    @property
    def points(self) -> np.ndarray:
        return self.example.points[self.track_index, self.source_query_frame :]

    @property
    def occluded(self) -> np.ndarray:
        return self.example.occluded[
            self.track_index, self.source_query_frame :
        ]


def _decode_frame(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        frame = value
    elif isinstance(value, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(value))) as image:
            frame = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        raise ValueError("TAP-Vid frame must be uint8 RGB or encoded image bytes")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("TAP-Vid frame must have HxWx3 geometry")
    if frame.dtype != np.uint8:
        if not np.issubdtype(frame.dtype, np.integer):
            raise ValueError("TAP-Vid RGB frames must use integer pixels")
        if frame.size and (int(frame.min()) < 0 or int(frame.max()) > 255):
            raise ValueError("TAP-Vid RGB pixels are outside uint8 range")
        frame = frame.astype(np.uint8)
    return np.ascontiguousarray(frame)


def decode_frames(values: Any) -> np.ndarray:
    if isinstance(values, np.ndarray) and values.dtype != object:
        if values.ndim != 4 or values.shape[-1] != 3:
            raise ValueError("TAP-Vid video must have TxHxWx3 geometry")
        if values.dtype != np.uint8:
            if not np.issubdtype(values.dtype, np.integer):
                raise ValueError("TAP-Vid RGB video must use integer pixels")
            if values.size and (int(values.min()) < 0 or int(values.max()) > 255):
                raise ValueError("TAP-Vid RGB pixels are outside uint8 range")
            values = values.astype(np.uint8)
        return np.ascontiguousarray(values)
    frames = [_decode_frame(value) for value in values]
    if not frames:
        raise ValueError("TAP-Vid video is empty")
    geometry = frames[0].shape
    if any(frame.shape != geometry for frame in frames):
        raise ValueError("TAP-Vid video frames have inconsistent geometry")
    return np.stack(frames, axis=0)


def normalize_example(
    spec: DatasetSpec,
    source_video_id: str,
    video_order: int,
    value: Mapping[str, Any],
) -> VideoExample:
    if not isinstance(value, Mapping):
        raise ValueError("TAP-Vid example must be a mapping")
    missing = {"video", "points", "occluded"} - set(value)
    if missing:
        raise ValueError(f"TAP-Vid example is missing fields: {sorted(missing)}")
    frames = decode_frames(value["video"])
    points = np.asarray(value["points"], dtype=np.float64)
    occluded = np.asarray(value["occluded"], dtype=np.bool_)
    if points.ndim != 3 or points.shape[2] != 2:
        raise ValueError("TAP-Vid points must have [track,time,xy] geometry")
    if occluded.ndim != 2:
        raise ValueError("TAP-Vid occlusion must have [track,time] geometry")
    if points.shape[:2] != occluded.shape:
        raise ValueError("TAP-Vid point and occlusion geometry differs")
    if points.shape[1] != frames.shape[0]:
        raise ValueError("TAP-Vid annotation and video frame counts differ")
    if not source_video_id or "/" in source_video_id or "\\" in source_video_id:
        raise ValueError("source video identity is empty or path-unsafe")
    return VideoExample(
        spec=spec,
        source_video_id=source_video_id,
        video_order=video_order,
        frames=frames,
        points=points,
        occluded=occluded,
    )


def _single_pickle_member(archive: zipfile.ZipFile) -> str:
    members = sorted(
        name
        for name in archive.namelist()
        if not name.endswith("/")
        and name.lower().endswith((".pkl", ".pickle"))
        and not name.startswith("__MACOSX/")
    )
    if len(members) != 1:
        raise ValueError(
            f"TAP-Vid archive must contain exactly one pickle payload, found {len(members)}"
        )
    return members[0]


def load_archive_payload(
    archive_path: str | Path,
    spec: DatasetSpec,
    *,
    verify_identity: bool,
) -> Any:
    path = (
        verify_archive(archive_path, spec)
        if verify_identity
        else require_nonempty_test_archive(archive_path)
    )
    with zipfile.ZipFile(path, mode="r") as archive:
        member = _single_pickle_member(archive)
        with archive.open(member, mode="r") as payload:
            # Pickle is loaded only after the formal path verifies the exact
            # pinned official archive identity. Test bypass is explicitly
            # restricted by scripts/generate.py to --allow-dirty runs.
            return pickle.load(payload)


def iter_examples_from_payload(
    payload: Any,
    spec: DatasetSpec,
) -> Iterator[VideoExample]:
    if spec.container == "mapping":
        if not isinstance(payload, Mapping):
            raise ValueError(f"{spec.key} payload must be a mapping")
        keys = sorted(payload, key=lambda value: str(value))
        for order, key in enumerate(keys):
            yield normalize_example(spec, str(key), order, payload[key])
        return
    if spec.container == "sequence":
        if isinstance(payload, (str, bytes, bytearray)) or not isinstance(
            payload, Sequence
        ):
            raise ValueError(f"{spec.key} payload must be a sequence")
        for order, value in enumerate(payload):
            yield normalize_example(spec, f"video_{order:06d}", order, value)
        return
    raise ValueError(f"unsupported TAP-Vid payload container: {spec.container}")


def iter_archive_examples(
    archive_path: str | Path,
    spec: DatasetSpec,
    *,
    verify_identity: bool = True,
) -> Iterator[VideoExample]:
    payload = load_archive_payload(
        archive_path,
        spec,
        verify_identity=verify_identity,
    )
    yield from iter_examples_from_payload(payload, spec)


def _eligible_query_frame(example: VideoExample, track_index: int) -> int | None:
    occluded = example.occluded[track_index]
    visible = np.flatnonzero(~occluded)
    if visible.size < 2:
        return None
    query_frame = int(visible[0])
    if query_frame >= example.frames.shape[0] - 1:
        return None
    if not np.any(visible > query_frame):
        return None
    points = example.points[track_index, visible]
    if not np.isfinite(points).all():
        raise ValueError("visible TAP-Vid point contains a non-finite coordinate")
    lower = -COORDINATE_TOLERANCE
    upper = 1.0 + COORDINATE_TOLERANCE
    if np.any(points < lower) or np.any(points > upper):
        raise ValueError("visible TAP-Vid point lies outside normalized frame bounds")
    return query_frame


def iter_candidates(
    examples: Iterable[VideoExample],
    *,
    start_ordinal: int = 0,
) -> Iterator[TrackCandidate]:
    if start_ordinal < 0:
        raise ValueError("start ordinal must be non-negative")
    ordinal = start_ordinal
    for example in examples:
        for track_index in range(example.points.shape[0]):
            query_frame = _eligible_query_frame(example, track_index)
            if query_frame is None:
                continue
            yield TrackCandidate(
                ordinal=ordinal,
                example=example,
                track_index=track_index,
                source_query_frame=query_frame,
            )
            ordinal += 1


def normalized_to_pixel(value: float, extent: int) -> int:
    if extent <= 0 or not math.isfinite(float(value)):
        raise ValueError("point coordinate or raster extent is invalid")
    coordinate = math.floor(float(value) * extent + 0.5)
    return min(extent - 1, max(0, coordinate))


def visible_pixel_centers(candidate: TrackCandidate) -> list[list[int] | None]:
    height, width = candidate.frames.shape[1:3]
    centers: list[list[int] | None] = []
    for point, occluded in zip(candidate.points, candidate.occluded):
        if bool(occluded):
            centers.append(None)
            continue
        x = normalized_to_pixel(float(point[0]), width)
        y = normalized_to_pixel(float(point[1]), height)
        centers.append([x, y])
    if not centers or centers[0] is None:
        raise ValueError("rebased query point must be visible on output frame 0")
    return centers

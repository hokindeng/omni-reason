"""PersonPath22 annotations and videos to deterministic Task 367 samples.

This module has no download, upload, cloud, or publication capability. It
accepts either extracted official annotation directories or their ZIP files.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont, __version__ as PILLOW_VERSION

from core import compute_sample_fingerprint, validate_metadata

from .config import DEFAULT_CONFIG, PROMPT, PipelineConfig

TASK_ID = DEFAULT_CONFIG.task_id
TASK_NAME = DEFAULT_CONFIG.task_name
SCHEMA_VERSION = "task-367-candidate-row/2"
SELECTION_RULE_VERSION = "personpath22-native-frames-length81-stride16-positive-visible-person-v2"
DEFAULT_WINDOW_LENGTH = DEFAULT_CONFIG.window_length
DEFAULT_STRIDE = DEFAULT_CONFIG.stride
DEFAULT_TRAIL_LENGTH = DEFAULT_CONFIG.trail_length
SPLITS = ("train", "test")
CANONICAL_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


class PipelineError(RuntimeError):
    pass


class AnnotationError(PipelineError):
    """A malformed video's annotations must be quarantined, not guessed through."""


@dataclass(frozen=True)
class VideoIndexEntry:
    video_name: str
    frame_count: int
    fps: float
    width: int
    height: int


@dataclass(frozen=True)
class BoxRecord:
    frame_index: int
    track_id: str
    xywh: tuple[float, float, float, float]
    labels: Mapping[str, Any]


@dataclass(frozen=True)
class ResolvedBox:
    frame_index: int
    track_id: str
    xywh: tuple[float, float, float, float]
    provenance: str
    left_frame: int | None = None
    right_frame: int | None = None


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    fps_fraction: str
    frame_count: int
    duration_seconds: float
    codec_name: str
    pixel_format: str
    audio_streams: int


@dataclass(frozen=True)
class GenerateOptions:
    videos_root: Path
    visible_annotations: Path
    amodal_annotations: Path
    splits_path: Path
    output_root: Path
    allowed_splits: tuple[str, ...] = SPLITS
    limit: int | None = None
    sample_indices: tuple[int, ...] = ()
    fail_fast: bool = False
    trail_length: int = DEFAULT_TRAIL_LENGTH
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    expected_commit: str = ""
    source_inventory: Path | None = None
    formal: bool = False
    rejections_path: Path | None = None
    config: PipelineConfig = DEFAULT_CONFIG

    def __post_init__(self) -> None:
        if not self.allowed_splits or any(split not in SPLITS for split in self.allowed_splits):
            raise PipelineError(f"allowed_splits must use {SPLITS}")
        if len(set(self.allowed_splits)) != len(self.allowed_splits):
            raise PipelineError("allowed_splits contains duplicates")
        if self.limit is not None and self.limit <= 0:
            raise PipelineError("limit must be positive")
        if self.limit is not None and self.sample_indices:
            raise PipelineError("limit and sample_indices are mutually exclusive")
        if len(set(self.sample_indices)) != len(self.sample_indices) or any(index < 0 for index in self.sample_indices):
            raise PipelineError("sample_indices must be unique non-negative integers")
        if not 0 <= self.trail_length <= 80:
            raise PipelineError("trail length must be between 0 and 80")
        if self.trail_length != self.config.trail_length:
            raise PipelineError("formal Task 367 trail length is frozen")
        if len(self.expected_commit) != 40 or any(
            character not in "0123456789abcdef" for character in self.expected_commit
        ):
            raise PipelineError("expected_commit must be a full lowercase Git SHA")
        self.config.validate()
        if self.formal and self.source_inventory is None:
            raise PipelineError("formal generation requires an immutable source inventory")


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise PipelineError(f"{field} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise PipelineError(f"{field} must be numeric") from exc
    if not math.isfinite(result):
        raise PipelineError(f"{field} must be finite")
    return result


def _positive_int(value: Any, field: str) -> int:
    number = _number(value, field)
    result = int(number)
    if result <= 0 or result != number:
        raise PipelineError(f"{field} must be a positive integer")
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(payload: bytes, context: str) -> Mapping[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AnnotationError(f"invalid JSON in {context}") from exc
    if not isinstance(value, Mapping):
        raise AnnotationError(f"{context} must contain a JSON object")
    return value


class AnnotationStore:
    """Read an official extracted annotation tree, aggregate JSON, or ZIP."""

    def __init__(self, path: Path, modality: str):
        if modality not in {"visible", "amodal"}:
            raise ValueError("modality must be visible or amodal")
        self.path = Path(path)
        self.modality = modality
        if not self.path.exists():
            raise FileNotFoundError(self.path)

    @property
    def aggregate_name(self) -> str:
        return f"anno_{self.modality}_2022.json"

    def _zip_member(self, *, aggregate: bool = False, video_name: str | None = None) -> str:
        with zipfile.ZipFile(self.path) as archive:
            names = archive.namelist()
        if aggregate:
            matches = [name for name in names if Path(name).name == self.aggregate_name]
        else:
            wanted = f"{video_name}.json"
            matches = [name for name in names if Path(name).name == wanted]
        if len(matches) != 1:
            label = self.aggregate_name if aggregate else f"{video_name}.json"
            raise AnnotationError(f"expected one {label} in {self.path}, found {len(matches)}")
        return matches[0]

    def _aggregate_payload(self) -> Mapping[str, Any]:
        if self.path.suffix.lower() == ".zip":
            member = self._zip_member(aggregate=True)
            with zipfile.ZipFile(self.path) as archive:
                return _json_bytes(archive.read(member), f"{self.path.name}:{member}")
        if self.path.is_file():
            return _json_bytes(self.path.read_bytes(), str(self.path))
        candidates = (self.path / self.aggregate_name, self.path / f"anno_{self.modality}_2022" / self.aggregate_name)
        matches = [path for path in candidates if path.is_file()]
        if len(matches) != 1:
            raise AnnotationError(f"cannot resolve {self.aggregate_name} under {self.path}")
        return _json_bytes(matches[0].read_bytes(), str(matches[0]))

    def aggregate_bytes(self) -> bytes:
        if self.path.suffix.lower() == ".zip":
            member = self._zip_member(aggregate=True)
            with zipfile.ZipFile(self.path) as archive:
                return archive.read(member)
        if self.path.is_file():
            return self.path.read_bytes()
        candidates = (
            self.path / self.aggregate_name,
            self.path / f"anno_{self.modality}_2022" / self.aggregate_name,
        )
        matches = [path for path in candidates if path.is_file()]
        if len(matches) != 1:
            raise AnnotationError(f"cannot resolve {self.aggregate_name} under {self.path}")
        return matches[0].read_bytes()

    def index(self) -> dict[str, VideoIndexEntry]:
        payload = self._aggregate_payload()
        samples = payload.get("samples")
        if not isinstance(samples, Mapping) or not samples:
            # A single-video payload is useful for bounded testing.
            if "entities" in payload and isinstance(payload.get("metadata"), Mapping):
                metadata = payload["metadata"]
                name = metadata.get("data_path")
                samples = {name: {"metadata": metadata}}
            else:
                raise AnnotationError("aggregate annotation JSON has no samples object")
        result: dict[str, VideoIndexEntry] = {}
        for name, sample in samples.items():
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".mp4"):
                raise AnnotationError(f"unsafe video name in annotation index: {name!r}")
            if not isinstance(sample, Mapping) or not isinstance(sample.get("metadata"), Mapping):
                raise AnnotationError(f"missing metadata for {name}")
            metadata = sample["metadata"]
            resolution = metadata.get("resolution")
            if not isinstance(resolution, Mapping):
                raise AnnotationError(f"missing resolution for {name}")
            result[name] = VideoIndexEntry(
                video_name=name,
                frame_count=_positive_int(metadata.get("number_of_frames"), f"{name}.number_of_frames"),
                fps=_number(metadata.get("fps"), f"{name}.fps"),
                width=_positive_int(resolution.get("width"), f"{name}.width"),
                height=_positive_int(resolution.get("height"), f"{name}.height"),
            )
            if result[name].fps <= 0:
                raise AnnotationError(f"{name}.fps must be positive")
        return result

    def video_payload(self, video_name: str) -> Mapping[str, Any]:
        if Path(video_name).name != video_name:
            raise AnnotationError(f"unsafe video name: {video_name!r}")
        if self.path.suffix.lower() == ".zip":
            member = self._zip_member(video_name=video_name)
            with zipfile.ZipFile(self.path) as archive:
                return _json_bytes(archive.read(member), f"{self.path.name}:{member}")
        if self.path.is_file():
            payload = _json_bytes(self.path.read_bytes(), str(self.path))
            metadata = payload.get("metadata")
            if "entities" not in payload or not isinstance(metadata, Mapping) or metadata.get("data_path") != video_name:
                raise AnnotationError(f"{self.path} is not the per-video annotation for {video_name}")
            return payload
        candidates = (
            self.path / f"{video_name}.json",
            self.path / f"anno_{self.modality}_2022" / f"{video_name}.json",
        )
        matches = [path for path in candidates if path.is_file()]
        if len(matches) != 1:
            raise AnnotationError(f"cannot resolve {video_name}.json under {self.path}")
        return _json_bytes(matches[0].read_bytes(), str(matches[0]))

    def source_reference(self, video_name: str) -> str:
        if self.path.suffix.lower() == ".zip":
            return f"{self.path.name}:{self._zip_member(video_name=video_name)}"
        if self.path.is_file():
            return self.path.name
        candidates = (
            self.path / f"{video_name}.json",
            self.path / f"anno_{self.modality}_2022" / f"{video_name}.json",
        )
        matches = [path for path in candidates if path.is_file()]
        if len(matches) != 1:
            raise AnnotationError(f"cannot resolve {video_name}.json under {self.path}")
        return matches[0].relative_to(self.path).as_posix()

    def video_bytes(self, video_name: str) -> bytes:
        """Return the exact per-video annotation bytes used by generation."""
        if Path(video_name).name != video_name:
            raise AnnotationError(f"unsafe video name: {video_name!r}")
        if self.path.suffix.lower() == ".zip":
            member = self._zip_member(video_name=video_name)
            with zipfile.ZipFile(self.path) as archive:
                return archive.read(member)
        if self.path.is_file():
            payload = self.path.read_bytes()
            decoded = _json_bytes(payload, str(self.path))
            metadata = decoded.get("metadata")
            if "entities" not in decoded or not isinstance(metadata, Mapping) or metadata.get("data_path") != video_name:
                raise AnnotationError(f"{self.path} is not the per-video annotation for {video_name}")
            return payload
        candidates = (
            self.path / f"{video_name}.json",
            self.path / f"anno_{self.modality}_2022" / f"{video_name}.json",
        )
        matches = [path for path in candidates if path.is_file()]
        if len(matches) != 1:
            raise AnnotationError(f"cannot resolve {video_name}.json under {self.path}")
        return matches[0].read_bytes()


def read_splits(path: Path) -> dict[str, tuple[str, ...]]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"cannot read split file {path}: {exc}") from exc
    if not isinstance(payload, Mapping) or set(payload) != set(SPLITS):
        raise PipelineError(f"split file must contain exactly {SPLITS}")
    result: dict[str, tuple[str, ...]] = {}
    seen: set[str] = set()
    for split in SPLITS:
        names = payload[split]
        if not isinstance(names, list):
            raise PipelineError(f"split {split} must be a list")
        clean: list[str] = []
        for name in names:
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".mp4"):
                raise PipelineError(f"unsafe video name in {split}: {name!r}")
            if name in seen:
                raise PipelineError(f"video occurs in multiple splits: {name}")
            seen.add(name)
            clean.append(name)
        result[split] = tuple(clean)
    return result


def _candidate_id(split: str, video_name: str, start: int, end: int, length: int, stride: int) -> str:
    material = "\x1f".join(
        (SELECTION_RULE_VERSION, split, video_name, str(start), str(end), str(length), str(stride))
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


def interpolation_gap_for_fps(fps: float) -> int:
    fps = _number(fps, "fps")
    if fps <= 0:
        raise PipelineError("fps must be positive")
    return math.ceil(fps / 5.0)


def candidate_has_visible_person(
    annotations: Mapping[int, Mapping[str, Mapping[str, ResolvedBox]]],
    start: int,
    end: int,
) -> bool:
    """Return true only when the window has at least one renderable visible-person box."""
    if start < 0 or end < start:
        raise PipelineError("candidate frame window is invalid")
    return any(annotations.get(frame) for frame in range(start, end + 1))


def build_inventory(
    visible_annotations: Path,
    amodal_annotations: Path,
    splits_path: Path,
    *,
    window_length: int = DEFAULT_WINDOW_LENGTH,
    stride: int = DEFAULT_STRIDE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if window_length != DEFAULT_WINDOW_LENGTH or stride != DEFAULT_STRIDE:
        raise PipelineError("this pipeline is frozen to length=81 and stride=16")
    visible = AnnotationStore(visible_annotations, "visible").index()
    amodal = AnnotationStore(amodal_annotations, "amodal").index()
    if set(visible) != set(amodal):
        raise PipelineError("visible/amodal video indexes differ")
    for name in visible:
        if visible[name] != amodal[name]:
            raise PipelineError(f"visible/amodal metadata differs for {name}")
    splits = read_splits(splits_path)
    split_names = {name for names in splits.values() for name in names}
    if split_names != set(visible):
        missing = sorted(set(visible) - split_names)
        unknown = sorted(split_names - set(visible))
        raise PipelineError(f"split/index mismatch; missing={missing}, unknown={unknown}")
    visible_store = AnnotationStore(visible_annotations, "visible")
    amodal_store = AnnotationStore(amodal_annotations, "amodal")
    quarantined: list[dict[str, Any]] = []
    accepted_videos: set[str] = set()
    resolved_by_video: dict[str, dict[int, dict[str, dict[str, ResolvedBox]]]] = {}
    for split in SPLITS:
        for video_name in sorted(splits[split]):
            info = visible[video_name]
            logical_windows = max(0, (info.frame_count - window_length) // stride + 1)
            try:
                resolved, _ = resolve_video_annotations(
                    visible_store.video_payload(video_name),
                    amodal_store.video_payload(video_name),
                    video_name,
                    interpolation_gap_for_fps(info.fps),
                )
            except AnnotationError as exc:
                quarantined.append(
                    {
                        "video_name": video_name,
                        "split": split,
                        "logical_candidate_count": logical_windows,
                        "reason": str(exc),
                    }
                )
            else:
                accepted_videos.add(video_name)
                resolved_by_video[video_name] = resolved
    if [item["video_name"] for item in quarantined] != [DEFAULT_CONFIG.quarantined_video_name]:
        raise PipelineError(
            "annotation quarantine set differs from the frozen Task 367 census: "
            f"{[item['video_name'] for item in quarantined]}"
        )

    records: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    logical_counts: Counter[str] = Counter()
    zero_visible_counts: Counter[str] = Counter()
    logical_candidate_index = 0
    for split in SPLITS:
        for video_name in sorted(splits[split]):
            info = visible[video_name]
            for start in range(0, max(0, info.frame_count - window_length + 1), stride):
                end = start + window_length - 1
                current_logical_index = logical_candidate_index
                logical_candidate_index += 1
                logical_counts[split] += 1
                if video_name not in accepted_videos:
                    continue
                if not candidate_has_visible_person(resolved_by_video[video_name], start, end):
                    zero_visible_counts[split] += 1
                    continue
                candidate_index = len(records)
                records.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "selection_rule_version": SELECTION_RULE_VERSION,
                        "candidate_index": candidate_index,
                        "logical_candidate_index": current_logical_index,
                        "sample_id": DEFAULT_CONFIG.sample_id(candidate_index),
                        "candidate_key": _candidate_id(split, video_name, start, end, window_length, stride),
                        "split": split,
                        "video_name": video_name,
                        "start_frame": start,
                        "end_frame": end,
                        "length": window_length,
                        "stride": stride,
                        "source_metadata": {
                            "frame_count": info.frame_count,
                            "fps": info.fps,
                            "width": info.width,
                            "height": info.height,
                        },
                    }
                )
                counts[split] += 1
    summary = {
        "schema_version": "task-367-candidate-inventory-summary/2",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "selection_rule_version": SELECTION_RULE_VERSION,
        "window_length": window_length,
        "stride": stride,
        "tail_policy": "discard",
        "source_video_safe": True,
        "video_count": len(visible),
        "source_frames": sum(item.frame_count for item in visible.values()),
        "logical_candidate_count": logical_candidate_index,
        "quarantined_video_count": len(quarantined),
        "quarantined_candidate_count": sum(item["logical_candidate_count"] for item in quarantined),
        "quarantined_videos": quarantined,
        "zero_visible_candidate_count": sum(zero_visible_counts.values()),
        "zero_visible_candidates_by_split": {split: zero_visible_counts[split] for split in SPLITS},
        "zero_visible_policy": "exclude-before-canonical-id",
        "candidate_count": len(records),
        "candidates_by_split": {split: counts[split] for split in SPLITS},
        "logical_candidates_by_split": {split: logical_counts[split] for split in SPLITS},
        "videos_by_split": {split: len(splits[split]) for split in SPLITS},
    }
    observed = (
        summary["video_count"],
        summary["source_frames"],
        summary["logical_candidate_count"],
        summary["quarantined_video_count"],
        summary["quarantined_candidate_count"],
        summary["zero_visible_candidate_count"],
        summary["candidates_by_split"]["train"],
        summary["candidates_by_split"]["test"],
        summary["candidate_count"],
    )
    expected = (
        DEFAULT_CONFIG.expected_source_videos,
        DEFAULT_CONFIG.expected_source_frames,
        DEFAULT_CONFIG.expected_logical_candidates,
        DEFAULT_CONFIG.expected_quarantined_videos,
        DEFAULT_CONFIG.expected_quarantined_candidates,
        DEFAULT_CONFIG.expected_zero_visible_candidates,
        DEFAULT_CONFIG.expected_train_candidates,
        DEFAULT_CONFIG.expected_test_candidates,
        DEFAULT_CONFIG.expected_full_candidates,
    )
    if observed != expected:
        raise PipelineError(f"Task 367 candidate census drift: observed={observed}, expected={expected}")
    return records, summary


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False, sort_keys=True) + "\n")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _eligible_person(labels: Mapping[str, Any]) -> bool:
    """Fail closed: only explicit person=1 rows without any ignore-like tag are eligible."""
    if labels.get("person") != 1:
        return False
    excluded = {"crowd", "reflection"}
    for key, value in labels.items():
        normalized = str(key).strip().lower()
        if bool(value) and (normalized in excluded or "ignore" in normalized):
            return False
    return True


def parse_annotation_payload(payload: Mapping[str, Any], modality: str, video_name: str) -> tuple[BoxRecord, ...]:
    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping) or metadata.get("data_path") != video_name:
        raise AnnotationError(f"{modality} metadata.data_path mismatch for {video_name}")
    frame_count = _positive_int(metadata.get("number_of_frames"), f"{video_name}.number_of_frames")
    fps = _number(metadata.get("fps"), f"{video_name}.fps")
    if fps <= 0:
        raise AnnotationError(f"{video_name}.fps must be positive")
    entities = payload.get("entities")
    if not isinstance(entities, list):
        raise AnnotationError(f"{modality} entities must be a list for {video_name}")
    records: list[BoxRecord] = []
    seen: set[tuple[int, str]] = set()
    for index, entity in enumerate(entities):
        context = f"{video_name}:{modality}:entity[{index}]"
        if not isinstance(entity, Mapping) or not isinstance(entity.get("blob"), Mapping):
            raise AnnotationError(f"{context}: malformed entity")
        frame_number = _number(entity["blob"].get("frame_idx"), f"{context}.frame_idx")
        frame_index = int(frame_number)
        if frame_index < 0 or frame_index != frame_number:
            raise AnnotationError(f"{context}: frame_idx must be a non-negative integer")
        if frame_index >= frame_count:
            raise AnnotationError(f"{context}: frame_idx exceeds metadata.number_of_frames")
        time_number = _number(entity.get("time"), f"{context}.time")
        time_ms = int(time_number)
        expected_time_ms = math.floor(1000.0 * frame_index / fps)
        if time_ms != time_number or time_ms != expected_time_ms:
            raise AnnotationError(
                f"{context}: time must equal floor(1000*frame_idx/fps)={expected_time_ms}"
            )
        raw_id = entity.get("id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, (int, str)) or str(raw_id) == "":
            raise AnnotationError(f"{context}: invalid track id")
        track_id = str(raw_id)
        bb = entity.get("bb")
        if not isinstance(bb, list) or len(bb) != 4:
            raise AnnotationError(f"{context}: bb must be [x,y,width,height]")
        xywh = tuple(_number(value, f"{context}.bb") for value in bb)
        if xywh[2] <= 0 or xywh[3] <= 0:
            raise AnnotationError(f"{context}: box width and height must be positive")
        labels = entity.get("labels", {})
        if not isinstance(labels, Mapping):
            raise AnnotationError(f"{context}: labels must be an object")
        truthy_ignore_keys = [str(key) for key, value in labels.items() if "ignore" in str(key).lower() and bool(value)]
        if truthy_ignore_keys:
            raise AnnotationError(f"{context}: explicit ignore label(s) {truthy_ignore_keys}; video quarantined")
        if _eligible_person(labels):
            key = (frame_index, track_id)
            if key in seen:
                raise AnnotationError(
                    f"{context}: duplicate eligible-person (frame,id) {key}; video quarantined rather than ambiguously merged"
                )
            seen.add(key)
            records.append(BoxRecord(frame_index, track_id, xywh, dict(labels)))
    return tuple(sorted(records, key=lambda row: (row.frame_index, row.track_id)))


def _interpolate(
    records: Sequence[BoxRecord],
    max_gap_frames: int,
    blocked: set[tuple[str, int]] | None = None,
) -> dict[tuple[int, str], ResolvedBox]:
    resolved = {
        (record.frame_index, record.track_id): ResolvedBox(
            record.frame_index, record.track_id, record.xywh, "native"
        )
        for record in records
    }
    if max_gap_frames <= 1:
        return resolved
    by_track: dict[str, list[BoxRecord]] = defaultdict(list)
    for record in records:
        by_track[record.track_id].append(record)
    blocked = blocked or set()
    for track_id, track in by_track.items():
        track.sort(key=lambda row: row.frame_index)
        for left, right in zip(track, track[1:]):
            gap = right.frame_index - left.frame_index
            if gap <= 1 or gap > max_gap_frames:
                continue
            if any((track_id, frame) in blocked for frame in range(left.frame_index + 1, right.frame_index)):
                continue
            for frame in range(left.frame_index + 1, right.frame_index):
                alpha = (frame - left.frame_index) / gap
                box = tuple(a + (b - a) * alpha for a, b in zip(left.xywh, right.xywh))
                resolved[(frame, track_id)] = ResolvedBox(
                    frame, track_id, box, "interpolated", left.frame_index, right.frame_index
                )
    return resolved


def resolve_video_annotations(
    visible_payload: Mapping[str, Any],
    amodal_payload: Mapping[str, Any],
    video_name: str,
    max_gap_frames: int,
) -> tuple[dict[int, dict[str, dict[str, ResolvedBox]]], dict[str, Any]]:
    visible_native = parse_annotation_payload(visible_payload, "visible", video_name)
    amodal_native = parse_annotation_payload(amodal_payload, "amodal", video_name)
    fully_occluded = {
        (record.track_id, record.frame_index)
        for record in amodal_native
        if bool(record.labels.get("fully_occluded"))
    }
    visible = _interpolate(visible_native, max_gap_frames, blocked=fully_occluded)
    # Amodal annotations are QA-only.  They block unsafe visible interpolation
    # through full occlusion and are summarized, but are never target pixels.
    frames: dict[int, dict[str, dict[str, ResolvedBox]]] = defaultdict(lambda: defaultdict(dict))
    for (frame, track_id), box in visible.items():
        frames[frame][track_id]["visible"] = box
    summary = {
        "visible_native_boxes": len(visible_native),
        "visible_interpolated_boxes": sum(box.provenance == "interpolated" for box in visible.values()),
        "amodal_native_boxes": len(amodal_native),
        "amodal_interpolated_boxes": 0,
        "fully_occluded_native_boxes": len(fully_occluded),
    }
    return {frame: dict(tracks) for frame, tracks in frames.items()}, summary


def _parse_rate(value: str) -> Fraction:
    try:
        rate = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise PipelineError(f"invalid video frame rate {value!r}") from exc
    if rate <= 0:
        raise PipelineError("video frame rate must be positive")
    return rate


def probe_video(path: Path, ffprobe: str = "ffprobe") -> VideoInfo:
    command = [
        ffprobe, "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise PipelineError(f"ffprobe failed for {path}: {result.stderr.strip()}")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"ffprobe returned invalid JSON for {path}") from exc
    videos = [stream for stream in payload.get("streams", []) if stream.get("codec_type") == "video"]
    audios = [stream for stream in payload.get("streams", []) if stream.get("codec_type") == "audio"]
    if len(videos) != 1:
        raise PipelineError(f"expected exactly one video stream in {path}")
    video = videos[0]
    rate_text = video.get("avg_frame_rate")
    if not rate_text or rate_text == "0/0":
        rate_text = video.get("r_frame_rate")
    rate = _parse_rate(str(rate_text))
    raw_count = video.get("nb_read_frames") or video.get("nb_frames")
    frame_count = _positive_int(raw_count, f"{path}.frame_count")
    duration = payload.get("format", {}).get("duration") or video.get("duration")
    return VideoInfo(
        width=_positive_int(video.get("width"), f"{path}.width"),
        height=_positive_int(video.get("height"), f"{path}.height"),
        fps=float(rate),
        fps_fraction=f"{rate.numerator}/{rate.denominator}",
        frame_count=frame_count,
        duration_seconds=_number(duration, f"{path}.duration"),
        codec_name=str(video.get("codec_name") or ""),
        pixel_format=str(video.get("pix_fmt") or ""),
        audio_streams=len(audios),
    )


def _read_exact(handle: Any, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        chunk = handle.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _track_color(video_name: str, track_id: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(f"{video_name}\x1f{track_id}".encode("utf-8")).digest()
    return tuple(80 + (byte % 176) for byte in digest[:3])


def _clip_box(box: Sequence[float], scale_x: float, scale_y: float, width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x1 = max(0, min(width - 1, round(x * scale_x)))
    y1 = max(0, min(height - 1, round(y * scale_y)))
    x2 = max(0, min(width - 1, round((x + w) * scale_x)))
    y2 = max(0, min(height - 1, round((y + h) * scale_y)))
    return x1, y1, max(x1, x2), max(y1, y2)


def _dashed_rectangle(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], color: tuple[int, int, int], width: int = 3) -> None:
    x1, y1, x2, y2 = box
    dash = 9
    gap = 6
    for start in range(x1, x2 + 1, dash + gap):
        draw.line((start, y1, min(start + dash, x2), y1), fill=color, width=width)
        draw.line((start, y2, min(start + dash, x2), y2), fill=color, width=width)
    for start in range(y1, y2 + 1, dash + gap):
        draw.line((x1, start, x1, min(start + dash, y2)), fill=color, width=width)
        draw.line((x2, start, x2, min(start + dash, y2)), fill=color, width=width)


def _draw_overlay(
    image: Image.Image,
    frame_tracks: Mapping[str, Mapping[str, ResolvedBox]],
    histories: dict[str, list[tuple[int, int]]],
    last_seen: dict[str, int],
    frame_index: int,
    scale_x: float,
    scale_y: float,
    trail_length: int,
    video_name: str,
) -> None:
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for track_id in sorted(frame_tracks, key=lambda value: (len(value), value)):
        modalities = frame_tracks[track_id]
        anchor = modalities.get("visible")
        assert anchor is not None
        box = _clip_box(anchor.xywh, scale_x, scale_y, image.width, image.height)
        center = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
        if last_seen.get(track_id) != frame_index - 1:
            histories[track_id] = []
        histories.setdefault(track_id, []).append(center)
        if trail_length:
            histories[track_id] = histories[track_id][-trail_length:]
        last_seen[track_id] = frame_index
        color = _track_color(video_name, track_id)
        if len(histories[track_id]) >= 2:
            draw.line(histories[track_id], fill=color, width=3)
        if "visible" in modalities:
            draw.rectangle(
                _clip_box(modalities["visible"].xywh, scale_x, scale_y, image.width, image.height),
                outline=color,
                width=3,
            )
        label = f"ID {track_id}"
        text_box = draw.textbbox((0, 0), label, font=font, stroke_width=1)
        text_width = text_box[2] - text_box[0]
        label_x = max(0, min(box[0], image.width - text_width - 4))
        label_y = max(0, box[1] - (text_box[3] - text_box[1]) - 4)
        text_box = draw.textbbox((label_x, label_y), label, font=font, stroke_width=1)
        draw.rectangle((text_box[0] - 2, text_box[1] - 2, text_box[2] + 2, text_box[3] + 2), fill=(0, 0, 0))
        draw.text((label_x, label_y), label, font=font, fill=color, stroke_width=1, stroke_fill=(0, 0, 0))


def _encoder_command(
    ffmpeg: str,
    width: int,
    height: int,
    rate: str,
    frames: int,
    output: Path,
    config: PipelineConfig,
) -> list[str]:
    return [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", rate, "-i", "pipe:0", "-frames:v", str(frames), "-an",
        "-c:v", config.video_codec, "-preset", config.encoder_preset,
        "-crf", str(config.video_crf), "-threads", str(config.video_threads),
        "-pix_fmt", config.video_pixel_format, "-movflags", "+faststart",
        "-map_metadata", "-1", str(output),
    ]


def render_window(
    source_video: Path,
    start_frame: int,
    length: int,
    source_info: VideoInfo,
    annotations: Mapping[int, Mapping[str, Mapping[str, ResolvedBox]]],
    input_path: Path,
    target_path: Path,
    *,
    trail_length: int,
    ffmpeg: str,
    video_name: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    output_width = source_info.width + source_info.width % 2
    output_height = source_info.height + source_info.height % 2
    decoder_command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source_video),
        "-vf", f"trim=start_frame={start_frame}:end_frame={start_frame + length}",
        "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    decoder = subprocess.Popen(decoder_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    input_encoder = subprocess.Popen(
        _encoder_command(
            ffmpeg, output_width, output_height, source_info.fps_fraction, length, input_path, config
        ),
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    target_encoder = subprocess.Popen(
        _encoder_command(
            ffmpeg, output_width, output_height, source_info.fps_fraction, length, target_path, config
        ),
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert decoder.stdout and decoder.stderr and input_encoder.stdin and input_encoder.stderr
    assert target_encoder.stdin and target_encoder.stderr
    frame_bytes = source_info.width * source_info.height * 3
    histories: dict[str, list[tuple[int, int]]] = {}
    last_seen: dict[str, int] = {}
    error: Exception | None = None
    try:
        for offset in range(length):
            raw = _read_exact(decoder.stdout, frame_bytes)
            if len(raw) != frame_bytes:
                raise PipelineError(f"decoded only {offset} of {length} requested frames")
            base = Image.frombytes("RGB", (source_info.width, source_info.height), raw)
            if (output_width, output_height) != base.size:
                padded = Image.new("RGB", (output_width, output_height), (0, 0, 0))
                padded.paste(base, (0, 0))
                base = padded
            input_encoder.stdin.write(base.tobytes())
            target = base.copy()
            absolute_frame = start_frame + offset
            _draw_overlay(
                target,
                annotations.get(absolute_frame, {}),
                histories,
                last_seen,
                absolute_frame,
                1.0,
                1.0,
                trail_length,
                video_name,
            )
            target_encoder.stdin.write(target.tobytes())
        if decoder.stdout.read(1):
            raise PipelineError("decoder produced more frames than requested")
    except Exception as exc:  # preserve the first useful error while cleaning subprocesses
        error = exc
    finally:
        for process in (input_encoder, target_encoder):
            if process.stdin and not process.stdin.closed:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
        for process in (decoder, input_encoder, target_encoder):
            if error is not None and process.poll() is None:
                process.terminate()
        decoder_error = decoder.stderr.read().decode("utf-8", errors="replace").strip()
        input_error = input_encoder.stderr.read().decode("utf-8", errors="replace").strip()
        target_error = target_encoder.stderr.read().decode("utf-8", errors="replace").strip()
        codes = (decoder.wait(), input_encoder.wait(), target_encoder.wait())
        decoder.stdout.close()
        decoder.stderr.close()
        input_encoder.stderr.close()
        target_encoder.stderr.close()
    if error is not None:
        raise error
    if any(codes):
        raise PipelineError(
            f"FFmpeg failed: decoder={codes[0]} {decoder_error}; input={codes[1]} {input_error}; "
            f"target={codes[2]} {target_error}"
        )


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PipelineError(f"invalid manifest JSON at line {line_number}") from exc
            if not isinstance(record, dict):
                raise PipelineError(f"manifest line {line_number} is not an object")
            required = {
                "schema_version",
                "selection_rule_version",
                "candidate_index",
                "logical_candidate_index",
                "sample_id",
                "candidate_key",
                "split",
                "video_name",
                "start_frame",
                "end_frame",
                "length",
                "stride",
                "source_metadata",
            }
            if not required.issubset(record):
                raise PipelineError(f"manifest line {line_number} missing {sorted(required - set(record))}")
            if record["schema_version"] != SCHEMA_VERSION or record["selection_rule_version"] != SELECTION_RULE_VERSION:
                raise PipelineError(f"manifest contract mismatch at line {line_number}")
            candidate_index = record["candidate_index"]
            if candidate_index != len(records):
                raise PipelineError(f"manifest candidate indexes are not continuous at line {line_number}")
            if record["sample_id"] != DEFAULT_CONFIG.sample_id(candidate_index):
                raise PipelineError(f"manifest sample ID mismatch at line {line_number}")
            if record["length"] != DEFAULT_WINDOW_LENGTH or record["stride"] != DEFAULT_STRIDE:
                raise PipelineError("manifest violates frozen length=81/stride=16")
            if record["end_frame"] - record["start_frame"] + 1 != DEFAULT_WINDOW_LENGTH:
                raise PipelineError("manifest window bounds are inconsistent")
            expected_key = _candidate_id(
                record["split"], record["video_name"], record["start_frame"], record["end_frame"],
                record["length"], record["stride"],
            )
            if record["candidate_key"] != expected_key:
                raise PipelineError(f"manifest candidate key mismatch at line {line_number}")
            if expected_key in seen:
                raise PipelineError(f"duplicate candidate key at line {line_number}")
            seen.add(expected_key)
            records.append(record)
    if not records:
        raise PipelineError("manifest is empty")
    if len(records) != DEFAULT_CONFIG.expected_full_candidates:
        raise PipelineError(
            f"manifest contains {len(records)} candidates, expected {DEFAULT_CONFIG.expected_full_candidates}"
        )
    if Counter(record["split"] for record in records) != Counter(
        {"train": DEFAULT_CONFIG.expected_train_candidates, "test": DEFAULT_CONFIG.expected_test_candidates}
    ):
        raise PipelineError("manifest split census differs from frozen Task 367")
    return records


def _find_video(root: Path, video_name: str) -> Path:
    direct = Path(root) / video_name
    if direct.is_file():
        return direct
    matches = list(Path(root).glob(f"*/{video_name}"))
    if len(matches) == 1 and matches[0].is_file():
        return matches[0]
    raise FileNotFoundError(f"cannot resolve {video_name} under {root}")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _load_source_inventory(
    path: Path | None,
    *,
    formal: bool,
    expected_video_names: set[str],
    config: PipelineConfig,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    if path is None:
        if formal:
            raise PipelineError("formal generation requires a source inventory")
        return {}, None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    required_top_level = {
        "schema_version",
        "task",
        "raw_s3_prefix",
        "state",
        "video_count",
        "object_count",
        "total_bytes",
        "objects",
        "source_inventory_sha256",
    }
    if not isinstance(payload, dict) or set(payload) != required_top_level:
        raise PipelineError("source inventory top-level fields differ")
    if payload.get("schema_version") != "task-367-source-inventory/1":
        raise PipelineError("source inventory schema is not canonical")
    if payload.get("task") != {"id": config.task_id, "name": config.task_name}:
        raise PipelineError("source inventory Task identity differs")
    if payload.get("raw_s3_prefix") != config.raw_s3_prefix:
        raise PipelineError("source inventory Raw prefix differs")
    digest = payload.get("source_inventory_sha256")
    digest_input = dict(payload)
    digest_input.pop("source_inventory_sha256", None)
    if not isinstance(digest, str) or digest != canonical_sha256(digest_input):
        raise PipelineError("source inventory digest is invalid")
    rows = payload.get("objects")
    if not isinstance(rows, list):
        raise PipelineError("source inventory objects must be a list")
    if (
        payload.get("video_count") != config.expected_source_videos
        or payload.get("object_count") != 711
        or len(rows) != 711
    ):
        raise PipelineError("source inventory census differs from 236 videos / 711 objects")
    state = payload.get("state")
    if state not in {"local-prestage", "immutable-s3"}:
        raise PipelineError("source inventory state is invalid")
    if formal and state != "immutable-s3":
        raise PipelineError("formal generation requires immutable-s3 source inventory state")
    required = {
        "key",
        "uri",
        "size_bytes",
        "sha256",
        "version_id",
        "etag",
        "server_side_encryption",
        "owner_tag",
    }
    objects: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != required:
            raise PipelineError("source inventory object row has the wrong fields")
        key = row["key"]
        if not isinstance(key, str) or not key or key.startswith("/") or ".." in Path(key).parts:
            raise PipelineError("source inventory contains an unsafe key")
        if key in objects or row["uri"] != f"{config.raw_s3_prefix}{key}":
            raise PipelineError("source inventory contains a duplicate key or URI mismatch")
        if (
            not isinstance(row["size_bytes"], int)
            or row["size_bytes"] <= 0
            or not isinstance(row["sha256"], str)
            or len(row["sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in row["sha256"])
        ):
            raise PipelineError("source inventory contains invalid size/hash")
        if state == "local-prestage":
            if any(
                row[field] is not None
                for field in ("version_id", "etag", "server_side_encryption", "owner_tag")
            ):
                raise PipelineError("local-prestage source inventory must not claim S3 identity")
        elif (
            not isinstance(row["version_id"], str)
            or not row["version_id"]
            or not isinstance(row["etag"], str)
            or not row["etag"]
            or row["server_side_encryption"] != "AES256"
            or row["owner_tag"] != "task-owner"
        ):
            raise PipelineError("immutable-s3 source inventory lacks required S3 controls")
        objects[key] = row
    expected_keys = {
        *(f"videos/{name}" for name in expected_video_names),
        *(f"annotations/anno_visible_2022/{name}.json" for name in expected_video_names),
        *(f"annotations/anno_amodal_2022/{name}.json" for name in expected_video_names),
        "annotations/anno_visible_2022.json",
        "annotations/anno_amodal_2022.json",
        "metadata/splits.json",
    }
    if set(objects) != expected_keys:
        missing = sorted(expected_keys - set(objects))
        extra = sorted(set(objects) - expected_keys)
        raise PipelineError(
            f"source inventory key set differs; missing={missing[:5]}, extra={extra[:5]}"
        )
    if payload.get("total_bytes") != sum(int(row["size_bytes"]) for row in objects.values()):
        raise PipelineError("source inventory total byte count differs from object rows")
    return objects, digest


def _verify_inventory_object(path: Path, row: Mapping[str, Any], *, context: str) -> tuple[str, int]:
    if not path.is_file() or path.is_symlink():
        raise PipelineError(f"{context} is missing or unsafe: {path}")
    size = path.stat().st_size
    digest = sha256_file(path)
    if (size, digest) != (int(row["size_bytes"]), row["sha256"]):
        raise PipelineError(f"{context} bytes differ from immutable source inventory")
    return digest, size


def _window_annotation_summary(
    annotations: Mapping[int, Mapping[str, Mapping[str, ResolvedBox]]], start: int, end: int
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    tracks: set[str] = set()
    interpolated: list[dict[str, Any]] = []
    frames_with_boxes = 0
    for frame in range(start, end + 1):
        frame_tracks = annotations.get(frame, {})
        if frame_tracks:
            frames_with_boxes += 1
        for track_id, modalities in frame_tracks.items():
            tracks.add(track_id)
            for modality, box in modalities.items():
                counts[f"{modality}_{box.provenance}_boxes"] += 1
                if box.provenance == "interpolated":
                    interpolated.append(
                        {
                            "frame_index": frame,
                            "track_id": track_id,
                            "modality": modality,
                            "between_native_frames": [box.left_frame, box.right_frame],
                            "alpha": (frame - int(box.left_frame)) / (int(box.right_frame) - int(box.left_frame)),
                        }
                    )
    return {
        "frames_with_boxes": frames_with_boxes,
        "track_count": len(tracks),
        "track_ids": sorted(tracks, key=lambda value: (len(value), value)),
        "visible_native_boxes": counts["visible_native_boxes"],
        "visible_interpolated_boxes": counts["visible_interpolated_boxes"],
        "interpolated_observations": interpolated,
    }


def _assert_source_matches(candidate: Mapping[str, Any], info: VideoInfo) -> None:
    expected = candidate["source_metadata"]
    if info.frame_count != int(expected["frame_count"]):
        raise PipelineError(f"source frame count mismatch: {info.frame_count} != {expected['frame_count']}")
    if (info.width, info.height) != (int(expected["width"]), int(expected["height"])):
        raise PipelineError("source dimensions differ from annotation metadata")
    if abs(info.fps - float(expected["fps"])) > 0.02:
        raise PipelineError("source FPS differs from annotation metadata")
    if candidate["end_frame"] >= info.frame_count:
        raise PipelineError("window exceeds source video")


def _media_dict(info: VideoInfo, file_name: str) -> dict[str, Any]:
    return {
        "file": file_name,
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "num_frames": info.frame_count,
    }


def _verify_inventory_bytes(payload: bytes, row: Mapping[str, Any], *, context: str) -> tuple[str, int]:
    digest = hashlib.sha256(payload).hexdigest()
    size = len(payload)
    if (size, digest) != (int(row["size_bytes"]), row["sha256"]):
        raise PipelineError(f"{context} bytes differ from immutable source inventory")
    return digest, size


def validate_tracking_sample(
    sample_dir: Path,
    *,
    expected_commit: str,
    ffprobe: str = "ffprobe",
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    sample_dir = Path(sample_dir)
    if not sample_dir.is_dir() or sample_dir.is_symlink():
        raise PipelineError(f"sample directory is missing or unsafe: {sample_dir}")
    entries = sorted(item.name for item in sample_dir.iterdir())
    if entries != sorted(CANONICAL_FILES):
        raise PipelineError(f"sample must contain exactly four canonical files: {sample_dir}")
    for name in CANONICAL_FILES:
        path = sample_dir / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
            raise PipelineError(f"sample file is missing, empty, or unsafe: {path}")
    if (sample_dir / "prompt.txt").read_bytes() != config.prompt.encode("utf-8"):
        raise PipelineError("Prompt bytes differ from the frozen Task 367 contract")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["task"] != {"id": config.task_id, "name": config.task_name, "modality": "v2v"}:
        raise PipelineError("metadata Task identity differs")
    if metadata["pipeline"]["name"] != config.task_name or metadata["pipeline"]["version"] != config.pipeline_version:
        raise PipelineError("metadata pipeline identity differs")
    optional = metadata["optional"]
    required_optional = {
        "candidate_index",
        "logical_candidate_index",
        "candidate_key",
        "selection_rule_version",
        "candidate_inventory_sha256",
        "source_inventory_sha256",
        "source_video",
        "source_annotations",
        "split_source",
        "window",
        "annotation_policy",
        "annotation_summary",
        "source_annotation_summary",
        "rendering",
        "output_sha256",
    }
    if set(optional) != required_optional:
        raise PipelineError("metadata.optional fields differ from the Task 367 contract")
    candidate_index = optional["candidate_index"]
    if not isinstance(candidate_index, int) or config.sample_id(candidate_index) != sample_dir.name:
        raise PipelineError("sample directory does not match candidate index")
    if optional["selection_rule_version"] != SELECTION_RULE_VERSION:
        raise PipelineError("selection rule differs")
    window = optional["window"]
    annotation_policy = optional["annotation_policy"]
    source_video = optional["source_video"]
    if not all(isinstance(value, Mapping) for value in (window, annotation_policy, source_video)):
        raise PipelineError("Task 367 optional structures are malformed")
    if (window.get("length"), window.get("stride"), window.get("tail_policy")) != (81, 16, "discard"):
        raise PipelineError("sample violates frozen 81-frame/stride-16 windowing")
    if window.get("end_frame") - window.get("start_frame") + 1 != 81:
        raise PipelineError("sample frame bounds are inconsistent")
    if annotation_policy.get("interpolation_extrapolates") is not False:
        raise PipelineError("interpolation policy must forbid extrapolation")
    video_name = source_video.get("name")
    if metadata["source"]["uri"] != config.source_video_uri(video_name):
        raise PipelineError("metadata Raw source URI differs")
    if metadata["source"]["sample_id"] != config.source_sample_id(
        video_name, int(window["start_frame"]), int(window["end_frame"])
    ):
        raise PipelineError("metadata source sample ID differs")
    input_info = probe_video(sample_dir / "input_video.mp4", ffprobe)
    target_info = probe_video(sample_dir / "target_video.mp4", ffprobe)
    for label, info in (("input", input_info), ("target", target_info)):
        if info.frame_count != config.window_length:
            raise PipelineError(f"{label} has {info.frame_count} frames, expected {config.window_length}")
        if info.codec_name != "h264" or info.pixel_format != config.video_pixel_format:
            raise PipelineError(f"{label} is not H.264/{config.video_pixel_format}")
        if info.audio_streams:
            raise PipelineError(f"{label} contains audio")
        if metadata["media"][label] != _media_dict(info, f"{label}_video.mp4"):
            raise PipelineError(f"metadata.media.{label} differs from decoded media")
    if (input_info.width, input_info.height, input_info.fps_fraction) != (
        target_info.width,
        target_info.height,
        target_info.fps_fraction,
    ):
        raise PipelineError("Input and Target geometry/FPS differ")
    output_hashes = optional["output_sha256"]
    if not isinstance(output_hashes, Mapping) or set(output_hashes) != {
        "input_video.mp4",
        "target_video.mp4",
        "prompt.txt",
    }:
        raise PipelineError("output hash set differs")
    for name, expected_hash in output_hashes.items():
        if sha256_file(sample_dir / name) != expected_hash:
            raise PipelineError(f"{name} hash differs from Metadata")
    return {
        "sample_id": sample_dir.name,
        "candidate_index": candidate_index,
        "candidate_key": optional["candidate_key"],
        "split": metadata["source"]["split"],
        "video_name": video_name,
        "frame_count": config.window_length,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
    }


def generate_dataset(manifest_path: Path, options: GenerateOptions) -> dict[str, Any]:
    all_records = _load_manifest(manifest_path)
    records = [record for record in all_records if record["split"] in options.allowed_splits]
    if options.sample_indices:
        by_index = {record["candidate_index"]: record for record in records}
        missing = [index for index in options.sample_indices if index not in by_index]
        if missing:
            raise PipelineError(f"sample indices are unavailable in the selected splits: {missing}")
        records = [by_index[index] for index in options.sample_indices]
    elif options.limit is not None:
        records = records[: options.limit]
    visible_store = AnnotationStore(options.visible_annotations, "visible")
    amodal_store = AnnotationStore(options.amodal_annotations, "amodal")
    visible_index = visible_store.index()
    amodal_index = amodal_store.index()
    if visible_index != amodal_index:
        raise PipelineError("visible/amodal indexes differ during generation")
    source_objects, source_inventory_digest = _load_source_inventory(
        options.source_inventory,
        formal=options.formal,
        expected_video_names=set(visible_index),
        config=options.config,
    )
    if source_objects:
        fixed_payloads = {
            "annotations/anno_visible_2022.json": visible_store.aggregate_bytes(),
            "annotations/anno_amodal_2022.json": amodal_store.aggregate_bytes(),
            "metadata/splits.json": Path(options.splits_path).read_bytes(),
        }
        for key, payload in fixed_payloads.items():
            _verify_inventory_bytes(payload, source_objects[key], context=key)
    dataset_root = Path(options.output_root)
    dataset_root.mkdir(parents=True, exist_ok=True)
    candidate_inventory_sha256 = sha256_file(manifest_path)
    annotation_cache: dict[str, tuple[dict[int, dict[str, dict[str, ResolvedBox]]], dict[str, Any]]] = {}
    annotation_identity_cache: dict[str, dict[str, dict[str, Any]]] = {}
    source_identity_cache: dict[Path, dict[str, Any]] = {}
    source_info_cache: dict[Path, VideoInfo] = {}
    written = 0
    skipped = 0
    rejections: list[dict[str, str]] = []
    for candidate in records:
        sample_dir = dataset_root / candidate["sample_id"]
        try:
            video_name = candidate["video_name"]
            source_video = _find_video(options.videos_root, video_name)
            if source_video not in source_info_cache:
                source_info_cache[source_video] = probe_video(source_video, options.ffprobe)
            info = source_info_cache[source_video]
            _assert_source_matches(candidate, info)
            if source_video not in source_identity_cache:
                key = f"videos/{video_name}"
                if source_objects:
                    digest, size = _verify_inventory_object(
                        source_video, source_objects[key], context=key
                    )
                    row = source_objects[key]
                else:
                    digest, size = sha256_file(source_video), source_video.stat().st_size
                    row = {}
                source_identity_cache[source_video] = {
                    "name": video_name,
                    "sha256": digest,
                    "size_bytes": size,
                    "version_id": row.get("version_id"),
                    "etag": row.get("etag"),
                    "width": info.width,
                    "height": info.height,
                    "fps": info.fps,
                    "num_frames": info.frame_count,
                }
            if video_name not in annotation_cache:
                visible_bytes = visible_store.video_bytes(video_name)
                amodal_bytes = amodal_store.video_bytes(video_name)
                annotation_cache[video_name] = resolve_video_annotations(
                    _json_bytes(visible_bytes, f"visible:{video_name}"),
                    _json_bytes(amodal_bytes, f"amodal:{video_name}"),
                    video_name,
                    interpolation_gap_for_fps(info.fps),
                )
                identities: dict[str, dict[str, Any]] = {}
                for modality, payload in (("visible", visible_bytes), ("amodal", amodal_bytes)):
                    key = f"annotations/anno_{modality}_2022/{video_name}.json"
                    if source_objects:
                        digest, size = _verify_inventory_bytes(payload, source_objects[key], context=key)
                        row = source_objects[key]
                    else:
                        digest, size = hashlib.sha256(payload).hexdigest(), len(payload)
                        row = {}
                    identities[modality] = {
                        "uri": options.config.annotation_uri(modality, video_name),
                        "sha256": digest,
                        "size_bytes": size,
                        "version_id": row.get("version_id"),
                        "etag": row.get("etag"),
                    }
                annotation_identity_cache[video_name] = identities
            annotations, whole_video_summary = annotation_cache[video_name]
            start = int(candidate["start_frame"])
            end = int(candidate["end_frame"])
            window_summary = _window_annotation_summary(annotations, start, end)
            if window_summary["frames_with_boxes"] <= 0 or window_summary["track_count"] <= 0:
                raise PipelineError(
                    "candidate has no renderable visible person; zero-person windows are excluded"
                )
            if sample_dir.exists():
                result = validate_tracking_sample(
                    sample_dir,
                    expected_commit=options.expected_commit,
                    ffprobe=options.ffprobe,
                    config=options.config,
                )
                if (result["candidate_index"], result["candidate_key"]) != (
                    candidate["candidate_index"],
                    candidate["candidate_key"],
                ):
                    raise PipelineError("existing sample identity differs from candidate inventory")
                skipped += 1
                continue
            with tempfile.TemporaryDirectory(prefix=f".{candidate['sample_id']}-", dir=dataset_root) as tmp:
                temp_sample = Path(tmp) / candidate["sample_id"]
                temp_sample.mkdir()
                input_path = temp_sample / "input_video.mp4"
                target_path = temp_sample / "target_video.mp4"
                render_window(
                    source_video,
                    start,
                    options.config.window_length,
                    info,
                    annotations,
                    input_path,
                    target_path,
                    trail_length=options.trail_length,
                    ffmpeg=options.ffmpeg,
                    video_name=video_name,
                    config=options.config,
                )
                input_info = probe_video(input_path, options.ffprobe)
                target_info = probe_video(target_path, options.ffprobe)
                (temp_sample / "prompt.txt").write_bytes(options.config.prompt.encode("utf-8"))
                metadata: dict[str, Any] = {
                    "schema_version": "1.2",
                    "sample_id": candidate["sample_id"],
                    "task": {
                        "id": options.config.task_id,
                        "name": options.config.task_name,
                        "modality": "v2v",
                    },
                    "source": {
                        "dataset": options.config.source_dataset,
                        "split": candidate["split"],
                        "sample_id": options.config.source_sample_id(video_name, start, end),
                        "uri": options.config.source_video_uri(video_name),
                    },
                    "media": {
                        "input": _media_dict(input_info, "input_video.mp4"),
                        "target": _media_dict(target_info, "target_video.mp4"),
                    },
                    "pipeline": {
                        "name": options.config.task_name,
                        "version": options.config.pipeline_version,
                        "commit": options.expected_commit,
                    },
                    "optional": {
                        "candidate_index": candidate["candidate_index"],
                        "logical_candidate_index": candidate["logical_candidate_index"],
                        "candidate_key": candidate["candidate_key"],
                        "selection_rule_version": SELECTION_RULE_VERSION,
                        "candidate_inventory_sha256": candidate_inventory_sha256,
                        "source_inventory_sha256": source_inventory_digest,
                        "source_video": source_identity_cache[source_video],
                        "source_annotations": annotation_identity_cache[video_name],
                        "split_source": {
                            "uri": options.config.splits_uri(),
                            "sha256": (
                                source_objects["metadata/splits.json"]["sha256"]
                                if source_objects
                                else sha256_file(options.splits_path)
                            ),
                            "version_id": (
                                source_objects["metadata/splits.json"]["version_id"]
                                if source_objects
                                else None
                            ),
                        },
                        "window": {
                            "start_frame": start,
                            "end_frame": end,
                            "length": options.config.window_length,
                            "stride": options.config.stride,
                            "tail_policy": "discard",
                            "source_video_safe": True,
                            "start_time_ms": math.floor(1000.0 * start / info.fps),
                            "end_time_exclusive_ms": math.floor(1000.0 * (end + 1) / info.fps),
                        },
                        "annotation_policy": {
                            "visible_person_label": 1,
                            "excluded_truthy_labels": ["crowd", "reflection", "*ignore*"],
                            "amodal_usage": "qa-only-never-rendered",
                            "native_and_interpolated_distinguished": True,
                            "max_same_id_gap_frames": interpolation_gap_for_fps(info.fps),
                            "max_same_id_gap_rule": "ceil(source_fps/5)",
                            "interpolation": "linear-between-consecutive-same-id-native-observations",
                            "interpolation_extrapolates": False,
                            "fully_occluded_amodal_blocks_visible_interpolation": True,
                            "duplicate_eligible_frame_track": "quarantine-entire-video",
                        },
                        "annotation_summary": window_summary,
                        "source_annotation_summary": whole_video_summary,
                        "rendering": {
                            "visible_box": "solid-track-color",
                            "persistent_source_track_id": True,
                            "trail_length_frames": options.trail_length,
                            "trail_resets_after_visibility_gap": True,
                            "renderer": "Pillow",
                            "renderer_version": PILLOW_VERSION,
                            "identity_color_hash": "sha256-video-name-track-id-v1",
                            "font": "Pillow-default",
                            "box_line_width_pixels": 3,
                            "trail_line_width_pixels": 3,
                            "text_stroke_width_pixels": 1,
                            "coordinate_policy": "round-xyxy-clip-to-encoded-frame",
                            "direct_and_interpolated_style": "identical",
                            "even_geometry_policy": "right-bottom-black-pad-at-most-one-pixel",
                        },
                        "output_sha256": {
                            "input_video.mp4": sha256_file(input_path),
                            "target_video.mp4": sha256_file(target_path),
                            "prompt.txt": sha256_file(temp_sample / "prompt.txt"),
                        },
                    },
                    "identity": {"sample_fingerprint": "0" * 64},
                }
                metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
                validate_metadata(
                    metadata,
                    sample_id=candidate["sample_id"],
                    expected_commit=options.expected_commit,
                    require_1_2=True,
                )
                (temp_sample / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                validate_tracking_sample(
                    temp_sample,
                    expected_commit=options.expected_commit,
                    ffprobe=options.ffprobe,
                    config=options.config,
                )
                os.replace(temp_sample, sample_dir)
            written += 1
        except (OSError, ValueError, PipelineError) as exc:
            rejections.append({"candidate_key": str(candidate.get("candidate_key")), "reason": str(exc)})
            if options.fail_fast or options.formal:
                raise
    if options.rejections_path is not None:
        path = Path(options.rejections_path)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in rejections),
            encoding="utf-8",
        )
    return {
        "schema_version": "task-367-generation-audit/1",
        "task": {"id": options.config.task_id, "name": options.config.task_name},
        "pipeline_version": options.config.pipeline_version,
        "expected_commit": options.expected_commit,
        "formal": options.formal,
        "candidate_inventory_sha256": candidate_inventory_sha256,
        "source_inventory_sha256": source_inventory_digest,
        "output_root": str(dataset_root),
        "selected_indices": [record["candidate_index"] for record in records],
        "selected": len(records),
        "written": written,
        "skipped_existing": skipped,
        "rejected": len(rejections),
        "rejections": rejections,
    }

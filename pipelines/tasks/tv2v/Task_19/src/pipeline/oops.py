"""Convert Oops! transition annotations into reverse-causality V2V samples.

The implementation deliberately accepts a small set of common annotation
formats instead of guessing a single unpublished archive layout. A caller
supplies the extracted manifest explicitly; every accepted output preserves the
original annotation values and the effective source-video boundaries.  When a
manifest supplies no reviewed event window, the pipeline partitions the source
at high-confidence hard cuts and separated annotation clusters.  It never
emits an unannotated partition.
"""
from __future__ import annotations

import csv
import bisect
import json
import math
import os
import re
import statistics
import subprocess
import tempfile
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote

from core import (
    TaskSample,
    ValidationError,
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_sample,
    write_sample,
)


TASK_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
PIPELINE_ID = "Task_19"
PIPELINE_NAME = "Task_19_oops_reverse_video"
PIPELINE_VERSION = "3.5.0"
DATASET_NAME = "Oops! — Unintentional Action Dataset"
RAW_ARCHIVE_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_19_oops_reverse_video_data-pipeline/"
    "video_and_anns.tar.gz"
)
VIDEO_EXTENSIONS = (".mp4", ".webm", ".mkv", ".mov", ".avi")
DEFAULT_SCENE_CUT_THRESHOLD = 0.25
DEFAULT_ANNOTATION_CLUSTER_SECONDS = 2.0
DEFAULT_MIN_SEGMENT_SECONDS = 1.0
DEFAULT_MAX_BEFORE_SECONDS = 5.0
DEFAULT_MAX_AFTER_SECONDS = 5.0
DEFAULT_OUTPUT_FPS = 16.0
OFFICIAL_SCOPE_POLICY = "official_filtered_native_split_v1"
OFFICIAL_PRIMARY_MANIFEST = "transition_times"
OFFICIAL_HELDOUT_MANIFEST = "heldout_transition_times"

VIDEO_ID_FIELDS = ("video_id", "videoid", "id", "uid", "clip_id", "clipid")
VIDEO_PATH_FIELDS = (
    "video_path", "filepath", "file_path", "path", "filename", "file", "video"
)
SPLIT_FIELDS = ("split", "subset", "set", "partition")
EVENT_ID_FIELDS = ("event_id", "eventid", "event_key")
EVENT_START_FIELDS = (
    "event_start_seconds",
    "event_start_second",
    "event_start",
    "source_event_start_seconds",
)
EVENT_END_FIELDS = (
    "event_end_seconds",
    "event_end_second",
    "event_end",
    "source_event_end_seconds",
)
MANUAL_REVIEW_REASON_FIELDS = (
    "review_reason",
    "manual_review_reason",
    "reason",
)
MANUAL_REVIEW_OBSERVATION_FIELDS = (
    "review_observation",
    "manual_review_observation",
    "observation",
    "notes",
)
PERSON_CONTENT_DISPOSITION_FIELDS = (
    "person_content_disposition",
    "review_disposition",
    "disposition",
)
PERSON_CONTENT_VERSION_FIELDS = (
    "review_version",
    "person_content_review_version",
    "version",
)
TRANSITION_FIELDS: tuple[tuple[str, str], ...] = (
    ("transition_frames", "frames"),
    ("transition_frame", "frames"),
    ("transition_times", "auto"),
    ("transition_time", "auto"),
    ("transition_seconds", "seconds"),
    ("transition_second", "seconds"),
    ("transition_sec", "seconds"),
    ("transition_time_s", "seconds"),
    ("transitions", "auto"),
    ("transition", "auto"),
    ("timestamp", "seconds"),
    ("time", "auto"),
    ("frames", "frames"),
    ("frame", "frames"),
)


class PipelineError(RuntimeError):
    """An input record cannot safely become a V2V sample."""


@dataclass(frozen=True)
class VideoInfo:
    duration_seconds: float
    fps: float
    width: int
    height: int
    num_frames: int


@dataclass(frozen=True)
class TransitionRecord:
    source_record_index: int
    video_id: str
    video_ref: str | None
    source_split: str | None
    transition_values: tuple[float, ...]
    transition_field: str
    transition_unit_hint: str
    event_id: str | None
    event_start_seconds: float | None
    event_end_seconds: float | None
    raw_annotation: Mapping[str, Any]


@dataclass(frozen=True)
class EventPlan:
    """One isolated event to emit from a source record."""

    event_id: str
    start_seconds: float
    end_seconds: float
    transition_seconds: float
    annotation_values: tuple[float, ...]
    annotation_indices: tuple[int, ...]
    annotation_unit: str
    annotation_aggregation: str
    window_provenance: str
    start_boundary_kind: str
    end_boundary_kind: str


@dataclass(frozen=True)
class ManualReviewFlag:
    """A human-observed source that must not use automatic event boundaries."""

    source_key: str
    reason: str
    observation: str | None
    list_path: Path
    source_record_index: int


@dataclass(frozen=True)
class PersonContentReview:
    """One authorised source-level person-content disposition."""

    source_key: str
    disposition: str
    review_version: str
    list_path: Path
    source_record_index: int


@dataclass(frozen=True)
class PipelineOptions:
    raw_root: Path
    manifests: tuple[Path, ...]
    output_root: Path
    split_files: tuple[Path, ...] = ()
    filtered_lists: tuple[Path, ...] = ()
    manual_review_lists: tuple[Path, ...] = ()
    manual_review_queue: Path | None = None
    person_content_review_lists: tuple[Path, ...] = ()
    transition_unit: str = "auto"
    min_segment_seconds: float = DEFAULT_MIN_SEGMENT_SECONDS
    max_before_seconds: float | None = DEFAULT_MAX_BEFORE_SECONDS
    max_after_seconds: float | None = DEFAULT_MAX_AFTER_SECONDS
    boundary_gap_seconds: float = 0.0
    output_fps: float | None = DEFAULT_OUTPUT_FPS
    scene_cut_threshold: float = DEFAULT_SCENE_CUT_THRESHOLD
    annotation_cluster_seconds: float = DEFAULT_ANNOTATION_CLUSTER_SECONDS
    limit: int | None = None
    resume: bool = False
    fail_fast: bool = False
    plan_only: bool = False


def _normalise_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _normalised_mapping(record: Mapping[str, Any]) -> dict[str, tuple[str, Any]]:
    return {_normalise_key(str(key)): (str(key), value) for key, value in record.items()}


def _first_field(
    fields: Mapping[str, tuple[str, Any]], aliases: Sequence[str]
) -> tuple[str, Any] | None:
    for alias in aliases:
        hit = fields.get(alias)
        if hit is not None and hit[1] not in (None, ""):
            return hit
    return None


def _numbers(value: Any, *, field_name: str) -> tuple[float, ...]:
    """Turn a scalar/list/comma-delimited annotation value into finite floats."""
    if isinstance(value, bool):
        raise PipelineError(f"{field_name}: boolean is not a transition value")
    if isinstance(value, (int, float)):
        values = (float(value),)
    elif isinstance(value, str):
        pieces = [piece.strip() for piece in re.split(r"[,;|]", value) if piece.strip()]
        if not pieces:
            raise PipelineError(f"{field_name}: empty transition value")
        try:
            values = tuple(float(piece) for piece in pieces)
        except ValueError as exc:
            raise PipelineError(f"{field_name}: non-numeric transition value {value!r}") from exc
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        flattened: list[float] = []
        for item in value:
            flattened.extend(_numbers(item, field_name=field_name))
        values = tuple(flattened)
    else:
        raise PipelineError(f"{field_name}: unsupported transition type {type(value).__name__}")
    if not values or not all(math.isfinite(number) for number in values):
        raise PipelineError(f"{field_name}: transition values must be finite")
    return values


def _optional_scalar_seconds(
    fields: Mapping[str, tuple[str, Any]], aliases: Sequence[str], *, record_index: int
) -> float | None:
    """Read one explicit event-window bound expressed in source seconds."""
    hit = _first_field(fields, aliases)
    if hit is None:
        return None
    values = _numbers(hit[1], field_name=hit[0])
    if len(values) != 1:
        raise PipelineError(
            f"manifest record {record_index}: {hit[0]!r} must contain exactly one value"
        )
    return values[0]


def _records_from_json(payload: Any) -> list[Mapping[str, Any]]:
    if isinstance(payload, list):
        if not all(isinstance(item, Mapping) for item in payload):
            raise PipelineError("JSON manifest list must contain objects")
        return [dict(item) for item in payload]
    if not isinstance(payload, Mapping):
        raise PipelineError("JSON manifest must contain an object or list of objects")

    for key in ("annotations", "records", "items", "data", "videos"):
        value = payload.get(key)
        if isinstance(value, list):
            if not all(isinstance(item, Mapping) for item in value):
                raise PipelineError(f"JSON manifest field {key!r} must contain objects")
            return [dict(item) for item in value]

    records: list[Mapping[str, Any]] = []
    for video_id, value in payload.items():
        if isinstance(value, Mapping):
            record = dict(value)
            record.setdefault("video_id", str(video_id))
        else:
            record = {"video_id": str(video_id), "transition_time": value}
        records.append(record)
    return records


def _read_manifest(manifest_path: Path) -> list[Mapping[str, Any]]:
    suffix = manifest_path.suffix.lower()
    try:
        text = manifest_path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise PipelineError(f"cannot read manifest {manifest_path}: {exc}") from exc
    if suffix == ".json":
        return _records_from_json(json.loads(text))
    if suffix in {".jsonl", ".ndjson"}:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        return _records_from_json(records)
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        return [dict(row) for row in csv.DictReader(text.splitlines(), delimiter=delimiter)]
    raise PipelineError("manifest must use .json, .jsonl, .ndjson, .csv, or .tsv")


def _split_label(path: Path) -> str:
    stem = _normalise_key(path.stem)
    for canonical in ("train", "val", "test", "heldout"):
        if stem.startswith(canonical):
            return canonical
    return stem or "unspecified"


def _load_split_map(manifest_path: Path, split_files: Sequence[Path]) -> dict[str, str]:
    """Load official Oops! train/val lists or explicitly supplied split lists."""
    candidates = list(split_files)
    if not candidates:
        candidates = [manifest_path.parent / "train.txt", manifest_path.parent / "val.txt"]
    split_map: dict[str, str] = {}
    for split_file in candidates:
        split_file = Path(split_file)
        if not split_file.is_file():
            continue
        label = _split_label(split_file)
        for line in split_file.read_text(encoding="utf-8-sig").splitlines():
            video_id = line.strip()
            if video_id:
                split_map[video_id] = label
    return split_map


def _official_annotation_source(manifest_path: Path) -> str | None:
    """Return the approved source role for a recognised official manifest."""
    stem = _normalise_key(Path(manifest_path).stem)
    if stem == OFFICIAL_HELDOUT_MANIFEST:
        return "heldout"
    if stem == OFFICIAL_PRIMARY_MANIFEST:
        return "primary"
    return None


def _video_identity(value: str) -> str:
    """Normalize an Oops! ID without treating title punctuation as an extension.

    Oops! IDs are often human-readable titles such as ``"Fails vs. Winter19"``.
    ``Path.stem`` would incorrectly collapse every such title at ``"vs"``
    because it treats the period in ``"vs."`` as a suffix separator. Remove
    only a known video filename extension, retaining all other punctuation.
    """
    cleaned = str(value).strip().replace("\\", "/")
    filename = Path(cleaned).name
    lowered = filename.casefold()
    for extension in VIDEO_EXTENSIONS:
        if lowered.endswith(extension):
            return lowered[: -len(extension)]
    return lowered


def _read_video_id_list(path: Path) -> set[str]:
    try:
        values = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise PipelineError(f"cannot read filtered video list {path}: {exc}") from exc
    return {_video_identity(value) for value in values if value.strip()}


def _discover_filtered_lists(
    manifests: Sequence[Path], supplied_lists: Sequence[Path]
) -> tuple[set[str], tuple[Path, ...]]:
    """Find the official filtered set or fail closed for an official run.

    Oops! releases either one `filtered_vids.txt` file or equivalent
    `train_filtered.txt` / `val_filtered.txt` lists.  The full native
    train/val lists are deliberately not a substitute: they include 9,217
    archive members outside the curated official scope.
    """
    explicit = tuple(Path(path).resolve() for path in supplied_lists if Path(path).is_file())
    candidates: list[Path] = []
    for manifest in manifests:
        manifest = Path(manifest)
        for directory in (manifest.parent, manifest.parent.parent):
            for name in ("filtered_vids.txt", "train_filtered.txt", "val_filtered.txt"):
                candidate = directory / name
                if candidate.is_file() and candidate not in candidates:
                    candidates.append(candidate)
    discovered = tuple(path.resolve() for path in candidates if path.is_file())
    if explicit:
        existing = explicit
    else:
        combined = tuple(path for path in discovered if path.name == "filtered_vids.txt")
        train_filtered = tuple(path for path in discovered if path.name == "train_filtered.txt")
        val_filtered = tuple(path for path in discovered if path.name == "val_filtered.txt")
        existing = combined or (train_filtered + val_filtered if train_filtered and val_filtered else ())
    if not existing:
        raise PipelineError(
            "official Oops! scope requires filtered_vids.txt (or train_filtered.txt and "
            "val_filtered.txt); supply it with --filtered-list instead of falling back to "
            "the unfiltered native archive"
        )
    values: set[str] = set()
    for path in existing:
        values.update(_read_video_id_list(path))
    if not values:
        raise PipelineError(f"official filtered lists are empty: {', '.join(map(str, existing))}")
    return values, existing


def _official_oops_records(
    manifest_path: Path, split_files: Sequence[Path]
) -> list[Mapping[str, Any]] | None:
    """Recognize Oops!' `transition_times.json` and retain valid worker times.

    Official records map video ID to `t` (one absolute-second value per worker),
    `len`, `rel_t`, and uncertainty fields. A value of -1 marks a worker who
    could not locate a transition. Valid absolute worker times are retained so
    the event planner can discard unannotated source partitions and split
    distinct annotated events; each emitted event uses its cluster median. The
    complete original record remains in output metadata.
    """
    if manifest_path.suffix.lower() != ".json":
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"cannot parse JSON manifest {manifest_path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        return None
    official_values = [value for value in payload.values() if isinstance(value, Mapping)]
    if not official_values or not any("t" in value for value in official_values):
        return None

    annotation_source = _official_annotation_source(manifest_path)
    split_map = _load_split_map(manifest_path, split_files)
    default_split = "heldout" if _normalise_key(manifest_path.stem).startswith("heldout") else None
    records: list[Mapping[str, Any]] = []
    for video_id, value in payload.items():
        if not isinstance(value, Mapping) or "t" not in value:
            continue
        raw = dict(value)
        try:
            worker_times = _numbers(raw["t"], field_name=f"{video_id}.t")
        except PipelineError:
            worker_times = ()
        try:
            annotated_length = float(raw.get("len"))
        except (TypeError, ValueError):
            annotated_length = float("nan")
        valid_times = [
            time for time in worker_times
            if math.isfinite(time) and time >= 0 and (
                not math.isfinite(annotated_length) or time <= annotated_length
            )
        ]
        record = dict(raw)
        record.update(
            {
                "video_id": str(video_id),
                # Keep -1 for no-consensus records. The event planner will
                # record a clear skip instead of fabricating a transition.
                "transition_seconds": valid_times if valid_times else -1.0,
                "split": split_map.get(str(video_id), default_split),
                "_pipeline_annotation_source": (
                    f"official_{annotation_source}" if annotation_source else "official_unknown"
                ),
                "_pipeline_annotation_source_manifest": str(manifest_path),
                "_pipeline_transition_aggregation": "median_event_cluster_worker_seconds",
                "_pipeline_valid_worker_count": len(valid_times),
                "_pipeline_total_worker_count": len(worker_times),
            }
        )
        records.append(record)
    return records


def parse_manifest(
    manifest_path: Path, split_files: Sequence[Path] = ()
) -> list[TransitionRecord]:
    """Parse an explicit source manifest into source-neutral transition records."""
    manifest_path = Path(manifest_path)
    source_records = _official_oops_records(manifest_path, split_files)
    if source_records is None:
        source_records = _read_manifest(manifest_path)
    parsed: list[TransitionRecord] = []
    for source_record_index, raw_record in enumerate(source_records):
        fields = _normalised_mapping(raw_record)
        video_id_hit = _first_field(fields, VIDEO_ID_FIELDS)
        video_path_hit = _first_field(fields, VIDEO_PATH_FIELDS)
        if video_id_hit is None and video_path_hit is None:
            raise PipelineError(
                f"manifest record {source_record_index}: needs video_id/id or video_path/path"
            )

        video_ref = str(video_path_hit[1]) if video_path_hit is not None else None
        video_id = str(video_id_hit[1]) if video_id_hit is not None else Path(video_ref).stem
        if not video_id.strip():
            raise PipelineError(f"manifest record {source_record_index}: empty video ID")

        transition_hit = _first_field(fields, [field for field, _ in TRANSITION_FIELDS])
        if transition_hit is None:
            raise PipelineError(
                f"manifest record {source_record_index}: no transition field; expected one of "
                + ", ".join(field for field, _ in TRANSITION_FIELDS)
            )
        transition_field = _normalise_key(transition_hit[0])
        transition_unit_hint = next(
            hint for field, hint in TRANSITION_FIELDS if field == transition_field
        )
        transition_values = _numbers(transition_hit[1], field_name=transition_hit[0])
        split_hit = _first_field(fields, SPLIT_FIELDS)
        event_id_hit = _first_field(fields, EVENT_ID_FIELDS)
        event_start_seconds = _optional_scalar_seconds(
            fields, EVENT_START_FIELDS, record_index=source_record_index
        )
        event_end_seconds = _optional_scalar_seconds(
            fields, EVENT_END_FIELDS, record_index=source_record_index
        )
        if (event_start_seconds is None) != (event_end_seconds is None):
            raise PipelineError(
                f"manifest record {source_record_index}: event_start_seconds and "
                "event_end_seconds must be supplied together"
            )
        if event_start_seconds is not None:
            if event_id_hit is None or not str(event_id_hit[1]).strip():
                raise PipelineError(
                    f"manifest record {source_record_index}: explicit event bounds require event_id"
                )
            if event_start_seconds < 0 or event_end_seconds <= event_start_seconds:
                raise PipelineError(
                    f"manifest record {source_record_index}: invalid event window "
                    f"[{event_start_seconds}, {event_end_seconds}]"
                )
            if len(transition_values) != 1:
                raise PipelineError(
                    f"manifest record {source_record_index}: a reviewed event needs exactly "
                    "one transition value"
                )
        parsed.append(
            TransitionRecord(
                source_record_index=source_record_index,
                video_id=video_id.strip(),
                video_ref=video_ref,
                source_split=str(split_hit[1]).strip() if split_hit is not None else None,
                transition_values=transition_values,
                transition_field=transition_hit[0],
                transition_unit_hint=transition_unit_hint,
                event_id=(
                    str(event_id_hit[1]).strip()
                    if event_id_hit is not None and str(event_id_hit[1]).strip()
                    else None
                ),
                event_start_seconds=event_start_seconds,
                event_end_seconds=event_end_seconds,
                raw_annotation=dict(raw_record),
            )
        )
    if not parsed:
        raise PipelineError(f"manifest contains no records: {manifest_path}")
    return parsed


def _load_manual_review_flags(
    review_lists: Sequence[Path],
) -> dict[str, tuple[ManualReviewFlag, ...]]:
    """Load human-observed continuous-shot exceptions without guessing semantics.

    A review list uses the same JSON/JSONL/CSV/TSV container formats as an
    annotation manifest, but each record requires a video ID/path and a
    non-empty ``review_reason`` (``reason`` is accepted for CSV convenience).
    The list is an explicit visual-review input: the pipeline intentionally
    does not pretend that hard cuts or timestamps can detect a second,
    semantically unrelated incident in one continuous shot.
    """
    flags: dict[str, list[ManualReviewFlag]] = {}
    for review_list in review_lists:
        review_list = Path(review_list)
        source_records = _read_manifest(review_list)
        if not source_records:
            raise PipelineError(f"manual review list contains no records: {review_list}")
        for source_record_index, raw_record in enumerate(source_records):
            fields = _normalised_mapping(raw_record)
            video_id_hit = _first_field(fields, VIDEO_ID_FIELDS)
            video_path_hit = _first_field(fields, VIDEO_PATH_FIELDS)
            if video_id_hit is None and video_path_hit is None:
                raise PipelineError(
                    f"manual review record {source_record_index} in {review_list}: "
                    "needs video_id/id or video_path/path"
                )
            source_value = (
                str(video_id_hit[1]) if video_id_hit is not None else str(video_path_hit[1])
            )
            source_key = _video_identity(source_value)
            reason_hit = _first_field(fields, MANUAL_REVIEW_REASON_FIELDS)
            if reason_hit is None or not str(reason_hit[1]).strip():
                raise PipelineError(
                    f"manual review record {source_record_index} in {review_list}: "
                    "needs a non-empty review_reason"
                )
            observation_hit = _first_field(fields, MANUAL_REVIEW_OBSERVATION_FIELDS)
            observation = (
                str(observation_hit[1]).strip()
                if observation_hit is not None and str(observation_hit[1]).strip()
                else None
            )
            flags.setdefault(source_key, []).append(
                ManualReviewFlag(
                    source_key=source_key,
                    reason=str(reason_hit[1]).strip(),
                    observation=observation,
                    list_path=review_list.resolve(),
                    source_record_index=source_record_index,
                )
            )
    return {source_key: tuple(values) for source_key, values in flags.items()}


def _load_person_content_reviews(
    review_lists: Sequence[Path],
) -> dict[str, PersonContentReview]:
    """Load a versioned, fail-closed retain/exclude disposition per source.

    This is intentionally a separate input from the continuous-shot exception
    queue. A person-content decision answers whether a source may be retained
    in restricted internal evidence; it does not resolve event-boundary risk.
    """
    reviews: dict[str, PersonContentReview] = {}
    for review_list in review_lists:
        review_list = Path(review_list)
        source_records = _read_manifest(review_list)
        if not source_records:
            raise PipelineError(f"person-content review list contains no records: {review_list}")
        for source_record_index, raw_record in enumerate(source_records):
            fields = _normalised_mapping(raw_record)
            video_id_hit = _first_field(fields, VIDEO_ID_FIELDS)
            video_path_hit = _first_field(fields, VIDEO_PATH_FIELDS)
            if video_id_hit is None and video_path_hit is None:
                raise PipelineError(
                    f"person-content review record {source_record_index} in {review_list}: "
                    "needs video_id/id or video_path/path"
                )
            source_value = (
                str(video_id_hit[1]) if video_id_hit is not None else str(video_path_hit[1])
            )
            source_key = _video_identity(source_value)
            disposition_hit = _first_field(fields, PERSON_CONTENT_DISPOSITION_FIELDS)
            disposition = (
                str(disposition_hit[1]).strip().lower() if disposition_hit is not None else ""
            )
            if disposition not in {"retain_internal", "exclude"}:
                raise PipelineError(
                    f"person-content review record {source_record_index} in {review_list}: "
                    "person_content_disposition must be retain_internal or exclude"
                )
            version_hit = _first_field(fields, PERSON_CONTENT_VERSION_FIELDS)
            if version_hit is None or not str(version_hit[1]).strip():
                raise PipelineError(
                    f"person-content review record {source_record_index} in {review_list}: "
                    "needs a non-empty review_version"
                )
            if source_key in reviews:
                raise PipelineError(
                    "person-content review lists contain duplicate source disposition: "
                    f"{source_value!r}; consolidate it in a new versioned list"
                )
            reviews[source_key] = PersonContentReview(
                source_key=source_key,
                disposition=disposition,
                review_version=str(version_hit[1]).strip(),
                list_path=review_list.resolve(),
                source_record_index=source_record_index,
            )
    return reviews


class VideoResolver:
    """Resolve manifest identifiers against an extracted Oops! raw-data tree."""

    def __init__(self, raw_root: Path):
        self.raw_root = Path(raw_root).resolve()
        if not self.raw_root.is_dir():
            raise PipelineError(f"raw root does not exist: {self.raw_root}")
        self._by_name: dict[str, Path] | None = None
        self._by_stem: dict[str, Path] | None = None

    def _build_index(self) -> None:
        by_name: dict[str, Path] = {}
        by_stem: dict[str, Path] = {}
        for candidate in self.raw_root.rglob("*"):
            if not candidate.is_file() or candidate.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            by_name.setdefault(candidate.name.lower(), candidate)
            by_stem.setdefault(_video_identity(candidate.name), candidate)
        self._by_name = by_name
        self._by_stem = by_stem

    def resolve(self, record: TransitionRecord) -> Path:
        direct_candidates: list[Path] = []
        if record.video_ref:
            supplied = Path(record.video_ref)
            direct_candidates.append(supplied if supplied.is_absolute() else self.raw_root / supplied)
        id_path = Path(record.video_id)
        if id_path.suffix.lower() in VIDEO_EXTENSIONS:
            direct_candidates.append(self.raw_root / id_path)
        else:
            for directory in (self.raw_root, self.raw_root / "videos", self.raw_root / "oops_video"):
                for extension in VIDEO_EXTENSIONS:
                    direct_candidates.append(directory / f"{record.video_id}{extension}")
        for candidate in direct_candidates:
            if candidate.is_file():
                return candidate.resolve()

        if self._by_name is None or self._by_stem is None:
            self._build_index()
        assert self._by_name is not None and self._by_stem is not None
        by_name = self._by_name.get(Path(record.video_id).name.lower())
        by_stem = self._by_stem.get(_video_identity(record.video_id))
        match = by_name or by_stem
        if match is None:
            raise PipelineError(f"source video not found for {record.video_id!r}")
        return match.resolve()


def _float_rate(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_video(video_path: Path) -> VideoInfo:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate,r_frame_rate,width,height,duration,nb_frames",
        "-show_entries", "format=duration", "-of", "json", str(video_path),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise PipelineError(f"ffprobe failed for {video_path}: {result.stderr.strip()}")
    try:
        payload = json.loads(result.stdout)
        stream = payload["streams"][0]
        duration = float(stream.get("duration") or payload["format"]["duration"])
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise PipelineError(f"ffprobe returned incomplete video metadata for {video_path}") from exc
    fps = _float_rate(stream.get("avg_frame_rate")) or _float_rate(stream.get("r_frame_rate"))
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(fps) or fps <= 0:
        raise PipelineError(f"invalid duration/FPS for {video_path}: duration={duration}, fps={fps}")
    try:
        num_frames = int(stream.get("nb_frames"))
    except (TypeError, ValueError):
        num_frames = round(duration * fps)
    if num_frames <= 0:
        raise PipelineError(f"invalid frame count for {video_path}: {num_frames}")
    return VideoInfo(
        duration_seconds=duration,
        fps=fps,
        width=int(stream.get("width") or 0),
        height=int(stream.get("height") or 0),
        num_frames=num_frames,
    )


def transition_seconds(
    annotation_value: float,
    *,
    selected_unit: str,
    field_hint: str,
    source_info: VideoInfo,
) -> tuple[float, str]:
    """Resolve an annotation value into seconds and report the effective unit."""
    unit = selected_unit if selected_unit != "auto" else field_hint
    if unit == "auto":
        unit = "normalized" if 0.0 <= annotation_value <= 1.0 else "seconds"
    if unit == "frames":
        return annotation_value / source_info.fps, unit
    if unit == "normalized":
        return annotation_value * source_info.duration_seconds, unit
    if unit == "seconds":
        return annotation_value, unit
    raise PipelineError(f"unsupported transition unit: {unit}")


def scene_cut_times(video_path: Path, *, threshold: float) -> tuple[float, ...]:
    """Return high-confidence hard-cut timestamps reported by FFmpeg's scene score."""
    with tempfile.TemporaryDirectory(prefix="task19-scene-cuts-") as temporary_directory:
        report_path = Path(temporary_directory) / "scene-cuts.txt"
        filter_graph = (
            f"select='gt(scene,{threshold:.6f})',"
            f"metadata=print:file={report_path}"
        )
        result = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                "-i", str(video_path), "-map", "0:v:0", "-an", "-vf", filter_graph,
                "-f", "null", "-",
            ],
            text=True,
            capture_output=True,
        )
        if result.returncode != 0:
            raise PipelineError(
                f"ffmpeg scene detection failed for {video_path}: {result.stderr.strip()}"
            )
        if not report_path.is_file():
            return ()
        values = [float(value) for value in re.findall(
            r"pts_time:([-+]?(?:\d+(?:\.\d*)?|\.\d+))", report_path.read_text(encoding="utf-8")
        )]
    unique: list[float] = []
    for value in values:
        if math.isfinite(value) and (not unique or abs(value - unique[-1]) > 1e-4):
            unique.append(value)
    return tuple(unique)


def segment_bounds(
    transition_time_seconds: float,
    source_duration_seconds: float,
    options: PipelineOptions,
    *,
    event_start_seconds: float,
    event_end_seconds: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return before/after intervals confined to one isolated source event."""
    if options.boundary_gap_seconds < 0:
        raise PipelineError("boundary gap must be non-negative")
    epsilon = 1e-6
    if event_start_seconds < -epsilon or event_end_seconds > source_duration_seconds + epsilon:
        raise PipelineError(
            "event window lies outside source duration: "
            f"[{event_start_seconds:.6f}, {event_end_seconds:.6f}] vs "
            f"{source_duration_seconds:.6f}s"
        )
    if event_end_seconds <= event_start_seconds:
        raise PipelineError("event window must have positive duration")
    if not event_start_seconds < transition_time_seconds < event_end_seconds:
        raise PipelineError(
            "transition must lie strictly inside its event window: "
            f"t={transition_time_seconds:.6f}, "
            f"window=[{event_start_seconds:.6f}, {event_end_seconds:.6f}]"
        )
    half_gap = options.boundary_gap_seconds / 2.0
    before_end = transition_time_seconds - half_gap
    after_start = transition_time_seconds + half_gap
    before_start = event_start_seconds if options.max_before_seconds is None else max(
        event_start_seconds, before_end - options.max_before_seconds
    )
    after_end = event_end_seconds if options.max_after_seconds is None else min(
        event_end_seconds, after_start + options.max_after_seconds
    )
    before = (before_start, before_end)
    after = (after_start, after_end)
    if before_end - before_start < options.min_segment_seconds:
        raise PipelineError(f"before segment is shorter than {options.min_segment_seconds}s")
    if after_end - after_start < options.min_segment_seconds:
        raise PipelineError(f"after segment is shorter than {options.min_segment_seconds}s")
    return before, after


def _clip_video(
    source_path: Path,
    destination_path: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    output_fps: float | None,
) -> VideoInfo:
    duration = end_seconds - start_seconds
    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(source_path), "-ss", f"{start_seconds:.6f}", "-t", f"{duration:.6f}",
        "-map", "0:v:0", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
    ]
    if output_fps is not None:
        command.extend(["-r", f"{output_fps:.6f}"])
    command.extend([
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(destination_path),
    ])
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise PipelineError(f"ffmpeg clip failed for {source_path}: {result.stderr.strip()}")
    if not destination_path.is_file() or destination_path.stat().st_size == 0:
        raise PipelineError(f"ffmpeg did not create {destination_path}")
    return probe_video(destination_path)


def _relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _source_relative_path(path: Path, raw_root: Path) -> str:
    """Return a stable source-relative path; never leak a local absolute path."""
    try:
        return path.resolve().relative_to(raw_root.resolve()).as_posix()
    except ValueError as exc:
        raise PipelineError(
            f"source video must reside below raw root for canonical metadata: {path}"
        ) from exc


def _source_uri(source_relative_path: str) -> str:
    """Canonical preserved-Raw location, with the archive member in its fragment."""
    return RAW_ARCHIVE_URI + "#" + quote(source_relative_path, safe="/")


def _prompt() -> str:
    return (
        "The input video shows the consequence of an unintentional incident. "
        "Generate the immediately preceding video segment from the same incident "
        "that led to this outcome."
    )


class Task19OopsPipeline:
    """Split Oops! sources into annotation-bearing, isolated Task_19 events."""

    def __init__(self, options: PipelineOptions):
        if options.min_segment_seconds <= 0:
            raise PipelineError("min segment duration must be positive")
        if options.max_before_seconds is not None and options.max_before_seconds <= 0:
            raise PipelineError("max before duration must be positive")
        if options.max_after_seconds is not None and options.max_after_seconds <= 0:
            raise PipelineError("max after duration must be positive")
        if options.output_fps is not None and options.output_fps <= 0:
            raise PipelineError("output FPS must be positive")
        if not 0.0 < options.scene_cut_threshold <= 1.0:
            raise PipelineError("scene cut threshold must lie in (0, 1]")
        if options.annotation_cluster_seconds <= 0:
            raise PipelineError("annotation cluster duration must be positive")
        if options.manual_review_queue is not None and not options.manual_review_lists:
            raise PipelineError(
                "--manual-review-queue requires at least one --manual-review-list"
            )
        self.options = options
        self._pipeline_commit: str | None = None
        if not options.plan_only:
            try:
                self._pipeline_commit = resolve_clean_commit(REPOSITORY_ROOT)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                raise PipelineError(
                    "formal Task 19 media generation requires a clean repository worktree "
                    "and a resolvable exact commit"
                ) from exc

    def _converted_annotations(
        self, record: TransitionRecord, source_info: VideoInfo
    ) -> tuple[tuple[int, float, float, str], ...]:
        """Return valid source annotations as index, raw value, seconds, and unit."""
        converted: list[tuple[int, float, float, str]] = []
        for annotation_index, annotation_value in enumerate(record.transition_values):
            # Oops! uses -1 for a worker that could not locate a transition.
            if annotation_value < 0:
                continue
            time_seconds, effective_unit = transition_seconds(
                annotation_value,
                selected_unit=self.options.transition_unit,
                field_hint=record.transition_unit_hint,
                source_info=source_info,
            )
            if not 0.0 < time_seconds < source_info.duration_seconds:
                raise PipelineError(
                    f"transition {time_seconds:.6f}s is outside source duration "
                    f"(0, {source_info.duration_seconds:.6f})"
                )
            converted.append((annotation_index, annotation_value, time_seconds, effective_unit))
        if len({item[3] for item in converted}) > 1:
            raise PipelineError(
                "annotation values resolve to inconsistent units; specify --transition-unit"
            )
        return tuple(sorted(converted, key=lambda item: item[2]))

    @staticmethod
    def _clusters(
        annotations: Sequence[tuple[int, float, float, str]], maximum_gap_seconds: float
    ) -> tuple[tuple[tuple[int, float, float, str], ...], ...]:
        clusters: list[list[tuple[int, float, float, str]]] = []
        for annotation in annotations:
            if not clusters or annotation[2] - clusters[-1][-1][2] > maximum_gap_seconds:
                clusters.append([annotation])
            else:
                clusters[-1].append(annotation)
        return tuple(tuple(cluster) for cluster in clusters)

    def _plan_events(
        self,
        record: TransitionRecord,
        source_path: Path,
        source_info: VideoInfo,
    ) -> tuple[tuple[EventPlan, ...], int]:
        """Make safe event windows, dropping source partitions with no annotation."""
        annotations = self._converted_annotations(record, source_info)
        if record.event_start_seconds is not None and record.event_end_seconds is not None:
            if len(annotations) != 1:
                raise PipelineError("a reviewed event must retain exactly one valid transition")
            annotation_index, annotation_value, time_seconds, effective_unit = annotations[0]
            return (
                EventPlan(
                    event_id=record.event_id or "",
                    start_seconds=record.event_start_seconds,
                    end_seconds=record.event_end_seconds,
                    transition_seconds=time_seconds,
                    annotation_values=(annotation_value,),
                    annotation_indices=(annotation_index,),
                    annotation_unit=effective_unit,
                    annotation_aggregation=record.raw_annotation.get(
                        "_pipeline_transition_aggregation", "direct_annotation_value"
                    ),
                    window_provenance="reviewed_event_manifest",
                    start_boundary_kind="reviewed_manifest",
                    end_boundary_kind="reviewed_manifest",
                ),
            ), 0

        # A source without a valid annotation cannot provide a task boundary and
        # is intentionally not emitted, even if it contains visually salient action.
        if not annotations:
            return (), 1

        epsilon = 1e-4
        cuts = tuple(
            cut for cut in scene_cut_times(
                source_path, threshold=self.options.scene_cut_threshold
            )
            if epsilon < cut < source_info.duration_seconds - epsilon
        )
        edges = (0.0, *cuts, source_info.duration_seconds)
        scene_annotations: list[list[tuple[int, float, float, str]]] = [
            [] for _ in range(len(edges) - 1)
        ]
        for annotation in annotations:
            scene_index = bisect.bisect_right(cuts, annotation[2])
            scene_annotations[scene_index].append(annotation)

        plans: list[EventPlan] = []
        auto_event_index = 0
        for scene_index, scene_values in enumerate(scene_annotations):
            if not scene_values:
                continue
            clusters = self._clusters(scene_values, self.options.annotation_cluster_seconds)
            cluster_times = [statistics.median(item[2] for item in cluster) for cluster in clusters]
            for cluster_index, cluster in enumerate(clusters):
                if cluster_index == 0:
                    start_seconds = edges[scene_index]
                    start_kind = "source_start" if scene_index == 0 else "scene_cut"
                else:
                    start_seconds = (cluster_times[cluster_index - 1] + cluster_times[cluster_index]) / 2.0
                    start_kind = "annotation_midpoint"
                if cluster_index == len(clusters) - 1:
                    end_seconds = edges[scene_index + 1]
                    end_kind = "source_end" if scene_index == len(scene_annotations) - 1 else "scene_cut"
                else:
                    end_seconds = (cluster_times[cluster_index] + cluster_times[cluster_index + 1]) / 2.0
                    end_kind = "annotation_midpoint"
                transition_time = cluster_times[cluster_index]
                if not start_seconds < transition_time < end_seconds:
                    raise PipelineError(
                        "transition lies on an automatic event boundary; provide a reviewed "
                        "event window for this source"
                    )
                plans.append(
                    EventPlan(
                        event_id=(
                            f"auto_{record.source_record_index:09d}_{auto_event_index:02d}"
                        ),
                        start_seconds=start_seconds,
                        end_seconds=end_seconds,
                        transition_seconds=transition_time,
                        annotation_values=tuple(item[1] for item in cluster),
                        annotation_indices=tuple(item[0] for item in cluster),
                        annotation_unit=cluster[0][3],
                        annotation_aggregation=record.raw_annotation.get(
                            "_pipeline_transition_aggregation", "median_annotation_cluster"
                        ),
                        window_provenance="annotation_scene_partition",
                        start_boundary_kind=start_kind,
                        end_boundary_kind=end_kind,
                    )
                )
                auto_event_index += 1
        return tuple(plans), len(scene_annotations) - sum(bool(values) for values in scene_annotations)

    def _apply_official_scope_policy(
        self, records: Sequence[TransitionRecord]
    ) -> tuple[list[TransitionRecord], dict[str, Any]]:
        """Enforce the Gate-A-approved filtered/native-split policy.

        Official `transition_times.json` is canonical only for native train
        IDs.  `heldout_transition_times.json` is canonical only for native val
        IDs. Their overlap must never create duplicate source-derived samples.
        A reviewed exception manifest is confined to the same filtered source
        set whenever the caller supplies `--filtered-list`.
        """
        official_run = any(
            _official_annotation_source(manifest) is not None
            for manifest in self.options.manifests
        )
        scope_active = official_run or bool(self.options.filtered_lists)
        policy: dict[str, Any] = {
            "name": OFFICIAL_SCOPE_POLICY if scope_active else None,
            "filtered_lists": [],
            "excluded_unfiltered_records": 0,
            "excluded_wrong_annotation_source_records": 0,
            "deduplicated_official_source_records": 0,
            "overridden_automatic_source_records": 0,
        }
        if not scope_active:
            return self._apply_reviewed_event_overrides(list(records), policy)

        filtered_ids, filtered_lists = _discover_filtered_lists(
            self.options.manifests, self.options.filtered_lists
        )
        policy["filtered_lists"] = [str(path) for path in filtered_lists]
        selected: list[TransitionRecord] = []
        selected_official_sources: set[str] = set()
        expected_split = {"official_primary": "train", "official_heldout": "val"}

        for record in records:
            source_key = _video_identity(record.video_id)
            if source_key not in filtered_ids:
                policy["excluded_unfiltered_records"] += 1
                continue
            annotation_source = str(record.raw_annotation.get("_pipeline_annotation_source", ""))
            required_split = expected_split.get(annotation_source)
            if required_split is not None:
                if record.source_split != required_split:
                    policy["excluded_wrong_annotation_source_records"] += 1
                    continue
                if source_key in selected_official_sources:
                    policy["deduplicated_official_source_records"] += 1
                    continue
                selected_official_sources.add(source_key)
            selected.append(
                replace(
                    record,
                    raw_annotation={
                        **record.raw_annotation,
                        "_pipeline_scope_policy": OFFICIAL_SCOPE_POLICY,
                        "_pipeline_filtered_lists": [str(path) for path in filtered_lists],
                    },
                )
            )
        return self._apply_reviewed_event_overrides(selected, policy)

    @staticmethod
    def _apply_reviewed_event_overrides(
        records: Sequence[TransitionRecord], policy: dict[str, Any]
    ) -> tuple[list[TransitionRecord], dict[str, Any]]:
        """Let reviewed event windows replace, rather than duplicate, auto plans.

        A reviewed manifest can name more than one isolated event from one
        source.  When such records are supplied together with the official
        manifest, every unbounded record for that source is removed before
        planning so the reviewed source cannot also generate its old automatic
        full-shot candidate.
        """
        reviewed_sources = {
            _video_identity(record.video_id)
            for record in records
            if record.event_start_seconds is not None and record.event_end_seconds is not None
        }
        if not reviewed_sources:
            return list(records), policy
        selected: list[TransitionRecord] = []
        for record in records:
            if (
                _video_identity(record.video_id) in reviewed_sources
                and record.event_start_seconds is None
            ):
                policy["overridden_automatic_source_records"] += 1
                continue
            selected.append(record)
        return selected, policy

    def _manual_review_queue_path(self) -> Path | None:
        if not self.options.manual_review_lists:
            return None
        if self.options.manual_review_queue is not None:
            return Path(self.options.manual_review_queue)
        return self.options.output_root / f"{PIPELINE_NAME}_manual-review-queue.json"

    @staticmethod
    def _defer_manual_review_records(
        records: Sequence[TransitionRecord],
        review_flags: Mapping[str, Sequence[ManualReviewFlag]],
    ) -> tuple[list[TransitionRecord], list[dict[str, Any]]]:
        """Defer human-flagged continuous-shot sources before event planning."""
        selected: list[TransitionRecord] = []
        entries: list[dict[str, Any]] = []
        for record in records:
            flags = review_flags.get(_video_identity(record.video_id), ())
            if not flags:
                selected.append(record)
                continue
            entries.append(
                {
                    "queue_id": f"{PIPELINE_NAME}_manual-review_{record.source_record_index:09d}",
                    "status": "pending_human_review",
                    "source": {
                        "video_id": record.video_id,
                        "video_ref": record.video_ref,
                        "split": record.source_split,
                        "annotation_source": record.raw_annotation.get(
                            "_pipeline_annotation_source", "reviewed_or_custom_manifest"
                        ),
                        "manifest": record.raw_annotation.get("_pipeline_manifest"),
                        "record_index": record.source_record_index,
                    },
                    "transition": {
                        "annotation_field": record.transition_field,
                        "annotation_values": list(record.transition_values),
                        "annotation_unit_hint": record.transition_unit_hint,
                    },
                    "review_flags": [
                        {
                            "reason": flag.reason,
                            "observation": flag.observation,
                            "list_path": str(flag.list_path),
                            "list_record_index": flag.source_record_index,
                        }
                        for flag in flags
                    ],
                    "required_resolution": (
                        "Do not emit automatically. Either retain this source in a new "
                        "versioned manual-review list as excluded, or supply a new "
                        "reviewed manifest record with event_id, event_start_seconds, "
                        "event_end_seconds, and exactly one transition_seconds value."
                    ),
                }
            )
        return selected, entries

    @staticmethod
    def _apply_person_content_reviews(
        records: Sequence[TransitionRecord],
        reviews: Mapping[str, PersonContentReview],
    ) -> tuple[list[TransitionRecord], dict[str, Any]]:
        """Apply explicit restricted-internal retain/exclude source decisions."""
        if not reviews:
            return list(records), {
                "active": False,
                "considered_source_count": len({_video_identity(record.video_id) for record in records}),
                "retained_source_count": 0,
                "excluded_source_count": 0,
                "unreviewed_source_count": 0,
                "deferred_record_count": 0,
            }
        selected: list[TransitionRecord] = []
        considered_source_keys = {_video_identity(record.video_id) for record in records}
        retained_source_keys: set[str] = set()
        excluded_source_keys: set[str] = set()
        unreviewed_source_keys: set[str] = set()
        deferred_record_count = 0
        for record in records:
            review = reviews.get(_video_identity(record.video_id))
            if review is None:
                unreviewed_source_keys.add(_video_identity(record.video_id))
                deferred_record_count += 1
                continue
            if review.disposition == "exclude":
                excluded_source_keys.add(review.source_key)
                deferred_record_count += 1
                continue
            retained_source_keys.add(review.source_key)
            selected.append(record)
        return selected, {
            "active": True,
            "considered_source_count": len(considered_source_keys),
            "retained_source_count": len(retained_source_keys),
            "excluded_source_count": len(excluded_source_keys),
            "unreviewed_source_count": len(unreviewed_source_keys),
            "deferred_record_count": deferred_record_count,
            "unmatched_declared_source_count": len(set(reviews) - considered_source_keys),
        }

    @staticmethod
    def _write_manual_review_queue(
        queue_path: Path,
        *,
        review_lists: Sequence[Path],
        review_flags: Mapping[str, Sequence[ManualReviewFlag]],
        entries: Sequence[Mapping[str, Any]],
    ) -> None:
        """Write a new, immutable-by-default queue for human exception review."""
        queue_path = Path(queue_path)
        if queue_path.exists():
            raise PipelineError(
                f"manual review queue already exists: {queue_path}; provide a new dated "
                "--manual-review-queue path rather than overwriting review history"
            )
        queue_path.parent.mkdir(parents=True, exist_ok=True)
        entry_source_keys = {
            _video_identity(str(entry["source"]["video_id"])) for entry in entries
        }
        payload = {
            "schema_version": "task19-oops-manual-review-v1",
            "purpose": (
                "Human review queue for visually observed continuous-shot, "
                "unannotated unrelated incidents. The pipeline cannot infer this "
                "semantic condition from timestamps or scene cuts."
            ),
            "review_list_paths": [str(Path(path).resolve()) for path in review_lists],
            "declared_source_count": len(review_flags),
            "deferred_source_count": len(entry_source_keys),
            "unmatched_source_keys": sorted(set(review_flags) - entry_source_keys),
            "entries": list(entries),
        }
        temporary_path = queue_path.with_name(f".{queue_path.name}.tmp")
        try:
            with temporary_path.open("x", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(temporary_path, queue_path)
        except OSError as exc:
            raise PipelineError(f"cannot write manual review queue {queue_path}: {exc}") from exc

    @staticmethod
    def _add_breakdown_count(summary: dict[str, Any], bucket: str, key: str) -> None:
        values = summary["eligible_event_breakdown"][bucket]
        values[key] = values.get(key, 0) + 1

    @staticmethod
    def _add_rejection_count(summary: dict[str, Any], reason: str) -> None:
        values = summary["segment_rejection_reasons"]
        values[reason] = values.get(reason, 0) + 1

    def run(self) -> dict[str, Any]:
        records: list[TransitionRecord] = []
        for manifest_path in self.options.manifests:
            for record in parse_manifest(manifest_path, self.options.split_files):
                records.append(
                    replace(
                        record,
                        source_record_index=len(records),
                        raw_annotation={
                            **record.raw_annotation,
                            "_pipeline_manifest": str(manifest_path),
                        },
                    )
                )
        records_loaded = len(records)
        records, scope_policy = self._apply_official_scope_policy(records)
        official_generation = any(
            _official_annotation_source(manifest) is not None
            for manifest in self.options.manifests
        )
        if official_generation and not self.options.plan_only and not self.options.person_content_review_lists:
            raise PipelineError(
                "official media generation requires at least one "
                "--person-content-review-list with retain_internal/exclude dispositions"
            )
        if self.options.limit is not None:
            records = records[: self.options.limit]
        records_considered = len(records)
        person_content_reviews = _load_person_content_reviews(
            self.options.person_content_review_lists
        )
        records, person_content_summary = self._apply_person_content_reviews(
            records, person_content_reviews
        )
        review_flags = _load_manual_review_flags(self.options.manual_review_lists)
        records, manual_review_entries = self._defer_manual_review_records(records, review_flags)
        manual_review_queue = self._manual_review_queue_path()
        if manual_review_queue is not None:
            self._write_manual_review_queue(
                manual_review_queue,
                review_lists=self.options.manual_review_lists,
                review_flags=review_flags,
                entries=manual_review_entries,
            )
        resolver = VideoResolver(self.options.raw_root)
        dataset_root = self.options.output_root / PIPELINE_NAME
        if not self.options.plan_only:
            dataset_root.mkdir(parents=True, exist_ok=True)
        summary: dict[str, Any] = {
            "pipeline_id": PIPELINE_ID,
            "dataset": DATASET_NAME,
            "mode": "plan_only" if self.options.plan_only else "generate",
            "manifests": [str(path) for path in self.options.manifests],
            "scope_policy": scope_policy,
            "records_loaded": records_loaded,
            "records_considered": records_considered,
            "records_eligible_for_generation": len(records),
            "person_content_review": {
                "list_paths": [
                    str(Path(path).resolve())
                    for path in self.options.person_content_review_lists
                ],
                "declared_source_count": len(person_content_reviews),
                **person_content_summary,
            },
            "manual_review": {
                "list_paths": [str(Path(path).resolve()) for path in self.options.manual_review_lists],
                "queue_path": str(manual_review_queue) if manual_review_queue else None,
                "declared_source_count": len(review_flags),
                "deferred_record_count": len(manual_review_entries),
                "deferred_source_count": len({
                    _video_identity(str(entry["source"]["video_id"]))
                    for entry in manual_review_entries
                }),
            },
            "transition_candidates": 0,
            "event_candidates": 0,
            "segment_eligible": 0,
            "segment_rejected": 0,
            "planned": 0,
            "eligible_event_breakdown": {
                "split": {},
                "annotation_source": {},
                "worker_confidence": {},
            },
            "segment_rejection_reasons": {},
            "discarded_unannotated_source_partitions": 0,
            "written": 0,
            "resumed": 0,
            "skipped": [],
        }

        for record in records:
            summary["transition_candidates"] += len(record.transition_values)
            planning_id = f"{PIPELINE_NAME}_{record.source_record_index:09d}"
            try:
                source_path = resolver.resolve(record)
                source_info = probe_video(source_path)
                event_plans, discarded_partitions = self._plan_events(
                    record, source_path, source_info
                )
            except (OSError, PipelineError, subprocess.SubprocessError) as exc:
                if self.options.fail_fast:
                    raise
                summary["skipped"].append({"sample_id": planning_id, "reason": str(exc)})
                print(f"SKIP {planning_id}: {exc}")
                continue
            summary["discarded_unannotated_source_partitions"] += discarded_partitions
            summary["event_candidates"] += len(event_plans)
            if not event_plans:
                message = "no valid annotation-bearing event after automatic partitioning"
                summary["skipped"].append({"sample_id": planning_id, "reason": message})
                print(f"SKIP {planning_id}: {message}")
                continue
            for event_index, event in enumerate(event_plans):
                if event_index >= 100:
                    raise PipelineError(
                        f"{record.video_id!r} has {event_index + 1} events; "
                        "Task_19's canonical deterministic ID reserve is 100 events/source"
                    )
                sample_id = (
                    f"{PIPELINE_ID}_oops_reverse_video_"
                    f"{record.source_record_index * 100 + event_index:09d}"
                )
                try:
                    segment_bounds(
                        event.transition_seconds,
                        source_info.duration_seconds,
                        self.options,
                        event_start_seconds=event.start_seconds,
                        event_end_seconds=event.end_seconds,
                    )
                except PipelineError as exc:
                    reason = str(exc)
                    if self.options.fail_fast:
                        raise
                    summary["segment_rejected"] += 1
                    self._add_rejection_count(summary, reason)
                    summary["skipped"].append({"sample_id": sample_id, "reason": reason})
                    print(f"SKIP {sample_id}: {reason}")
                    continue
                summary["segment_eligible"] += 1
                self._add_breakdown_count(summary, "split", record.source_split or "unspecified")
                self._add_breakdown_count(
                    summary,
                    "annotation_source",
                    str(record.raw_annotation.get(
                        "_pipeline_annotation_source", "reviewed_or_custom_manifest"
                    )),
                )
                valid_worker_count = record.raw_annotation.get("_pipeline_valid_worker_count")
                worker_confidence = (
                    "single_worker" if valid_worker_count == 1
                    else "multi_worker" if isinstance(valid_worker_count, int)
                    else "not_applicable"
                )
                self._add_breakdown_count(summary, "worker_confidence", worker_confidence)
                if self.options.plan_only:
                    summary["planned"] += 1
                    continue
                sample_dir = dataset_root / sample_id
                if sample_dir.exists():
                    if self.options.resume:
                        try:
                            validate_sample(
                                sample_dir,
                                exact=True,
                                expected_commit=self._pipeline_commit,
                                require_1_2=True,
                            )
                        except (OSError, ValidationError) as exc:
                            raise PipelineError(
                                f"{sample_id}: resume requires a valid four-file package "
                                "from this exact commit; choose a new versioned output root "
                                f"instead of replacing it ({exc})"
                            ) from exc
                        summary["resumed"] += 1
                        continue
                    message = (
                        f"{sample_id}: destination already exists; use --resume only after "
                        "validating this exact-commit package, or choose a new versioned output root"
                    )
                    if self.options.fail_fast:
                        raise PipelineError(message)
                    summary["skipped"].append({"sample_id": sample_id, "reason": message})
                    continue
                try:
                    self._write_one(
                        record=record,
                        event=event,
                        sample_id=sample_id,
                        sample_dir=sample_dir,
                        source_path=source_path,
                        source_info=source_info,
                        person_content_review=person_content_reviews.get(
                            _video_identity(record.video_id)
                        ),
                    )
                except (OSError, PipelineError, subprocess.SubprocessError) as exc:
                    if self.options.fail_fast:
                        raise
                    summary["skipped"].append({"sample_id": sample_id, "reason": str(exc)})
                    print(f"SKIP {sample_id}: {exc}")
                    continue
                summary["written"] += 1
                print(f"WROTE {sample_dir}")
        return summary

    def _write_one(
        self,
        *,
        record: TransitionRecord,
        event: EventPlan,
        sample_id: str,
        sample_dir: Path,
        source_path: Path,
        source_info: VideoInfo,
        person_content_review: PersonContentReview | None,
    ) -> None:
        before, after = segment_bounds(
            event.transition_seconds,
            source_info.duration_seconds,
            self.options,
            event_start_seconds=event.start_seconds,
            event_end_seconds=event.end_seconds,
        )

        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_directory:
            temporary = Path(temporary_directory)
            staged_input = temporary / "after_input.mp4"
            staged_target = temporary / "before_target.mp4"
            input_info = _clip_video(
                source_path, staged_input, start_seconds=after[0], end_seconds=after[1],
                output_fps=self.options.output_fps,
            )
            target_info = _clip_video(
                source_path, staged_target, start_seconds=before[0], end_seconds=before[1],
                output_fps=self.options.output_fps,
            )
            valid_worker_count = record.raw_annotation.get("_pipeline_valid_worker_count")
            total_worker_count = record.raw_annotation.get("_pipeline_total_worker_count")
            source_relative_path = _source_relative_path(source_path, self.options.raw_root)
            optional: dict[str, Any] = {
                "direction": "after_to_before",
                "source_video": {
                    "video_id": record.video_id,
                    "video_path": source_relative_path,
                    "annotation_source": record.raw_annotation.get(
                        "_pipeline_annotation_source", "reviewed_or_custom_manifest"
                    ),
                    "scope_policy": record.raw_annotation.get("_pipeline_scope_policy"),
                    "record_index": record.source_record_index,
                    "duration_seconds": round(source_info.duration_seconds, 6),
                    "fps": round(source_info.fps, 6),
                    "width": source_info.width,
                    "height": source_info.height,
                    "num_frames": source_info.num_frames,
                },
                "transition": {
                    "annotation_field": record.transition_field,
                    "annotation_value": statistics.median(event.annotation_values),
                    "annotation_values": list(event.annotation_values),
                    "annotation_unit": event.annotation_unit,
                    "annotation_index": event.annotation_indices[0],
                    "annotation_indices": list(event.annotation_indices),
                    "annotation_aggregation": event.annotation_aggregation,
                    "valid_worker_count": valid_worker_count,
                    "total_worker_count": total_worker_count,
                    "worker_confidence": (
                        "single_worker" if valid_worker_count == 1
                        else "multi_worker" if isinstance(valid_worker_count, int)
                        else None
                    ),
                    "time_seconds": round(event.transition_seconds, 6),
                    "frame_at_source_fps": round(event.transition_seconds * source_info.fps, 3),
                },
                "event": {
                    "event_id": event.event_id,
                    "source_start_seconds": round(event.start_seconds, 6),
                    "source_end_seconds": round(event.end_seconds, 6),
                    "window_provenance": event.window_provenance,
                    "start_boundary_kind": event.start_boundary_kind,
                    "end_boundary_kind": event.end_boundary_kind,
                    "scene_cut_threshold": (
                        self.options.scene_cut_threshold
                        if event.window_provenance == "annotation_scene_partition" else None
                    ),
                    "annotation_cluster_seconds": (
                        self.options.annotation_cluster_seconds
                        if event.window_provenance == "annotation_scene_partition" else None
                    ),
                },
                "input_segment": {
                    "role": "after_consequence",
                    "start_seconds": round(after[0], 6),
                    "end_seconds": round(after[1], 6),
                    "duration_seconds": round(after[1] - after[0], 6),
                    "encoded_fps": round(input_info.fps, 6),
                },
                "target_segment": {
                    "role": "before_antecedent",
                    "start_seconds": round(before[0], 6),
                    "end_seconds": round(before[1], 6),
                    "duration_seconds": round(before[1] - before[0], 6),
                    "encoded_fps": round(target_info.fps, 6),
                },
                "boundary_gap_seconds": self.options.boundary_gap_seconds,
                "encoding": {"codec": "libx264", "pixel_format": "yuv420p"},
            }
            if person_content_review is not None:
                optional["person_content_review"] = {
                    "disposition": person_content_review.disposition,
                    "review_version": person_content_review.review_version,
                    "review_list": person_content_review.list_path.name,
                }
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {
                    "id": PIPELINE_ID,
                    "name": "oops_reverse_video",
                    "modality": "v2v",
                },
                "source": {
                    "dataset": DATASET_NAME,
                    "split": record.source_split or "unspecified",
                    "sample_id": record.video_id,
                    "uri": _source_uri(source_relative_path),
                },
                "media": {
                    "input": {
                        "file": "input_video.mp4",
                        "width": input_info.width,
                        "height": input_info.height,
                        "fps": round(input_info.fps, 6),
                        "num_frames": input_info.num_frames,
                    },
                    "target": {
                        "file": "target_video.mp4",
                        "width": target_info.width,
                        "height": target_info.height,
                        "fps": round(target_info.fps, 6),
                        "num_frames": target_info.num_frames,
                    },
                },
                "pipeline": {
                    "name": PIPELINE_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": self._pipeline_commit,
                },
                "optional": optional,
                "identity": {},
            }
            metadata["identity"] = {
                "sample_fingerprint": compute_sample_fingerprint(metadata)
            }
            write_sample(
                TaskSample(
                    sample_id=sample_id,
                    prompt=_prompt(),
                    input_video=staged_input,
                    target_video=staged_target,
                    metadata=metadata,
                ),
                sample_dir,
            )

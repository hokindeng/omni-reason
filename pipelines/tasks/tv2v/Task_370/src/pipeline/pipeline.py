"""Caltech Pedestrians scale-band timeline generation for Task 370."""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import struct
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import loadmat

from core import compute_sample_fingerprint, validate_metadata

from .config import DEFAULT_CONFIG, PipelineConfig, scale_band


CANONICAL_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
CANDIDATE_SCHEMA = "task-370-candidate/1"
SELECTION_RULE_VERSION = "caltech-person-scale-window-v1"
SOURCE_INVENTORY_SCHEMA = "task-370-source-inventory/1"
SMALL_COLOR = (56, 189, 248)
MEDIUM_COLOR = (251, 191, 36)
LARGE_COLOR = (232, 121, 249)
SELECTED_COLOR = (34, 211, 238)
PANEL_COLOR = (15, 23, 42)
BAND_COLORS = {
    "small": SMALL_COLOR,
    "medium": MEDIUM_COLOR,
    "large": LARGE_COLOR,
}


class PipelineError(RuntimeError):
    """Fail-closed Task 370 pipeline error."""


@dataclass(frozen=True)
class SeqHeader:
    width: int
    height: int
    image_bit_depth: int
    image_bit_depth_real: int
    image_size_bytes: int
    image_format: int
    num_frames: int
    true_image_size: int
    header_fps: float
    version: int


@dataclass(frozen=True)
class TrackObservation:
    frame_index: int
    box: tuple[float, float, float, float]
    visible_box: tuple[float, float, float, float]
    occluded: bool

    @property
    def height(self) -> float:
        return self.box[3]


@dataclass(frozen=True)
class VbbData:
    num_frames: int
    labels: tuple[str, ...]
    tracks: Mapping[int, Mapping[int, TrackObservation]]


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps_fraction: Fraction
    frame_count: int
    codec_name: str
    pixel_format: str
    audio_streams: int

    @property
    def fps(self) -> float:
        return float(self.fps_fraction)


@dataclass(frozen=True)
class GenerateOptions:
    raw_root: Path
    output_root: Path
    expected_commit: str
    source_inventory: Path | None = None
    formal: bool = False
    limit: int | None = None
    sample_indices: tuple[int, ...] = ()
    allowed_splits: tuple[str, ...] = ("train", "test")
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    fail_fast: bool = False
    config: PipelineConfig = DEFAULT_CONFIG


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_exact(handle: Any, count: int, context: str) -> bytes:
    payload = handle.read(count)
    if len(payload) != count:
        raise PipelineError(f"truncated {context}: expected {count} bytes, got {len(payload)}")
    return payload


def read_seq_header(path: Path) -> SeqHeader:
    """Read the documented Norpix/Caltech 1024-byte little-endian header."""
    with Path(path).open("rb") as handle:
        raw_header = _read_exact(handle, 1024, "SEQ header")
    if not any(raw_header):
        raise PipelineError(f"SEQ header is empty: {path}")
    magic = struct.unpack_from("<I", raw_header, 0)[0]
    name = raw_header[4:24].decode("utf-16le", errors="strict").rstrip("\x00")
    if magic != 0xFEED or name != "Norpix seq":
        raise PipelineError(f"invalid Norpix SEQ signature: {path}")
    version = struct.unpack_from("<i", raw_header, 28)[0]
    header_size = struct.unpack_from("<I", raw_header, 32)[0]
    if header_size != 1024:
        raise PipelineError(f"unsupported SEQ header size {header_size}: {path}")
    values = struct.unpack_from("<9I", raw_header, 548)
    width, height, bit_depth, bit_depth_real, image_size, image_format, num_frames, reserved, true_size = values
    fps = struct.unpack_from("<d", raw_header, 584)[0]
    if reserved != 0 or bit_depth_real != 8:
        raise PipelineError(f"unsupported SEQ header fields: {path}")
    if image_format not in {102, 201}:
        raise PipelineError(f"Task 370 requires JPEG SEQ frames, got format {image_format}: {path}")
    if min(width, height, num_frames, image_size, true_size) <= 0 or not math.isfinite(fps) or fps <= 0:
        raise PipelineError(f"invalid SEQ dimensions/count/FPS: {path}")
    return SeqHeader(
        width=int(width),
        height=int(height),
        image_bit_depth=int(bit_depth),
        image_bit_depth_real=int(bit_depth_real),
        image_size_bytes=int(image_size),
        image_format=int(image_format),
        num_frames=int(num_frames),
        true_image_size=int(true_size),
        header_fps=float(fps),
        version=int(version),
    )


class SeqReader:
    """Random-access reader for JPEG-compressed Caltech/Norpix SEQ files."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.header = read_seq_header(self.path)
        self.offsets, self.timestamps = self._build_index()
        self.fps = self._timestamp_fps()

    def _build_index(self) -> tuple[tuple[int, ...], tuple[float, ...]]:
        offsets: list[int] = []
        timestamps: list[float] = []
        position = 1024
        extra_bytes = 8
        file_size = self.path.stat().st_size
        with self.path.open("rb") as handle:
            for frame_index in range(self.header.num_frames):
                if position + 10 > file_size:
                    raise PipelineError(f"SEQ ended before frame {frame_index}: {self.path}")
                handle.seek(position)
                nbytes = struct.unpack("<I", _read_exact(handle, 4, "SEQ frame length"))[0]
                if nbytes < 8 or position + nbytes + 6 > file_size:
                    raise PipelineError(f"invalid SEQ frame length at frame {frame_index}: {self.path}")
                offsets.append(position)
                handle.seek(position + nbytes)
                seconds = struct.unpack("<I", _read_exact(handle, 4, "SEQ timestamp seconds"))[0]
                milliseconds = struct.unpack("<H", _read_exact(handle, 2, "SEQ timestamp milliseconds"))[0]
                timestamps.append(float(seconds) + float(milliseconds) / 1000.0)
                if frame_index == 0 and self.header.num_frames > 1:
                    probe = position + nbytes + 8
                    if probe + 4 > file_size:
                        raise PipelineError(f"SEQ has no second frame: {self.path}")
                    handle.seek(probe)
                    if struct.unpack("<I", _read_exact(handle, 4, "SEQ second-frame probe"))[0] == 0:
                        extra_bytes = 16
                position += nbytes + extra_bytes
        return tuple(offsets), tuple(timestamps)

    def _timestamp_fps(self) -> float:
        timestamps = self.timestamps[: min(100, len(self.timestamps))]
        if len(timestamps) < 2:
            return self.header.header_fps
        deltas = [right - left for left, right in zip(timestamps, timestamps[1:]) if right > left]
        if not deltas:
            return self.header.header_fps
        center = statistics.median(deltas)
        filtered = [delta for delta in deltas if abs(delta - center) < 0.005]
        if not filtered:
            return self.header.header_fps
        return 1.0 / statistics.mean(filtered)

    def read_frame(self, frame_index: int) -> Image.Image:
        if not 0 <= frame_index < self.header.num_frames:
            raise PipelineError(f"SEQ frame index is out of range: {frame_index}")
        with self.path.open("rb") as handle:
            handle.seek(self.offsets[frame_index])
            nbytes = struct.unpack("<I", _read_exact(handle, 4, "SEQ frame length"))[0]
            jpeg = _read_exact(handle, nbytes - 4, "SEQ JPEG payload")
        if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
            raise PipelineError(f"SEQ frame {frame_index} is not a complete JPEG: {self.path}")
        try:
            with Image.open(BytesIO(jpeg)) as image:
                decoded = image.convert("RGB")
                decoded.load()
        except OSError as exc:
            raise PipelineError(f"cannot decode SEQ JPEG frame {frame_index}: {self.path}") from exc
        if decoded.size != (self.header.width, self.header.height):
            raise PipelineError(f"decoded SEQ geometry differs at frame {frame_index}: {self.path}")
        return decoded


def _mat_objects(value: Any) -> list[Any]:
    if isinstance(value, np.ndarray):
        return [] if value.size == 0 else list(value.flat)
    return [value]


def _mat_int(value: Any) -> int:
    flat = np.asarray(value).reshape(-1)
    if flat.size != 1:
        raise PipelineError("VBB scalar field has unexpected shape")
    return int(flat[0])


def _mat_box(value: Any, field: str) -> tuple[float, float, float, float]:
    flat = np.asarray(value, dtype=float).reshape(-1)
    if flat.size != 4 or not np.isfinite(flat).all():
        raise PipelineError(f"VBB {field} must contain four finite numbers")
    return tuple(float(item) for item in flat)  # type: ignore[return-value]


def read_vbb(path: Path) -> VbbData:
    try:
        payload = loadmat(Path(path), squeeze_me=True, struct_as_record=False)
    except (OSError, ValueError, TypeError) as exc:
        raise PipelineError(f"cannot read VBB annotation: {path}") from exc
    annotation = payload.get("A")
    if annotation is None or not hasattr(annotation, "objLists"):
        raise PipelineError(f"VBB annotation lacks A.objLists: {path}")
    num_frames = _mat_int(annotation.nFrame)
    raw_labels = np.atleast_1d(annotation.objLbl).tolist()
    if not isinstance(raw_labels, list):
        raw_labels = [raw_labels]
    labels = tuple(str(value) for value in raw_labels)
    frame_lists = np.atleast_1d(annotation.objLists)
    if len(frame_lists) != num_frames:
        raise PipelineError(f"VBB frame count differs from objLists length: {path}")
    tracks: dict[int, dict[int, TrackObservation]] = defaultdict(dict)
    for frame_index, frame_objects in enumerate(frame_lists):
        for item in _mat_objects(frame_objects):
            track_id = _mat_int(item.id)
            if not 1 <= track_id <= len(labels):
                raise PipelineError(f"VBB track ID has no label: {path}")
            if frame_index in tracks[track_id]:
                raise PipelineError(f"duplicate VBB frame/track record: {path}")
            box = _mat_box(item.pos, "pos")
            if box[2] <= 0 or box[3] <= 0:
                raise PipelineError(f"VBB full box is non-positive: {path}")
            visible = _mat_box(item.posv, "posv")
            tracks[track_id][frame_index] = TrackObservation(
                frame_index=frame_index,
                box=box,
                visible_box=visible,
                occluded=bool(_mat_int(item.occl)),
            )
    return VbbData(num_frames=num_frames, labels=labels, tracks=tracks)


def _contiguous_runs(frames: Sequence[int]) -> list[tuple[int, ...]]:
    runs: list[list[int]] = []
    current: list[int] = []
    for frame in frames:
        if current and frame != current[-1] + 1:
            runs.append(current)
            current = []
        current.append(frame)
    if current:
        runs.append(current)
    return [tuple(run) for run in runs]


def _band_sequence(bands: Sequence[str]) -> list[str]:
    result: list[str] = []
    for band in bands:
        if not result or result[-1] != band:
            result.append(band)
    return result


def _annotation_box_renderable(
    box: Sequence[float], width: int, height: int
) -> bool:
    x, y, box_width, box_height = box
    if box_width < 2.0 or box_height < 2.0:
        return False
    x0 = max(0, min(width - 1, int(round(x))))
    y0 = max(0, min(height - 1, int(round(y))))
    x1 = max(0, min(width - 1, int(round(x + box_width))))
    y1 = max(0, min(height - 1, int(round(y + box_height))))
    return x1 - x0 >= 2 and y1 - y0 >= 2


def _candidate_key(split: str, set_id: str, video_id: str, track_id: int, start: int, end: int) -> str:
    return f"{split}/{set_id}/{video_id}#track={track_id}#frames={start}-{end}"


def _source_paths(raw_root: Path, split: str, set_id: str, video_id: str) -> tuple[Path, Path]:
    seq = Path(raw_root) / "videos" / split / set_id / f"{video_id}.seq"
    vbb = Path(raw_root) / "annotations" / split / set_id / f"{video_id}.vbb"
    return seq, vbb


def build_candidate_inventory(
    raw_root: Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
    require_full_census: bool = True,
    require_seq_headers: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enumerate accepted windows in official split/set/video/track/start order."""
    config.validate()
    raw_root = Path(raw_root)
    annotation_paths: list[tuple[str, Path]] = []
    for split in ("train", "test"):
        annotation_paths.extend((split, path) for path in sorted((raw_root / "annotations" / split).glob("set*/V*.vbb")))
    if not annotation_paths:
        raise PipelineError(f"no standardized VBB annotations found under {raw_root}")
    records: list[dict[str, Any]] = []
    exclusion_counts: Counter[str] = Counter()
    source_frames = 0
    kind_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    for split, vbb_path in annotation_paths:
        set_id = vbb_path.parent.name
        video_id = vbb_path.stem
        seq_path, expected_vbb = _source_paths(raw_root, split, set_id, video_id)
        if expected_vbb != vbb_path or (require_seq_headers and not seq_path.is_file()):
            raise PipelineError(f"standardized SEQ/VBB pair is incomplete for {split}/{set_id}/{video_id}")
        data = read_vbb(vbb_path)
        if require_seq_headers:
            header = read_seq_header(seq_path)
            if data.num_frames != header.num_frames:
                raise PipelineError(f"SEQ/VBB frame counts differ for {split}/{set_id}/{video_id}")
            if (header.width, header.height) != (config.source_width, config.source_height):
                raise PipelineError(f"source geometry differs for {split}/{set_id}/{video_id}")
            header_fps = header.header_fps
        else:
            header_fps = 30.0
        source_frames += data.num_frames
        for track_id in sorted(data.tracks):
            label = data.labels[track_id - 1]
            if label != "person":
                exclusion_counts[f"label:{label}"] += 1
                continue
            track = data.tracks[track_id]
            for run in _contiguous_runs(sorted(track)):
                if len(run) < config.window_length:
                    exclusion_counts["short_contiguous_run"] += 1
                    continue
                for start in range(run[0], run[-1] - config.window_length + 2, config.stride):
                    end = start + config.window_length - 1
                    observations = [track[frame] for frame in range(start, end + 1)]
                    heights = [item.height for item in observations]
                    occluded_frames = sum(item.occluded for item in observations)
                    if not all(
                        _annotation_box_renderable(
                            item.box, config.source_width, config.source_height
                        )
                        for item in observations
                    ):
                        exclusion_counts["unrenderable_full_box"] += 1
                        continue
                    if min(heights) < config.minimum_height:
                        exclusion_counts["below_minimum_height"] += 1
                        continue
                    if occluded_frames / config.window_length > config.maximum_occluded_fraction:
                        exclusion_counts["excessive_occlusion"] += 1
                        continue
                    bands = [scale_band(height) for height in heights]
                    counts = Counter(bands)
                    if len(counts) == 1:
                        kind = f"stable_{bands[0]}"
                    elif sorted(counts.values(), reverse=True)[1] >= config.minimum_secondary_band_frames:
                        kind = "transition"
                    else:
                        exclusion_counts["transient_secondary_band"] += 1
                        continue
                    candidate_index = len(records)
                    key = _candidate_key(split, set_id, video_id, track_id, start, end)
                    records.append(
                        {
                            "schema_version": CANDIDATE_SCHEMA,
                            "selection_rule_version": SELECTION_RULE_VERSION,
                            "candidate_index": candidate_index,
                            "sample_id": config.sample_id(candidate_index),
                            "candidate_key": key,
                            "split": split,
                            "set_id": set_id,
                            "video_id": video_id,
                            "track_id": track_id,
                            "label": label,
                            "start_frame": start,
                            "end_frame": end,
                            "length": config.window_length,
                            "stride": config.stride,
                            "scale_kind": kind,
                            "band_sequence": _band_sequence(bands),
                            "band_counts": {name: counts.get(name, 0) for name in ("small", "medium", "large")},
                            "minimum_height": min(heights),
                            "maximum_height": max(heights),
                            "occluded_frames": occluded_frames,
                            "source": {
                                "seq_key": f"videos/{split}/{set_id}/{video_id}.seq",
                                "annotation_key": f"annotations/{split}/{set_id}/{video_id}.vbb",
                                "num_frames": data.num_frames,
                                "width": config.source_width,
                                "height": config.source_height,
                                "header_fps": header_fps,
                            },
                        }
                    )
                    split_counts[split] += 1
                    kind_counts[kind] += 1
    summary = {
        "schema_version": "task-370-candidate-census/1",
        "selection_rule_version": SELECTION_RULE_VERSION,
        "source_videos": len(annotation_paths),
        "source_frames": source_frames,
        "accepted": len(records),
        "accepted_by_split": dict(sorted(split_counts.items())),
        "accepted_by_scale_kind": dict(sorted(kind_counts.items())),
        "terminal_exclusions": dict(sorted(exclusion_counts.items())),
        "full_census_required": require_full_census,
        "seq_headers_required": require_seq_headers,
    }
    if require_full_census:
        expected_splits = {"test": config.expected_test_candidates, "train": config.expected_train_candidates}
        expected_kinds = {
            "stable_large": config.expected_stable_large,
            "stable_medium": config.expected_stable_medium,
            "stable_small": config.expected_stable_small,
            "transition": config.expected_transition,
        }
        if (len(annotation_paths), source_frames, len(records)) != (
            config.expected_source_videos,
            config.expected_source_frames,
            config.expected_full_candidates,
        ):
            raise PipelineError("source or accepted candidate census differs from frozen Task 370")
        if dict(sorted(split_counts.items())) != expected_splits or dict(sorted(kind_counts.items())) != expected_kinds:
            raise PipelineError("Task 370 split/scale-kind census differs from the frozen contract")
    return records, summary


def write_jsonl_create_only(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def write_json_create_only(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_manifest(path: Path, *, require_full: bool, config: PipelineConfig) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PipelineError(f"invalid candidate JSON at line {line_number}") from exc
            required = {
                "schema_version", "selection_rule_version", "candidate_index", "sample_id",
                "candidate_key", "split", "set_id", "video_id", "track_id", "label",
                "start_frame", "end_frame", "length", "stride", "scale_kind",
                "band_sequence", "band_counts", "minimum_height", "maximum_height",
                "occluded_frames", "source",
            }
            if not isinstance(record, dict) or set(record) != required:
                raise PipelineError(f"candidate fields differ at line {line_number}")
            if record["schema_version"] != CANDIDATE_SCHEMA or record["selection_rule_version"] != SELECTION_RULE_VERSION:
                raise PipelineError(f"candidate contract differs at line {line_number}")
            index = record["candidate_index"]
            if index != len(records) or record["sample_id"] != config.sample_id(index):
                raise PipelineError(f"candidate indexes/sample IDs are not continuous at line {line_number}")
            if record["length"] != config.window_length or record["stride"] != config.stride:
                raise PipelineError(f"candidate temporal parameters differ at line {line_number}")
            if record["end_frame"] - record["start_frame"] + 1 != config.window_length:
                raise PipelineError(f"candidate bounds differ at line {line_number}")
            expected_key = _candidate_key(
                record["split"], record["set_id"], record["video_id"], record["track_id"],
                record["start_frame"], record["end_frame"],
            )
            if record["candidate_key"] != expected_key or expected_key in seen:
                raise PipelineError(f"candidate key is invalid or duplicated at line {line_number}")
            seen.add(expected_key)
            records.append(record)
    if not records:
        raise PipelineError("candidate manifest is empty")
    if require_full:
        if len(records) != config.expected_full_candidates:
            raise PipelineError("formal generation requires the frozen complete candidate manifest")
        if Counter(item["split"] for item in records) != Counter(
            {"train": config.expected_train_candidates, "test": config.expected_test_candidates}
        ):
            raise PipelineError("formal candidate manifest split census differs")
        if Counter(item["scale_kind"] for item in records) != Counter(
            {
                "stable_small": config.expected_stable_small,
                "stable_medium": config.expected_stable_medium,
                "stable_large": config.expected_stable_large,
                "transition": config.expected_transition,
            }
        ):
            raise PipelineError("formal candidate manifest scale-kind census differs")
    return records


def _load_source_inventory(
    path: Path | None,
    *,
    formal: bool,
    config: PipelineConfig,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    if path is None:
        if formal:
            raise PipelineError("formal generation requires an immutable source inventory")
        return {}, None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    required_top = {
        "schema_version", "task", "raw_s3_prefix", "state", "object_count",
        "total_bytes", "objects", "source_inventory_sha256",
    }
    if not isinstance(payload, dict) or set(payload) != required_top:
        raise PipelineError("source inventory top-level fields differ")
    if payload["schema_version"] != SOURCE_INVENTORY_SCHEMA:
        raise PipelineError("source inventory schema differs")
    if payload["task"] != {"id": config.task_id, "name": config.task_name}:
        raise PipelineError("source inventory Task identity differs")
    if payload["raw_s3_prefix"] != config.raw_s3_prefix:
        raise PipelineError("source inventory Raw prefix differs")
    digest_input = dict(payload)
    digest = digest_input.pop("source_inventory_sha256")
    if not isinstance(digest, str) or digest != canonical_sha256(digest_input):
        raise PipelineError("source inventory digest is invalid")
    if payload["state"] not in {"local-prestage", "immutable-s3"}:
        raise PipelineError("source inventory state is invalid")
    if formal and payload["state"] != "immutable-s3":
        raise PipelineError("formal generation requires immutable-s3 source state")
    rows = payload["objects"]
    if not isinstance(rows, list) or payload["object_count"] != len(rows):
        raise PipelineError("source inventory object count differs")
    objects: dict[str, dict[str, Any]] = {}
    required_row = {
        "key", "uri", "size_bytes", "sha256", "version_id", "etag",
        "server_side_encryption", "owner_tag",
    }
    for row in rows:
        if not isinstance(row, dict) or set(row) != required_row:
            raise PipelineError("source inventory object fields differ")
        key = row["key"]
        if not isinstance(key, str) or not key or key.startswith("/") or ".." in Path(key).parts:
            raise PipelineError("source inventory contains an unsafe key")
        if key in objects or row["uri"] != f"{config.raw_s3_prefix}{key}":
            raise PipelineError("source inventory key/URI is duplicated or inconsistent")
        if not isinstance(row["size_bytes"], int) or row["size_bytes"] <= 0:
            raise PipelineError("source inventory size is invalid")
        if not isinstance(row["sha256"], str) or len(row["sha256"]) != 64:
            raise PipelineError("source inventory SHA-256 is invalid")
        if payload["state"] == "immutable-s3":
            if (
                not row["version_id"] or not row["etag"]
                or row["server_side_encryption"] != "AES256"
                or row["owner_tag"] != "task-owner"
            ):
                raise PipelineError("immutable source object lacks required S3 controls")
        objects[key] = row
    if payload["total_bytes"] != sum(int(row["size_bytes"]) for row in rows):
        raise PipelineError("source inventory byte total differs")
    annotation_count = sum(key.endswith(".vbb") for key in objects)
    sequence_count = sum(key.endswith(".seq") for key in objects)
    if formal and (annotation_count != config.expected_source_videos or sequence_count <= 0):
        raise PipelineError(
            "formal source inventory requires all 137 annotations and at least one registered SEQ"
        )
    return objects, digest


def _verify_source(path: Path, row: Mapping[str, Any] | None, context: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise PipelineError(f"source object is missing or unsafe: {path}")
    size = path.stat().st_size
    digest = sha256_file(path)
    if row is not None and (size, digest) != (int(row["size_bytes"]), row["sha256"]):
        raise PipelineError(f"{context} bytes differ from source inventory")
    return {
        "sha256": digest,
        "size_bytes": size,
        "version_id": row.get("version_id") if row else None,
        "etag": row.get("etag") if row else None,
    }


def _fraction(value: str) -> Fraction:
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise PipelineError(f"invalid ffprobe frame rate: {value}") from exc
    if result <= 0:
        raise PipelineError(f"non-positive ffprobe frame rate: {value}")
    return result


def probe_video(path: Path, ffprobe: str = "ffprobe") -> VideoInfo:
    result = subprocess.run(
        [
            ffprobe, "-v", "error", "-show_streams", "-count_frames",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise PipelineError(f"ffprobe returned no streams: {path}")
    videos = [stream for stream in streams if stream.get("codec_type") == "video"]
    audios = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if len(videos) != 1:
        raise PipelineError(f"expected exactly one video stream: {path}")
    stream = videos[0]
    count_value = stream.get("nb_read_frames") or stream.get("nb_frames")
    if count_value in {None, "N/A"}:
        raise PipelineError(f"ffprobe returned no decoded frame count: {path}")
    rate_value = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    return VideoInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps_fraction=_fraction(str(rate_value)),
        frame_count=int(count_value),
        codec_name=str(stream.get("codec_name", "")),
        pixel_format=str(stream.get("pix_fmt", "")),
        audio_streams=len(audios),
    )


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _clipped_box(box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x0 = max(0, min(width - 1, int(round(x))))
    y0 = max(0, min(height - 1, int(round(y))))
    x1 = max(0, min(width - 1, int(round(x + w))))
    y1 = max(0, min(height - 1, int(round(y + h))))
    if x1 <= x0 or y1 <= y0:
        raise PipelineError("selected pedestrian box is outside the source view")
    return x0, y0, x1, y1


def _draw_labeled_box(
    draw: ImageDraw.ImageDraw,
    box: Sequence[float],
    color: tuple[int, int, int],
    label: str,
    *,
    width: int,
    height: int,
) -> None:
    clipped = _clipped_box(box, width, height)
    draw.rectangle(clipped, outline=color, width=3)
    font = _font(15)
    text_bbox = draw.textbbox((0, 0), label, font=font, stroke_width=1)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    x0, y0, _, _ = clipped
    label_y = y0 - text_height - 8 if y0 >= text_height + 10 else y0 + 3
    label_x = min(x0, max(0, width - text_width - 10))
    draw.rectangle(
        (label_x, label_y, label_x + text_width + 8, label_y + text_height + 6),
        fill=(*color, 235),
    )
    draw.text(
        (label_x + 4 - text_bbox[0], label_y + 3 - text_bbox[1]),
        label,
        font=font,
        fill=(4, 8, 16),
        stroke_width=1,
        stroke_fill=(255, 255, 255),
    )


def _base_canvas(source: Image.Image, config: PipelineConfig) -> Image.Image:
    if source.size != (config.source_width, config.source_height):
        raise PipelineError("source frame geometry differs from frozen Task 370")
    canvas = Image.new("RGB", (config.output_width, config.output_height), PANEL_COLOR)
    canvas.paste(source, (0, 0))
    return canvas


def _draw_input_panel(draw: ImageDraw.ImageDraw) -> None:
    title_font = _font(20)
    body_font = _font(16)
    draw.text((16, 493), "SELECTED PEDESTRIAN", font=title_font, fill=SELECTED_COLOR)
    entries = [
        ("SMALL  20-29 px", SMALL_COLOR),
        ("MEDIUM  30-79 px", MEDIUM_COLOR),
        ("LARGE  80+ px", LARGE_COLOR),
    ]
    for index, (label, color) in enumerate(entries):
        x = 18 + index * 205
        draw.rounded_rectangle((x, 545, x + 18, 563), radius=3, fill=color)
        draw.text((x + 27, 544), label, font=body_font, fill=(232, 237, 245))
    draw.text(
        (18, 594),
        "INPUT CUE: CYAN BOX  |  OUTPUT: SIZE-BAND TIMELINE",
        font=_font(14),
        fill=(148, 163, 184),
    )


def _timeline_geometry(frame_count: int) -> tuple[int, int, dict[str, int], list[int]]:
    x0, x1 = 104, 624
    lanes = {"large": 519, "medium": 561, "small": 603}
    xs = [int(round(x0 + index * (x1 - x0) / (frame_count - 1))) for index in range(frame_count)]
    return x0, x1, lanes, xs


def _draw_target_panel(draw: ImageDraw.ImageDraw, bands: Sequence[str], current_index: int) -> None:
    _, _, lanes, xs = _timeline_geometry(len(bands))
    title_font = _font(16)
    label_font = _font(14)
    draw.text((14, 487), "SIZE BAND TIMELINE", font=title_font, fill=(241, 245, 249))
    labels = (("LARGE", "large"), ("MEDIUM", "medium"), ("SMALL", "small"))
    for label, band in labels:
        y = lanes[band]
        draw.line((104, y, 624, y), fill=(71, 85, 105), width=2)
        draw.text((14, y - 8), label, font=label_font, fill=BAND_COLORS[band])
    for index in range(len(bands) - 1):
        left_band = bands[index]
        right_band = bands[index + 1]
        draw.line(
            (xs[index], lanes[left_band], xs[index + 1], lanes[right_band]),
            fill=BAND_COLORS[right_band],
            width=5,
        )
    current_x = xs[current_index]
    draw.line((current_x, 505, current_x, 619), fill=(255, 255, 255), width=2)
    current_y = lanes[bands[current_index]]
    draw.ellipse((current_x - 6, current_y - 6, current_x + 6, current_y + 6), fill=(255, 255, 255))
    draw.text((104, 620), "1", font=_font(12), fill=(148, 163, 184))
    draw.text((606, 620), str(len(bands)), font=_font(12), fill=(148, 163, 184))


def render_input_frame(source: Image.Image, observation: TrackObservation, config: PipelineConfig) -> Image.Image:
    canvas = _base_canvas(source, config)
    draw = ImageDraw.Draw(canvas, "RGBA")
    _draw_labeled_box(
        draw, observation.box, SELECTED_COLOR, "SELECTED", width=config.source_width, height=config.source_height
    )
    _draw_input_panel(draw)
    return canvas


def render_target_frame(
    source: Image.Image,
    observation: TrackObservation,
    heights: Sequence[float],
    bands: Sequence[str],
    current_index: int,
    config: PipelineConfig,
) -> Image.Image:
    canvas = _base_canvas(source, config)
    draw = ImageDraw.Draw(canvas, "RGBA")
    band = bands[current_index]
    _draw_labeled_box(
        draw,
        observation.box,
        BAND_COLORS[band],
        f"{band.upper()}  {int(round(heights[current_index]))} px",
        width=config.source_width,
        height=config.source_height,
    )
    _draw_target_panel(draw, bands, current_index)
    return canvas


def _encoder_command(path: Path, fps: float, ffmpeg: str, config: PipelineConfig) -> list[str]:
    return [
        ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s:v", f"{config.output_width}x{config.output_height}", "-r", f"{fps:.9f}",
        "-i", "-", "-an", "-map_metadata", "-1", "-c:v", config.video_codec,
        "-preset", config.encoder_preset, "-crf", str(config.video_crf),
        "-threads", str(config.video_threads), "-pix_fmt", config.video_pixel_format,
        "-movflags", "+faststart", str(path),
    ]


def render_window(
    seq_reader: SeqReader,
    observations: Sequence[TrackObservation],
    input_path: Path,
    target_path: Path,
    *,
    ffmpeg: str,
    config: PipelineConfig,
) -> None:
    if len(observations) != config.window_length:
        raise PipelineError("render window length differs from the frozen contract")
    heights = [item.height for item in observations]
    bands = [scale_band(height) for height in heights]
    input_encoder = subprocess.Popen(
        _encoder_command(input_path, seq_reader.fps, ffmpeg, config),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    target_encoder = subprocess.Popen(
        _encoder_command(target_path, seq_reader.fps, ffmpeg, config),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if input_encoder.stdin is None or target_encoder.stdin is None:
        raise PipelineError("FFmpeg encoder stdin is unavailable")
    error: BaseException | None = None
    try:
        for current_index, observation in enumerate(observations):
            source = seq_reader.read_frame(observation.frame_index)
            input_frame = render_input_frame(source, observation, config)
            target_frame = render_target_frame(source, observation, heights, bands, current_index, config)
            input_encoder.stdin.write(input_frame.tobytes())
            target_encoder.stdin.write(target_frame.tobytes())
    except BaseException as exc:  # preserve the first render/pipe failure
        error = exc
    finally:
        for encoder in (input_encoder, target_encoder):
            if encoder.stdin is not None and not encoder.stdin.closed:
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass
        input_error = input_encoder.stderr.read().decode("utf-8", errors="replace") if input_encoder.stderr else ""
        target_error = target_encoder.stderr.read().decode("utf-8", errors="replace") if target_encoder.stderr else ""
        input_code = input_encoder.wait()
        target_code = target_encoder.wait()
    if error is not None:
        raise error
    if input_code or target_code:
        raise PipelineError(
            f"FFmpeg encoding failed: input={input_code} {input_error}; target={target_code} {target_error}"
        )


def _media_dict(info: VideoInfo, file_name: str) -> dict[str, Any]:
    return {
        "file": file_name,
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "num_frames": info.frame_count,
    }


def _observations_for_candidate(data: VbbData, candidate: Mapping[str, Any], config: PipelineConfig) -> list[TrackObservation]:
    track_id = int(candidate["track_id"])
    if track_id not in data.tracks or data.labels[track_id - 1] != "person":
        raise PipelineError("candidate selected track is absent or not labeled person")
    start = int(candidate["start_frame"])
    observations: list[TrackObservation] = []
    for frame in range(start, start + config.window_length):
        observation = data.tracks[track_id].get(frame)
        if observation is None:
            raise PipelineError("candidate selected track is not continuous")
        observations.append(observation)
    heights = [item.height for item in observations]
    occluded = sum(item.occluded for item in observations)
    bands = [scale_band(height) for height in heights]
    counts = Counter(bands)
    kind = (
        f"stable_{bands[0]}"
        if len(counts) == 1
        else "transition"
        if sorted(counts.values(), reverse=True)[1] >= config.minimum_secondary_band_frames
        else "invalid"
    )
    if not all(
        _annotation_box_renderable(item.box, config.source_width, config.source_height)
        for item in observations
    ):
        raise PipelineError("candidate contains an unrenderable full box")
    if min(heights) < config.minimum_height or occluded / config.window_length > config.maximum_occluded_fraction:
        raise PipelineError("candidate no longer satisfies height/occlusion rules")
    if kind != candidate["scale_kind"] or _band_sequence(bands) != candidate["band_sequence"]:
        raise PipelineError("candidate scale classification differs from source annotation")
    if {name: counts.get(name, 0) for name in ("small", "medium", "large")} != candidate["band_counts"]:
        raise PipelineError("candidate band counts differ from source annotation")
    return observations


def validate_sample(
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
    if sorted(item.name for item in sample_dir.iterdir()) != sorted(CANONICAL_FILES):
        raise PipelineError("sample must contain exactly four canonical files")
    for name in CANONICAL_FILES:
        path = sample_dir / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
            raise PipelineError(f"sample file is missing, empty, or unsafe: {path}")
    if (sample_dir / "prompt.txt").read_bytes() != config.prompt.encode("utf-8"):
        raise PipelineError("Prompt bytes differ from the frozen Task 370 contract")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=sample_dir.name, expected_commit=expected_commit)
    if metadata["task"] != {"id": config.task_id, "name": config.task_name, "modality": "v2v"}:
        raise PipelineError("metadata Task identity differs")
    if metadata["pipeline"]["name"] != config.task_name or metadata["pipeline"]["version"] != config.pipeline_version:
        raise PipelineError("metadata pipeline identity differs")
    optional = metadata["optional"]
    required_optional = {
        "candidate_index", "candidate_key", "selection_rule_version", "candidate_inventory_sha256",
        "source_inventory_sha256", "source_video", "source_annotation", "window",
        "selected_track", "scale_policy", "rendering", "output_sha256",
    }
    if not isinstance(optional, dict) or set(optional) != required_optional:
        raise PipelineError("metadata.optional fields differ from the Task 370 contract")
    index = optional["candidate_index"]
    if not isinstance(index, int) or config.sample_id(index) != sample_dir.name:
        raise PipelineError("sample directory differs from candidate index")
    if optional["selection_rule_version"] != SELECTION_RULE_VERSION:
        raise PipelineError("selection rule differs")
    window = optional["window"]
    if (window.get("length"), window.get("stride"), window.get("end_frame") - window.get("start_frame") + 1) != (
        config.window_length, config.stride, config.window_length,
    ):
        raise PipelineError("metadata window differs from the frozen temporal contract")
    input_info = probe_video(sample_dir / "input_video.mp4", ffprobe)
    target_info = probe_video(sample_dir / "target_video.mp4", ffprobe)
    for role, info in (("input", input_info), ("target", target_info)):
        if (info.width, info.height, info.frame_count) != (
            config.output_width, config.output_height, config.window_length,
        ):
            raise PipelineError(f"{role} geometry/frame count differs")
        if info.codec_name != "h264" or info.pixel_format != config.video_pixel_format or info.audio_streams:
            raise PipelineError(f"{role} is not silent H.264/{config.video_pixel_format}")
        if metadata["media"][role] != _media_dict(info, f"{role}_video.mp4"):
            raise PipelineError(f"metadata.media.{role} differs from decoded media")
    if input_info.fps_fraction != target_info.fps_fraction:
        raise PipelineError("Input and Target FPS differ")
    output_hashes = optional["output_sha256"]
    if not isinstance(output_hashes, dict) or set(output_hashes) != {
        "input_video.mp4", "target_video.mp4", "prompt.txt",
    }:
        raise PipelineError("metadata output hash set differs")
    for name, expected in output_hashes.items():
        if sha256_file(sample_dir / name) != expected:
            raise PipelineError(f"{name} SHA-256 differs from Metadata")
    return {
        "sample_id": sample_dir.name,
        "candidate_index": index,
        "candidate_key": optional["candidate_key"],
        "split": metadata["source"]["split"],
        "scale_kind": optional["selected_track"]["scale_kind"],
        "fingerprint": metadata["identity"]["sample_fingerprint"],
    }


def generate_dataset(manifest_path: Path, options: GenerateOptions) -> dict[str, Any]:
    options.config.validate()
    records = _load_manifest(manifest_path, require_full=options.formal, config=options.config)
    records = [record for record in records if record["split"] in options.allowed_splits]
    if options.sample_indices:
        by_index = {record["candidate_index"]: record for record in records}
        missing = [index for index in options.sample_indices if index not in by_index]
        if missing:
            raise PipelineError(f"requested sample indices are absent: {missing}")
        records = [by_index[index] for index in options.sample_indices]
    elif options.limit is not None:
        if options.limit <= 0:
            raise PipelineError("--num-samples must be positive")
        records = records[: options.limit]
    source_objects, source_inventory_digest = _load_source_inventory(
        options.source_inventory, formal=options.formal, config=options.config
    )
    output_root = Path(options.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_digest = sha256_file(manifest_path)
    seq_cache: dict[Path, SeqReader] = {}
    vbb_cache: dict[Path, VbbData] = {}
    identity_cache: dict[Path, dict[str, Any]] = {}
    written = 0
    skipped = 0
    rejections: list[dict[str, str]] = []
    for candidate in records:
        sample_dir = output_root / candidate["sample_id"]
        try:
            seq_path, vbb_path = _source_paths(
                options.raw_root, candidate["split"], candidate["set_id"], candidate["video_id"]
            )
            seq_key = candidate["source"]["seq_key"]
            vbb_key = candidate["source"]["annotation_key"]
            if (seq_key, vbb_key) != (
                f"videos/{candidate['split']}/{candidate['set_id']}/{candidate['video_id']}.seq",
                f"annotations/{candidate['split']}/{candidate['set_id']}/{candidate['video_id']}.vbb",
            ):
                raise PipelineError("candidate source keys differ from canonical layout")
            if options.formal and (seq_key not in source_objects or vbb_key not in source_objects):
                raise PipelineError("formal source inventory lacks selected SEQ/VBB objects")
            for path, key in ((seq_path, seq_key), (vbb_path, vbb_key)):
                if path not in identity_cache:
                    identity_cache[path] = _verify_source(path, source_objects.get(key), key)
            if seq_path not in seq_cache:
                seq_cache[seq_path] = SeqReader(seq_path)
            if vbb_path not in vbb_cache:
                vbb_cache[vbb_path] = read_vbb(vbb_path)
            seq_reader = seq_cache[seq_path]
            vbb_data = vbb_cache[vbb_path]
            if vbb_data.num_frames != seq_reader.header.num_frames:
                raise PipelineError("source SEQ/VBB frame counts differ")
            observations = _observations_for_candidate(vbb_data, candidate, options.config)
            if sample_dir.exists():
                result = validate_sample(
                    sample_dir, expected_commit=options.expected_commit, ffprobe=options.ffprobe, config=options.config
                )
                if (result["candidate_index"], result["candidate_key"]) != (
                    candidate["candidate_index"], candidate["candidate_key"],
                ):
                    raise PipelineError("existing sample identity differs from candidate")
                skipped += 1
                continue
            with tempfile.TemporaryDirectory(prefix=f".{candidate['sample_id']}-", dir=output_root) as temp_root:
                temp_sample = Path(temp_root) / candidate["sample_id"]
                temp_sample.mkdir()
                input_path = temp_sample / "input_video.mp4"
                target_path = temp_sample / "target_video.mp4"
                render_window(
                    seq_reader, observations, input_path, target_path,
                    ffmpeg=options.ffmpeg, config=options.config,
                )
                input_info = probe_video(input_path, options.ffprobe)
                target_info = probe_video(target_path, options.ffprobe)
                (temp_sample / "prompt.txt").write_bytes(options.config.prompt.encode("utf-8"))
                heights = [item.height for item in observations]
                bands = [scale_band(height) for height in heights]
                source_video_identity = {
                    "key": seq_key,
                    "name": seq_path.name,
                    **identity_cache[seq_path],
                    "header": {
                        "width": seq_reader.header.width,
                        "height": seq_reader.header.height,
                        "num_frames": seq_reader.header.num_frames,
                        "header_fps": seq_reader.header.header_fps,
                        "timestamp_fps": seq_reader.fps,
                        "image_format": seq_reader.header.image_format,
                    },
                }
                source_annotation_identity = {
                    "key": vbb_key,
                    "name": vbb_path.name,
                    "uri": options.config.annotation_uri(
                        candidate["split"], candidate["set_id"], candidate["video_id"]
                    ),
                    **identity_cache[vbb_path],
                    "format": "Caltech VBB MATLAB annotation",
                }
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
                        "sample_id": candidate["candidate_key"],
                        "uri": options.config.seq_uri(candidate["split"], candidate["set_id"], candidate["video_id"]),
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
                        "candidate_key": candidate["candidate_key"],
                        "selection_rule_version": SELECTION_RULE_VERSION,
                        "candidate_inventory_sha256": manifest_digest,
                        "source_inventory_sha256": source_inventory_digest,
                        "source_video": source_video_identity,
                        "source_annotation": source_annotation_identity,
                        "window": {
                            "start_frame": candidate["start_frame"],
                            "end_frame": candidate["end_frame"],
                            "length": options.config.window_length,
                            "stride": options.config.stride,
                            "anchor": "start-of-contiguous-track-run",
                            "tail_policy": "discard",
                        },
                        "selected_track": {
                            "track_id": candidate["track_id"],
                            "label": "person",
                            "scale_kind": candidate["scale_kind"],
                            "band_sequence": candidate["band_sequence"],
                            "band_counts": candidate["band_counts"],
                            "full_box_heights": heights,
                            "full_boxes_xywh": [list(item.box) for item in observations],
                            "occluded": [item.occluded for item in observations],
                        },
                        "scale_policy": {
                            "height_source": "annotated-full-box-pos-h",
                            "small": "20<=h<30",
                            "medium": "30<=h<80",
                            "large": "h>=80",
                            "maximum_occluded_fraction": options.config.maximum_occluded_fraction,
                            "minimum_secondary_band_frames_for_transition": options.config.minimum_secondary_band_frames,
                            "stable_windows_included": True,
                        },
                        "rendering": {
                            "canvas": "640x640-with-source-640x480-at-top",
                            "input_box": "cyan-selected-track-only",
                            "target_box": "scale-band-color-selected-track-only",
                            "timeline": "complete-61-frame-categorical-scale-band-path-with-white-playhead",
                            "colors_rgb": {
                                "selected": list(SELECTED_COLOR),
                                "small": list(SMALL_COLOR),
                                "medium": list(MEDIUM_COLOR),
                                "large": list(LARGE_COLOR),
                            },
                            "renderer": "Pillow",
                            "font": "Pillow-default",
                            "encoder": "H.264/yuv420p-crf18-medium-threads1",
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
                validate_metadata(metadata, sample_id=candidate["sample_id"], expected_commit=options.expected_commit)
                (temp_sample / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                validate_sample(
                    temp_sample, expected_commit=options.expected_commit, ffprobe=options.ffprobe, config=options.config
                )
                os.replace(temp_sample, sample_dir)
            written += 1
        except (OSError, ValueError, subprocess.SubprocessError, PipelineError) as exc:
            rejections.append({"candidate_key": str(candidate.get("candidate_key")), "reason": str(exc)})
            if options.fail_fast or options.formal:
                raise
    return {
        "schema_version": "task-370-generation-audit/1",
        "task": {"id": options.config.task_id, "name": options.config.task_name},
        "pipeline_version": options.config.pipeline_version,
        "expected_commit": options.expected_commit,
        "formal": options.formal,
        "candidate_inventory_sha256": manifest_digest,
        "source_inventory_sha256": source_inventory_digest,
        "output_root": str(output_root.resolve()),
        "selected_indices": [record["candidate_index"] for record in records],
        "selected": len(records),
        "written": written,
        "skipped_existing": skipped,
        "rejected": len(rejections),
        "rejections": rejections,
    }

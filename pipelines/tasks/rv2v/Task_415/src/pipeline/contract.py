"""Frozen Task_415 EventKitchen alignment, census, and rendering contract."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


DATASET = "EventKitchen"
DATASET_FULL_NAME = "Multimodal Event-based Kitchen Activities"
DOI = "10.4121/583f8a2f-5448-4a9f-84c7-caaca92b1835.v2"
LICENSE = "CC BY 4.0"
TASK_ID = "Task_415"
TASK_NAME = "event_guided_synchronized_depth_video_reconstruction"
PIPELINE_VERSION = "2.0.0"
PROMPT = (
    "Reconstruct the synchronized measured depth sequence from the RGB video, "
    "using the paired event stream only as the declared reference and preserving "
    "exact timestamps. Render valid depth in millimetres with the frozen linear "
    "OpenCV 4.11.0 TURBO scale: 200 mm = LUT 0 / #30123B, 525 mm = LUT 64 / "
    "#28BCEB, 850 mm = LUT 128 / #A4FC3C, 1175 mm = LUT 191 / #FB8122, and "
    "1500 mm = LUT 255 / #7A0403; intermediate valid depths use the same linear "
    "LUT mapping. Render 0, 65535, and all values outside 200–1500 mm as black "
    "(#000000), without adaptive normalization or depth completion."
)

FRAME_COUNT = 81
EVENT_WINDOW_US = 33_333
EVENT_WIDTH = 1280
EVENT_HEIGHT = 720
EVENT_COUNT_CLIP_PER_PIXEL = 8
OPENCV_VERSION = "4.11.0"
DEPTH_UNIT = "millimeter"
DEPTH_VALID_MIN_MM = 200
DEPTH_VALID_MAX_MM = 1500
DEPTH_INVALID_SENTINELS = (0, 65535)
DEPTH_COLORMAP = "OpenCV 4.11.0 COLORMAP_TURBO; fixed linear 200 mm..1500 mm to LUT 0..255"
DEPTH_COLOR_LEGEND = (
    (200, 0, "#30123B"),
    (525, 64, "#28BCEB"),
    (850, 128, "#A4FC3C"),
    (1175, 191, "#FB8122"),
    (1500, 255, "#7A0403"),
)
TIMESTAMP_QUANTUM = Decimal("0.000001")


def canonical_json(value: Any) -> bytes:
    """Return the task's canonical UTF-8 JSON representation."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def prompt_bytes() -> bytes:
    """Prompt files contain the exact frozen prompt followed by one LF."""
    return (PROMPT + "\n").encode("utf-8")


def prompt_digest() -> str:
    return sha256_bytes(prompt_bytes())


def seconds_text_to_microseconds(value: str) -> int:
    """Convert publisher decimal seconds to integer microseconds without float drift."""
    text = value.strip()
    if not text:
        raise ValueError("timestamp is empty")
    try:
        seconds = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"invalid publisher timestamp: {value!r}") from exc
    if not seconds.is_finite():
        raise ValueError(f"publisher timestamp is not finite: {value!r}")
    quantized = seconds.quantize(TIMESTAMP_QUANTUM, rounding=ROUND_HALF_UP)
    return int(quantized * 1_000_000)


@dataclass(frozen=True)
class TimestampRecord:
    source_index: int
    publisher_text: str
    timestamp_us: int


def read_timestamp_csv(path: str | Path) -> list[TimestampRecord]:
    """Read a publisher timestamp CSV and preserve both text and integer time."""
    source = Path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames or []
        timestamp_column = next(
            (name for name in names if name.strip().lower() == "timestamp"),
            None,
        )
        if timestamp_column is None:
            raise ValueError(f"no timestamp column in {source}: {names}")
        frame_column = next(
            (name for name in names if name.strip().lower() in {"frame_id", "frame", "index"}),
            None,
        )
        result: list[TimestampRecord] = []
        for ordinal, row in enumerate(reader):
            raw = (row.get(timestamp_column) or "").strip()
            if not raw:
                continue
            source_index = ordinal
            if frame_column and (row.get(frame_column) or "").strip():
                source_index = int((row.get(frame_column) or "").strip())
            if source_index != len(result):
                raise ValueError(
                    f"non-contiguous source frame index in {source}: "
                    f"expected {len(result)}, got {source_index}"
                )
            result.append(
                TimestampRecord(
                    source_index=source_index,
                    publisher_text=raw,
                    timestamp_us=seconds_text_to_microseconds(raw),
                )
            )
    if len(result) < FRAME_COUNT:
        raise ValueError(f"{source} has only {len(result)} timestamps")
    values = np.asarray([item.timestamp_us for item in result], dtype=np.int64)
    if np.any(np.diff(values) <= 0):
        raise ValueError(f"timestamps must be strictly increasing in {source}")
    return result


def nearest_indices(sorted_values_us: Sequence[int], queries_us: Sequence[int]) -> np.ndarray:
    """Nearest-neighbour join with the earlier/lower index winning exact ties."""
    values = np.asarray(sorted_values_us, dtype=np.int64)
    queries = np.asarray(queries_us, dtype=np.int64)
    if values.ndim != 1 or not len(values) or np.any(np.diff(values) <= 0):
        raise ValueError("join values must be one strictly increasing series")
    right = np.searchsorted(values, queries, side="left")
    right = np.clip(right, 0, len(values) - 1)
    left = np.clip(right - 1, 0, len(values) - 1)
    use_left = np.abs(queries - values[left]) <= np.abs(values[right] - queries)
    return np.where(use_left, left, right).astype(np.int64)


@dataclass(frozen=True)
class FrameAlignment:
    frame_number: int
    depth_index: int
    depth_timestamp_text: str
    depth_timestamp_us: int
    event_start_us: int
    event_end_us_exclusive: int
    rgb_index: int
    rgb_timestamp_text: str
    rgb_timestamp_us: int
    rgb_join_offset_us: int


def build_alignment(
    depth: Sequence[TimestampRecord],
    rgb: Sequence[TimestampRecord],
    *,
    depth_start_index: int,
    event_start_us: int,
    event_end_us: int,
) -> list[FrameAlignment]:
    """Build and fail-closed validate one same-sequence 81-frame alignment."""
    if depth_start_index < 0 or depth_start_index + FRAME_COUNT > len(depth):
        raise ValueError("81-frame depth window is outside the source series")
    selected = list(depth[depth_start_index : depth_start_index + FRAME_COUNT])
    expected_indices = list(range(depth_start_index, depth_start_index + FRAME_COUNT))
    if [item.source_index for item in selected] != expected_indices:
        raise ValueError("target depth frames are not consecutive publisher indices")
    target_us = np.asarray([item.timestamp_us for item in selected], dtype=np.int64)
    rgb_us = np.asarray([item.timestamp_us for item in rgb], dtype=np.int64)
    joined = nearest_indices(rgb_us, target_us)
    if len(set(int(item) for item in joined)) != FRAME_COUNT:
        raise ValueError("nearest DRGB join repeats a source frame")
    rows: list[FrameAlignment] = []
    for frame_number, (target, rgb_index) in enumerate(zip(selected, joined)):
        end = target.timestamp_us
        start = end - EVENT_WINDOW_US
        if start < event_start_us or end > event_end_us:
            raise ValueError("event window is outside the real publisher event stream")
        reference = rgb[int(rgb_index)]
        rows.append(
            FrameAlignment(
                frame_number=frame_number,
                depth_index=target.source_index,
                depth_timestamp_text=target.publisher_text,
                depth_timestamp_us=end,
                event_start_us=start,
                event_end_us_exclusive=end,
                rgb_index=reference.source_index,
                rgb_timestamp_text=reference.publisher_text,
                rgb_timestamp_us=reference.timestamp_us,
                rgb_join_offset_us=reference.timestamp_us - end,
            )
        )
    validate_alignment(rows)
    return rows


def validate_alignment(rows: Sequence[FrameAlignment]) -> None:
    if len(rows) != FRAME_COUNT:
        raise ValueError(f"alignment must contain exactly {FRAME_COUNT} rows")
    if [row.frame_number for row in rows] != list(range(FRAME_COUNT)):
        raise ValueError("alignment frame numbers are not bijective")
    depth_indices = [row.depth_index for row in rows]
    if depth_indices != list(range(depth_indices[0], depth_indices[0] + FRAME_COUNT)):
        raise ValueError("depth frame indices are not one consecutive publisher window")
    if len({row.depth_timestamp_us for row in rows}) != FRAME_COUNT:
        raise ValueError("depth target timestamps are not unique")
    if len({row.rgb_index for row in rows}) != FRAME_COUNT:
        raise ValueError("DRGB source indices repeat")
    for row in rows:
        if row.event_end_us_exclusive != row.depth_timestamp_us:
            raise ValueError("event window does not end on the target depth clock")
        if row.event_end_us_exclusive - row.event_start_us != EVENT_WINDOW_US:
            raise ValueError("event window is not exactly 33,333 microseconds")


def event_slice_bounds(sorted_event_t_us: Sequence[int], start_us: int, end_us: int) -> tuple[int, int]:
    """Return exact `[start,end)` event indices and prove no future event leakage."""
    timestamps = np.asarray(sorted_event_t_us, dtype=np.int64)
    if timestamps.ndim != 1 or np.any(np.diff(timestamps) < 0):
        raise ValueError("event timestamps must be non-decreasing")
    if start_us >= end_us:
        raise ValueError("event interval is empty or reversed")
    left = int(np.searchsorted(timestamps, start_us, side="left"))
    right = int(np.searchsorted(timestamps, end_us, side="left"))
    selected = timestamps[left:right]
    if selected.size and (int(selected.min()) < start_us or int(selected.max()) >= end_us):
        raise AssertionError("future-event or pre-window leakage detected")
    if right < len(timestamps) and int(timestamps[right]) < end_us:
        raise AssertionError("event upper-bound search is not exclusive")
    return left, right


def render_event_frame(
    x: np.ndarray,
    y: np.ndarray,
    polarity: np.ndarray,
    *,
    width: int = EVENT_WIDTH,
    height: int = EVENT_HEIGHT,
    clip_count: int = EVENT_COUNT_CLIP_PER_PIXEL,
) -> np.ndarray:
    """Render real polarity counts with one task-wide, non-adaptive scale."""
    if clip_count <= 0:
        raise ValueError("event clip_count must be positive")
    xs = np.asarray(x, dtype=np.int64)
    ys = np.asarray(y, dtype=np.int64)
    ps = np.asarray(polarity)
    if not (xs.shape == ys.shape == ps.shape):
        raise ValueError("event x/y/p arrays differ in shape")
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    if not np.all(valid):
        raise ValueError("publisher event coordinates lie outside the frozen sensor extent")
    polarity_values = set(int(item) for item in np.unique(ps))
    if not polarity_values.issubset({0, 1}):
        raise ValueError(f"publisher event polarity is not binary: {sorted(polarity_values)}")
    positive_mask = ps.astype(np.int64) > 0
    positive = np.zeros((height, width), dtype=np.uint16)
    negative = np.zeros((height, width), dtype=np.uint16)
    np.add.at(positive, (ys[positive_mask], xs[positive_mask]), 1)
    np.add.at(negative, (ys[~positive_mask], xs[~positive_mask]), 1)
    scale = 255.0 / float(clip_count)
    red = np.minimum(positive, clip_count).astype(np.float32) * scale
    blue = np.minimum(negative, clip_count).astype(np.float32) * scale
    result = np.zeros((height, width, 3), dtype=np.uint8)
    result[..., 0] = np.rint(red).astype(np.uint8)
    result[..., 2] = np.rint(blue).astype(np.uint8)
    return result


def depth_valid_mask(depth: np.ndarray) -> np.ndarray:
    frame = np.asarray(depth)
    if frame.dtype != np.uint16 or frame.ndim != 2:
        raise TypeError(f"depth must be one uint16 plane, got {frame.dtype} {frame.shape}")
    return (
        (frame != DEPTH_INVALID_SENTINELS[0])
        & (frame != DEPTH_INVALID_SENTINELS[1])
        & (frame >= DEPTH_VALID_MIN_MM)
        & (frame <= DEPTH_VALID_MAX_MM)
    )


def depth_raw_sha256(depth: np.ndarray) -> str:
    frame = np.asarray(depth)
    if frame.dtype != np.uint16 or frame.ndim != 2:
        raise TypeError("raw depth hash requires a uint16 2-D frame")
    little_endian = np.ascontiguousarray(frame.astype("<u2", copy=False))
    return sha256_bytes(little_endian.tobytes(order="C"))


def render_depth_frame(depth: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Render measured depth through the frozen 200–1500 mm physical scale."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - exercised on the formal worker
        raise RuntimeError("OpenCV is required for the frozen TURBO LUT") from exc
    if cv2.__version__ != OPENCV_VERSION:
        raise RuntimeError(
            f"frozen depth LUT requires OpenCV {OPENCV_VERSION}, got {cv2.__version__}"
        )
    frame = np.asarray(depth)
    valid = depth_valid_mask(frame)
    normalized = np.zeros(frame.shape, dtype=np.uint8)
    if np.any(valid):
        scaled = (
            (frame[valid].astype(np.float64) - DEPTH_VALID_MIN_MM)
            * 255.0
            / (DEPTH_VALID_MAX_MM - DEPTH_VALID_MIN_MM)
        )
        normalized[valid] = np.rint(np.clip(scaled, 0.0, 255.0)).astype(np.uint8)
    bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    bgr[~valid] = 0
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    stats = {
        "raw_dtype": "uint16",
        "raw_little_endian_sha256": depth_raw_sha256(frame),
        "unit": DEPTH_UNIT,
        "valid_min_mm": DEPTH_VALID_MIN_MM,
        "valid_max_mm": DEPTH_VALID_MAX_MM,
        "invalid_sentinels": list(DEPTH_INVALID_SENTINELS),
        "invalid_pixels": int((~valid).sum()),
        "invalid_ratio": float((~valid).mean()),
        "valid_pixels": int(valid.sum()),
        "valid_observed_min_mm": int(frame[valid].min()) if np.any(valid) else None,
        "valid_observed_max_mm": int(frame[valid].max()) if np.any(valid) else None,
        "colormap": DEPTH_COLORMAP,
        "invalid_rgb_hex": "#000000",
        "color_legend": [
            {"depth_mm": depth_mm, "lut_index": lut_index, "rgb_hex": rgb_hex}
            for depth_mm, lut_index, rgb_hex in DEPTH_COLOR_LEGEND
        ],
    }
    return rgb, stats


@dataclass(frozen=True)
class WindowCensus:
    sequence_key: str
    start_depth_index: int
    end_depth_index: int
    start_timestamp_us: int
    end_timestamp_us: int
    event_count_mean: float
    event_count_max: int
    invalid_depth_ratio_mean: float
    motion_score_mean: float
    rgb_join_offset_abs_max_us: int
    rgb_join_offset_abs_median_us: float


def build_sequence_window_census(
    *,
    sequence_key: str,
    depth_timestamps_us: Sequence[int],
    rgb_timestamps_us: Sequence[int],
    event_counts: Sequence[int],
    event_start_us: int,
    event_end_us_exclusive: int,
    depth_invalid_ratios: Sequence[float],
    rgb_motion_scores: Sequence[float],
    defect_intervals_us: Sequence[tuple[int, int]] = (),
) -> list[WindowCensus]:
    """Enumerate every valid consecutive 81-depth-frame source window."""
    depth = np.asarray(depth_timestamps_us, dtype=np.int64)
    rgb = np.asarray(rgb_timestamps_us, dtype=np.int64)
    counts = np.asarray(event_counts, dtype=np.int64)
    invalid = np.asarray(depth_invalid_ratios, dtype=np.float64)
    motion = np.asarray(rgb_motion_scores, dtype=np.float64)
    if len(depth) != len(invalid):
        raise ValueError("depth invalid-ratio census does not match timestamps")
    if len(depth) != len(counts) or np.any(counts < -1):
        raise ValueError("event-count census does not match depth timestamps")
    if len(rgb) != len(motion):
        raise ValueError("RGB motion census does not match timestamps")
    if event_start_us >= event_end_us_exclusive:
        raise ValueError("publisher event span is empty or reversed")
    if np.any(np.diff(depth) <= 0) or np.any(np.diff(rgb) <= 0):
        raise ValueError("census timestamps are not sorted")
    defects: list[tuple[int, int]] = []
    for defect_start, defect_end in defect_intervals_us:
        if defect_start > defect_end:
            raise ValueError("publisher defect interval is reversed")
        defects.append((int(defect_start), int(defect_end)))
    joined = nearest_indices(rgb, depth)
    join_abs = np.abs(rgb[joined] - depth)
    result: list[WindowCensus] = []
    for start in range(0, len(depth) - FRAME_COUNT + 1):
        stop = start + FRAME_COUNT
        if (
            depth[start] - EVENT_WINDOW_US < event_start_us
            or depth[stop - 1] > event_end_us_exclusive
            or np.any(counts[start:stop] < 0)
        ):
            continue
        window_start_us = int(depth[start]) - EVENT_WINDOW_US
        window_end_us_exclusive = int(depth[stop - 1]) + 1
        if any(
            window_start_us <= defect_end and defect_start < window_end_us_exclusive
            for defect_start, defect_end in defects
        ):
            continue
        window_joined = joined[start:stop]
        if len(set(int(item) for item in window_joined)) != FRAME_COUNT:
            continue
        selected_motion = motion[window_joined]
        result.append(
            WindowCensus(
                sequence_key=sequence_key,
                start_depth_index=start,
                end_depth_index=stop - 1,
                start_timestamp_us=int(depth[start]),
                end_timestamp_us=int(depth[stop - 1]),
                event_count_mean=float(counts[start:stop].mean()),
                event_count_max=int(counts[start:stop].max()),
                invalid_depth_ratio_mean=float(invalid[start:stop].mean()),
                motion_score_mean=float(selected_motion.mean()),
                rgb_join_offset_abs_max_us=int(join_abs[start:stop].max()),
                rgb_join_offset_abs_median_us=float(np.median(join_abs[start:stop])),
            )
        )
    if not result:
        raise ValueError(f"{sequence_key} cannot form one truthful 81-frame window")
    return result


def census_digest(records: Iterable[WindowCensus]) -> str:
    payload = [asdict(item) for item in records]
    return sha256_bytes(canonical_json(payload))


def validate_frame_event_membership(
    event_timestamps_us: Sequence[int],
    alignment: Sequence[FrameAlignment],
) -> list[tuple[int, int]]:
    """Return all slice bounds after proving `[start,end)` for every frame."""
    result: list[tuple[int, int]] = []
    timestamps = np.asarray(event_timestamps_us, dtype=np.int64)
    for row in alignment:
        left, right = event_slice_bounds(
            timestamps,
            row.event_start_us,
            row.event_end_us_exclusive,
        )
        selected = timestamps[left:right]
        if selected.size and int(selected.max()) >= row.depth_timestamp_us:
            raise AssertionError(f"future event leaked into frame {row.frame_number}")
        result.append((left, right))
    if len(result) != FRAME_COUNT:
        raise AssertionError("event/frame bijection is incomplete")
    return result


def media_role_bindings() -> dict[str, dict[str, str]]:
    """Bind canonical paths to publisher streams, independently of UI labels."""
    return {
        "input": {"stream": "DRGB", "path": "input_video.mp4"},
        "reference": {"stream": "LeftEvent", "path": "reference/reference_video.mp4"},
        "target": {"stream": "DEPTH", "path": "target_video.mp4"},
    }


def frozen_contract() -> dict[str, Any]:
    from .official_contract import TOOLKIT_TO_ARCHIVE_ACTIVITY

    return {
        "dataset": DATASET,
        "dataset_full_name": DATASET_FULL_NAME,
        "doi": DOI,
        "license": LICENSE,
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "frame_count": FRAME_COUNT,
        "media_roles": media_role_bindings(),
        "event_window_us": EVENT_WINDOW_US,
        "event_interval": "[depth_timestamp_us - 33333, depth_timestamp_us)",
        "event_render": {
            "polarity": {"positive": "red", "negative": "blue"},
            "count_clip_per_pixel": EVENT_COUNT_CLIP_PER_PIXEL,
            "width": EVENT_WIDTH,
            "height": EVENT_HEIGHT,
            "adaptive_normalization": False,
        },
        "rgb_join": "nearest publisher global timestamp; lower index wins ties; repeats rejected",
        "depth": {
            "raw_dtype": "uint16",
            "unit": DEPTH_UNIT,
            "valid_range_mm": [DEPTH_VALID_MIN_MM, DEPTH_VALID_MAX_MM],
            "invalid_sentinels": list(DEPTH_INVALID_SENTINELS),
            "out_of_range_policy": "invalid-and-black",
            "colormap": DEPTH_COLORMAP,
            "color_legend": [
                {"depth_mm": depth_mm, "lut_index": lut_index, "rgb_hex": rgb_hex}
                for depth_mm, lut_index, rgb_hex in DEPTH_COLOR_LEGEND
            ],
            "invalid_rgb_hex": "#000000",
            "adaptive_normalization": False,
        },
        "prompt": PROMPT,
        "prompt_sha256": prompt_digest(),
        "source_activity_mapping": {
            "semantic_authority": "digest-pinned publisher toolkit depth roster",
            "archive_authority": "official EventKitchen v2 ZIP member paths",
            "toolkit_to_archive": {
                f"{session}/{activity}": f"{session}/{archive_activity}"
                for (session, activity), archive_activity in sorted(
                    TOOLKIT_TO_ARCHIVE_ACTIVITY.items()
                )
            },
            "undeclared_aliases_forbidden": True,
        },
        "prohibitions": [
            "future events",
            "padding",
            "interpolation",
            "repeated source frames",
            "cross-sequence concatenation",
            "learned depth completion",
        ],
    }

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import DHF1K_DATASET, OUTPUT_FRAMES
from .source import Candidate


@dataclass(frozen=True)
class GazeRecord:
    archive_id: str
    width: int
    height: int
    timestamps_us: np.ndarray
    x: np.ndarray
    y: np.ndarray
    confidence: np.ndarray
    saccade_intervals_us: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class FixationBatch:
    points_per_frame: tuple[tuple[tuple[float, float], ...], ...]
    summary: dict[str, Any]


def _ceil_fraction(value: Fraction) -> int:
    return -(-value.numerator // value.denominator)


def _fraction_microseconds(value: Fraction) -> Fraction:
    return value * 1_000_000


def _parse_coord(data: bytes, archive_id: str, label: str) -> GazeRecord:
    width: int | None = None
    height: int | None = None
    timestamps: list[int] = []
    xs: list[float] = []
    ys: list[float] = []
    confidences: list[float] = []
    for line_number, raw_line in enumerate(data.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith(b"#"):
            continue
        parts = line.split()
        if parts[0] == b"gaze":
            if len(parts) != 3:
                raise ValueError(f"{label}:{line_number}: malformed gaze header")
            width, height = int(parts[1]), int(parts[2])
            continue
        if parts[0] == b"geometry":
            continue
        if len(parts) != 4:
            raise ValueError(f"{label}:{line_number}: malformed gaze row")
        timestamps.append(int(parts[0]))
        xs.append(float(parts[1]))
        ys.append(float(parts[2]))
        confidences.append(float(parts[3]))
    if width is None or height is None or not timestamps:
        raise ValueError(f"{label}: incomplete gaze record")
    timestamp_array = np.asarray(timestamps, dtype=np.int64)
    if timestamp_array[0] != 0 or np.any(np.diff(timestamp_array) <= 0):
        raise ValueError(f"{label}: gaze timestamps are not zero-based monotonic")
    return GazeRecord(
        archive_id=archive_id,
        width=width,
        height=height,
        timestamps_us=timestamp_array,
        x=np.asarray(xs, dtype=np.float64),
        y=np.asarray(ys, dtype=np.float64),
        confidence=np.asarray(confidences, dtype=np.float64),
        saccade_intervals_us=(),
    )


def _parse_saccades(
    data: bytes,
    *,
    expected_width: int,
    expected_height: int,
    label: str,
) -> tuple[tuple[int, int], ...]:
    width: int | None = None
    height: int | None = None
    intervals: list[tuple[int, int]] = []
    for line_number, raw_line in enumerate(data.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith(b"#"):
            continue
        parts = line.split()
        if parts[0] == b"saccades":
            if len(parts) != 3:
                raise ValueError(
                    f"{label}:{line_number}: malformed saccade header"
                )
            width, height = int(parts[1]), int(parts[2])
            continue
        if len(parts) != 6:
            raise ValueError(f"{label}:{line_number}: malformed saccade row")
        onset = int(parts[0])
        offset = int(parts[3])
        if onset < 0 or offset < onset:
            raise ValueError(f"{label}:{line_number}: invalid saccade interval")
        intervals.append((onset, offset))
    if (width, height) != (expected_width, expected_height):
        raise ValueError(f"{label}: saccade/gaze geometry differs")
    if any(
        intervals[index + 1][0] < intervals[index][0]
        for index in range(len(intervals) - 1)
    ):
        raise ValueError(f"{label}: saccade onsets are not monotonic")
    return tuple(intervals)


class HollywoodGazeStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.archives = {
            f"s{index}": zipfile.ZipFile(root / f"subject{index}.zip", "r")
            for index in range(5)
        }

    def close(self) -> None:
        for archive in self.archives.values():
            archive.close()

    def load_record(
        self,
        archive_id: str,
        source_id: str,
        *,
        source_width: int,
        source_height: int,
    ) -> GazeRecord:
        archive = self.archives[archive_id]
        stem = f"{archive_id}_{source_id}"
        coord_name = f"{stem}.coord"
        sacc_name = f"{stem}.sacc"
        try:
            coord_data = archive.read(coord_name)
            sacc_data = archive.read(sacc_name)
        except KeyError as error:
            raise ValueError(f"Hollywood2 gaze member missing: {stem}") from error
        record = _parse_coord(coord_data, archive_id, coord_name)
        if (record.width, record.height) != (source_width, source_height):
            raise ValueError(f"{coord_name}: gaze/source geometry differs")
        intervals = _parse_saccades(
            sacc_data,
            expected_width=record.width,
            expected_height=record.height,
            label=sacc_name,
        )
        return GazeRecord(
            archive_id=record.archive_id,
            width=record.width,
            height=record.height,
            timestamps_us=record.timestamps_us,
            x=record.x,
            y=record.y,
            confidence=record.confidence,
            saccade_intervals_us=intervals,
        )


def _dhf1k_fixations(
    candidate: Candidate,
    *,
    source_width: int,
    source_height: int,
) -> FixationBatch:
    assert candidate.fixation_root is not None
    points_per_frame: list[tuple[tuple[float, float], ...]] = []
    valid_points = 0
    for native_index in candidate.native_frame_indices:
        path = candidate.fixation_root / f"{native_index + 1:04d}.png"
        fixation = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if fixation is None:
            raise ValueError(f"DHF1K fixation image unreadable: {path}")
        if fixation.shape != (source_height, source_width):
            raise ValueError(f"DHF1K fixation/source geometry differs: {path}")
        rows, columns = np.nonzero(fixation)
        points = tuple(
            (float(column), float(row))
            for row, column in zip(rows.tolist(), columns.tolist())
        )
        valid_points += len(points)
        points_per_frame.append(points)
    frames_with = sum(bool(points) for points in points_per_frame)
    return FixationBatch(
        points_per_frame=tuple(points_per_frame),
        summary={
            "included_observer_record_ids": [
                "aggregate-17-observer-fixation-support"
            ],
            "includes_pooled_s4_slot": False,
            "frames_with_fixations": frames_with,
            "frames_without_fixations": OUTPUT_FRAMES - frames_with,
            "valid_points": valid_points,
            "discarded_confidence_zero": 0,
            "discarded_undocumented_confidence": 0,
            "discarded_nonfinite": 0,
            "discarded_out_of_bounds": 0,
            "discarded_saccade_time": 0,
        },
    )


def _saccade_mask(
    timestamps: np.ndarray,
    intervals: tuple[tuple[int, int], ...],
) -> np.ndarray:
    mask = np.zeros(timestamps.shape, dtype=bool)
    for onset, offset in intervals:
        start = int(np.searchsorted(timestamps, onset, side="left"))
        end = int(np.searchsorted(timestamps, offset, side="right"))
        mask[start:end] = True
    return mask


def _hollywood2_fixations(
    candidate: Candidate,
    store: HollywoodGazeStore,
    *,
    source_width: int,
    source_height: int,
) -> FixationBatch:
    last_right = candidate.frame_cell_bounds(
        candidate.native_frame_indices[-1]
    )[1]
    records: list[GazeRecord] = []
    for archive_id in candidate.available_archive_ids:
        record = store.load_record(
            archive_id,
            candidate.source_id,
            source_width=source_width,
            source_height=source_height,
        )
        if Fraction(int(record.timestamps_us[-1]), 1_000_000) >= last_right:
            records.append(record)
    if len(records) < 3:
        raise ValueError(
            f"{candidate.source_window_id}: fewer than three complete gaze records"
        )

    summary = {
        "included_observer_record_ids": [
            record.archive_id for record in records
        ],
        "includes_pooled_s4_slot": any(
            record.archive_id == "s4" for record in records
        ),
        "frames_with_fixations": 0,
        "frames_without_fixations": 0,
        "valid_points": 0,
        "discarded_confidence_zero": 0,
        "discarded_undocumented_confidence": 0,
        "discarded_nonfinite": 0,
        "discarded_out_of_bounds": 0,
        "discarded_saccade_time": 0,
    }
    record_saccade_masks = {
        record.archive_id: _saccade_mask(
            record.timestamps_us,
            record.saccade_intervals_us,
        )
        for record in records
    }
    points_per_frame: list[tuple[tuple[float, float], ...]] = []
    for native_index in candidate.native_frame_indices:
        left, right = candidate.frame_cell_bounds(native_index)
        start_us = _ceil_fraction(_fraction_microseconds(left))
        end_us = _ceil_fraction(_fraction_microseconds(right))
        frame_points: list[tuple[float, float]] = []
        for record in records:
            start = int(
                np.searchsorted(record.timestamps_us, start_us, side="left")
            )
            end = int(
                np.searchsorted(record.timestamps_us, end_us, side="left")
            )
            if start == end:
                continue
            confidence = record.confidence[start:end]
            x = record.x[start:end]
            y = record.y[start:end]
            finite = np.isfinite(x) & np.isfinite(y)
            confidence_zero = confidence == 0.0
            documented_positive = (confidence == 0.75) | (confidence == 1.0)
            undocumented = ~(confidence_zero | documented_positive)
            out_of_bounds = (
                documented_positive
                & finite
                & (
                    (x < 0)
                    | (x >= source_width)
                    | (y < 0)
                    | (y >= source_height)
                )
            )
            nonfinite = documented_positive & ~finite
            saccade = (
                documented_positive
                & finite
                & ~out_of_bounds
                & record_saccade_masks[record.archive_id][start:end]
            )
            retained = (
                documented_positive
                & finite
                & ~out_of_bounds
                & ~saccade
            )
            summary["discarded_confidence_zero"] += int(
                np.count_nonzero(confidence_zero)
            )
            summary["discarded_undocumented_confidence"] += int(
                np.count_nonzero(undocumented)
            )
            summary["discarded_nonfinite"] += int(
                np.count_nonzero(nonfinite)
            )
            summary["discarded_out_of_bounds"] += int(
                np.count_nonzero(out_of_bounds)
            )
            summary["discarded_saccade_time"] += int(
                np.count_nonzero(saccade)
            )
            if np.any(retained):
                median_x = float(np.median(x[retained]))
                median_y = float(np.median(y[retained]))
                if not math.isfinite(median_x) or not math.isfinite(median_y):
                    raise ValueError("median gaze coordinate is non-finite")
                frame_points.append((median_x, median_y))
        collapsed = tuple(sorted(set(frame_points)))
        summary["valid_points"] += len(collapsed)
        points_per_frame.append(collapsed)

    frames_with = sum(bool(points) for points in points_per_frame)
    summary["frames_with_fixations"] = frames_with
    summary["frames_without_fixations"] = OUTPUT_FRAMES - frames_with
    return FixationBatch(
        points_per_frame=tuple(points_per_frame),
        summary=summary,
    )


def load_fixations(
    candidate: Candidate,
    *,
    source_width: int,
    source_height: int,
    hollywood_store: HollywoodGazeStore | None,
) -> FixationBatch:
    if candidate.dataset == DHF1K_DATASET:
        return _dhf1k_fixations(
            candidate,
            source_width=source_width,
            source_height=source_height,
        )
    if hollywood_store is None:
        raise ValueError("Hollywood2 gaze store is unavailable")
    return _hollywood2_fixations(
        candidate,
        hollywood_store,
        source_width=source_width,
        source_height=source_height,
    )

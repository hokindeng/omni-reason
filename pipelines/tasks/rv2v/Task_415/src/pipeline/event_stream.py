"""Memory-bounded exact slicer for the publisher DSEC-style LeftEvent stream."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

try:  # Register the filters used by the publisher before opening the file.
    import hdf5plugin  # noqa: F401
except ImportError:  # pragma: no cover - worker requirements make it mandatory.
    hdf5plugin = None

from .contract import EVENT_WINDOW_US


class EventStream:
    """Read exact global-time `[start,end)` event slices without loading the stream."""

    REQUIRED_KEYS = ("events/x", "events/y", "events/p", "events/t", "ms_to_idx")

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.file = h5py.File(self.path, "r")
        missing = [key for key in self.REQUIRED_KEYS if key not in self.file]
        if missing:
            self.file.close()
            raise ValueError(f"LeftEvent HDF5 lacks required keys: {missing}")
        self.x = self.file["events/x"]
        self.y = self.file["events/y"]
        self.p = self.file["events/p"]
        self.t = self.file["events/t"]
        self.ms_to_idx = self.file["ms_to_idx"]
        lengths = {len(self.x), len(self.y), len(self.p), len(self.t)}
        if len(lengths) != 1 or not lengths or next(iter(lengths)) <= 0:
            self.file.close()
            raise ValueError("LeftEvent x/y/p/t arrays are empty or length-mismatched")
        self.offset_us = (
            int(np.asarray(self.file["t_offset"][()]).reshape(-1)[0])
            if "t_offset" in self.file
            else 0
        )
        first_local = int(self.t[0])
        last_local = int(self.t[-1])
        if last_local < first_local:
            self.file.close()
            raise ValueError("LeftEvent boundary timestamps are reversed")
        # The publisher slicer declares the stream start as t_offset, even if
        # the first observed event occurs later and an initial interval is empty.
        self.start_us = self.offset_us
        self.end_us_exclusive = self.offset_us + last_local + 1

    def __enter__(self) -> "EventStream":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        if self.file:
            self.file.close()

    def _ms_index(self, millisecond: int) -> int:
        if millisecond < 0:
            return 0
        if millisecond >= len(self.ms_to_idx):
            return len(self.t)
        return min(len(self.t), max(0, int(self.ms_to_idx[millisecond])))

    def _coarse_local_slice(self, global_start_us: int, global_end_us: int) -> tuple[int, int, np.ndarray]:
        if global_start_us >= global_end_us:
            raise ValueError("event interval is empty or reversed")
        if global_start_us < self.start_us or global_end_us > self.end_us_exclusive:
            raise ValueError("event interval is outside the publisher event span")
        local_start = global_start_us - self.offset_us
        local_end = global_end_us - self.offset_us
        lower_ms = math.floor(local_start / 1000) - 2
        upper_ms = math.ceil(local_end / 1000) + 2
        coarse_left = self._ms_index(lower_ms)
        coarse_right = self._ms_index(upper_ms)
        if coarse_right <= coarse_left:
            coarse_right = min(len(self.t), coarse_left + 1)
        local_times = np.asarray(self.t[coarse_left:coarse_right], dtype=np.int64)
        left = int(np.searchsorted(local_times, local_start, side="left"))
        right = int(np.searchsorted(local_times, local_end, side="left"))
        absolute_left = coarse_left + left
        absolute_right = coarse_left + right
        selected = local_times[left:right] + self.offset_us
        if selected.size and (
            int(selected[0]) < global_start_us or int(selected[-1]) >= global_end_us
        ):
            raise AssertionError("event coarse-index lookup leaked across `[start,end)`")
        if absolute_left and int(self.t[absolute_left - 1]) + self.offset_us >= global_start_us:
            raise AssertionError("event lower bound omitted an in-window event")
        if absolute_right < len(self.t) and int(self.t[absolute_right]) + self.offset_us < global_end_us:
            raise AssertionError("event upper bound omitted an in-window event")
        return absolute_left, absolute_right, selected

    def count(self, global_start_us: int, global_end_us: int) -> int:
        left, right, _ = self._coarse_local_slice(global_start_us, global_end_us)
        return right - left

    def counts_for_depth_clock(self, depth_timestamps_us: Sequence[int]) -> np.ndarray:
        result = np.full(len(depth_timestamps_us), -1, dtype=np.int64)
        for index, end_us in enumerate(depth_timestamps_us):
            start_us = int(end_us) - EVENT_WINDOW_US
            if start_us >= self.start_us and int(end_us) <= self.end_us_exclusive:
                result[index] = self.count(start_us, int(end_us))
        return result

    def slice(self, global_start_us: int, global_end_us: int) -> dict[str, np.ndarray]:
        left, right, global_times = self._coarse_local_slice(global_start_us, global_end_us)
        x = np.asarray(self.x[left:right])
        y = np.asarray(self.y[left:right])
        p = np.asarray(self.p[left:right])
        if not (len(x) == len(y) == len(p) == len(global_times)):
            raise AssertionError("event slice x/y/p/t lengths disagree")
        return {"x": x, "y": y, "p": p, "t": global_times}

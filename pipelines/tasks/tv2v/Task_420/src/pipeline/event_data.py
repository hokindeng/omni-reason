from __future__ import annotations

import math
from pathlib import Path

import cv2
import h5py
import hdf5plugin  # noqa: F401: registers the upstream HDF5 filters
import numpy as np


class EventStore:
    def __init__(self, events_path: Path, rectify_path: Path):
        self.file = h5py.File(events_path, "r")
        self.events = self.file["events"]
        self.ms_to_idx = np.asarray(self.file["ms_to_idx"], dtype=np.int64)
        self.t_offset = int(self.file["t_offset"][()]) if "t_offset" in self.file else 0
        with h5py.File(rectify_path, "r") as rectify_file:
            self.rectify_map = np.asarray(rectify_file["rectify_map"], dtype=np.float32)
        if self.rectify_map.shape != (480, 640, 2):
            raise ValueError(f"unexpected rectify map shape: {self.rectify_map.shape}")

    def close(self):
        self.file.close()

    def _indices(self, start_timestamp_us: int, end_timestamp_us: int):
        start = start_timestamp_us - self.t_offset
        end = end_timestamp_us - self.t_offset
        if start < 0 or end <= start:
            raise ValueError("event interval is outside source time")
        start_ms = math.floor(start / 1000)
        end_ms = math.ceil(end / 1000)
        if end_ms >= len(self.ms_to_idx):
            raise ValueError("event interval exceeds ms_to_idx")
        conservative_start = int(self.ms_to_idx[start_ms])
        conservative_end = int(self.ms_to_idx[end_ms])
        times = np.asarray(self.events["t"][conservative_start:conservative_end], dtype=np.int64)
        left = int(np.searchsorted(times, start, side="left"))
        right = int(np.searchsorted(times, end, side="left"))
        return conservative_start + left, conservative_start + right

    def render_interval(self, start_timestamp_us: int, end_timestamp_us: int):
        left, right = self._indices(start_timestamp_us, end_timestamp_us)
        x = np.asarray(self.events["x"][left:right], dtype=np.intp)
        y = np.asarray(self.events["y"][left:right], dtype=np.intp)
        polarity = np.asarray(self.events["p"][left:right], dtype=np.uint8)
        if not (len(x) == len(y) == len(polarity)):
            raise ValueError("event array length mismatch")
        rectified = self.rectify_map[y, x]
        x_float = rectified[:, 0]
        y_float = rectified[:, 1]
        x_base = np.floor(x_float).astype(np.int32)
        y_base = np.floor(y_float).astype(np.int32)
        x_fraction = x_float - x_base
        y_fraction = y_float - y_base
        valid_event = (x_float > -1) & (x_float < 640) & (y_float > -1) & (y_float < 480)

        def splat(polarity_mask):
            counts = np.zeros(640 * 480, dtype=np.float64)
            for x_offset, y_offset, weights in (
                (0, 0, (1 - x_fraction) * (1 - y_fraction)),
                (1, 0, x_fraction * (1 - y_fraction)),
                (0, 1, (1 - x_fraction) * y_fraction),
                (1, 1, x_fraction * y_fraction),
            ):
                x_neighbor = x_base + x_offset
                y_neighbor = y_base + y_offset
                valid = (
                    valid_event
                    & polarity_mask
                    & (x_neighbor >= 0)
                    & (x_neighbor < 640)
                    & (y_neighbor >= 0)
                    & (y_neighbor < 480)
                    & (weights > 0)
                )
                flat = y_neighbor[valid].astype(np.int64) * 640 + x_neighbor[valid].astype(np.int64)
                counts += np.bincount(flat, weights=weights[valid], minlength=640 * 480)
            return counts.reshape(480, 640)

        positive = splat(polarity > 0)
        negative = splat(polarity == 0)
        total = positive + negative
        clipped_total = np.minimum(total, 15)
        intensity = np.zeros((480, 640), dtype=np.float32)
        active = total > 0
        intensity[active] = 40.0 + 215.0 * np.log1p(clipped_total[active]) / np.log(16.0)
        positive_share = np.zeros_like(intensity)
        positive_share[active] = positive[active] / total[active]
        negative_share = np.zeros_like(intensity)
        negative_share[active] = negative[active] / total[active]
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[..., 0] = np.rint(intensity * positive_share).astype(np.uint8)
        frame[..., 1] = np.rint(intensity * positive_share).astype(np.uint8)
        frame[..., 2] = np.rint(intensity * negative_share).astype(np.uint8)
        return frame, {
            "raw_event_count": int(right - left),
            "rectified_event_count": int(valid_event.sum()),
            "active_pixel_count": int(active.sum()),
            "positive_event_count": int(((polarity > 0) & valid_event).sum()),
            "negative_event_count": int(((polarity == 0) & valid_event).sum()),
        }


def rgb_to_event_view(frame: np.ndarray, event_matrix, frame_matrix):
    fx_event, fy_event, cx_event, cy_event = event_matrix
    fx_frame, fy_frame, cx_frame, cy_frame = frame_matrix
    u, v = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(480, dtype=np.float32))
    map_x = (u - cx_event) * (fx_frame / fx_event) + cx_frame
    map_y = (v - cy_event) * (fy_frame / fy_event) + cy_frame
    return cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

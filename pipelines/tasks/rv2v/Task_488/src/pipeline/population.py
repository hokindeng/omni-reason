"""Compact day census expanded lazily into stable, non-cross-midnight windows."""

from __future__ import annotations
import bisect
from collections.abc import Sequence
import numpy as np


class WindowPopulation(Sequence):
    def __init__(self, manifest):
        if manifest["schema"] != "task488-raw-inventory/2":
            raise ValueError("unsupported day census")
        self.days = manifest["days"]
        self.stride = manifest["window_stride"]
        if self.stride not in (1, 12):
            raise ValueError("unsupported fixed stride")
        self.ends = []
        self.starts = []
        self.metrics = []
        seen = set()
        previous = None
        total = 0
        for day in self.days:
            identity = (day["day"]["city"], day["day"]["date"], day["release"])
            if identity in seen or (previous is not None and identity <= previous):
                raise ValueError("duplicate or unsorted city/day/release")
            seen.add(identity)
            previous = identity
            active = day["frame_active_counts"]
            if len(active) != 288 or min(active) < 0:
                raise ValueError("invalid day activity")
            for key in ("frame_total_volume", "frame_active_mean_speed"):
                if len(day[key]) != 288:
                    raise ValueError("incomplete day statistics")
            starts = [
                s for s in range(0, 265, self.stride) if min(active[s : s + 24]) > 0
            ]
            kept = day["eligible_starts"]
            duplicates = day.get("duplicate_starts", [])
            if sorted(kept + duplicates) != starts or len(
                set(kept + duplicates)
            ) != len(starts):
                raise ValueError(
                    "quality/duplicate partition differs from recomputation"
                )
            if kept != sorted(kept):
                raise ValueError("noncanonical start order")
            volume = np.asarray(day["frame_total_volume"], dtype=float)
            hourly = np.convolve(volume, np.ones(12), mode="valid") / 12
            speeds = (
                np.convolve(
                    np.asarray(day["frame_active_mean_speed"]),
                    np.ones(24),
                    mode="valid",
                )
                / 24
            )
            minimum = np.lib.stride_tricks.sliding_window_view(
                np.asarray(active), 24
            ).min(axis=1)
            steps = np.abs(np.diff(volume)) / np.maximum(volume[:-1], 1)
            peaks = np.lib.stride_tricks.sliding_window_view(steps, 23).max(axis=1)
            self.metrics.append((hourly[:265], hourly[12:], speeds, minimum, peaks))
            self.starts.append(kept)
            total += len(kept)
            self.ends.append(total)
        if total != manifest["eligible_count"]:
            raise ValueError("census eligible count mismatch")

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if isinstance(index, slice):
            return WindowSubset(self, range(*index.indices(len(self))))
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        d = bisect.bisect_right(self.ends, index)
        a = self.days[d]
        start = self.starts[d][index - (self.ends[d - 1] if d else 0)]
        day, source = a["day"], a["source"]
        metrics = self.metrics[d]
        return {
            "ordinal": index,
            "sample_id": "Task_488_urban_traffic_flow_nowcasting_"
            + str(index).zfill(9),
            "city": day["city"],
            "date": day["date"],
            "split": day["split"],
            "day_type": day["day_type"],
            "start_frame": start,
            "input_range": [start, start + 12],
            "target_range": [start + 12, start + 24],
            "source_uri": source["uri"],
            "source_sha256": source["sha256"],
            "source_version_id": source["version_id"],
            "source_release": a["release"],
            "source_channel_indices": a["channel_indices"],
            "source_channels": a.get("source_channels", 8),
            "accepted": True,
            "exclusion_reason": None,
            "input_mean_volume": float(metrics[0][start]),
            "target_mean_volume": float(metrics[1][start]),
            "mean_active_speed": float(metrics[2][start]),
            "min_active_cells": int(metrics[3][start]),
            "relative_peak_step": float(metrics[4][start]),
        }


class WindowSubset(Sequence):
    def __init__(self, population, indices):
        self.population, self.indices = population, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return WindowSubset(self.population, self.indices[index])
        return self.population[self.indices[index]]


def audit_sequence_deduplication(manifest):
    """Recompute retained sequences and reject any exact cross-split frame reuse."""
    import hashlib

    if (
        manifest.get("sequence_deduplication")
        != "sha256-of-24-normalized-frame-digests-v1"
    ):
        raise ValueError("unsupported sequence deduplication")
    rank = {2021: 0, 2022: 1, 2020: 2}
    seen = set()
    frame_splits = {}
    duplicates = 0
    counts = {"train": 0, "validation": 0, "test": 0}
    for day in sorted(
        manifest["days"],
        key=lambda d: (
            rank[d["release"]],
            d["day"]["city"],
            d["day"]["date"],
            d["source"]["sha256"],
        ),
    ):
        hashes = day["frame_sha256"]
        if len(hashes) != 288 or any(len(x) != 64 for x in hashes):
            raise ValueError("incomplete normalized frame identities")
        binary = [bytes.fromhex(x) for x in hashes]
        kept, removed = [], []
        for start in range(0, 265, manifest["window_stride"]):
            if min(day["frame_active_counts"][start : start + 24]) == 0:
                continue
            key = hashlib.sha256(b"".join(binary[start : start + 24])).digest()
            if key in seen:
                removed.append(start)
                continue
            seen.add(key)
            kept.append(start)
            split = day["day"]["split"]
            counts[split] += 1
            for frame in binary[start : start + 24]:
                previous = frame_splits.setdefault(frame, split)
                if previous != split:
                    raise ValueError("identical observed frame crosses split")
        if kept != day["eligible_starts"] or removed != day["duplicate_starts"]:
            raise ValueError("sequence deduplication does not reproduce")
        duplicates += len(removed)
    if (
        len(seen) != manifest["eligible_count"]
        or duplicates != manifest["duplicate_count"]
    ):
        raise ValueError("sequence census count mismatch")
    if counts != manifest["split_counts"]:
        raise ValueError("sequence split count mismatch")
    return {
        "unique_sequences": len(seen),
        "exact_duplicates_removed": duplicates,
        "unique_observed_frames": len(frame_splits),
        "split_counts": counts,
    }


def assign_observation_groups(
    days, heldout_city="BERLIN", forced_training=("ISTANBUL", "MOSCOW")
):
    """Keep every city/date intact and union dates sharing any active observed frame."""
    import hashlib

    parent = {}

    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    def union(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen_frames = {}
    for day in days:
        key = (day["day"]["city"], day["day"]["date"])
        find(key)
        for frame, active in zip(day["frame_sha256"], day["frame_active_counts"]):
            if active:
                union(key, seen_frames.setdefault(frame, key))
    members = {}
    for key in parent:
        members.setdefault(find(key), []).append(key)
    result = {}
    for representative, group in sorted(members.items()):
        cities = {city for city, date in group}
        if heldout_city in cities:
            if cities != {heldout_city}:
                raise ValueError(
                    "held-out city shares active observations with another city"
                )
            split = "test"
        elif cities.intersection(forced_training):
            split = "train"
        else:
            date = min(date for city, date in group)
            split = (
                "validation"
                if int(
                    hashlib.sha256(("task488-split-v1|" + date).encode()).hexdigest(),
                    16,
                )
                % 5
                == 0
                else "train"
            )
        for key in group:
            result[key] = split
    for day in days:
        day["day"]["split"] = result[(day["day"]["city"], day["day"]["date"])]
    return [
        {
            "representative": list(key),
            "members": [list(x) for x in sorted(group)],
            "split": result[key],
        }
        for key, group in sorted(members.items())
        if len(group) > 1
    ]

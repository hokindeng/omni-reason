"""Deterministic class-constrained temporal identity assignment for Task_356."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .config import MAX_NORMALIZED_CENTER_DISTANCE, MAX_TRACK_GAP, TRACKING_METHOD
from .models import Box, Candidate, ObjectObservation, TrackedFrame, TrackedObservation


@dataclass
class _Track:
    track_id: int
    class_name: str
    last_box: Box
    last_ordinal: int
    previous_center: tuple[float, float] | None = None
    previous_ordinal: int | None = None

    def predicted_box(self, ordinal: int) -> Box:
        if self.previous_center is None or self.previous_ordinal is None:
            return self.last_box
        previous_gap = self.last_ordinal - self.previous_ordinal
        if previous_gap <= 0:
            return self.last_box
        cx, cy = self.last_box.center
        vx = (cx - self.previous_center[0]) / previous_gap
        vy = (cy - self.previous_center[1]) / previous_gap
        forward = ordinal - self.last_ordinal
        return Box(
            x=self.last_box.x + vx * forward,
            y=self.last_box.y + vy * forward,
            width=self.last_box.width,
            height=self.last_box.height,
        )


def _iou(left: Box, right: Box) -> float:
    lx0, ly0, lx1, ly1 = left.xyxy
    rx0, ry0, rx1, ry1 = right.xyxy
    width = max(0.0, min(lx1, rx1) - max(lx0, rx0))
    height = max(0.0, min(ly1, ry1) - max(ly0, ry0))
    intersection = width * height
    union = left.area + right.area - intersection
    return 0.0 if union <= 0 else intersection / union


def _cost(track: _Track, observation: ObjectObservation, ordinal: int) -> float | None:
    if observation.bbox is None:
        return None
    predicted = track.predicted_box(ordinal)
    overlap = _iou(predicted, observation.bbox)
    px, py = predicted.center
    ox, oy = observation.bbox.center
    normalizer = max(
        math.hypot(predicted.width, predicted.height),
        math.hypot(observation.bbox.width, observation.bbox.height),
        1.0,
    )
    center_distance = math.hypot(px - ox, py - oy) / normalizer
    if overlap <= 0.01 and center_distance > MAX_NORMALIZED_CENTER_DISTANCE:
        return None
    area_ratio = abs(
        math.log(max(observation.bbox.area, 1e-9) / max(predicted.area, 1e-9))
    )
    return 0.55 * (1.0 - overlap) + 0.35 * center_distance + 0.10 * min(area_ratio, 4.0)


def _assign_class(
    tracks: list[_Track],
    observations: list[ObjectObservation],
    ordinal: int,
) -> list[int | None]:
    """Maximize valid matches, then minimize motion cost and IDs."""
    if not observations:
        return []
    if not tracks:
        return [None] * len(observations)
    costs = [
        [_cost(track, observation, ordinal) for track in tracks]
        for observation in observations
    ]

    if len(tracks) > 14:
        edges = sorted(
            (cost, track_index, observation_index)
            for observation_index, row in enumerate(costs)
            for track_index, cost in enumerate(row)
            if cost is not None
        )
        assignments: list[int | None] = [None] * len(observations)
        used: set[int] = set()
        for _, track_index, observation_index in edges:
            if assignments[observation_index] is None and track_index not in used:
                assignments[observation_index] = track_index
                used.add(track_index)
        return assignments

    sentinel = len(tracks) + 1

    @lru_cache(maxsize=None)
    def solve(
        observation_index: int, used_mask: int
    ) -> tuple[int, float, tuple[int, ...]]:
        if observation_index == len(observations):
            return (0, 0.0, ())
        best_tail = solve(observation_index + 1, used_mask)
        best = (best_tail[0], best_tail[1], (sentinel,) + best_tail[2])
        for track_index, cost in enumerate(costs[observation_index]):
            if cost is None or used_mask & (1 << track_index):
                continue
            tail = solve(observation_index + 1, used_mask | (1 << track_index))
            candidate = (
                tail[0] - 1,
                round(tail[1] + cost, 12),
                (track_index,) + tail[2],
            )
            if candidate < best:
                best = candidate
        return best

    encoded = solve(0, 0)[2]
    return [None if value == sentinel else value for value in encoded]


def track_candidate(candidate: Candidate) -> tuple[list[TrackedFrame], dict[str, Any]]:
    active: dict[str, list[_Track]] = {}
    next_track_id = 1
    tracked_frames: list[TrackedFrame] = []
    assignment_rows: list[dict[str, Any]] = []
    track_classes: dict[int, str] = {}

    for ordinal, frame in enumerate(candidate.frames):
        renderable = [
            item
            for item in frame.objects
            if item.visible and item.bbox is not None and item.has_relationship
        ]
        renderable.sort(
            key=lambda item: (
                item.class_name,
                item.bbox.y if item.bbox else 0.0,
                item.bbox.x if item.bbox else 0.0,
                item.bbox.area if item.bbox else 0.0,
                item.attention,
                item.spatial,
                item.contact,
            )
        )
        output: list[TrackedObservation] = []
        by_class: dict[str, list[ObjectObservation]] = {}
        for item in renderable:
            by_class.setdefault(item.class_name, []).append(item)
        for class_name in sorted(by_class):
            observations = by_class[class_name]
            class_tracks = [
                track
                for track in active.get(class_name, [])
                if ordinal - track.last_ordinal <= MAX_TRACK_GAP
            ]
            class_tracks.sort(key=lambda item: item.track_id)
            assignments = _assign_class(class_tracks, observations, ordinal)
            for observation, track_index in zip(observations, assignments):
                if track_index is None:
                    track = _Track(
                        track_id=next_track_id,
                        class_name=class_name,
                        last_box=observation.bbox,
                        last_ordinal=ordinal,
                    )
                    next_track_id += 1
                    class_tracks.append(track)
                    track_classes[track.track_id] = class_name
                else:
                    track = class_tracks[track_index]
                    track.previous_center = track.last_box.center
                    track.previous_ordinal = track.last_ordinal
                    track.last_box = observation.bbox
                    track.last_ordinal = ordinal
                output.append(
                    TrackedObservation(track_id=track.track_id, source=observation)
                )
            active[class_name] = class_tracks
        output.sort(key=lambda item: item.track_id)
        tracked_frames.append(TrackedFrame(source=frame, objects=tuple(output)))
        assignment_rows.append(
            {
                "frame_number": frame.frame_number,
                "objects": [
                    {
                        "track_id": item.track_id,
                        "class": item.source.class_name,
                        "bbox_xywh": list(item.source.bbox.__dict__.values()),
                        "attention": list(item.source.attention),
                        "spatial": list(item.source.spatial),
                        "contact": list(item.source.contact),
                    }
                    for item in output
                ],
            }
        )
    digest = hashlib.sha256(
        json.dumps(
            assignment_rows,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return tracked_frames, {
        "method": TRACKING_METHOD,
        "maximum_annotated_frame_gap": MAX_TRACK_GAP,
        "maximum_normalized_center_distance": MAX_NORMALIZED_CENTER_DISTANCE,
        "track_count": len(track_classes),
        "track_classes": {
            str(key): track_classes[key] for key in sorted(track_classes)
        },
        "assignment_sha256": digest,
    }

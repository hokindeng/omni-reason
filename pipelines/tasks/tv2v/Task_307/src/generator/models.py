"""Typed scene-bundle reader used between Kubric rendering and V2V packaging."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config


@dataclass(frozen=True)
class PointTrack:
    point_id: int
    object_name: str
    object_segmentation_id: int
    query_xy: tuple[float, float]
    positions_xy: tuple[tuple[float, float], ...]
    occluded: tuple[bool, ...]

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> "PointTrack":
        positions = tuple((float(x), float(y)) for x, y in value["positions_xy"])
        if any(
            not coordinate.is_integer() for point in positions for coordinate in point
        ):
            raise ValueError("GT positions must be canonical integer pixel centers")
        occluded = tuple(bool(item) for item in value["occluded"])
        if len(positions) != config.NUM_FRAMES or len(occluded) != config.NUM_FRAMES:
            raise ValueError("every point track must cover the complete frame sequence")
        return cls(
            point_id=int(value["point_id"]),
            object_name=str(value["object_name"]),
            object_segmentation_id=int(value["object_segmentation_id"]),
            query_xy=(float(value["query_xy"][0]), float(value["query_xy"][1])),
            positions_xy=positions,
            occluded=occluded,
        )

    def as_json(self) -> dict[str, Any]:
        return {
            "point_id": self.point_id,
            "object_name": self.object_name,
            "object_segmentation_id": self.object_segmentation_id,
            "query_xy": list(self.query_xy),
            "positions_xy": [list(item) for item in self.positions_xy],
            "occluded": list(self.occluded),
        }


@dataclass(frozen=True)
class SceneBundle:
    root: Path
    candidate_id: str
    seed: int
    scene_config: dict[str, Any]
    tracks: tuple[PointTrack, ...]

    @classmethod
    def load(cls, root: str | Path) -> "SceneBundle":
        root = Path(root)
        value = json.loads((root / "tracks.json").read_text(encoding="utf-8"))
        tracks = tuple(PointTrack.from_json(item) for item in value["tracks"])
        if [track.point_id for track in tracks] != list(range(config.NUM_QUERY_POINTS)):
            raise ValueError("point IDs must be continuous and color-order stable")
        frames = sorted((root / "rgb").glob("frame_*.png"))
        if len(frames) != config.NUM_FRAMES:
            raise ValueError("scene bundle does not contain the frozen RGB frame count")
        if len(tracks) != config.NUM_QUERY_POINTS:
            raise ValueError(
                "scene bundle does not contain the frozen query-point count"
            )
        for track in tracks:
            if any(track.occluded[: config.QUERY_FRAMES]):
                raise ValueError(
                    "query points must stay visible throughout the input query frames"
                )
        for frame_index in range(config.NUM_FRAMES):
            centers = [
                tuple(
                    math.floor(value + 0.5) for value in track.positions_xy[frame_index]
                )
                for track in tracks
            ]
            for first_index, first in enumerate(centers):
                for second in centers[first_index + 1 :]:
                    if math.dist(first, second) < config.MIN_MARKER_CENTER_SEPARATION:
                        raise ValueError(
                            "scene bundle contains overlapping identity markers"
                        )
        reappearing = sum(_has_reappearance(track.occluded) for track in tracks)
        if reappearing < config.REQUIRED_REAPPEARING_TRACKS:
            raise ValueError("scene bundle lacks the required cross-occlusion tracks")
        return cls(
            root=root,
            candidate_id=str(value["candidate_id"]),
            seed=int(value["seed"]),
            scene_config=dict(value["scene_config"]),
            tracks=tracks,
        )

    def frame_path(self, frame_index: int) -> Path:
        return self.root / "rgb" / f"frame_{frame_index:05d}.png"


def _has_reappearance(occluded: tuple[bool, ...]) -> bool:
    first_occluded = next(
        (
            index
            for index, value in enumerate(
                occluded[config.QUERY_FRAMES :], config.QUERY_FRAMES
            )
            if value
        ),
        None,
    )
    return first_occluded is not None and any(
        not item for item in occluded[first_occluded + 1 :]
    )

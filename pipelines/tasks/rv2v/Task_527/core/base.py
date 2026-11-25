"""Deterministic Visual WetlandBirds annotation adapter."""

from __future__ import annotations

import ast
import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Annotation:
    video_id: str
    frame: int
    species: str
    x1: float
    y1: float
    x2: float
    y2: float


def parse_box_field(value: str) -> list[tuple[float, float, float, float]]:
    """Parse the official list of `(x1,y1,x2,y2,behavior,instance)` boxes."""
    raw = ast.literal_eval(value.strip())
    if not isinstance(raw, list):
        raise ValueError("official bounding_boxes value must be a list")
    boxes: list[tuple[float, float, float, float]] = []
    for item in raw:
        if not isinstance(item, (tuple, list)) or len(item) < 4:
            raise ValueError("official bounding box tuple is malformed")
        boxes.append(tuple(float(item[i]) for i in range(4)))
    return boxes


def load_annotations(path: str | Path) -> dict[tuple[str, int], list[Annotation]]:
    """Load official frame annotations without inventing tracks or labels."""
    result: dict[tuple[str, int], list[Annotation]] = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            video_id = row["video_name"]
            frame = int(row["frame"])
            for x1, y1, x2, y2 in parse_box_field(row["bounding_boxes"]):
                result.setdefault((video_id, frame), []).append(
                    Annotation(video_id, frame, row["species"], x1, y1, x2, y2)
                )
    return result

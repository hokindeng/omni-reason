"""Task 360 immutable source and candidate records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Event:
    building_id: int
    kind: str
    transition_index: int
    transition_month: str
    center_x: float
    center_y: float
    footprint_area: float

    def metadata_record(self) -> dict[str, Any]:
        return {
            "building_id": self.building_id,
            "kind": self.kind,
            "transition_index": self.transition_index,
            "transition_month": self.transition_month,
            "center": [round(self.center_x, 3), round(self.center_y, 3)],
            "footprint_area_source_pixels": round(self.footprint_area, 3),
        }


@dataclass(frozen=True)
class Candidate:
    index: int
    sample_id: str
    aoi_id: str
    row: int
    col: int
    x0: int
    y0: int
    source_width: int
    source_height: int
    months: tuple[str, ...]
    image_paths: tuple[Path, ...]
    label_paths: tuple[Path, ...]
    udm_paths: tuple[Path | None, ...]
    events: tuple[Event, ...]

    @property
    def construction_count(self) -> int:
        return sum(event.kind == "construction" for event in self.events)

    @property
    def demolition_count(self) -> int:
        return sum(event.kind == "demolition" for event in self.events)

    @property
    def source_key(self) -> str:
        return f"{self.aoi_id}:r{self.row}:c{self.col}"

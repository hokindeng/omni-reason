"""Deterministic SpaceNet 7 source audit and candidate construction."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from rasterio.features import rasterize
from shapely.geometry import shape

from .config import (
    CONFIRMATION_WINDOW,
    GRID_SIZE,
    MAX_EVENTS_PER_TILE,
    MIN_CLEAR_OBSERVATIONS,
    MIN_FOOTPRINT_AREA,
    SOURCE_CROP_SIZE,
    TASK_ID,
    TASK_NAME,
    UDM_BAD_VALUE,
    UDM_OVERLAP_THRESHOLD,
)
from .models import Candidate, Event

_MONTH_RE = re.compile(r"global_monthly_(\d{4}_\d{2})_")


def _month(path: Path) -> str:
    match = _MONTH_RE.search(path.name)
    if match is None:
        raise ValueError(f"cannot parse official month from {path}")
    return match.group(1)


def _load_feature_collection(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("type") != "FeatureCollection" or not isinstance(
        data.get("features"), list
    ):
        raise ValueError(f"invalid GeoJSON FeatureCollection: {path}")
    return data["features"]


def _crop_origin(length: int, grid_index: int) -> int:
    if length < SOURCE_CROP_SIZE:
        raise ValueError(f"source dimension {length} is smaller than crop")
    return round(grid_index * (length - SOURCE_CROP_SIZE) / (GRID_SIZE - 1))


def _tile_index(x: float, y: float, width: int, height: int) -> tuple[int, int]:
    x_centers = [
        _crop_origin(width, index) + SOURCE_CROP_SIZE / 2 for index in range(GRID_SIZE)
    ]
    y_centers = [
        _crop_origin(height, index) + SOURCE_CROP_SIZE / 2 for index in range(GRID_SIZE)
    ]
    col = min(range(GRID_SIZE), key=lambda index: (abs(x - x_centers[index]), index))
    row = min(range(GRID_SIZE), key=lambda index: (abs(y - y_centers[index]), index))
    return row, col


def _bad_overlap_fraction(geometry: dict[str, Any], udm: np.ndarray | None) -> float:
    if udm is None:
        return 0.0
    geom = shape(geometry)
    min_x, min_y, max_x, max_y = geom.bounds
    x0 = max(0, math.floor(min_x))
    y0 = max(0, math.floor(min_y))
    x1 = min(udm.shape[1], math.ceil(max_x) + 1)
    y1 = min(udm.shape[0], math.ceil(max_y) + 1)
    if x0 >= x1 or y0 >= y1:
        return 1.0
    footprint = rasterize(
        [(geometry, 1)],
        out_shape=(y1 - y0, x1 - x0),
        transform=Affine.translation(x0, y0),
        fill=0,
        all_touched=True,
        dtype="uint8",
    )
    selected = footprint.astype(bool)
    count = int(selected.sum())
    if count == 0:
        return 1.0
    bad = udm[y0:y1, x0:x1] == UDM_BAD_VALUE
    return float(np.count_nonzero(bad & selected) / count)


class SpaceNet7Source:
    def __init__(self, dataset_root: str | Path):
        self.root = Path(dataset_root)
        if not self.root.is_dir():
            raise ValueError(f"dataset root does not exist: {self.root}")
        self._candidates: tuple[Candidate, ...] | None = None
        self._audit: dict[str, Any] | None = None

    def _aoi_records(
        self, aoi: Path
    ) -> tuple[
        tuple[Path, ...],
        tuple[Path, ...],
        tuple[Path | None, ...],
        tuple[str, ...],
        int,
        int,
    ]:
        images_by_month = {_month(p): p for p in (aoi / "images").glob("*.tif")}
        labels_by_month = {
            _month(p): p for p in (aoi / "labels_match_pix").glob("*.geojson")
        }
        if not images_by_month or set(images_by_month) != set(labels_by_month):
            raise ValueError(f"image/label month mismatch in {aoi.name}")
        months = tuple(sorted(images_by_month))
        udm_by_month = {_month(p): p for p in (aoi / "UDM_masks").glob("*.tif")}
        unknown = set(udm_by_month) - set(months)
        if unknown:
            raise ValueError(f"UDM month absent from images in {aoi.name}: {unknown}")
        images = tuple(images_by_month[m] for m in months)
        labels = tuple(labels_by_month[m] for m in months)
        udms = tuple(udm_by_month.get(m) for m in months)
        with rasterio.open(images[0]) as dataset:
            width, height = dataset.width, dataset.height
        for path in images[1:]:
            with rasterio.open(path) as dataset:
                if (dataset.width, dataset.height) != (width, height):
                    raise ValueError(f"mixed raster geometry in {aoi.name}")
        return images, labels, udms, months, width, height

    def _events(
        self,
        labels: tuple[Path, ...],
        udm_paths: tuple[Path | None, ...],
        months: tuple[str, ...],
        width: int,
        height: int,
    ) -> tuple[Event, ...]:
        tracks: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
        for frame_index, path in enumerate(labels):
            seen: set[int] = set()
            for feature in _load_feature_collection(path):
                properties = feature.get("properties", {})
                raw_id = properties.get("Id")
                geometry = feature.get("geometry")
                if (
                    isinstance(raw_id, bool)
                    or not isinstance(raw_id, (int, float))
                    or not float(raw_id).is_integer()
                    or geometry is None
                ):
                    raise ValueError(f"invalid matched building feature in {path}")
                building_id = int(raw_id)
                if building_id in seen:
                    raise ValueError(f"duplicate building ID {building_id} in {path}")
                seen.add(building_id)
                tracks[building_id][frame_index] = geometry

        udms: list[np.ndarray | None] = []
        for path in udm_paths:
            if path is None:
                udms.append(None)
            else:
                with rasterio.open(path) as dataset:
                    udms.append(dataset.read(1))

        events: list[Event] = []
        frame_count = len(months)
        for building_id, observations in tracks.items():
            present = set(observations)
            ordered = sorted(present)
            first, last = ordered[0], ordered[-1]

            first_geometry = observations[first]
            first_shape = shape(first_geometry)
            if (
                first > 0
                and first_shape.area >= MIN_FOOTPRINT_AREA
                and not first_shape.is_empty
                and first_shape.is_valid
            ):
                point = first_shape.representative_point()
                if 0 <= point.x < width and 0 <= point.y < height:
                    clear = [
                        _bad_overlap_fraction(first_geometry, udm)
                        < UDM_OVERLAP_THRESHOLD
                        for udm in udms
                    ]
                    clear_before = [i for i in range(first) if clear[i]]
                    clear_after = [i for i in range(first, frame_count) if clear[i]]
                    confirmed = sum(
                        i in present for i in clear_after[:CONFIRMATION_WINDOW]
                    )
                    if (
                        clear[first]
                        and len(clear_before) >= MIN_CLEAR_OBSERVATIONS
                        and confirmed >= MIN_CLEAR_OBSERVATIONS
                    ):
                        events.append(
                            Event(
                                building_id,
                                "construction",
                                first,
                                months[first],
                                point.x,
                                point.y,
                                first_shape.area,
                            )
                        )

            last_geometry = observations[last]
            last_shape = shape(last_geometry)
            if (
                last < frame_count - 1
                and last_shape.area >= MIN_FOOTPRINT_AREA
                and not last_shape.is_empty
                and last_shape.is_valid
            ):
                point = last_shape.representative_point()
                if 0 <= point.x < width and 0 <= point.y < height:
                    clear = [
                        _bad_overlap_fraction(last_geometry, udm)
                        < UDM_OVERLAP_THRESHOLD
                        for udm in udms
                    ]
                    clear_before = [i for i in range(last + 1) if clear[i]]
                    clear_after = [i for i in range(last + 1, frame_count) if clear[i]]
                    confirmed = sum(
                        i in present for i in clear_before[-CONFIRMATION_WINDOW:]
                    )
                    if (
                        clear[last]
                        and len(clear_after) >= MIN_CLEAR_OBSERVATIONS
                        and confirmed >= MIN_CLEAR_OBSERVATIONS
                    ):
                        events.append(
                            Event(
                                building_id,
                                "demolition",
                                last,
                                months[last],
                                point.x,
                                point.y,
                                last_shape.area,
                            )
                        )
        return tuple(
            sorted(events, key=lambda e: (e.transition_index, e.kind, e.building_id))
        )

    def candidates(self) -> tuple[Candidate, ...]:
        if self._candidates is not None:
            return self._candidates
        provisional: list[Candidate] = []
        aoi_rows: list[dict[str, Any]] = []
        for aoi in sorted(path for path in self.root.iterdir() if path.is_dir()):
            images, labels, udms, months, width, height = self._aoi_records(aoi)
            events = self._events(labels, udms, months, width, height)
            by_tile: dict[tuple[int, int], list[Event]] = defaultdict(list)
            for event in events:
                by_tile[
                    _tile_index(event.center_x, event.center_y, width, height)
                ].append(event)
            eligible = 0
            for row in range(GRID_SIZE):
                for col in range(GRID_SIZE):
                    tile_events = tuple(by_tile.get((row, col), ()))
                    if not 1 <= len(tile_events) <= MAX_EVENTS_PER_TILE:
                        continue
                    eligible += 1
                    provisional.append(
                        Candidate(
                            index=-1,
                            sample_id="",
                            aoi_id=aoi.name,
                            row=row,
                            col=col,
                            x0=_crop_origin(width, col),
                            y0=_crop_origin(height, row),
                            source_width=width,
                            source_height=height,
                            months=months,
                            image_paths=images,
                            label_paths=labels,
                            udm_paths=udms,
                            events=tile_events,
                        )
                    )
            aoi_rows.append(
                {
                    "aoi_id": aoi.name,
                    "frame_count": len(months),
                    "udm_month_count": sum(path is not None for path in udms),
                    "construction_count": sum(e.kind == "construction" for e in events),
                    "demolition_count": sum(e.kind == "demolition" for e in events),
                    "eligible_tile_count": eligible,
                }
            )
        candidates = tuple(
            Candidate(
                **{
                    **candidate.__dict__,
                    "index": index,
                    "sample_id": (f"{TASK_ID}_{TASK_NAME}_{index:09d}"),
                }
            )
            for index, candidate in enumerate(provisional)
        )
        if not candidates:
            raise ValueError("no eligible Task 360 candidates")
        frame_hist = Counter(len(c.months) for c in candidates)
        event_hist = Counter(len(c.events) for c in candidates)
        self._audit = {
            "schema_version": "task-360-source-audit/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "aoi_count": len(aoi_rows),
            "candidate_count": len(candidates),
            "all_aoi_have_candidate": all(
                r["eligible_tile_count"] > 0 for r in aoi_rows
            ),
            "monthly_image_count": sum(r["frame_count"] for r in aoi_rows),
            "confirmed_construction_count": sum(
                r["construction_count"] for r in aoi_rows
            ),
            "confirmed_demolition_count": sum(r["demolition_count"] for r in aoi_rows),
            "frame_count_distribution": dict(sorted(frame_hist.items())),
            "event_count_distribution": dict(sorted(event_hist.items())),
            "aoi": aoi_rows,
        }
        self._candidates = candidates
        return candidates

    def audit(self) -> dict[str, Any]:
        if self._audit is None:
            self.candidates()
        assert self._audit is not None
        return self._audit

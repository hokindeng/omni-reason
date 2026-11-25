"""Raster reading and deterministic lifecycle overlay rendering."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.windows import Window
from shapely import affinity
from shapely.geometry import box, shape

from .config import (
    CONSTRUCTION_COLOR,
    DEMOLITION_COLOR,
    OUTLINE_WIDTH,
    OUTPUT_SIZE,
    SOURCE_CROP_SIZE,
    UDM_OVERLAP_THRESHOLD,
)
from .models import Candidate, Event
from .source import _bad_overlap_fraction, _load_feature_collection


def load_frame(candidate: Candidate, frame_index: int) -> Image.Image:
    path = candidate.image_paths[frame_index]
    with rasterio.open(path) as dataset:
        if dataset.count < 3 or dataset.dtypes[0] != "uint8":
            raise ValueError(f"unsupported source raster: {path}")
        array = dataset.read(
            (1, 2, 3),
            window=Window(
                candidate.x0, candidate.y0, SOURCE_CROP_SIZE, SOURCE_CROP_SIZE
            ),
        )
    if array.shape != (3, SOURCE_CROP_SIZE, SOURCE_CROP_SIZE):
        raise ValueError(f"incomplete crop from {path}: {array.shape}")
    rgb = np.moveaxis(array, 0, 2)
    return Image.fromarray(rgb, "RGB").resize(
        (OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.LANCZOS
    )


def _frame_geometries(path: Path) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for feature in _load_feature_collection(path):
        building_id = feature["properties"]["Id"]
        result[int(building_id)] = feature["geometry"]
    return result


def load_geometry_sequence(
    candidate: Candidate,
) -> tuple[dict[int, dict[str, Any]], ...]:
    return tuple(_frame_geometries(path) for path in candidate.label_paths)


def load_udm_sequence(candidate: Candidate) -> tuple[np.ndarray | None, ...]:
    result: list[np.ndarray | None] = []
    for path in candidate.udm_paths:
        if path is None:
            result.append(None)
        else:
            with rasterio.open(path) as dataset:
                result.append(dataset.read(1))
    return tuple(result)


def _polygon_rings(geometry: Any) -> list[list[tuple[float, ...]]]:
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [list(geometry.exterior.coords)]
    if geometry.geom_type == "MultiPolygon":
        return [list(item.exterior.coords) for item in geometry.geoms]
    if geometry.geom_type == "GeometryCollection":
        rings: list[list[tuple[float, ...]]] = []
        for item in geometry.geoms:
            rings.extend(_polygon_rings(item))
        return rings
    return []


def _draw_geometry(
    draw: ImageDraw.ImageDraw,
    geometry: dict[str, Any],
    candidate: Candidate,
    color: tuple[int, int, int],
) -> None:
    source_shape = shape(geometry)
    if source_shape.is_empty or not source_shape.is_valid:
        return
    clipped = source_shape.intersection(
        box(
            candidate.x0,
            candidate.y0,
            candidate.x0 + SOURCE_CROP_SIZE,
            candidate.y0 + SOURCE_CROP_SIZE,
        )
    )
    shifted = affinity.translate(clipped, xoff=-candidate.x0, yoff=-candidate.y0)
    scaled = affinity.scale(
        shifted,
        xfact=OUTPUT_SIZE / SOURCE_CROP_SIZE,
        yfact=OUTPUT_SIZE / SOURCE_CROP_SIZE,
        origin=(0, 0),
    )
    for ring in _polygon_rings(scaled):
        if len(ring) >= 3:
            # SpaceNet pixel polygons are planar, but some official vertices
            # carry an additional zero-valued Z ordinate.
            points = [
                (round(coordinate[0]), round(coordinate[1])) for coordinate in ring
            ]
            draw.line(
                points + [points[0]], fill=color, width=OUTLINE_WIDTH, joint="curve"
            )


def render_target(
    candidate: Candidate,
    frame_index: int,
    input_frame: Image.Image,
    geometries: tuple[dict[int, dict[str, Any]], ...],
    udms: tuple[np.ndarray | None, ...],
) -> Image.Image:
    target = input_frame.copy()
    draw = ImageDraw.Draw(target)
    current = geometries[frame_index]
    events_by_id: dict[int, list[Event]] = defaultdict(list)
    for event in candidate.events:
        events_by_id[event.building_id].append(event)

    for building_id in sorted(events_by_id):
        event_list = events_by_id[building_id]
        construction = next(
            (event for event in event_list if event.kind == "construction"), None
        )
        demolition = next(
            (event for event in event_list if event.kind == "demolition"), None
        )
        if demolition is not None and frame_index > demolition.transition_index:
            last_geometry = geometries[demolition.transition_index].get(building_id)
            if (
                last_geometry is not None
                and _bad_overlap_fraction(last_geometry, udms[frame_index])
                < UDM_OVERLAP_THRESHOLD
            ):
                _draw_geometry(draw, last_geometry, candidate, DEMOLITION_COLOR)
            continue
        if construction is not None and frame_index >= construction.transition_index:
            geometry = current.get(building_id)
            if (
                geometry is not None
                and _bad_overlap_fraction(geometry, udms[frame_index])
                < UDM_OVERLAP_THRESHOLD
            ):
                _draw_geometry(draw, geometry, candidate, CONSTRUCTION_COLOR)
    return target

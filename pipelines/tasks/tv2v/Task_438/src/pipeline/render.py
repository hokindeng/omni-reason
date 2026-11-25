"""Render the collision corridor, projected cuboids, motion paths, and TTC labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import (
    CORRIDOR_FAR_M,
    CORRIDOR_HALF_WIDTH_M,
    CORRIDOR_NEAR_M,
    MAX_RENDER_DISTANCE_M,
    MIN_INTERIOR_LIDAR_POINTS,
    MIN_PROJECTED_HEIGHT_PX,
    MIN_PROJECTED_WIDTH_PX,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PEDESTRIAN_CATEGORIES,
    RENDER_CATEGORIES,
    RISK_COLORS,
)
from .geometry import Camera, SE3, cuboid_vertices, motion_compensate_points
from .risk import ActorRisk


CUBOID_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
FONT = ImageFont.load_default(size=16)
SMALL_FONT = ImageFont.load_default(size=14)


@dataclass(frozen=True)
class RenderFacts:
    rendered_actor_count: int
    risk_counts: dict[str, int]
    minimum_ttc_seconds: float | None


@dataclass(frozen=True)
class ProjectedActor:
    uv: np.ndarray
    positive: np.ndarray
    box_left: float
    box_right: float
    box_top: float
    box_bottom: float
    center_camera_ego: np.ndarray


def _output_uv(uv: np.ndarray, camera: Camera) -> np.ndarray:
    result = uv.copy()
    result[:, 0] *= OUTPUT_WIDTH / camera.width
    result[:, 1] *= OUTPUT_HEIGHT / camera.height
    return result


def _project_ego(points: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    uv, points_camera, _ = camera.project_ego(points)
    return _output_uv(uv, camera), points_camera


def project_renderable_actor(
    row: dict[str, object],
    annotation_pose: SE3,
    camera_pose: SE3,
    camera: Camera,
) -> ProjectedActor | None:
    """Apply the exact frozen render-eligibility and projection rules."""
    if str(row["category"]) not in RENDER_CATEGORIES:
        return None
    if int(row["num_interior_pts"]) < MIN_INTERIOR_LIDAR_POINTS:
        return None
    if float(np.hypot(float(row["tx_m"]), float(row["ty_m"]))) > MAX_RENDER_DISTANCE_M:
        return None
    vertices_camera_ego = motion_compensate_points(
        cuboid_vertices(row), annotation_pose, camera_pose
    )
    uv, vertices_camera = _project_ego(vertices_camera_ego, camera)
    positive = vertices_camera[:, 2] > 0.05
    projected = uv[positive]
    if len(projected) < 4:
        return None
    box_left = float(projected[:, 0].min())
    box_right = float(projected[:, 0].max())
    box_top = float(projected[:, 1].min())
    box_bottom = float(projected[:, 1].max())
    if (
        box_right < 0
        or box_left >= OUTPUT_WIDTH
        or box_bottom < 0
        or box_top >= OUTPUT_HEIGHT
        or box_right - box_left < MIN_PROJECTED_WIDTH_PX
        or box_bottom - box_top < MIN_PROJECTED_HEIGHT_PX
    ):
        return None
    center_annotation_ego = np.asarray(
        [float(row["tx_m"]), float(row["ty_m"]), float(row["tz_m"])],
        dtype=np.float64,
    )
    center_camera_ego = motion_compensate_points(
        center_annotation_ego[None, :], annotation_pose, camera_pose
    )[0]
    return ProjectedActor(
        uv=uv,
        positive=positive,
        box_left=box_left,
        box_right=box_right,
        box_top=box_top,
        box_bottom=box_bottom,
        center_camera_ego=center_camera_ego,
    )


def _draw_corridor(image: Image.Image, camera: Camera) -> None:
    points = np.asarray(
        [
            [CORRIDOR_NEAR_M, CORRIDOR_HALF_WIDTH_M, 0.0],
            [CORRIDOR_FAR_M, CORRIDOR_HALF_WIDTH_M, 0.0],
            [CORRIDOR_FAR_M, -CORRIDOR_HALF_WIDTH_M, 0.0],
            [CORRIDOR_NEAR_M, -CORRIDOR_HALF_WIDTH_M, 0.0],
        ],
        dtype=np.float64,
    )
    uv, points_camera = _project_ego(points, camera)
    if not np.all(points_camera[:, 2] > 0.05):
        return
    polygon = [(float(point[0]), float(point[1])) for point in uv]
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.polygon(polygon, fill=(25, 205, 235, 44), outline=(35, 225, 250, 170), width=3)
    image.alpha_composite(layer)


def _draw_path(
    draw: ImageDraw.ImageDraw,
    center_camera_ego: np.ndarray,
    relative_velocity_camera_ego: np.ndarray,
    ttc: float,
    camera: Camera,
    color: tuple[int, int, int],
) -> None:
    horizon = max(0.25, min(ttc, 6.0))
    times = np.linspace(0.0, horizon, 10)
    points = (
        center_camera_ego[None, :]
        + times[:, None] * relative_velocity_camera_ego[None, :]
    )
    uv, points_camera = _project_ego(points, camera)
    valid = points_camera[:, 2] > 0.05
    segments = [tuple(map(float, point)) for point, keep in zip(uv, valid) if keep]
    if len(segments) >= 2:
        draw.line(segments, fill=(*color, 230), width=4)


def _draw_legend(draw: ImageDraw.ImageDraw) -> None:
    labels = (
        ("HIGH <=2s", "HIGH"),
        ("MED <=4s", "MEDIUM"),
        ("LOW <=6s", "LOW"),
        ("NONE >6s", "NONE"),
    )
    x, y = 10, 10
    draw.rounded_rectangle((x, y, x + 190, y + 82), radius=6, fill=(0, 0, 0, 170))
    draw.text(
        (x + 8, y + 5), "TTC collision risk", font=FONT, fill=(255, 255, 255, 255)
    )
    for index, (label, level) in enumerate(labels):
        column = index % 2
        row = index // 2
        left = x + 8 + column * 91
        top = y + 31 + row * 23
        color = RISK_COLORS[level]
        draw.rectangle((left, top + 3, left + 10, top + 13), fill=(*color, 255))
        draw.text((left + 15, top), label, font=SMALL_FONT, fill=(255, 255, 255, 255))


def render_frame(
    source_image: Image.Image,
    annotation_rows: list[dict[str, object]],
    annotation_pose: SE3,
    camera_pose: SE3,
    camera: Camera,
    risks: dict[tuple[int, str], ActorRisk],
) -> tuple[Image.Image, RenderFacts]:
    image = (
        source_image.convert("RGB")
        .resize((OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.Resampling.LANCZOS)
        .convert("RGBA")
    )
    _draw_corridor(image, camera)
    draw = ImageDraw.Draw(image, "RGBA")
    timestamp_ns = int(annotation_rows[0]["timestamp_ns"]) if annotation_rows else 0
    actors = [
        row for row in annotation_rows if str(row["category"]) in RENDER_CATEGORIES
    ]
    actors.sort(key=lambda row: float(row["tx_m"]), reverse=True)
    risk_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "NONE": 0}
    finite_ttc: list[float] = []
    rendered = 0
    label_slots = {"left": 0, "right": 0}
    visible_actors: list[tuple[dict[str, object], ProjectedActor]] = []
    for row in actors:
        projected_actor = project_renderable_actor(
            row, annotation_pose, camera_pose, camera
        )
        if projected_actor is not None:
            visible_actors.append((row, projected_actor))

    max_slots_per_rail = (len(visible_actors) + 1) // 2
    label_spacing = min(
        22.0,
        (OUTPUT_HEIGHT - 126.0) / max(1, max_slots_per_rail - 1),
    )
    for row, projected_actor in visible_actors:
        track_uuid = str(row["track_uuid"])
        risk = risks[(timestamp_ns, track_uuid)]
        uv = projected_actor.uv
        positive = projected_actor.positive
        box_left = projected_actor.box_left
        box_right = projected_actor.box_right
        box_top = projected_actor.box_top
        level = risk.level
        color = RISK_COLORS[level]
        for first, second in CUBOID_EDGES:
            if positive[first] and positive[second]:
                draw.line(
                    [tuple(map(float, uv[first])), tuple(map(float, uv[second]))],
                    fill=(*color, 245),
                    width=3,
                )

        if risk.ttc_seconds is not None:
            velocity_annotation_ego = np.asarray(
                [*risk.relative_velocity_xy_mps, 0.0], dtype=np.float64
            )
            velocity_camera_ego = (
                camera_pose.rotation.T
                @ annotation_pose.rotation
                @ velocity_annotation_ego
            )
            _draw_path(
                draw,
                projected_actor.center_camera_ego,
                velocity_camera_ego,
                risk.ttc_seconds,
                camera,
                color,
            )
            finite_ttc.append(risk.ttc_seconds)

        actor_type = "P" if str(row["category"]) in PEDESTRIAN_CATEGORIES else "V"
        ttc_text = f"{risk.ttc_seconds:.1f}s" if risk.ttc_seconds is not None else ">6s"
        compact_level = "MED" if level == "MEDIUM" else level
        label = f"{actor_type} TTC {ttc_text} {compact_level}"
        text_box = draw.textbbox((0, 0), label, font=SMALL_FONT, stroke_width=0)
        text_width = text_box[2] - text_box[0]
        anchor_x = float(np.clip((box_left + box_right) / 2.0, 0, OUTPUT_WIDTH - 1))
        anchor_y = float(np.clip(box_top, 0, OUTPUT_HEIGHT - 1))
        preferred_side = "left" if anchor_x < OUTPUT_WIDTH / 2 else "right"
        other_side = "right" if preferred_side == "left" else "left"
        side = (
            preferred_side
            if label_slots[preferred_side] <= label_slots[other_side]
            else other_side
        )
        top = float(104 + label_slots[side] * label_spacing)
        label_slots[side] += 1
        left = 6.0 if side == "left" else float(OUTPUT_WIDTH - text_width - 14)
        connector_x = left + text_width + 8 if side == "left" else left - 4
        draw.line(
            [(connector_x, top + 8), (anchor_x, anchor_y)],
            fill=(*color, 190),
            width=2,
        )
        box = draw.textbbox((left, top), label, font=SMALL_FONT, stroke_width=0)
        padded = (box[0] - 4, box[1] - 2, box[2] + 4, box[3] + 2)
        draw.rounded_rectangle(
            padded, radius=3, fill=(0, 0, 0, 205), outline=(*color, 255), width=2
        )
        draw.text((left, top), label, font=SMALL_FONT, fill=(255, 255, 255, 255))
        risk_counts[level] += 1
        rendered += 1

    _draw_legend(draw)
    return image.convert("RGB"), RenderFacts(
        rendered_actor_count=rendered,
        risk_counts=risk_counts,
        minimum_ttc_seconds=min(finite_ttc) if finite_ttc else None,
    )

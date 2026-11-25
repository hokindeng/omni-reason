"""Deterministic Task_408 scene construction and analytical validation."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable

from . import config
from .models import ObjectState, Scene, ShapeSpec
from .physics import (
    classify_density,
    shape_area,
    shape_bounds,
    solve_cut_for_fraction,
    solve_surface_y,
    submerged_area,
)


class CounterRng:
    """Named SHA-256 draws make scene construction independent of call order."""

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def unit(self, label: str) -> float:
        payload = f"task408-v1|{self.seed}|{label}".encode("ascii")
        integer = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        return integer / float(1 << 64)

    def uniform(self, label: str, low: float, high: float) -> float:
        return low + (high - low) * self.unit(label)

    def integer(self, label: str, low: int, high_inclusive: int) -> int:
        width = high_inclusive - low + 1
        return low + min(width - 1, int(self.unit(label) * width))


def _shape_spec(kind: str, rng: CounterRng) -> ShapeSpec:
    if kind == "rectangle":
        width = float(rng.integer("shape-width", 24, 34))
        height = float(rng.integer("shape-height", 24, 34))
    elif kind == "circle":
        diameter = float(rng.integer("shape-diameter", 25, 33))
        width = height = diameter
    elif kind == "triangle":
        width = float(rng.integer("shape-width", 29, 37))
        height = float(rng.integer("shape-height", 27, 35))
    else:
        raise ValueError(f"unsupported shape: {kind}")
    return ShapeSpec(kind=kind, width=width, height=height)


def _x_positions(object_count: int, rng: CounterRng) -> tuple[float, ...]:
    if object_count == 1:
        return (rng.uniform("single-x", 95.0, 202.0),)
    jitter = rng.uniform("dual-jitter", -7.0, 7.0)
    return (86.0 + jitter, 205.0 + jitter)


def _outcomes(primary: str, object_count: int) -> tuple[str, ...]:
    if object_count == 1:
        return (primary,)
    index = config.OUTCOMES.index(primary)
    return (primary, config.OUTCOMES[(index + 1) % len(config.OUTCOMES)])


def _build_object_drafts(
    *,
    shape: ShapeSpec,
    outcomes: Iterable[str],
    x_positions: Iterable[float],
    scene: Scene | None,
    liquid: config.LiquidSpec,
    difficulty: str,
    rng: CounterRng,
) -> list[dict[str, object]]:
    del scene
    drafts: list[dict[str, object]] = []
    area = shape_area(shape)
    _min_x, min_y, _max_x, max_y = shape_bounds(shape)
    held_center_y = 58.0 - min_y
    contact_center_y = config.INITIAL_SURFACE_Y - max_y
    for index, (outcome, center_x) in enumerate(
        zip(outcomes, x_positions, strict=True)
    ):
        material = config.material_for(outcome, liquid, difficulty)
        ratio = material.density / liquid.density
        observed = classify_density(material.density, liquid.density)
        if observed != outcome:
            raise ValueError("material selection disagrees with requested outcome")
        if (
            outcome != "hover"
            and config.AMBIGUITY_LOW <= ratio <= config.AMBIGUITY_HIGH
        ):
            raise ValueError("non-hover density ratio falls in ambiguity band")
        if outcome == "hover" and ratio != 1.0:
            raise ValueError("hover must use exact density equality")
        if outcome == "float":
            cutoff, error = solve_cut_for_fraction(shape, ratio)
            if error > config.MAX_AREA_FRACTION_ERROR:
                raise ValueError("immersed-area solution exceeds tolerance")
            displaced = area * ratio
            submerged_fraction = ratio
        else:
            cutoff = None
            displaced = area
            submerged_fraction = 1.0
        drafts.append(
            {
                "object_id": chr(ord("A") + index),
                "material": material,
                "outcome": outcome,
                "ratio": ratio,
                "center_x": center_x,
                "held_center_y": held_center_y,
                "contact_center_y": contact_center_y,
                "area": area,
                "cutoff": cutoff,
                "displaced": displaced,
                "submerged_fraction": submerged_fraction,
                "omega": rng.uniform(f"object-{index}-omega", 2.45, 2.85),
                "entry_velocity": (
                    rng.uniform(f"object-{index}-velocity", 155.0, 180.0)
                    if outcome == "float"
                    else 0.0
                ),
                "texture_phase": rng.integer(f"object-{index}-texture", 0, 31),
            }
        )
    return drafts


def construct_scene(candidate_index: int) -> Scene:
    seed = config.candidate_seed(candidate_index)
    stratum = config.candidate_stratum(candidate_index)
    rng = CounterRng(seed)
    object_count = 2 if stratum.difficulty == "dual_contrast" else 1
    shape = _shape_spec(stratum.shape, rng)
    outcomes = _outcomes(stratum.primary_outcome, object_count)
    positions = _x_positions(object_count, rng)
    drafts = _build_object_drafts(
        shape=shape,
        outcomes=outcomes,
        x_positions=positions,
        scene=None,
        liquid=stratum.liquid,
        difficulty=stratum.difficulty,
        rng=rng,
    )
    total_displaced = sum(float(item["displaced"]) for item in drafts)
    final_surface_y = (
        config.INITIAL_SURFACE_Y - total_displaced / config.TANK_INNER_WIDTH
    )

    objects: list[ObjectState] = []
    _min_x, min_y, _max_x, max_y = shape_bounds(shape)
    for item in drafts:
        outcome = str(item["outcome"])
        cutoff = item["cutoff"]
        if outcome == "float":
            assert isinstance(cutoff, float)
            final_center_y = final_surface_y - cutoff
        elif outcome == "hover":
            safe_top = final_surface_y + 16.0
            safe_bottom = config.TANK_BOTTOM - 34.0
            final_center_y = min(
                safe_bottom - max_y,
                max(safe_top - min_y, final_surface_y + 45.0),
            )
        else:
            final_center_y = config.TANK_BOTTOM - max_y
        objects.append(
            ObjectState(
                object_id=str(item["object_id"]),
                material=item["material"],  # type: ignore[arg-type]
                outcome=outcome,
                density_ratio=float(item["ratio"]),
                shape=shape,
                center_x=float(item["center_x"]),
                held_center_y=float(item["held_center_y"]),
                contact_center_y=float(item["contact_center_y"]),
                final_center_y=final_center_y,
                total_area=float(item["area"]),
                final_submerged_area=float(item["displaced"]),
                final_submerged_fraction=float(item["submerged_fraction"]),
                displaced_area=float(item["displaced"]),
                final_waterline_cut_local=(
                    float(cutoff) if isinstance(cutoff, float) else None
                ),
                motion_omega=float(item["omega"]),
                entry_velocity=float(item["entry_velocity"]),
                texture_phase=int(item["texture_phase"]),
            )
        )

    solved_surface, residual = solve_surface_y(
        objects,
        [item.final_center_y for item in objects],
        config.INITIAL_SURFACE_Y,
    )
    if abs(solved_surface - final_surface_y) > 1e-9:
        raise ValueError("direct final level and implicit surface solution disagree")
    scene = Scene(
        candidate_index=candidate_index,
        candidate_id=config.candidate_id(candidate_index),
        seed=seed,
        primary_outcome=stratum.primary_outcome,
        difficulty=stratum.difficulty,
        shape_kind=stratum.shape,
        liquid=stratum.liquid,
        objects=tuple(objects),
        initial_surface_y=config.INITIAL_SURFACE_Y,
        final_surface_y=final_surface_y,
        displaced_area=total_displaced,
        ripple_phase=rng.uniform("ripple-phase", 0.0, 2.0 * math.pi),
        ripple_frequency=rng.uniform("ripple-frequency", 0.075, 0.105),
        surface_volume_residual=residual,
    )
    validate_scene(scene)
    return scene


def validate_scene(scene: Scene) -> None:
    expected = config.candidate_stratum(scene.candidate_index)
    if scene.seed != config.candidate_seed(scene.candidate_index):
        raise ValueError("scene seed drift")
    if (
        scene.primary_outcome != expected.primary_outcome
        or scene.difficulty != expected.difficulty
        or scene.shape_kind != expected.shape
        or scene.liquid != expected.liquid
    ):
        raise ValueError("scene stratum drift")
    expected_count = 2 if scene.difficulty == "dual_contrast" else 1
    if len(scene.objects) != expected_count:
        raise ValueError("object count disagrees with difficulty")
    if scene.objects[0].outcome != scene.primary_outcome:
        raise ValueError("first object must carry the primary result")
    if expected_count == 2:
        expected_second = config.OUTCOMES[
            (config.OUTCOMES.index(scene.primary_outcome) + 1) % len(config.OUTCOMES)
        ]
        if scene.objects[1].outcome != expected_second:
            raise ValueError("dual contrast result pairing drift")
        if scene.objects[0].shape != scene.objects[1].shape:
            raise ValueError("dual objects must have the same shape")
        if scene.objects[0].material == scene.objects[1].material:
            raise ValueError("dual objects must have different materials")
    area_error = 0.0
    for item in scene.objects:
        if (
            classify_density(item.material.density, scene.liquid.density)
            != item.outcome
        ):
            raise ValueError("object outcome disagrees with density")
        if item.outcome == "hover":
            if item.density_ratio != 1.0 or item.final_submerged_fraction != 1.0:
                raise ValueError("hover contract drift")
            if item.final_center_y + min_y_for(item.shape) <= scene.final_surface_y:
                raise ValueError("hover object is not fully submerged")
        elif config.AMBIGUITY_LOW <= item.density_ratio <= config.AMBIGUITY_HIGH:
            raise ValueError("ambiguous non-hover density ratio")
        if item.outcome == "float":
            assert item.final_waterline_cut_local is not None
            fraction = (
                submerged_area(item.shape, item.final_waterline_cut_local)
                / item.total_area
            )
            area_error = max(area_error, abs(fraction - item.density_ratio))
            if (
                abs(
                    scene.final_surface_y
                    - item.final_center_y
                    - item.final_waterline_cut_local
                )
                > 1e-9
            ):
                raise ValueError("floating final pose disagrees with waterline cut")
        elif item.outcome == "sink":
            if (
                abs(
                    item.final_center_y
                    + shape_bounds(item.shape)[3]
                    - config.TANK_BOTTOM
                )
                > 1e-9
            ):
                raise ValueError("sink object does not rest on tank floor")
    if area_error > config.MAX_AREA_FRACTION_ERROR:
        raise ValueError("final submerged fraction exceeds tolerance")
    surface, residual = solve_surface_y(
        scene.objects,
        [item.final_center_y for item in scene.objects],
        scene.initial_surface_y,
    )
    if abs(surface - scene.final_surface_y) > 1e-9:
        raise ValueError("final implicit water level drift")
    if residual > config.MAX_VOLUME_RESIDUAL_PX2:
        raise ValueError("final volume conservation residual exceeds tolerance")
    if scene.surface_volume_residual != residual:
        raise ValueError("stored final residual drift")


def min_y_for(shape: ShapeSpec) -> float:
    return shape_bounds(shape)[1]

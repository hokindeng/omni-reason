"""Immutable records for Task_408 construction, physics, rendering, and metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import TANK_INNER_WIDTH, LiquidSpec, MaterialSpec


def number(value: float) -> float:
    rounded = round(float(value), 9)
    return 0.0 if rounded == 0.0 else rounded


@dataclass(frozen=True)
class ShapeSpec:
    kind: str
    width: float
    height: float

    def as_json(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "width_px": number(self.width),
            "height_px": number(self.height),
        }


@dataclass(frozen=True)
class ObjectState:
    object_id: str
    material: MaterialSpec
    outcome: str
    density_ratio: float
    shape: ShapeSpec
    center_x: float
    held_center_y: float
    contact_center_y: float
    final_center_y: float
    total_area: float
    final_submerged_area: float
    final_submerged_fraction: float
    displaced_area: float
    final_waterline_cut_local: float | None
    motion_omega: float
    entry_velocity: float
    texture_phase: int

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.object_id,
            "material": {
                "key": self.material.key,
                "label": self.material.label,
                "density_kg_m3": self.material.density,
                "texture": self.material.texture,
            },
            "outcome": self.outcome,
            "density_ratio": number(self.density_ratio),
            "shape": self.shape.as_json(),
            "center_x_px": number(self.center_x),
            "held_center_y_px": number(self.held_center_y),
            "contact_center_y_px": number(self.contact_center_y),
            "final_center_y_px": number(self.final_center_y),
            "total_area_px2": number(self.total_area),
            "final_submerged_area_px2": number(self.final_submerged_area),
            "final_submerged_fraction": number(self.final_submerged_fraction),
            "displaced_area_px2": number(self.displaced_area),
            "final_waterline_cut_local_px": (
                number(self.final_waterline_cut_local)
                if self.final_waterline_cut_local is not None
                else None
            ),
            "motion": {
                "model": "closed_form_critical_damping",
                "omega_per_second": number(self.motion_omega),
                "entry_velocity_px_per_second": number(self.entry_velocity),
            },
            "texture_phase": self.texture_phase,
        }


@dataclass(frozen=True)
class Scene:
    candidate_index: int
    candidate_id: str
    seed: int
    primary_outcome: str
    difficulty: str
    shape_kind: str
    liquid: LiquidSpec
    objects: tuple[ObjectState, ...]
    initial_surface_y: float
    final_surface_y: float
    displaced_area: float
    ripple_phase: float
    ripple_frequency: float
    surface_volume_residual: float

    def optional_json(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "candidate_index": self.candidate_index,
            "stratum": {
                "primary_outcome": self.primary_outcome,
                "difficulty": self.difficulty,
                "shape": self.shape_kind,
                "liquid": self.liquid.key,
                "object_count": len(self.objects),
            },
            "coordinate_system": {
                "units": "output_pixels_and_unit_depth",
                "origin": "top_left",
                "x_axis": "right",
                "y_axis": "down",
            },
            "liquid": {
                "key": self.liquid.key,
                "label": self.liquid.label,
                "density_kg_m3": self.liquid.density,
                "initial_surface_y_px": number(self.initial_surface_y),
                "final_surface_y_px": number(self.final_surface_y),
                "level_rise_px": number(self.initial_surface_y - self.final_surface_y),
                "tank_inner_width_px": number(TANK_INNER_WIDTH),
                "total_displaced_area_px2": number(self.displaced_area),
                "final_volume_residual_px2": number(self.surface_volume_residual),
            },
            "objects": [item.as_json() for item in self.objects],
            "solver": {
                "immersed_area_root": "fixed_bisection",
                "immersed_area_iterations": 64,
                "surface_root": "fixed_bisection",
                "surface_root_iterations": 64,
                "ambiguity_exclusion_inclusive": [0.98, 1.02],
                "hover_ratio": 1.0,
            },
            "ripples": {
                "model": "deterministic_decaying_sine_superposition",
                "phase_radians": number(self.ripple_phase),
                "frequency": number(self.ripple_frequency),
                "final_static_amplitude_px": 0.0,
            },
        }

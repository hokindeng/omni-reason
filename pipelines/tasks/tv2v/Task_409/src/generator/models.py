"""Immutable analytical records for Task_409."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def number(value: float) -> float:
    rounded = round(float(value), 9)
    return 0.0 if rounded == 0.0 else rounded


@dataclass(frozen=True)
class BranchGeometry:
    branch_index: int
    shape: str
    center_x: float
    rim_height: float
    width_coefficients: tuple[float, float, float]
    curve_amplitude: float
    curve_phase: float

    def as_json(self) -> dict[str, Any]:
        return {
            "branch_index": self.branch_index,
            "shape": self.shape,
            "center_x": number(self.center_x),
            "rim_height": number(self.rim_height),
            "width_coefficients": [number(value) for value in self.width_coefficients],
            "curve_amplitude": number(self.curve_amplitude),
            "curve_phase": number(self.curve_phase),
        }


@dataclass(frozen=True)
class FrameState:
    frame_index: int
    time_seconds: float
    pipe_x: float
    pouring: bool
    injected_volume: float
    retained_volume: float
    spilled_volume: float
    equilibrium_height: float
    branch_volumes: tuple[float, ...]
    branch_heights: tuple[float, ...]
    spill_active: bool

    def as_json(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "time_seconds": number(self.time_seconds),
            "pipe_x": number(self.pipe_x),
            "pouring": self.pouring,
            "injected_volume": number(self.injected_volume),
            "retained_volume": number(self.retained_volume),
            "spilled_volume": number(self.spilled_volume),
            "equilibrium_height": number(self.equilibrium_height),
            "branch_volumes": [number(value) for value in self.branch_volumes],
            "branch_heights": [number(value) for value in self.branch_heights],
            "spill_active": self.spill_active,
        }


@dataclass(frozen=True)
class RateWitness:
    narrow_branch_index: int
    wide_branch_index: int
    analysis_height: float
    narrow_width: float
    wide_width: float
    inverse_area_response_ratio: float
    narrow_peak_rise_per_second: float
    wide_peak_rise_per_second: float

    def as_json(self) -> dict[str, Any]:
        return {
            "narrow_branch_index": self.narrow_branch_index,
            "wide_branch_index": self.wide_branch_index,
            "analysis_height": number(self.analysis_height),
            "narrow_width": number(self.narrow_width),
            "wide_width": number(self.wide_width),
            "inverse_area_response_ratio": number(self.inverse_area_response_ratio),
            "narrow_peak_rise_per_second": number(self.narrow_peak_rise_per_second),
            "wide_peak_rise_per_second": number(self.wide_peak_rise_per_second),
        }


@dataclass(frozen=True)
class Scenario:
    candidate_index: int
    candidate_id: str
    seed: int
    branch_count: int
    difficulty: str
    outcome: str
    branches: tuple[BranchGeometry, ...]
    pour_branch_index: int
    spill_branch_index: int | None
    pipe_start_x: float
    pour_start_frame: int
    pour_stop_frame: int
    flow_rate: float
    planned_injected_volume: float
    initial_common_height: float
    initial_branch_volumes: tuple[float, ...]
    initial_branch_heights: tuple[float, ...]
    capacity_height: float
    capacity_volume: float
    analytic_final_height: float
    final_retained_volume: float
    analytic_overflow_time_seconds: float | None
    analytic_overflow_frame: int | None
    trajectory: tuple[FrameState, ...]
    rate_witness: RateWitness

    def geometry_json(self) -> list[dict[str, Any]]:
        return [branch.as_json() for branch in self.branches]

    def optional_json(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "candidate_index": self.candidate_index,
            "difficulty": {
                "branch_count": self.branch_count,
                "tier": self.difficulty,
                "outcome": self.outcome,
            },
            "coordinate_system": {
                "units": "output_pixels_and_pixel_squared_volume",
                "origin": "top_left",
                "x_axis": "right",
                "height_axis": "up_from_branch_floor",
            },
            "branch_geometry": self.geometry_json(),
            "initial_state": {
                "common_height_equivalent": number(self.initial_common_height),
                "branch_volumes": [number(value) for value in self.initial_branch_volumes],
                "branch_heights": [number(value) for value in self.initial_branch_heights],
            },
            "pour_schedule": {
                "pour_branch_index": self.pour_branch_index,
                "pipe_start_x": number(self.pipe_start_x),
                "pour_start_frame": self.pour_start_frame,
                "pour_stop_frame": self.pour_stop_frame,
                "flow_rate_volume_per_second": number(self.flow_rate),
                "planned_injected_volume": number(self.planned_injected_volume),
            },
            "analytic_solution": {
                "root_iterations": 64,
                "relaxation_tau_seconds": 1.15,
                "capacity_height": number(self.capacity_height),
                "capacity_volume": number(self.capacity_volume),
                "final_retained_volume": number(self.final_retained_volume),
                "final_common_height": number(self.analytic_final_height),
                "overflow_branch_index": self.spill_branch_index,
                "overflow_time_seconds": (
                    number(self.analytic_overflow_time_seconds)
                    if self.analytic_overflow_time_seconds is not None
                    else None
                ),
                "overflow_frame": self.analytic_overflow_frame,
            },
            "rate_witness": self.rate_witness.as_json(),
            "trajectory": [state.as_json() for state in self.trajectory],
        }

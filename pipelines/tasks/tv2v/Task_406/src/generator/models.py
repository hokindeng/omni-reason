"""Internal analytical state models for Task_406."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CandidatePlan


@dataclass
class Fragment:
    """One final atomic region of the original sheet."""

    path: str
    original_polygon: np.ndarray
    transforms: list[np.ndarray]
    orientations: list[int]
    orders: list[int]


@dataclass(frozen=True)
class FoldRecord:
    fold_index: int
    kind: str
    mode: str
    moving_sign: int
    normal: np.ndarray
    offset: float
    crease_segment: np.ndarray
    reflection_matrix: np.ndarray
    pre_footprint: np.ndarray
    post_footprint: np.ndarray
    pre_visible_area: float
    post_visible_area: float


@dataclass(frozen=True)
class PunchRecord:
    punch_index: int
    folded_xy: np.ndarray
    total_layer_count: int
    penetrated_layer_count: int
    penetration_mode: str
    penetrated_layer_paths_top_to_bottom: tuple[str, ...]


@dataclass(frozen=True)
class FlatHole:
    punch_index: int
    layer_path: str
    layer_rank_top: int
    original_xy: np.ndarray
    folded_xy: np.ndarray


@dataclass(frozen=True)
class Scene:
    plan: CandidatePlan
    fragments: tuple[Fragment, ...]
    folds: tuple[FoldRecord, ...]
    punches: tuple[PunchRecord, ...]
    flat_holes: tuple[FlatHole, ...]
    folded_footprint: np.ndarray
    expected_max_layer_count: int

    @property
    def final_stage(self) -> int:
        return self.plan.fold_count

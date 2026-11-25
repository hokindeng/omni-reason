from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from .config import (
    MIN_INPUT_SECONDS,
    MIN_TARGET_SECONDS,
    ROTATION_THRESHOLD_RADIANS,
    SUSTAINED_MOTION_SAMPLES,
    TRANSLATION_THRESHOLD_METERS,
)
from .models import MediaProbe, Split


def _first_sustained(mask: np.ndarray, run: int = SUSTAINED_MOTION_SAMPLES) -> int | None:
    if mask.ndim != 1 or len(mask) < run:
        return None
    hits = np.convolve(mask.astype(np.int8), np.ones(run, dtype=np.int8), mode="valid")
    indices = np.flatnonzero(hits == run)
    return int(indices[0]) if len(indices) else None


def detect_motion_onset(trajectory_path: Path) -> tuple[int, int]:
    with h5py.File(trajectory_path, "r") as handle:
        state = np.asarray(handle["observation/robot_state/cartesian_position"], dtype=float)
        velocity = np.asarray(handle["action/cartesian_velocity"], dtype=float)
        enabled = np.asarray(handle["observation/controller_info/movement_enabled"], dtype=bool)
        skipped = np.asarray(handle["observation/timestamp/skip_action"], dtype=bool)
    if state.ndim != 2 or state.shape[1] != 6 or velocity.shape != state.shape:
        raise ValueError("unsupported_cartesian_trajectory_shape")
    if len(state) < 10 or enabled.shape != (len(state),) or skipped.shape != (len(state),):
        raise ValueError("invalid_trajectory_control_alignment")

    baseline_count = min(30, len(state))
    baseline = np.median(state[:baseline_count], axis=0)
    displacement = (
        np.linalg.norm(state[:, :3] - baseline[:3], axis=1) >= TRANSLATION_THRESHOLD_METERS
    ) | (
        np.linalg.norm(state[:, 3:] - baseline[3:], axis=1) >= ROTATION_THRESHOLD_RADIANS
    )
    moving = (
        np.linalg.norm(velocity[:, :3], axis=1) >= 0.005
    ) | (
        np.linalg.norm(velocity[:, 3:], axis=1) >= 0.02
    )
    actionable = enabled & ~skipped & (displacement | moving)
    onset = _first_sustained(actionable)
    if onset is None:
        raise ValueError("no_sustained_motion_onset")
    return len(state), onset


def derive_split(trajectory_length: int, onset_index: int, probe: MediaProbe) -> Split:
    if trajectory_length <= 0 or not 0 <= onset_index < trajectory_length:
        raise ValueError("invalid_motion_landmark")
    split_frame = int(np.ceil(MIN_INPUT_SECONDS * probe.fps))
    minimum_target = int(np.ceil(MIN_TARGET_SECONDS * probe.fps))
    target_frames = probe.num_frames - split_frame
    if target_frames < minimum_target:
        raise ValueError("insufficient_completion_future")
    return Split(
        trajectory_length=trajectory_length,
        motion_onset_index=onset_index,
        split_frame=split_frame,
        input_frames=split_frame,
        target_frames=target_frames,
    )

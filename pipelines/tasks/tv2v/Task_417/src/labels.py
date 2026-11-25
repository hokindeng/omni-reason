"""Deterministic per-frame gripper amplitude values."""

from __future__ import annotations

from . import config


def normalize_opening(distance: float) -> float:
    span = config.AMPLITUDE_DISTANCE_MAX - config.AMPLITUDE_DISTANCE_MIN
    value = (distance - config.AMPLITUDE_DISTANCE_MIN) / span
    return min(1.0, max(0.0, value))


def build_amplitudes(distances: list[float]) -> list[dict[str, float]]:
    return [
        {
            "amplitude": normalize_opening(distance),
            "distance": distance,
        }
        for distance in distances
    ]

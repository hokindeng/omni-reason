"""Native source cadence validation for Task 279 continuation windows."""

from __future__ import annotations

from typing import Any


ORDERED_VIEWS = ("camera_front", "camera_left", "camera_right")


class SourceCadenceError(ValueError):
    """A source view is unusable for one planned continuation window."""

    def __init__(self, finding: dict[str, float | int | str]) -> None:
        self.finding = finding
        super().__init__(
            "source view cadence is unusable: "
            f"{finding['window']}/{finding['view']}"
        )


def audit_native_source_cadence(
    handle: Any,
    raw_indices: tuple[int, ...],
    *,
    source_fps: float,
    window: str,
) -> dict[str, dict[str, float | int]]:
    """Audit native-rate camera holds without mistaking them for freezes."""

    if len(raw_indices) < 2 or source_fps <= 0:
        raise ValueError("native cadence audit requires a valid frame timeline")
    result: dict[str, dict[str, float | int]] = {}
    for view in ORDERED_VIEWS:
        stream = handle[f"camera_observations/color_images/{view}"]
        previous: bytes | None = None
        changes = 0
        current_run = 0
        maximum_run = 0
        for raw_index in raw_indices:
            payload = bytes(stream[raw_index])
            if previous is None or payload != previous:
                changes += int(previous is not None)
                current_run = 1
            else:
                current_run += 1
            maximum_run = max(maximum_run, current_run)
            previous = payload
        duration = len(raw_indices) / source_fps
        update_hz = changes / duration
        maximum_hold_seconds = maximum_run / source_fps
        finding = {
            "raw_frame_count": len(raw_indices),
            "payload_change_count": changes,
            "effective_update_hz": round(update_hz, 6),
            "maximum_identical_run_frames": maximum_run,
            "maximum_hold_seconds": round(maximum_hold_seconds, 6),
        }
        if changes == 0 or update_hz < 10.0 or maximum_hold_seconds > 0.15:
            raise SourceCadenceError({"window": window, "view": view, **finding})
        result[view] = finding
    return result

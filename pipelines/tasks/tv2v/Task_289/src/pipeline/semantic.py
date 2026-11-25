"""Deterministic semantic-window planning for canonical Task_289 samples."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import Any

from .annotations import build_state_runs


@dataclass(frozen=True)
class SemanticWindowConfig:
    """Frame-domain parameters for the non-overlapping semantic core plan."""

    target_frames: int
    min_frames: int
    max_frames: int
    neutral_min_frames: int
    boundary_context_frames: int

    def validate(self) -> None:
        values = asdict(self)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values.values()):
            raise ValueError("semantic-window parameters must be integer frame counts")
        if any(value < 0 for value in values.values()):
            raise ValueError("semantic-window parameters cannot be negative")
        if self.min_frames <= 0:
            raise ValueError("min_frames must be positive")
        if not self.min_frames <= self.target_frames <= self.max_frames:
            raise ValueError("require min_frames <= target_frames <= max_frames")
        if self.neutral_min_frames <= 0:
            raise ValueError("neutral_min_frames must be positive")

    def to_dict(self) -> dict[str, int]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class FixedSemanticWindowConfig:
    """Exact source/output sampling contract around each semantic core."""

    core_target_frames: int
    core_min_frames: int
    core_max_frames: int
    neutral_min_frames: int
    boundary_context_frames: int
    source_window_frames: int
    source_frame_step: int
    output_frames: int

    def validate(self) -> None:
        values = asdict(self)
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in values.values()
        ):
            raise ValueError("fixed semantic-window parameters must be integers")
        if any(value <= 0 for value in values.values()):
            raise ValueError("fixed semantic-window parameters must be positive")
        if not self.core_min_frames <= self.core_target_frames <= self.core_max_frames:
            raise ValueError("require core_min <= core_target <= core_max")
        if self.source_window_frames != self.source_frame_step * self.output_frames:
            raise ValueError("source window must map exactly to the output frame count")
        if (
            self.core_max_frames + 2 * self.boundary_context_frames
            > self.source_window_frames
        ):
            raise ValueError("fixed source window cannot retain both boundary contexts")

    def to_dict(self) -> dict[str, int]:
        self.validate()
        return asdict(self)


def build_semantic_state_runs(
    fine_segments: list[dict[str, Any]],
    mistake_segments: list[dict[str, Any]],
    total_frames: int,
) -> list[dict[str, Any]]:
    """Add hidden source provenance without changing the canonical run builder."""

    runs = build_state_runs(fine_segments, mistake_segments, total_frames)
    result: list[dict[str, Any]] = []
    for source in runs:
        start = int(source["start_frame"])
        active_source = [
            segment
            for segment in mistake_segments
            if int(segment["output_start_frame_60"]) <= start
            < int(segment["output_end_frame_60_exclusive"])
        ]
        run = dict(source)
        run["active_source_rows"] = [
            int(segment["source_row"]) for segment in active_source
        ]
        run["active_source_labels"] = [
            str(segment["label"]) for segment in active_source
        ]
        result.append(run)
    return result


def visible_state_key(run: dict[str, Any]) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    return (
        tuple(str(value) for value in run.get("action_labels", [])),
        str(run.get("status")),
        tuple(str(value) for value in run.get("error_types", [])),
    )


def validate_state_runs(state_runs: list[dict[str, Any]], total_frames: int) -> None:
    if total_frames <= 0 or not state_runs:
        raise ValueError("semantic planning requires nonempty positive-duration state runs")
    if int(state_runs[0]["start_frame"]) != 0:
        raise ValueError("state runs do not begin at frame zero")
    if int(state_runs[-1]["end_frame_exclusive"]) != total_frames:
        raise ValueError("state runs do not end at total_frames")
    for index, run in enumerate(state_runs):
        start = int(run["start_frame"])
        end = int(run["end_frame_exclusive"])
        if not 0 <= start < end <= total_frames:
            raise ValueError("state run lies outside the source clip")
        if run.get("status") not in {"none", "ok", "mistake"}:
            raise ValueError("state run has an unknown display status")
        if index and int(state_runs[index - 1]["end_frame_exclusive"]) != start:
            raise ValueError("state runs are not contiguous")


def coalesce_visible_runs(state_runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge only adjacent runs whose model-visible status panel is identical."""

    if not state_runs:
        return []
    result: list[dict[str, Any]] = []
    for source in state_runs:
        run = {
            "start_frame": int(source["start_frame"]),
            "end_frame_exclusive": int(source["end_frame_exclusive"]),
            "action_labels": list(source.get("action_labels", [])),
            "status": str(source["status"]),
            "error_types": list(source.get("error_types", [])),
        }
        if (
            result
            and result[-1]["end_frame_exclusive"] == run["start_frame"]
            and visible_state_key(result[-1]) == visible_state_key(run)
        ):
            result[-1]["end_frame_exclusive"] = run["end_frame_exclusive"]
        else:
            result.append(run)
    return result


def slice_state_runs(
    state_runs: list[dict[str, Any]], start_frame: int, end_frame_exclusive: int
) -> list[dict[str, Any]]:
    """Clip display runs to a source window and rebase them to local frame zero."""

    if not 0 <= start_frame < end_frame_exclusive:
        raise ValueError("invalid semantic source window")
    result: list[dict[str, Any]] = []
    for run in state_runs:
        left = max(start_frame, int(run["start_frame"]))
        right = min(end_frame_exclusive, int(run["end_frame_exclusive"]))
        if left >= right:
            continue
        item = {
            "start_frame": left - start_frame,
            "end_frame_exclusive": right - start_frame,
            "action_labels": list(run.get("action_labels", [])),
            "status": str(run["status"]),
            "error_types": list(run.get("error_types", [])),
        }
        # These fields are hidden from the rendered status bar but retained in
        # noncanonical preview metadata so reviewers can audit why a gray span
        # was or was not eligible as a neutral cut point.
        for key in ("active_source_rows", "active_source_labels"):
            if key in run:
                item[key] = list(run[key])
        result.append(item)
    expected = end_frame_exclusive - start_frame
    if (
        not result
        or result[0]["start_frame"] != 0
        or result[-1]["end_frame_exclusive"] != expected
        or any(
            left["end_frame_exclusive"] != right["start_frame"]
            for left, right in pairwise(result)
        )
    ):
        raise ValueError("sliced state runs do not cover the semantic window")
    return result


def slice_annotation_segments(
    segments: list[dict[str, Any]], start_frame: int, end_frame_exclusive: int
) -> list[dict[str, Any]]:
    """Retain source coordinates and add exact window-local clipped coordinates."""

    result: list[dict[str, Any]] = []
    for source in segments:
        source_start = int(source["output_start_frame_60"])
        source_end = int(source["output_end_frame_60_exclusive"])
        left = max(start_frame, source_start)
        right = min(end_frame_exclusive, source_end)
        if left >= right:
            continue
        item = dict(source)
        item["window_start_frame"] = left - start_frame
        item["window_end_frame_exclusive"] = right - start_frame
        item["clipped_at_window_start"] = source_start < start_frame
        item["clipped_at_window_end"] = source_end > end_frame_exclusive
        result.append(item)
    return result


def _stable_neutral_cut_positions(
    state_runs: list[dict[str, Any]],
    *,
    total_frames: int,
    neutral_min_frames: int,
) -> set[int]:
    positions: set[int] = set()
    for run in state_runs:
        start = int(run["start_frame"])
        end = int(run["end_frame_exclusive"])
        if start <= 0 or end >= total_frames:
            continue
        if run.get("status") != "none" or run.get("action_labels"):
            continue
        # A released mistake or correction interval is not a safe neutral gap,
        # even if no fine-action label makes the rendered panel look gray.
        active_source_labels = set(run.get("active_source_labels", []))
        if active_source_labels & {"mistake", "correction"}:
            continue
        if end - start < neutral_min_frames:
            continue
        positions.add((start + end) // 2)
    return positions


def _choose_nearest(positions: set[int], target: int, lower: int, upper: int) -> int | None:
    eligible = [position for position in positions if lower <= position <= upper]
    if not eligible:
        return None
    return min(eligible, key=lambda position: (abs(position - target), position))


def _window_facts(local_runs: list[dict[str, Any]]) -> dict[str, Any]:
    frame_counts: Counter[str] = Counter()
    source_label_frame_counts: Counter[str] = Counter()
    correction_gray_frames = 0
    safe_neutral_frames = 0
    error_types: list[str] = []
    action_labels: list[str] = []
    for run in local_runs:
        duration = int(run["end_frame_exclusive"]) - int(run["start_frame"])
        status = str(run["status"])
        frame_counts[status] += duration
        source_labels = {
            str(value) for value in run.get("active_source_labels", [])
        }
        for label in source_labels:
            source_label_frame_counts[label] += duration
        if status == "none" and "correction" in source_labels:
            correction_gray_frames += duration
        if (
            status == "none"
            and not run.get("action_labels")
            and not source_labels.intersection({"mistake", "correction"})
        ):
            safe_neutral_frames += duration
        for value in run.get("error_types", []):
            if value not in error_types:
                error_types.append(str(value))
        for value in run.get("action_labels", []):
            if value not in action_labels:
                action_labels.append(str(value))
    visible_runs = coalesce_visible_runs(local_runs)
    return {
        "source_run_count": len(local_runs),
        "visible_run_count": len(visible_runs),
        "visible_transition_count": max(0, len(visible_runs) - 1),
        "status_frame_counts": dict(sorted(frame_counts.items())),
        "source_label_frame_counts": dict(sorted(source_label_frame_counts.items())),
        "contains_mistake": frame_counts["mistake"] > 0,
        "contains_neutral": frame_counts["none"] > 0,
        "correction_gray_frames": correction_gray_frames,
        "safe_neutral_frames": safe_neutral_frames,
        "error_types": error_types,
        "action_labels": action_labels,
    }


def plan_semantic_windows(
    state_runs: list[dict[str, Any]],
    *,
    total_frames: int,
    config: SemanticWindowConfig,
) -> list[dict[str, Any]]:
    """Pack source runs into bounded windows with neutral-gap-preferred cuts.

    Base windows form a complete non-overlapping partition.  A fallback cut at
    an exact source boundary receives symmetric context overlap so the visible
    transition is not stranded at the edge of both clips.  A forced length cut
    is surfaced explicitly for later exclusion/owner review.
    """

    config.validate()
    validate_state_runs(state_runs, total_frames)
    stable_neutral = _stable_neutral_cut_positions(
        state_runs,
        total_frames=total_frames,
        neutral_min_frames=config.neutral_min_frames,
    )
    source_boundaries = {
        int(run["end_frame_exclusive"])
        for run in state_runs[:-1]
        if 0 < int(run["end_frame_exclusive"]) < total_frames
    }
    cuts: list[dict[str, Any]] = [{"frame": 0, "reason": "process-start"}]
    cursor = 0
    while cursor < total_frames:
        remaining = total_frames - cursor
        if remaining <= config.max_frames:
            cuts.append({"frame": total_frames, "reason": "process-end"})
            break
        lower = cursor + config.min_frames
        # Do not strand a final fragment shorter than min_frames.
        upper = min(cursor + config.max_frames, total_frames - config.min_frames)
        if upper < lower:
            raise ValueError("cannot satisfy semantic minimum/maximum window lengths")
        target = cursor + config.target_frames
        position = _choose_nearest(stable_neutral, target, lower, upper)
        if position is not None:
            reason = "stable-neutral-midpoint"
        else:
            position = _choose_nearest(source_boundaries, target, lower, upper)
            if position is not None:
                reason = "state-boundary-fallback"
            else:
                position = min(max(target, lower), upper)
                reason = "forced-length-fallback"
        if position <= cursor:
            raise ValueError("semantic planner failed to advance")
        cuts.append({"frame": position, "reason": reason})
        cursor = position

    overlap_reasons = {"state-boundary-fallback", "forced-length-fallback"}
    windows: list[dict[str, Any]] = []
    for index, (left_cut, right_cut) in enumerate(pairwise(cuts)):
        base_start = int(left_cut["frame"])
        base_end = int(right_cut["frame"])
        source_start = base_start
        source_end = base_end
        if left_cut["reason"] in overlap_reasons:
            source_start = max(0, source_start - config.boundary_context_frames)
        if right_cut["reason"] in overlap_reasons:
            source_end = min(total_frames, source_end + config.boundary_context_frames)
        local_runs = slice_state_runs(state_runs, source_start, source_end)
        windows.append(
            {
                "window_index": index,
                "base_start_frame": base_start,
                "base_end_frame_exclusive": base_end,
                "base_num_frames": base_end - base_start,
                "source_start_frame": source_start,
                "source_end_frame_exclusive": source_end,
                "num_frames": source_end - source_start,
                "left_boundary_reason": str(left_cut["reason"]),
                "right_boundary_reason": str(right_cut["reason"]),
                "left_context_overlap_frames": base_start - source_start,
                "right_context_overlap_frames": source_end - base_end,
                "requires_confirmation": "forced-length-fallback"
                in {left_cut["reason"], right_cut["reason"]},
                "facts": _window_facts(local_runs),
                "state_runs": local_runs,
            }
        )
    if not windows or windows[0]["base_start_frame"] != 0:
        raise ValueError("semantic plan does not begin at source frame zero")
    if windows[-1]["base_end_frame_exclusive"] != total_frames:
        raise ValueError("semantic plan does not end at the source boundary")
    if any(
        left["base_end_frame_exclusive"] != right["base_start_frame"]
        for left, right in pairwise(windows)
    ):
        raise ValueError("semantic base windows do not form a complete partition")
    return windows


def _fit_fixed_source_window(
    *,
    base_start: int,
    base_end: int,
    total_frames: int,
    config: FixedSemanticWindowConfig,
) -> tuple[int, int]:
    """Expand one semantic core to the exact sampled source-window length."""

    core_frames = base_end - base_start
    if not 0 <= base_start < base_end <= total_frames:
        raise ValueError("semantic core lies outside its source process")
    if core_frames > config.core_max_frames:
        raise ValueError("semantic core exceeds the frozen maximum")
    if total_frames < config.source_window_frames:
        raise ValueError("source process is shorter than one canonical window")

    minimum_left = config.boundary_context_frames if base_start > 0 else 0
    minimum_right = config.boundary_context_frames if base_end < total_frames else 0
    remaining = config.source_window_frames - core_frames - minimum_left - minimum_right
    if remaining < 0:
        raise ValueError("semantic core cannot fit with required boundary context")

    # Split surplus context symmetrically. At a process edge, clamp and shift
    # all unavailable context to the other side without padding or repetition.
    left = minimum_left + remaining // 2
    start = base_start - left
    end = start + config.source_window_frames
    if start < 0:
        start = 0
        end = config.source_window_frames
    if end > total_frames:
        end = total_frames
        start = end - config.source_window_frames
    if not start <= base_start < base_end <= end:
        raise ValueError("fixed source window does not contain its semantic core")
    if base_start > 0 and base_start - start < config.boundary_context_frames:
        raise ValueError("fixed source window lost left boundary context")
    if base_end < total_frames and end - base_end < config.boundary_context_frames:
        raise ValueError("fixed source window lost right boundary context")
    return start, end


def sample_state_runs(
    state_runs: list[dict[str, Any]],
    *,
    source_start_frame: int,
    source_frame_step: int,
    output_frames: int,
) -> list[dict[str, Any]]:
    """Evaluate official state on every retained source frame and coalesce it."""

    if source_start_frame < 0 or source_frame_step <= 0 or output_frames <= 0:
        raise ValueError("invalid sampled-state mapping")
    sampled: list[dict[str, Any]] = []
    run_index = 0
    for output_index in range(output_frames):
        source_frame = source_start_frame + output_index * source_frame_step
        while source_frame >= int(state_runs[run_index]["end_frame_exclusive"]):
            run_index += 1
            if run_index >= len(state_runs):
                raise ValueError("sampled source frame lies after the state inventory")
        source = state_runs[run_index]
        if not int(source["start_frame"]) <= source_frame < int(
            source["end_frame_exclusive"]
        ):
            raise ValueError("sampled source frame lies in a state-run gap")
        state = {
            "start_frame": output_index,
            "end_frame_exclusive": output_index + 1,
            "action_labels": list(source.get("action_labels", [])),
            "status": str(source["status"]),
            "error_types": list(source.get("error_types", [])),
        }
        for key in ("active_source_rows", "active_source_labels"):
            if key in source:
                state[key] = list(source[key])
        comparable_keys = (
            "action_labels",
            "status",
            "error_types",
            "active_source_rows",
            "active_source_labels",
        )
        if sampled and all(sampled[-1].get(key) == state.get(key) for key in comparable_keys):
            sampled[-1]["end_frame_exclusive"] = output_index + 1
        else:
            sampled.append(state)
    if (
        not sampled
        or sampled[0]["start_frame"] != 0
        or sampled[-1]["end_frame_exclusive"] != output_frames
        or any(
            left["end_frame_exclusive"] != right["start_frame"]
            for left, right in pairwise(sampled)
        )
    ):
        raise ValueError("sampled state runs do not cover the output timeline")
    return sampled


def sampled_annotation_segments(
    segments: list[dict[str, Any]],
    *,
    source_start_frame: int,
    source_end_frame_exclusive: int,
    source_frame_step: int,
    output_frames: int,
) -> list[dict[str, Any]]:
    """Clip annotations to one window and bind their retained output frames."""

    clipped = slice_annotation_segments(
        segments, source_start_frame, source_end_frame_exclusive
    )
    for item in clipped:
        source_start = max(
            source_start_frame, int(item["output_start_frame_60"])
        )
        source_end = min(
            source_end_frame_exclusive,
            int(item["output_end_frame_60_exclusive"]),
        )
        relative_start = source_start - source_start_frame
        relative_end = source_end - source_start_frame
        first = (relative_start + source_frame_step - 1) // source_frame_step
        last = (relative_end + source_frame_step - 1) // source_frame_step
        first = min(max(first, 0), output_frames)
        last = min(max(last, 0), output_frames)
        if first < last:
            item["sampled_output_start_frame"] = first
            item["sampled_output_end_frame_exclusive"] = last
            item["sampled_output_frame_count"] = last - first
        else:
            item["sampled_output_start_frame"] = None
            item["sampled_output_end_frame_exclusive"] = None
            item["sampled_output_frame_count"] = 0
    return clipped


def plan_fixed_semantic_windows(
    state_runs: list[dict[str, Any]],
    *,
    total_frames: int,
    config: FixedSemanticWindowConfig,
) -> list[dict[str, Any]]:
    """Plan exact fixed-length sampled windows around semantic core partitions."""

    config.validate()
    core_config = SemanticWindowConfig(
        target_frames=config.core_target_frames,
        min_frames=config.core_min_frames,
        max_frames=config.core_max_frames,
        neutral_min_frames=config.neutral_min_frames,
        boundary_context_frames=0,
    )
    cores = plan_semantic_windows(
        state_runs, total_frames=total_frames, config=core_config
    )
    windows: list[dict[str, Any]] = []
    for core in cores:
        base_start = int(core["base_start_frame"])
        base_end = int(core["base_end_frame_exclusive"])
        source_start, source_end = _fit_fixed_source_window(
            base_start=base_start,
            base_end=base_end,
            total_frames=total_frames,
            config=config,
        )
        sampled_with_provenance = sample_state_runs(
            state_runs,
            source_start_frame=source_start,
            source_frame_step=config.source_frame_step,
            output_frames=config.output_frames,
        )
        display_runs = [
            {
                "start_frame": int(run["start_frame"]),
                "end_frame_exclusive": int(run["end_frame_exclusive"]),
                "action_labels": list(run["action_labels"]),
                "status": str(run["status"]),
                "error_types": list(run["error_types"]),
            }
            for run in coalesce_visible_runs(sampled_with_provenance)
        ]
        source_local_runs = slice_state_runs(state_runs, source_start, source_end)
        facts = _window_facts(sampled_with_provenance)
        facts["source_window"] = _window_facts(source_local_runs)
        windows.append(
            {
                "window_index": int(core["window_index"]),
                "base_start_frame": base_start,
                "base_end_frame_exclusive": base_end,
                "base_num_frames": base_end - base_start,
                "source_start_frame": source_start,
                "source_end_frame_exclusive": source_end,
                "source_num_frames": source_end - source_start,
                "sampled_source_last_frame": source_start
                + (config.output_frames - 1) * config.source_frame_step,
                "source_frame_step": config.source_frame_step,
                "output_num_frames": config.output_frames,
                "left_boundary_reason": str(core["left_boundary_reason"]),
                "right_boundary_reason": str(core["right_boundary_reason"]),
                "left_context_frames": base_start - source_start,
                "right_context_frames": source_end - base_end,
                "uses_forced_core_boundary": "forced-length-fallback"
                in {
                    core["left_boundary_reason"],
                    core["right_boundary_reason"],
                },
                "facts": facts,
                "state_runs": display_runs,
            }
        )
    if any(
        window["source_num_frames"] != config.source_window_frames
        or window["output_num_frames"] != config.output_frames
        for window in windows
    ):
        raise ValueError("fixed semantic plan contains a noncanonical window")
    return windows


def summarize_window_plan(windows: list[dict[str, Any]], fps: float) -> dict[str, Any]:
    if not windows or fps <= 0:
        raise ValueError("cannot summarize an empty semantic plan")
    durations = sorted(int(window["num_frames"]) for window in windows)

    def percentile(fraction: float) -> float:
        position = round((len(durations) - 1) * fraction)
        return durations[position] / fps

    boundary_counts = Counter(
        str(window["right_boundary_reason"])
        for window in windows
        if window["right_boundary_reason"] != "process-end"
    )
    return {
        "window_count": len(windows),
        "duration_seconds": {
            "minimum": min(durations) / fps,
            "median": percentile(0.5),
            "p90": percentile(0.9),
            "maximum": max(durations) / fps,
        },
        "interior_right_boundary_counts": dict(sorted(boundary_counts.items())),
        "mistake_window_count": sum(
            bool(window["facts"]["contains_mistake"]) for window in windows
        ),
        "forced_window_count": sum(
            bool(window["requires_confirmation"]) for window in windows
        ),
    }


def summarize_fixed_window_plan(
    windows: list[dict[str, Any]], *, source_fps: float, output_fps: float
) -> dict[str, Any]:
    """Summarize one process's canonical fixed-window plan."""

    if not windows or source_fps <= 0 or output_fps <= 0:
        raise ValueError("cannot summarize an empty fixed semantic plan")
    core_frames = sorted(int(window["base_num_frames"]) for window in windows)

    def percentile(fraction: float) -> float:
        position = round((len(core_frames) - 1) * fraction)
        return core_frames[position] / source_fps

    return {
        "window_count": len(windows),
        "output_frames_per_window": int(windows[0]["output_num_frames"]),
        "output_fps": output_fps,
        "duration_seconds": int(windows[0]["output_num_frames"]) / output_fps,
        "core_duration_seconds": {
            "minimum": min(core_frames) / source_fps,
            "median": percentile(0.5),
            "p90": percentile(0.9),
            "maximum": max(core_frames) / source_fps,
        },
        "mistake_window_count": sum(
            bool(window["facts"]["contains_mistake"]) for window in windows
        ),
        "forced_core_boundary_window_count": sum(
            bool(window["uses_forced_core_boundary"]) for window in windows
        ),
    }

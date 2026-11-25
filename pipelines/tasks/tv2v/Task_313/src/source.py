"""Immutable Raw identity, deterministic window discovery, and selection."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass(frozen=True, order=True)
class Window:
    env_slug: str
    episode_id: int
    start_step: int
    stop_step: int
    transitions: tuple[str, ...]

    @property
    def source_window_id(self) -> str:
        return (
            f"Task_313_{self.env_slug}_episode-{self.episode_id:06d}_"
            f"steps-{self.start_step:06d}-{self.stop_step - 1:06d}"
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_episode_metadata(path: Path) -> list[dict]:
    record = json.loads(path.read_text(encoding="utf-8"))
    episodes = record.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"missing non-empty episodes array: {path}")
    episode_ids = [int(item["episode_id"]) for item in episodes]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("source episode IDs must be unique")
    return episodes


def changed_labels(states: Sequence[Mapping[str, bool]], index: int) -> tuple[str, ...]:
    if index <= 0 or index >= len(states):
        return ()
    before, after = states[index - 1], states[index]
    if set(before) != set(after):
        raise ValueError("topology state keys drift within an episode")
    return tuple(
        f"{key}:{'on' if after[key] else 'off'}"
        for key in sorted(before)
        if key != "success"
        if bool(before[key]) != bool(after[key])
    )


def transition_labels_for_span(
    states: Sequence[Mapping[str, bool]],
    *,
    start_step: int,
    stop_step: int,
) -> tuple[str, ...]:
    """Describe replay transitions inside exact, already-selected bounds.

    Selection requires scan-time topology transitions, but formal replay labels are
    diagnostic output and may legitimately differ from the scan.  In particular, an
    exact selected span remains renderable when formal replay contains zero transitions.
    """
    if start_step < 0 or start_step >= stop_step or stop_step > len(states):
        raise ValueError("transition-label span lies outside the replay state sequence")
    return tuple(
        f"step-{index:06d}/{label}"
        for index in range(max(1, start_step), stop_step)
        for label in changed_labels(states, index)
    )


def discover_transition_windows(
    env_slug: str,
    episode_id: int,
    states: Sequence[Mapping[str, bool]],
) -> tuple[Window, ...]:
    """Return state-rich source spans containing at most 81 real frames.

    Episodes with at least 81 frames expose every contiguous 81-frame window.
    A shorter episode contributes its complete span so every real frame can be
    retained before deterministic minimum-repeat expansion.  Enumerating every
    start step avoids an Agent-chosen stride becoming an eligibility gate.
    """
    if env_slug not in config.ENV_BY_SLUG:
        raise ValueError(f"unknown environment slug: {env_slug}")
    if not states:
        return ()
    result = []
    source_spans = (
        ((0, len(states)),)
        if len(states) < config.WINDOW_STEPS
        else tuple(
            (start, start + config.WINDOW_STEPS)
            for start in range(
                0,
                len(states) - config.WINDOW_STEPS + 1,
                1,
            )
        )
    )
    for start, stop in source_spans:
        labels = transition_labels_for_span(
            states,
            start_step=start,
            stop_step=stop,
        )
        if labels:
            result.append(Window(env_slug, int(episode_id), start, stop, labels))
    return tuple(result)


def minimum_repeat_frame_mapping(
    source_frame_count: int,
    *,
    output_frame_count: int = config.WINDOW_STEPS,
) -> tuple[int, ...]:
    """Use every source frame and add only the theoretical minimum repeats.

    The floor mapping spreads repeats across the timeline while remaining
    monotone.  For N <= M it contains all N source indices and exactly M-N
    repeated output positions.  N == M is therefore the identity mapping.
    """
    if source_frame_count <= 0:
        raise ValueError("source frame count must be positive")
    if source_frame_count > output_frame_count:
        raise ValueError("minimum-repeat mapping does not drop source frames")
    mapping = tuple(
        math.floor(index * source_frame_count / output_frame_count)
        for index in range(output_frame_count)
    )
    if (
        tuple(sorted(set(mapping))) != tuple(range(source_frame_count))
        or any(left > right for left, right in itertools.pairwise(mapping))
        or len(mapping) - len(set(mapping)) != output_frame_count - source_frame_count
    ):
        raise AssertionError("minimum-repeat frame mapping invariant failed")
    return mapping


def topology_coverage_score(
    window: Window,
    states: Sequence[Mapping[str, bool]],
) -> tuple[int, ...]:
    """Rank a window by visible topology-state coverage, then stable source order."""
    if window.env_slug not in config.ENV_BY_SLUG:
        raise ValueError(f"unknown environment slug: {window.env_slug}")
    if window.start_step < 0 or window.stop_step > len(states):
        raise ValueError("window lies outside topology state sequence")
    spec = config.ENV_BY_SLUG[window.env_slug]
    selected = states[window.start_step : window.stop_step]
    if not selected or len(selected) > config.WINDOW_STEPS:
        raise ValueError(
            "topology coverage requires one non-empty source span of at most 81 frames"
        )

    grasp_contact = f"contact/{spec.grasp_pair[0]}-{spec.grasp_pair[1]}"
    engaged_contact = f"contact/{spec.engaged_pair[0]}-{spec.engaged_pair[1]}"

    def active_frames(key: str) -> int:
        return sum(bool(state.get(key, False)) for state in selected)

    engaged = active_frames("engaged")
    tool_object_contact = active_frames(engaged_contact)
    grasped = active_frames("grasped")
    gripper_tool_contact = active_frames(grasp_contact)
    return (
        int(engaged > 0),
        engaged,
        tool_object_contact,
        int(grasped > 0),
        grasped,
        gripper_tool_contact,
        len(window.transitions),
        len(selected),
        -window.start_step,
    )


def select_formal_validation(
    windows: Iterable[Window],
    *,
    per_environment: int = config.SAMPLES_PER_ENVIRONMENT,
) -> tuple[Window, ...]:
    """First-N by frozen order, with distinct episodes inside every environment."""
    ordered = sorted(set(windows))
    selected = []
    for spec in config.ENVIRONMENTS:
        used_episodes: set[int] = set()
        for window in ordered:
            if window.env_slug != spec.slug or window.episode_id in used_episodes:
                continue
            selected.append(window)
            used_episodes.add(window.episode_id)
            if len(used_episodes) == per_environment:
                break
        if len(used_episodes) != per_environment:
            raise ValueError(
                f"{spec.slug} has fewer than {per_environment} qualifying distinct episodes"
            )
    expected = per_environment * len(config.ENVIRONMENTS)
    if (
        len(selected) != expected
        or len({item.source_window_id for item in selected}) != expected
    ):
        raise AssertionError("formal Validation selection identity is not unique")
    return tuple(selected)


def select_full_window(
    env_slug: str,
    episode_id: int,
    states: Sequence[Mapping[str, bool]],
    *,
    eligible: Callable[[Window], bool] | None = None,
) -> Window | None:
    """Choose the highest-ranked eligible state-rich window for one episode."""
    windows = discover_transition_windows(env_slug, episode_id, states)
    ranked = sorted(
        windows,
        key=lambda item: (
            topology_coverage_score(item, states),
            tuple(-x for x in (item.start_step, item.stop_step)),
        ),
        reverse=True,
    )
    return next(
        (
            window
            for window in ranked
            if eligible is None or eligible(window)
        ),
        None,
    )


def interleave_full_candidates(
    candidates_by_environment: Mapping[str, Sequence[Mapping[str, object]]],
) -> tuple[dict[str, object], ...]:
    """Round-robin accepted candidates in frozen environment order and assign IDs."""
    expected_slugs = tuple(spec.slug for spec in config.ENVIRONMENTS)
    if set(candidates_by_environment) != set(expected_slugs):
        raise ValueError("Full candidate environment inventory differs")
    ordered_by_environment: dict[str, list[Mapping[str, object]]] = {}
    for slug in expected_slugs:
        rows = sorted(
            candidates_by_environment[slug],
            key=lambda item: (
                int(item["episode_id"]),
                int(item["start_step"]),
                int(item["stop_step_exclusive"]),
            ),
        )
        if len({int(item["episode_id"]) for item in rows}) != len(rows):
            raise ValueError(f"Full candidates repeat a source episode: {slug}")
        ordered_by_environment[slug] = rows
    interleaved: list[Mapping[str, object]] = []
    maximum = max((len(rows) for rows in ordered_by_environment.values()), default=0)
    for index in range(maximum):
        for slug in expected_slugs:
            rows = ordered_by_environment[slug]
            if index < len(rows):
                interleaved.append(rows[index])
    result = []
    for index, row in enumerate(interleaved, start=1):
        item = dict(row)
        item["sample_id"] = f"{config.TASK_ID}_{config.TASK_NAME}_{index:09d}"
        result.append(item)
    return tuple(result)

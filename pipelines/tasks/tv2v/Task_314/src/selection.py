"""Deterministic 81-frame coverage inventory and frozen Gate B selection."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config


SAMPLE_ID = re.compile(
    rf"^{re.escape(config.TASK_ID)}_{re.escape(config.TASK_NAME)}_([0-9]{{9}})$"
)
DEMO_ID = re.compile(r"^demo_([0-9]+)$")
TRANSITION = re.compile(
    r"^step-([0-9]{6})/(milk|cereal|bread|can)/(held|correct_bin):(false|true)->(false|true)$"
)


@dataclass(frozen=True)
class Window:
    sample_index: int
    sample_id: str
    demo: str
    demo_window_ordinal: int
    start_step: int
    stop_step_exclusive: int
    strata: tuple[str, ...] = ()
    transitions: tuple[str, ...] = ()

    @property
    def source_steps(self) -> tuple[int, ...]:
        return tuple(range(self.start_step, self.stop_step_exclusive))


def sample_id(index: int) -> str:
    return f"{config.TASK_ID}_{config.TASK_NAME}_{index:09d}"


def plan_starts(frame_count: int, window_frames: int = config.WINDOW_FRAMES) -> list[int]:
    """Cover every source frame with the mathematical minimum total reuse."""
    if frame_count < window_frames:
        raise ValueError("source trajectory is shorter than the fixed window")
    window_count = math.ceil(frame_count / window_frames)
    if window_count == 1:
        return [0]
    final_start = frame_count - window_frames
    gaps = window_count - 1
    return [(position * final_start + gaps // 2) // gaps for position in range(window_count)]


def build_inventory(demo_lengths: list[tuple[str, int]]) -> tuple[Window, ...]:
    windows: list[Window] = []
    for demo, length in sorted(
        demo_lengths, key=lambda item: int(item[0].removeprefix("demo_"))
    ):
        if not DEMO_ID.fullmatch(demo):
            raise ValueError(f"invalid demo identity: {demo}")
        for ordinal, start in enumerate(plan_starts(length)):
            index = len(windows)
            windows.append(
                Window(
                    sample_index=index,
                    sample_id=sample_id(index),
                    demo=demo,
                    demo_window_ordinal=ordinal,
                    start_step=start,
                    stop_step_exclusive=start + config.WINDOW_FRAMES,
                )
            )
    return tuple(windows)


def load_source_inventory(path: Path) -> tuple[Window, ...]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != "task314-source-inventory/1":
        raise ValueError("source inventory schema differs")
    if value.get("source_sha256") != config.SOURCE_SHA256:
        raise ValueError("source inventory identity differs")
    demos = value.get("demos")
    if not isinstance(demos, list) or not demos:
        raise ValueError("source inventory has no demos")
    lengths = []
    for item in demos:
        if set(item) != {"demo", "source_frame_count"}:
            raise ValueError("source inventory demo fields differ")
        lengths.append((item["demo"], item["source_frame_count"]))
    windows = build_inventory(lengths)
    aggregate = value.get("aggregate", {})
    if aggregate.get("demo_count") != len(demos):
        raise ValueError("source inventory demo count differs")
    if aggregate.get("source_frame_count") != sum(length for _, length in lengths):
        raise ValueError("source inventory frame count differs")
    if aggregate.get("window_count") != len(windows):
        raise ValueError("source inventory window count differs")
    duplicate_appearances = len(windows) * config.WINDOW_FRAMES - sum(
        length for _, length in lengths
    )
    if aggregate.get("minimum_duplicate_appearances") != duplicate_appearances:
        raise ValueError("source inventory reuse lower bound differs")
    return windows


def _gate_window(value: dict[str, Any], inventory: tuple[Window, ...]) -> Window:
    required = {
        "sample_index", "sample_id", "demo", "demo_window_ordinal",
        "start_step", "stop_step_exclusive", "strata", "transitions",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("Gate B selection sample fields differ")
    index = value["sample_index"]
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(inventory):
        raise ValueError("Gate B sample index is out of range")
    canonical = inventory[index]
    if (
        value["sample_id"] != canonical.sample_id
        or value["demo"] != canonical.demo
        or value["demo_window_ordinal"] != canonical.demo_window_ordinal
        or value["start_step"] != canonical.start_step
        or value["stop_step_exclusive"] != canonical.stop_step_exclusive
    ):
        raise ValueError("Gate B selection is not a canonical coverage window")
    strata = value["strata"]
    transitions = value["transitions"]
    if not isinstance(strata, list) or not strata or len(strata) != len(set(strata)):
        raise ValueError("Gate B strata must be non-empty and unique")
    if not isinstance(transitions, list) or not transitions:
        raise ValueError("Gate B sample must exercise a transition")
    for transition in transitions:
        match = TRANSITION.fullmatch(transition) if isinstance(transition, str) else None
        if not match or match.group(4) == match.group(5):
            raise ValueError(f"invalid transition: {transition!r}")
        if not canonical.start_step <= int(match.group(1)) < canonical.stop_step_exclusive:
            raise ValueError("transition lies outside the canonical window")
    return Window(
        **{field: getattr(canonical, field) for field in (
            "sample_index", "sample_id", "demo", "demo_window_ordinal",
            "start_step", "stop_step_exclusive",
        )},
        strata=tuple(strata),
        transitions=tuple(transitions),
    )


def load_gate_b_selection(
    path: Path, inventory_path: Path, *, first_n: int | None = None
) -> tuple[Window, ...]:
    inventory = load_source_inventory(inventory_path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != "tv2v-task314-gate-b-selection/1":
        raise ValueError("Gate B selection schema differs")
    if value.get("source_sha256") != config.SOURCE_SHA256:
        raise ValueError("Gate B source identity differs")
    if value.get("window_frames") != config.WINDOW_FRAMES or float(value.get("fps")) != config.FPS:
        raise ValueError("Gate B media contract differs")
    samples = value.get("samples")
    if not isinstance(samples, list) or len(samples) != config.FORMAL_VALIDATION_COUNT:
        raise ValueError("Gate B selection must contain exactly eight samples")
    windows = tuple(_gate_window(item, inventory) for item in samples)
    if len({item.sample_index for item in windows}) != len(windows):
        raise ValueError("Gate B selection contains duplicates")
    if first_n is None:
        return windows
    if isinstance(first_n, bool) or not isinstance(first_n, int) or not 1 <= first_n <= len(windows):
        raise ValueError("first-N must be between one and eight")
    return windows[:first_n]

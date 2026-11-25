"""Conservative CALVIN task-resource graph for reversible temporal rewrites.

The previous prototype ignored the shared gripper state and consequently
classified pairs such as ``lift block`` then ``turn on light`` as reversible.
They are not: after the lift, the robot is still holding the block.  Formal
Task 30 candidates are therefore limited to primitives that start and finish
with an empty gripper and touch disjoint scene resources.  The simulator task
oracle remains authoritative and rejects false positives.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class TaskSpec:
    resources: frozenset[str]
    gripper_start: str
    gripper_end: str


EMPTY = "empty"
HELD = "held"


def _neutral(*resources: str) -> TaskSpec:
    return TaskSpec(frozenset(resources), EMPTY, EMPTY)


TASK_SPECS: dict[str, TaskSpec] = {
    **{
        f"rotate_{color}_block_{direction}": _neutral(f"block_{color}")
        for color in ("red", "blue", "pink")
        for direction in ("right", "left")
    },
    **{
        f"push_{color}_block_{direction}": _neutral(f"block_{color}")
        for color in ("red", "blue", "pink")
        for direction in ("right", "left")
    },
    "move_slider_left": _neutral("slider"),
    "move_slider_right": _neutral("slider"),
    "open_drawer": _neutral("drawer"),
    "close_drawer": _neutral("drawer"),
    "turn_on_lightbulb": _neutral("lightbulb"),
    "turn_off_lightbulb": _neutral("lightbulb"),
    "turn_on_led": _neutral("led"),
    "turn_off_led": _neutral("led"),
    "push_into_drawer": TaskSpec(
        frozenset({"drawer", "block_red", "block_blue", "block_pink"}),
        EMPTY,
        EMPTY,
    ),
    **{
        f"lift_{color}_block_{surface}": TaskSpec(
            frozenset({f"block_{color}", surface}), EMPTY, HELD
        )
        for color in ("red", "blue", "pink")
        for surface in ("table", "slider", "drawer")
    },
    "place_in_slider": TaskSpec(frozenset({"held_block", "slider"}), HELD, EMPTY),
    "place_in_drawer": TaskSpec(frozenset({"held_block", "drawer"}), HELD, EMPTY),
    "stack_block": TaskSpec(frozenset({"held_block", "all_blocks"}), HELD, EMPTY),
    "unstack_block": TaskSpec(frozenset({"all_blocks"}), EMPTY, HELD),
}


def classify_pair(task_a: str, task_b: str) -> dict[str, object]:
    """Return a conservative symbolic classification for an ordered pair."""
    if task_a not in TASK_SPECS or task_b not in TASK_SPECS:
        return {
            "relationship": "unsupported",
            "reversible": False,
            "reason": "one or both CALVIN tasks are unknown",
        }
    a = TASK_SPECS[task_a]
    b = TASK_SPECS[task_b]
    if (a.gripper_start, a.gripper_end, b.gripper_start, b.gripper_end) != (
        EMPTY,
        EMPTY,
        EMPTY,
        EMPTY,
    ):
        return {
            "relationship": "causal_or_gripper_coupled",
            "reversible": False,
            "reason": "at least one primitive requires or leaves a held object",
        }
    overlap = sorted(a.resources & b.resources)
    if overlap:
        return {
            "relationship": "shared_resource",
            "reversible": False,
            "reason": "shared scene resources: " + ", ".join(overlap),
        }
    return {
        "relationship": "independent",
        "reversible": True,
        "reason": "empty gripper boundary states and disjoint scene resources",
    }


def is_reversible(task_a: str, task_b: str) -> bool:
    return bool(classify_pair(task_a, task_b)["reversible"])


def classify_task_set(tasks: Sequence[str]) -> dict[str, object]:
    """Classify an N-action set for arbitrary-order replay.

    All tasks must be distinct, carry no object across a phase boundary, and
    touch pairwise-disjoint scene resources.  The simulator oracle remains the
    final authority after this symbolic prefilter.
    """
    ordered = tuple(str(task) for task in tasks)
    if len(ordered) < 2:
        return {
            "relationship": "unsupported",
            "reversible": False,
            "reason": "an order rewrite requires at least two tasks",
        }
    if len(set(ordered)) != len(ordered):
        return {
            "relationship": "repeated_task",
            "reversible": False,
            "reason": "the current oracle audit requires distinct task labels",
        }
    unknown = sorted(set(ordered) - set(TASK_SPECS))
    if unknown:
        return {
            "relationship": "unsupported",
            "reversible": False,
            "reason": "unknown CALVIN task(s): " + ", ".join(unknown),
        }
    coupled = [
        task
        for task in ordered
        if (TASK_SPECS[task].gripper_start, TASK_SPECS[task].gripper_end)
        != (EMPTY, EMPTY)
    ]
    if coupled:
        return {
            "relationship": "causal_or_gripper_coupled",
            "reversible": False,
            "reason": "task(s) require or leave a held object: " + ", ".join(coupled),
        }
    owner_by_resource: dict[str, str] = {}
    overlaps: list[str] = []
    for task in ordered:
        for resource in sorted(TASK_SPECS[task].resources):
            owner = owner_by_resource.get(resource)
            if owner is not None:
                overlaps.append(f"{resource} ({owner}, {task})")
            else:
                owner_by_resource[resource] = task
    if overlaps:
        return {
            "relationship": "shared_resource",
            "reversible": False,
            "reason": "shared scene resources: " + "; ".join(overlaps),
        }
    return {
        "relationship": "independent",
        "reversible": True,
        "reason": "empty gripper boundary states and pairwise-disjoint scene resources",
    }


def is_reversible_set(tasks: Sequence[str]) -> bool:
    return bool(classify_task_set(tasks)["reversible"])


def semantic_capacity(
    *, minimum_actions: int = 2, maximum_actions: int = 4
) -> dict[str, object]:
    """Count unique action/order signatures allowed by the symbolic graph.

    This is a vocabulary-level upper bound before Raw episode availability and
    simulator/oracle rejection.  Scene and source variants are deliberately not
    counted because the output contract deduplicates identical Input/Target
    action orderings.
    """
    if minimum_actions < 2 or maximum_actions < minimum_actions:
        raise ValueError("capacity range must satisfy 2 <= minimum <= maximum")
    neutral_tasks = tuple(
        sorted(
            task
            for task, spec in TASK_SPECS.items()
            if (spec.gripper_start, spec.gripper_end) == (EMPTY, EMPTY)
        )
    )
    rows: list[dict[str, int]] = []
    for action_count in range(minimum_actions, maximum_actions + 1):
        compatible_sets = sum(
            1
            for tasks in itertools.combinations(neutral_tasks, action_count)
            if classify_task_set(tasks)["reversible"]
        )
        permutations = math.factorial(action_count)
        order_pairs_per_set = permutations * (permutations - 1)
        rows.append(
            {
                "actions_per_video": action_count,
                "compatible_action_sets": compatible_sets,
                "input_target_order_pairs_per_set": order_pairs_per_set,
                "max_unique_semantic_signatures": compatible_sets
                * order_pairs_per_set,
            }
        )
    return {
        "neutral_task_count": len(neutral_tasks),
        "independent_scene_resource_count": 7,
        "rows": rows,
        "max_unique_semantic_signatures": sum(
            row["max_unique_semantic_signatures"] for row in rows
        ),
        "scope": "task vocabulary upper bound before Raw and oracle filtering",
    }

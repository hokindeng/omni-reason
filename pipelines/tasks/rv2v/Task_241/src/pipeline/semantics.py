"""Owner-frozen algorithm semantics and leakage-safe Prompt construction."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .config import CLRS_30_ALGORITHMS, PROBE_SCHEMAS

TASK_ROOT = Path(__file__).resolve().parents[2]
SEMANTICS_PATH = TASK_ROOT / "design" / "2026-08-10-algorithm-semantics.json"


@lru_cache(maxsize=1)
def algorithm_semantics() -> dict[str, dict[str, str]]:
    payload = json.loads(SEMANTICS_PATH.read_text(encoding="utf-8"))
    entries = {entry["id"]: entry for entry in payload["algorithms"]}
    if tuple(entries) != CLRS_30_ALGORITHMS:
        raise ValueError("algorithm semantics order differs from frozen CLRS-30 contract")
    return entries


def build_prompt(algorithm: str, boundary_hint: int) -> str:
    semantics = algorithm_semantics()[algorithm]
    inputs, hints, outputs = PROBE_SCHEMAS[algorithm]
    sections = [
        f"Algorithm goal: {semantics['goal']}",
        f"Visible inputs: {semantics['visible_inputs']}. Publisher probes: {', '.join(inputs)}.",
        (
            "State invariant: preserve the publisher-recorded meanings and all state already visible "
            "in Input; do not restart, renumber, substitute values, or invent a legal alternative trace."
        ),
        f"Transition and tie-breaking: {semantics['transition']}",
        f"Termination and output rule: {semantics['stop_and_output']} Output probes: {', '.join(outputs)}.",
        (
            f"Current visible boundary: Input ends at official hint index {boundary_hint} and shows "
            f"only the observed prefix of these state probes: {', '.join(hints)}. Continue from that "
            "exact visible state into the unseen chronological suffix."
        ),
        (
            "Reference role: algorithm_demo.mp4 shows the same algorithm and renderer grammar on a "
            "different isolated training record; probe_legend.png defines the visual probes. Use them "
            "to understand dynamics, but never copy their values into the current record."
        ),
    ]
    return "\n\n".join(sections) + "\n"

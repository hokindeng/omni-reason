from __future__ import annotations

import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline import config, sources  # noqa: E402


def test_task_identity_and_capacity() -> None:
    assert config.sample_id(0).endswith("_000000000")
    assert config.sample_id(config.EXPECTED_CANDIDATE_COUNT - 1).endswith("_000077494")
    assert len(sources.GATE_B_INDICES) == 8
    assert len(set(sources.GATE_B_INDICES)) == 8
    assert all(
        0 <= value < config.EXPECTED_CANDIDATE_COUNT for value in sources.GATE_B_INDICES
    )


def test_full_selection_is_frozen_unique_and_spread() -> None:
    chosen = sources.full_candidate_indices()
    assert len(chosen) == config.FULL_SAMPLE_COUNT == 10_000
    assert len(set(chosen)) == len(chosen)
    assert chosen[: config.FULL_EXISTING_PREFIX_COUNT] == tuple(
        range(config.FULL_EXISTING_PREFIX_COUNT)
    )
    assert chosen == tuple(sorted(chosen))
    assert chosen[-1] < config.EXPECTED_CANDIDATE_COUNT
    spread_gaps = [right - left for left, right in zip(chosen[11:], chosen[12:])]
    assert set(spread_gaps) == {7, 8}


def test_prompt_is_mesh_not_mask() -> None:
    assert "3D body mesh" in config.PROMPT
    assert "black background" in config.PROMPT
    assert "shaded light-gray mesh" in config.PROMPT
    assert "do not retain the source person" in config.PROMPT
    assert "binary mask" in config.PROMPT
    assert "audio" in config.PROMPT


def test_deterministic_range_selection() -> None:
    candidates = list(range(20))
    selected = sources.select_candidates(candidates, indices=range(4, 9))
    assert selected == [4, 5, 6, 7, 8]

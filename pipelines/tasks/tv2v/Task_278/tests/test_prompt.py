from __future__ import annotations

import pytest

from src.pipeline import config
from src.pipeline.annotations import prompt_for_interval


def test_prompt_names_only_one_constant_frozen_interval() -> None:
    masks = tuple(("D",) for _ in range(config.WINDOW_FRAMES))

    prompt = prompt_for_interval(masks, freeze_start=25, freeze_end=36)

    assert prompt == (
        "Repair the frozen interval at zero-based frames 25-35, inclusive. "
        "During this interval, the move-right control is held (key: D), so restore "
        "the missing character, camera, and scene motion. Preserve all other frames "
        "and return the same 81-frame, 30 fps, 1920x1080 timeline.\n"
    )
    assert "frames 00-24" not in prompt
    assert "frames 36-80" not in prompt


def test_prompt_preserves_control_changes_inside_frozen_interval() -> None:
    masks = tuple(("D",) for _ in range(config.WINDOW_FRAMES))
    masks = masks[:29] + (("W", "D"),) * 3 + masks[32:]

    prompt = prompt_for_interval(masks, freeze_start=25, freeze_end=36)

    assert "frames 25-28: the move-right control is held (key: D)" in prompt
    assert (
        "frames 29-31: the move-forward and move-right controls are held "
        "(keys: W+D)"
    ) in prompt
    assert "frames 32-35: the move-right control is held (key: D)" in prompt
    assert "frames 00-24" not in prompt
    assert "frames 36-80" not in prompt


@pytest.mark.parametrize(
    ("freeze_start", "freeze_end"),
    ((0, 8), (25, 25), (25, config.WINDOW_FRAMES)),
)
def test_prompt_rejects_invalid_frozen_interval(
    freeze_start: int, freeze_end: int
) -> None:
    masks = tuple(("D",) for _ in range(config.WINDOW_FRAMES))

    with pytest.raises(ValueError, match="outside the 81-frame timeline"):
        prompt_for_interval(
            masks,
            freeze_start=freeze_start,
            freeze_end=freeze_end,
        )

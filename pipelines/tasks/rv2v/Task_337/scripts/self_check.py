#!/usr/bin/env python3
"""Fast deterministic contract checks that do not require source media."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(ROOT))

from core.base import image_metadata, sha256_file
from src.pipeline.config import (
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    REFERENCE_HEIGHT,
    REFERENCE_WIDTH,
    status_for_rating,
)
from src.pipeline.reference_card import SCORE_ANCHORS, render_reference_card
from src.pipeline.source import load_inventory


def main() -> None:
    expected = {
        0: ("ROBOT FAILURE", None),
        1: ("TASK FAILURE", None),
        **{rating: ("COMPLETED", rating) for rating in range(2, 10)},
    }
    assert {rating: status_for_rating(rating) for rating in range(10)} == expected
    for invalid in (-1, 10, None, "9"):
        try:
            status_for_rating(invalid)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid rating was accepted: {invalid!r}")
    inventory = load_inventory(ROOT / "config" / "source_inventory.json")
    if inventory["schema_version"] == "task337-source-inventory/1":
        assert len(inventory["candidates"]) == 8
        assert sorted(item["rating"] for item in inventory["candidates"]) == [
            0, 1, 2, 4, 6, 7, 8, 9
        ]
    else:
        assert inventory["scope"] == "full"
        assert len(inventory["candidates"]) > 8
        assert {item["rating"] for item in inventory["candidates"]} == set(range(10))
    prompt = PROMPT_TEMPLATE.format(task_description="Place the object in the container.")
    assert PIPELINE_VERSION == "1.3.0"
    assert "upstream rating" not in prompt.lower()
    assert "supplied completion-quality rubric Reference" in prompt
    assert len(prompt.split()) < 100
    assert sorted(SCORE_ANCHORS) == list(range(2, 10))
    assert all(len(value) >= 3 for value in SCORE_ANCHORS.values())
    with tempfile.TemporaryDirectory(prefix="task337-reference-") as name:
        first = Path(name) / "first.png"
        second = Path(name) / "second.png"
        render_reference_card(first)
        render_reference_card(second)
        assert sha256_file(first) == sha256_file(second)
        assert image_metadata(first) == {"width": REFERENCE_WIDTH, "height": REFERENCE_HEIGHT}
    print("Task 337 self-check: PASS (mapping, short Prompt, detailed answer-free Reference, inventory)")


if __name__ == "__main__":
    main()

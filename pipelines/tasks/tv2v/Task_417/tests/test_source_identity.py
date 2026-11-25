"""Regression coverage for canonical IDs at the real selection boundary."""
import json
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.source import load_selection


def test_frozen_selection_preserves_source_mapping_and_first_n(tmp_path):
    path = ROOT / "gate_b_selection.json"
    items = load_selection(path)
    assert len(items) == 8
    assert len({x.source_stem for x in items}) == 8
    assert [x.sample_id for x in items] == [
        f"Task_417_visible_wrist_gripper_opening_state_overlay_{i:09d}" for i in range(8)
    ]
    value = json.loads(path.read_text())
    value["samples"] = value["samples"][3:6]
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps(value))
    assert [(x.sample_id, x.source_stem) for x in load_selection(subset)] == [
        (x.sample_id, x.source_stem) for x in items[3:6]
    ]


@pytest.mark.parametrize("bad_id", [
    "task417_arrangefruit_100",
    "../Task_417_visible_wrist_gripper_opening_state_overlay_000000000",
    "Task_417_visible_wrist_gripper_opening_state_overlay_1",
    "Task_416_visible_wrist_gripper_opening_state_overlay_000000000",
])
def test_rejects_noncanonical_selection_before_generation(tmp_path, bad_id):
    value = json.loads((ROOT / "gate_b_selection.json").read_text())
    value["samples"][0]["sample_id"] = bad_id
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="sample ID must follow"):
        load_selection(path)

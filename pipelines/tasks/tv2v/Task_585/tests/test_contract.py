import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_SAMPLES,
    PROMPT,
    canonical_sample_id,
    clear_archive_name,
    rain_archive_name,
)
from src.pipeline.inventory import load_inventory, select_candidates  # noqa: E402


def test_frozen_identity_and_prompt() -> None:
    assert canonical_sample_id(0).endswith("_000000000")
    assert canonical_sample_id(EXPECTED_SAMPLES - 1).endswith("_000016311")
    assert PROMPT.startswith("Transform this clear-weather driving video")
    assert "heavy-rain" in PROMPT
    assert "all vehicles and their trajectories" in PROMPT
    assert PROMPT.isascii()


def test_archive_pair_names() -> None:
    source_id = "D017_Town01_R01"
    assert clear_archive_name(source_id) == "D017_Town01_R01_RGB_Central_ClearNoon.tar.gz"
    assert rain_archive_name(source_id) == "D017_Town01_R01_RGB_Central_HardRainNoon.tar.gz"


def test_gate_b_inventory_and_global_selection() -> None:
    manifest, groups, candidates = load_inventory(
        TASK_ROOT / "source_manifests/gate_b_source_inventory.json"
    )
    indices = (0, 53, 54, 134, 5646, 5897, 11243, 11271)
    selected = select_candidates(candidates, num_samples=None, sample_indices=indices)
    assert manifest["scope"] == "gate-b-validation"
    assert len(groups) == 4
    assert [candidate.ordinal for candidate in selected] == list(indices)
    assert {candidate.group.source_id for candidate in selected} == {
        "D001_Town04_R03", "D001_Town10_R01", "D017_Town01_R01", "D031_Town06_R01"
    }

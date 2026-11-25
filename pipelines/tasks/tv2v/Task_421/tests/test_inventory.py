from pathlib import Path

from src.pipeline.config import prompt_for
from src.pipeline.inventory import garment_stratum, select_gate_b

ROOT = Path(__file__).resolve().parents[1]


def test_garment_strata_are_complete_and_disjoint() -> None:
    assert garment_stratum(0) == "top_short"
    assert garment_stratum(249) == "top_short"
    assert garment_stratum(250) == "top_long"
    assert garment_stratum(500) == "pant_short"
    assert garment_stratum(999) == "pant_long"


def test_gate_b_selects_four_strata_and_two_views() -> None:
    candidates = []
    for episode in range(1000):
        for view in ("left", "right"):
            candidates.append(
                {
                    "candidate_index": len(candidates),
                    "episode_index": episode,
                    "garment_stratum": garment_stratum(episode),
                    "target_view": view,
                }
            )
    selected = select_gate_b({"candidates": candidates})
    assert len(selected) == 8
    assert {(row["garment_stratum"], row["target_view"]) for row in selected} == {
        (garment, view)
        for garment in ("top_short", "top_long", "pant_short", "pant_long")
        for view in ("left", "right")
    }


def test_prompts_bind_one_native_wrist_view() -> None:
    assert "left-wrist" in prompt_for("left")
    assert "right-wrist" in prompt_for("right")
    assert "native 30 FPS" in prompt_for("left")


def test_generator_declares_native_output_cadence() -> None:
    script = (ROOT / "scripts" / "generate.py").read_text()
    assert '"-r",\n            str(NATIVE_FPS)' in script
    assert '"-fps_mode",\n            "cfr"' in script

from scripts.extract_source import required_members
from scripts.generate import metadata_media
from src.pipeline.config import SEQUENCES, SOURCE_FRAME_IDS, prompt
from src.pipeline.inventory import enumerate_candidates, select_gate_b


def test_gate_b_population_is_fixed_and_dense() -> None:
    assert len(SEQUENCES) == 8
    assert len(set(SEQUENCES)) == 8
    assert SOURCE_FRAME_IDS == tuple(range(0, 225, 5))
    candidates = [{"candidate_index": index, "gate_b_slot": index} for index in range(8)]
    assert select_gate_b({"candidates": candidates}) == candidates


def test_complete_census_adds_tail_without_changing_gate_b() -> None:
    def rows(count: int):
        return [
            {
                "frame_id": i * 5,
                "bbox_xywh": [1.0, 2.0, 3.0, 4.0],
                "motion_code": "0",
                "motion_state": "locomotion",
            }
            for i in range(count)
        ]

    annotations = {sequence: rows(45) for sequence in SEQUENCES}
    annotations["extra_long"] = rows(100)
    annotations["too_short"] = rows(44)
    candidates, excluded = enumerate_candidates(annotations)
    selected = select_gate_b({"candidates": candidates})
    assert [row["sequence"] for row in selected] == list(SEQUENCES)
    assert [(row["sequence"], row["window_start_row"]) for row in candidates[8:]] == [
        ("extra_long", 0),
        ("extra_long", 45),
        ("extra_long", 55),
    ]
    assert excluded == [
        {
            "sequence": "too_short",
            "reason": "fewer-than-45-rows-after-motion-state-resolution",
            "eligible_annotated_rows": 44,
        }
    ]


def test_minimal_extract_is_exact_and_traversal_free() -> None:
    members = required_members()
    assert len(members) == 361
    assert len(set(members)) == len(members)
    assert all(path.startswith("MoCA/") and ".." not in path for path in members)


def test_prompt_binds_annotation_and_color_contract() -> None:
    text = prompt()
    assert "camouflaged animal" in text
    assert "orange during locomotion" in text
    assert "cyan during subtle" in text
    assert "gray while still" in text
    assert "no text" in text


def test_metadata_media_uses_exact_contract_keys() -> None:
    result = metadata_media({
        "file": "target_video.mp4",
        "width": 960,
        "height": 540,
        "fps": 5.0,
        "num_frames": 45,
        "codec": "h264",
        "pixel_format": "yuv420p",
    })
    assert tuple(result) == ("file", "width", "height", "fps", "num_frames")

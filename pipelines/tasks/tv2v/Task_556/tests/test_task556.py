from __future__ import annotations

import json

from src.pipeline import config
from src.pipeline.render import identity_color
from src.pipeline.sources import _load


def test_gate_b_contract_is_diverse_and_frozen() -> None:
    assert len(config.GATE_B_VIDEO_NAMES) == 8
    assert len(set(config.GATE_B_VIDEO_NAMES)) == 8
    assert config.ANNOTATION_FPS == 6


def test_identity_colors_do_not_collide_for_dense_scene() -> None:
    colors = [identity_color(index) for index in range(70)]
    assert len(colors) == len(set(colors))
    assert all(all(0 <= channel <= 255 for channel in color) for color in colors)


def test_prompt_is_text_free_and_preservation_explicit() -> None:
    assert "add no text" in config.PROMPT
    assert "exact publisher segmentation mask" in config.PROMPT
    assert "frame order" in config.PROMPT


def test_full_sharding_contract_is_documented() -> None:
    readme = (__import__("pathlib").Path(__file__).parents[1] / "README.md").read_text()
    assert "index % shard_count" in readme


def test_resume_contract_is_source_bound() -> None:
    pipeline = (__import__("pathlib").Path(__file__).parents[1] / "src/pipeline/pipeline.py").read_text()
    assert "existing sample source identity collision" in pipeline


def test_full_census_excludes_only_zero_masklet_videos(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "EXPECTED_TRAIN_VIDEOS", 2)
    payload = {
        "info": {},
        "videos": [
            {
                "id": 1,
                "video_name": "positive",
                "length": 1,
                "file_names": ["positive/00000.jpg"],
            },
            {
                "id": 2,
                "video_name": "zero_masklet",
                "length": 1,
                "file_names": ["zero_masklet/00000.jpg"],
            },
        ],
        "annotations": [{"id": 10, "video_id": 1, "segmentations": [None]}],
        "categories": [],
        "video_np_pairs": [],
    }
    annotation = tmp_path / "train.json"
    annotation.write_text(json.dumps(payload), encoding="utf-8")
    rows = _load(annotation, "train")
    assert [row[1]["video_name"] for row in rows] == ["positive"]

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core.base import CANONICAL_FILES, validate_sample
from src.generator.audit import (
    CODEC_MEAN_ABSOLUTE_RGB_LIMIT,
    CODEC_P99_ABSOLUTE_RGB_LIMIT,
    audit_output_root,
)
from src.generator.config import (
    NUM_FRAMES,
    PROMPT,
    TYPE_COLORS_RGB,
    TYPE_LABELS,
    TRANSITION_TYPES,
    candidate_config,
)
from src.generator.generator import generate_candidate
from src.generator.render import (
    active_annotation_event,
    annotation_support_mask,
    encoder_identity,
    render_candidate_frames,
)

TEST_COMMIT = "a" * 40


def test_prompt_fully_specifies_annotation_format_and_color_map() -> None:
    assert "TRANSITION i/3 | TYPE" in PROMPT
    assert "START xxx END xxx DURATION xx FRAME(S)" in PROMPT
    assert "CURRENT FRAME xxx | ACTIVE TRANSITION" in PROMPT
    assert "4-pixel cue-colored border" in PROMPT
    assert "do not draw that border on context-only frames" in PROMPT
    assert "Color is only a secondary cue" in PROMPT
    for transition_type in TRANSITION_TYPES:
        rgb = ",".join(map(str, TYPE_COLORS_RGB[transition_type]))
        assert f"{TYPE_LABELS[transition_type]}={rgb}" in PROMPT


def test_candidate_mapping_is_stable_and_continuous() -> None:
    config = candidate_config(7)
    assert config.seed == 399000007
    assert config.candidate_id == "candidate-000000007"
    assert config.sample_id.endswith("_000000007")
    assert len(config.transitions) == 3
    assert len({event.transition_type for event in config.transitions}) == 3
    for event in config.transitions:
        assert event.duration_frames == event.end_frame - event.start_frame + 1
        assert 0 <= event.display_start_frame <= event.start_frame
        assert event.end_frame <= event.display_end_frame < NUM_FRAMES
        assert event.type_label == event.type_label.upper()
    for left, right in zip(config.transitions, config.transitions[1:]):
        assert left.end_frame < right.start_frame
        assert left.to_state == right.from_state


def test_boundary_fades_are_only_at_timeline_edges() -> None:
    found_in = False
    found_out = False
    for index in range(500):
        config = candidate_config(index)
        for event in config.transitions:
            if event.transition_type == "fade_in_from_black":
                found_in = True
                assert event.event_index == 0
                assert event.start_frame == 0
                assert event.from_state == "black"
            if event.transition_type == "fade_out_to_black":
                found_out = True
                assert event.event_index == 2
                assert event.end_frame == NUM_FRAMES - 1
                assert event.to_state == "black"
    assert found_in and found_out


def test_first_thousand_candidates_cover_complete_taxonomy() -> None:
    observed = {
        event.transition_type
        for index in range(1000)
        for event in candidate_config(index).transitions
    }
    assert observed == set(TRANSITION_TYPES)


def test_rendered_target_changes_only_declared_annotation_support() -> None:
    config = candidate_config(3)
    input_frames, target_frames = render_candidate_frames(config)
    assert input_frames.shape == target_frames.shape == (128, 288, 512, 3)
    assert input_frames.dtype == target_frames.dtype == np.uint8
    annotated = 0
    for frame_index in range(NUM_FRAMES):
        mask = annotation_support_mask(config, frame_index)
        difference = np.any(input_frames[frame_index] != target_frames[frame_index], axis=2)
        assert not np.any(difference & ~mask)
        event = active_annotation_event(config, frame_index)
        if event is None:
            assert np.array_equal(input_frames[frame_index], target_frames[frame_index])
        else:
            annotated += 1
            assert np.any(difference)
    assert annotated > 0


def test_active_border_uses_event_color_and_context_has_no_border() -> None:
    config = candidate_config(3)
    input_frames, target_frames = render_candidate_frames(config)
    for event in config.transitions:
        active_frame = event.start_frame
        assert np.array_equal(target_frames[active_frame, 144, 2], event.cue_color_rgb)
        assert np.array_equal(target_frames[active_frame, 144, 509], event.cue_color_rgb)

        context_frame = (
            event.display_start_frame
            if event.display_start_frame < event.start_frame
            else event.end_frame + 1
        )
        assert context_frame <= event.display_end_frame
        assert np.array_equal(
            target_frames[context_frame, 144, 2],
            input_frames[context_frame, 144, 2],
        )
        assert np.array_equal(
            target_frames[context_frame, 144, 509],
            input_frames[context_frame, 144, 509],
        )


def test_generate_audit_resume_and_tamper_rejection(tmp_path: Path) -> None:
    encoder = encoder_identity()
    first = generate_candidate(
        0,
        output_root=tmp_path,
        commit=TEST_COMMIT,
        current_encoder_identity=encoder,
    )
    assert first["status"] == "generated"
    sample_dir = tmp_path / first["sample_id"]
    assert {path.name for path in sample_dir.iterdir()} == CANONICAL_FILES
    metadata = validate_sample(
        sample_dir,
        expected_commit=TEST_COMMIT,
        expected_prompt=PROMPT,
    )
    assert metadata["schema_version"] == "1.2"
    assert metadata["pipeline"]["commit"] == TEST_COMMIT
    assert len(metadata["optional"]["transitions"]) == 3

    second = generate_candidate(
        0,
        output_root=tmp_path,
        commit=TEST_COMMIT,
        current_encoder_identity=encoder,
    )
    assert second["status"] == "validated-skip"

    report = audit_output_root(tmp_path, expected_commit=TEST_COMMIT)
    assert report["valid"] is True
    assert report["sample_count"] == 1
    assert report["payload_object_count"] == 4

    (sample_dir / "prompt.txt").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prompt bytes"):
        generate_candidate(
            0,
            output_root=tmp_path,
            commit=TEST_COMMIT,
            current_encoder_identity=encoder,
        )


def test_metadata_json_has_canonical_top_level_order(tmp_path: Path) -> None:
    result = generate_candidate(1, output_root=tmp_path, commit=TEST_COMMIT)
    metadata_path = tmp_path / result["sample_id"] / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert list(metadata) == [
        "schema_version",
        "sample_id",
        "task",
        "source",
        "media",
        "pipeline",
        "optional",
        "identity",
    ]


@pytest.mark.parametrize("candidate_index", [5732, 6466])
def test_complete_census_codec_extrema_are_accepted(
    tmp_path: Path, candidate_index: int
) -> None:
    result = generate_candidate(
        candidate_index,
        output_root=tmp_path,
        commit=TEST_COMMIT,
    )
    audit = result["audit"]
    for stream in ("input_codec_fidelity", "target_codec_fidelity"):
        assert audit[stream]["mean_absolute_rgb"] <= CODEC_MEAN_ABSOLUTE_RGB_LIMIT
        assert audit[stream]["p99_absolute_rgb"] <= CODEC_P99_ABSOLUTE_RGB_LIMIT

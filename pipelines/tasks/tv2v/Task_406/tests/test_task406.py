from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from core.base import CANONICAL_FILES
from scripts.select_gate_b import select_gate_b
from src.generator import config
from src.generator.audit import audit_output_root
from src.generator.generator import generate_candidate
from src.generator.geometry import (
    construct_scene,
    point_to_polygon_edges,
    polygon_area,
    reflection_matrix,
    transform_point,
)
from src.generator.render import encoder_identity, render_candidate_frames, render_state

TEST_COMMIT = "a" * 40


def test_prompt_is_frozen_exact_user_contract() -> None:
    assert config.PROMPT == (
        "The paper has been folded step by step and punched. Continue the video: unfold the "
        "paper step by step in the exact reverse order of the folds, keeping each unfolding "
        "motion smooth, until it lies completely flat and reveals the full pattern of holes, "
        "with every hole placed at the mirror positions determined by the folds it passed "
        "through. Keep everything else in the scene unchanged.\n"
    )


def test_candidate_population_has_bounded_joint_balance() -> None:
    joint: Counter[tuple[int, int, str, str]] = Counter()
    split: Counter[str] = Counter()
    palette: Counter[int] = Counter()
    fold: Counter[int] = Counter()
    punch: Counter[int] = Counter()
    terminal: Counter[str] = Counter()
    penetration: Counter[str] = Counter()
    for index in range(config.MAX_CANDIDATES):
        plan = config.candidate_plan(index)
        assert plan.seed == config.BASE_SEED + index
        assert plan.candidate_id == f"candidate-{index:09d}"
        assert plan.sample_id.endswith(f"_{index:09d}")
        assert len(plan.folds) == plan.fold_count
        assert plan.folds[-1].kind == plan.terminal_fold_kind
        joint[
            (
                plan.fold_count,
                plan.punch_count,
                plan.terminal_fold_kind,
                plan.penetration_mode,
            )
        ] += 1
        split[plan.split] += 1
        palette[plan.palette_index] += 1
        fold[plan.fold_count] += 1
        punch[plan.punch_count] += 1
        terminal[plan.terminal_fold_kind] += 1
        penetration[plan.penetration_mode] += 1
    assert len(joint) == 4 * 3 * 3 * 2
    assert Counter(joint.values()) == {139: 64, 138: 8}
    assert fold == {1: 2500, 2: 2500, 3: 2500, 4: 2500}
    assert punch == {1: 3336, 2: 3332, 3: 3332}
    assert terminal == {"horizontal": 3336, "vertical": 3336, "diagonal": 3328}
    assert penetration == {"all_layers": 5004, "partial_layers": 4996}
    assert palette == {0: 1667, 1: 1667, 2: 1667, 3: 1667, 4: 1666, 5: 1666}
    assert split == {"train": 8000, "validation": 1000, "test": 1000}

    for index in (0, 431, 432, 1295):
        slot = index // 4
        assert config.candidate_plan(index).palette_index == (slot // 18) % len(config.PALETTES)


def test_gate_b_selection_is_frozen_and_covers_every_named_risk() -> None:
    selection = select_gate_b()
    assert selection["candidate_indices"] == [0, 9, 55, 138, 172, 302, 4933, 9539]
    assert selection["selection_count"] == 8
    assert selection["missing_risks"] == []
    assert "risk:partial_corner_multi_punch" in selection["covered_risks"]
    assert "risk:four-fold-partial" in selection["covered_risks"]


def test_all_candidates_have_valid_layer_geometry_and_analytic_holes() -> None:
    minimum_area = 1.0
    maximum_holes = 0
    for index in range(config.MAX_CANDIDATES):
        scene = construct_scene(index)
        minimum_area = min(minimum_area, polygon_area(scene.folded_footprint))
        maximum_holes = max(maximum_holes, len(scene.flat_holes))
        assert len(scene.fragments) == 2**scene.plan.fold_count
        assert len(scene.flat_holes) == sum(punch.penetrated_layer_count for punch in scene.punches)
        for punch in scene.punches:
            assert punch.total_layer_count == 2**scene.plan.fold_count
            if scene.plan.penetration_mode == "all_layers":
                assert punch.penetrated_layer_count == punch.total_layer_count
            else:
                assert punch.penetrated_layer_count < punch.total_layer_count
            by_path = {fragment.path: fragment for fragment in scene.fragments}
            for layer_path in punch.penetrated_layer_paths_top_to_bottom:
                fragment = by_path[layer_path]
                polygon = (
                    fragment.transforms[-1]
                    @ np.column_stack(
                        (fragment.original_polygon, np.ones(len(fragment.original_polygon)))
                    ).T
                ).T[:, :2]
                assert (
                    point_to_polygon_edges(punch.folded_xy, polygon) >= config.MIN_CREASE_CLEARANCE
                )
    assert minimum_area >= 0.0625 - 1e-10
    assert maximum_holes == 48


def test_reflection_matrix_is_closed_form_involution() -> None:
    normal = np.asarray((1.0, -1.0), dtype=np.float64) / np.sqrt(2.0)
    matrix = reflection_matrix(normal, 0.125)
    assert np.allclose(matrix @ matrix, np.eye(3), atol=1e-12)
    point = np.asarray((0.73, 0.21), dtype=np.float64)
    reflected = transform_point(matrix, point)
    assert np.allclose(transform_point(matrix, reflected), point, atol=1e-12)


def test_formal_encoder_identity_fails_closed_on_binary_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = encoder_identity()
    assert len(str(observed["ffmpeg_binary_sha256"])) == 64
    monkeypatch.setattr(config, "CANONICAL_FFMPEG_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="formal Task_406 generation requires canonical FFmpeg"):
        encoder_identity(require_canonical=True)


def test_complex_render_has_exact_raw_continuation_and_visible_flat_holes() -> None:
    scene = construct_scene(431)
    assert scene.plan.fold_count == 4
    assert scene.plan.punch_count == 3
    assert scene.plan.terminal_fold_kind == "diagonal"
    assert scene.plan.penetration_mode == "partial_layers"
    bundle = render_candidate_frames(scene)
    assert bundle.input_frames.shape == (
        config.input_frame_count(scene.plan),
        config.HEIGHT,
        config.WIDTH,
        3,
    )
    assert bundle.target_frames.shape == (
        config.target_frame_count(scene.plan),
        config.HEIGHT,
        config.WIDTH,
        3,
    )
    assert np.array_equal(bundle.input_frames[-1], bundle.target_frames[0])
    without_holes = render_state(
        scene,
        from_stage=0,
        punch_progress=tuple(0.0 for _ in scene.punches),
    )
    with_holes = bundle.target_frames[-1]
    for hole in scene.flat_holes:
        x = int(round(config.PAPER_MARGIN_PX + hole.original_xy[0] * config.PAPER_SIDE_PX))
        y = int(round(config.PAPER_MARGIN_PX + hole.original_xy[1] * config.PAPER_SIDE_PX))
        patch_without = without_holes[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
        patch_with = with_holes[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
        assert np.any(patch_without != patch_with)


def test_generate_deep_audit_resume_reencode_and_tamper_rejection(tmp_path: Path) -> None:
    first = generate_candidate(
        0,
        output_root=tmp_path,
        commit=TEST_COMMIT,
        deep_media=True,
    )
    assert first["status"] == "generated"
    sample_dir = tmp_path / str(first["sample_id"])
    assert {item.name for item in sample_dir.iterdir()} == CANONICAL_FILES
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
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
    assert metadata["schema_version"] == "1.2"
    assert metadata["pipeline"]["commit"] == TEST_COMMIT
    assert metadata["source"]["uri"] == "generator://Task_406/candidate-000000000"
    assert metadata["optional"]["analytic_validation"]["expected_final_hole_count"] == 2
    assert first["palette"] == "ivory-blue"

    second = generate_candidate(
        0,
        output_root=tmp_path,
        commit=TEST_COMMIT,
        deep_media=True,
    )
    assert second["status"] == "validated-skip"
    assert second["file_sha256"] == first["file_sha256"]

    report = audit_output_root(
        tmp_path,
        expected_commit=TEST_COMMIT,
        expected_count=1,
        reencode_sample_ids={str(first["sample_id"])},
    )
    assert report["valid"] is True
    assert report["payload_object_count"] == 4
    assert report["strata"]["palette"] == {"ivory-blue": 1}
    assert report["samples"][0]["deterministic_reencode"]["byte_identical"] is True
    assert report["samples"][0]["media"]["boundary_frame_exact"] is True

    (sample_dir / "prompt.txt").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prompt bytes"):
        generate_candidate(
            0,
            output_root=tmp_path,
            commit=TEST_COMMIT,
            deep_media=False,
        )


@pytest.mark.parametrize("value", [-1, config.MAX_CANDIDATES, True, 1.25])
def test_invalid_candidate_indices_fail_closed(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        config.candidate_plan(value)  # type: ignore[arg-type]

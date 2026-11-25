"""Deterministic unit and contract tests for Task 194."""

from __future__ import annotations

import collections
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core.base import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.corruption import Box, build_corruption_plan  # noqa: E402
from src.pipeline.pipeline import build_metadata, select_candidates  # noqa: E402
from src.pipeline.render import (  # noqa: E402
    encode_mp4,
    line_width,
    render_pair_frames,
    validate_decoded_pair,
)
from src.pipeline.source import Candidate  # noqa: E402


COMMIT = "a" * 40


def synthetic_boxes() -> list[Box]:
    return [Box(20.0 + index, 30.0 + index / 2, 40.0, 20.0) for index in range(60)]


def candidate(index: int = 0) -> Candidate:
    boxes = synthetic_boxes()
    plan = build_corruption_plan("known-sequence", 180, boxes, 320, 240)
    return Candidate(
        index=index,
        sample_id=f"Task_194_tracking_error_correction_{index:09d}",
        sequence_id="known-sequence",
        chunk="TRAIN_0",
        source_uri="s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_194_tracking_error_correction_data-pipeline/TRAIN_0/sequences/known-sequence/",
        frames_zip_uri="s3://__OMNI_TV2V_BUCKET__/raw/example.zip",
        annotation_uri="s3://__OMNI_TV2V_BUCKET__/raw/example.txt",
        window_start=180,
        num_source_frames=180,
        source_frame_indices=tuple(180 + 3 * value for value in range(60)),
        source_width=320,
        source_height=240,
        output_width=683,
        output_height=512,
        corruption=plan.to_metadata(),
        strata_metrics={
            "edge_clipped_frame_count": 0,
            "max_area_ratio": 0.02,
            "max_step_motion_diagonal_ratio": 0.03,
            "mean_area_ratio": 0.01,
            "mean_step_motion_diagonal_ratio": 0.02,
            "min_area_ratio": 0.005,
            "visible_gt_frame_count": 60,
        },
    )


class DeterminismTests(unittest.TestCase):
    def test_frozen_prompt_bytes(self) -> None:
        encoded = DEFAULT_CONFIG.prompt.encode("utf-8")
        self.assertEqual(len(encoded), 445)
        self.assertFalse(encoded.endswith(b"\n"))

    def test_known_seed_and_plan_vector(self) -> None:
        plan = build_corruption_plan("known-sequence", 180, synthetic_boxes(), 320, 240)
        self.assertEqual(
            plan.seed,
            "64effb735b521d0c7ba791d930549824e04ebb18bc02ab52794ab8c2ef06c121",
        )
        self.assertEqual(len(plan.episodes), 1)
        self.assertEqual(plan.episodes[0].type, "premature_disappearance")
        self.assertEqual(
            (plan.episodes[0].frame_start, plan.episodes[0].frame_end), (16, 38)
        )
        self.assertEqual(plan.corrupted_frame_ratio, 22 / 60)

    def test_seeded_contract_over_many_sequences(self) -> None:
        types: collections.Counter[str] = collections.Counter()
        episode_counts: collections.Counter[int] = collections.Counter()
        for index in range(1000):
            plan = build_corruption_plan(
                f"sequence-{index:04d}", index % 2 * 180, synthetic_boxes(), 320, 240
            )
            episode_counts[len(plan.episodes)] += 1
            self.assertGreaterEqual(plan.corrupted_frame_ratio, 0.30)
            self.assertLessEqual(plan.corrupted_frame_ratio, 0.70)
            self.assertTrue(
                all(
                    plan.input_boxes[frame] == synthetic_boxes()[frame]
                    for frame in range(10)
                )
            )
            for episode in plan.episodes:
                types[episode.type] += 1
                self.assertGreaterEqual(episode.frame_start, 10)
                if episode.type == "premature_disappearance":
                    self.assertGreaterEqual(episode.length, 10)
            if len(plan.episodes) == 2:
                self.assertGreater(
                    plan.episodes[1].frame_start, plan.episodes[0].frame_end
                )
        self.assertEqual(
            set(types),
            {
                "drift",
                "wrong_target_jump",
                "lag_or_freeze",
                "scale_distortion",
                "premature_disappearance",
            },
        )
        self.assertEqual(set(episode_counts), {1, 2})


class MetadataAndSelectionTests(unittest.TestCase):
    def test_metadata_1_2_and_fingerprint_semantics(self) -> None:
        item = candidate()
        metadata = build_metadata(
            candidate=item,
            corruption=item.corruption,
            commit=COMMIT,
            line_width_pixels=line_width(item.output_width, item.output_height),
            config=DEFAULT_CONFIG,
        )
        validate_metadata(
            metadata,
            sample_id=item.sample_id,
            expected_commit=COMMIT,
            require_1_2=True,
        )
        original = metadata["identity"]["sample_fingerprint"]
        changed_pipeline = copy.deepcopy(metadata)
        changed_pipeline["pipeline"]["version"] = "999"
        self.assertEqual(compute_sample_fingerprint(changed_pipeline), original)
        reordered = json.loads(json.dumps(metadata, sort_keys=True))
        self.assertEqual(compute_sample_fingerprint(reordered), original)
        changed_source = copy.deepcopy(metadata)
        changed_source["source"]["sample_id"] += "-changed"
        self.assertNotEqual(compute_sample_fingerprint(changed_source), original)
        changed_optional = copy.deepcopy(metadata)
        changed_optional["optional"]["source_window"]["frame_start"] = 0
        self.assertNotEqual(compute_sample_fingerprint(changed_optional), original)

    def test_selection_modes_and_validation(self) -> None:
        items = [candidate(index) for index in range(3)]
        self.assertEqual(
            [
                value.index
                for value in select_candidates(
                    items, num_samples=2, selected_indexes=[]
                )
            ],
            [0, 1],
        )
        self.assertEqual(
            [
                value.index
                for value in select_candidates(
                    items, num_samples=None, selected_indexes=[2, 0]
                )
            ],
            [0, 2],
        )
        with self.assertRaises(ValueError):
            select_candidates(items, num_samples=1, selected_indexes=[0])
        with self.assertRaises(ValueError):
            select_candidates(items, num_samples=None, selected_indexes=[3])
        with self.assertRaises(ValueError):
            select_candidates(items, num_samples=None, selected_indexes=[1, 1])

    def test_later_non_overlapping_window_is_valid(self) -> None:
        item = candidate()
        later = Candidate(
            **{
                **item.__dict__,
                "window_start": 360,
                "source_frame_indices": tuple(360 + 3 * value for value in range(60)),
            }
        )
        later.validate()


class RenderTests(unittest.TestCase):
    def test_pair_encoding_preserves_non_box_equality(self) -> None:
        height, width = 64, 96
        base = np.zeros((height, width, 3), dtype=np.uint8)
        base[:, :, 0] = np.arange(width, dtype=np.uint8)[None, :]
        base[:, :, 1] = np.arange(height, dtype=np.uint8)[:, None]
        base[:, :, 2] = 80
        bases = [base.copy() for _ in range(60)]
        target_boxes = [Box(20, 15, 30, 20) for _ in range(60)]
        input_boxes: list[Box | None] = list(target_boxes)
        for index in range(15, 40):
            input_boxes[index] = None
        rendered_input, rendered_target, masks = render_pair_frames(
            bases, input_boxes, target_boxes
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "input.mp4"
            target_path = root / "target.mp4"
            encode_mp4(rendered_input, input_path)
            encode_mp4(rendered_target, target_path)
            result = validate_decoded_pair(
                input_path,
                target_path,
                rendered_input,
                rendered_target,
                masks,
                codec_tolerance=3,
            )
        self.assertTrue(result["valid"])
        self.assertEqual(result["background_mismatch_pixels"], 0)


if __name__ == "__main__":
    unittest.main()

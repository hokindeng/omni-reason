from __future__ import annotations

import unittest

from src.pipeline.config import EVENT_OUTPUT_INDEX, OUTPUT_FRAMES, PROMPT
from src.pipeline.pipeline import (
    Candidate,
    FrameRecord,
    SourceSequence,
    appearance_overlap,
    candidate_source_indices,
    enumerate_source_candidates,
    quaternion_angle,
)


class PipelineUnitTests(unittest.TestCase):
    def test_prompt_defines_one_continuous_input(self) -> None:
        self.assertIn("single, chronological camera video", PROMPT)
        self.assertIn("Do not split the frame", PROMPT)

    def test_positive_indices_put_event_at_frozen_output_index(self) -> None:
        candidate = Candidate(
            label="loop_closure",
            source_key="tum:test",
            start_index=10,
            end_index=210,
            earlier_index=10,
            current_index=206,
            gap_seconds=20.0,
            distance_meters=0.1,
            orientation_degrees=5.0,
            eligible_history_frames=None,
            eligible_history_pairs=None,
            nearest_history_index=None,
            nearest_query_index=None,
            nearest_history_gap_seconds=None,
            nearest_history_distance_meters=None,
            nearest_history_orientation_degrees=None,
            appearance_max_pair_score=None,
            appearance_max_pair_query_output_index=None,
            appearance_max_pair_history_output_index=None,
            appearance_run3_score=None,
            appearance_run3_history_output_index=None,
            appearance_run3_direction=None,
            appearance_run5_score=None,
            appearance_run5_history_output_index=None,
            appearance_run5_direction=None,
        )
        indices = candidate_source_indices(candidate)
        self.assertEqual(len(indices), OUTPUT_FRAMES)
        self.assertEqual(indices[0], candidate.earlier_index)
        self.assertEqual(indices[EVENT_OUTPUT_INDEX], candidate.current_index)
        self.assertEqual(indices[-1], candidate.end_index)
        self.assertEqual(indices, sorted(set(indices)))

    def test_negative_indices_are_one_ordered_interval(self) -> None:
        candidate = Candidate(
            label="no_loop",
            source_key="tum:test",
            start_index=30,
            end_index=230,
            earlier_index=None,
            current_index=222,
            gap_seconds=None,
            distance_meters=None,
            orientation_degrees=None,
            eligible_history_frames=50,
            eligible_history_pairs=200,
            nearest_history_index=130,
            nearest_query_index=222,
            nearest_history_gap_seconds=10.0,
            nearest_history_distance_meters=2.0,
            nearest_history_orientation_degrees=45.0,
            appearance_max_pair_score=0.70,
            appearance_max_pair_query_output_index=96,
            appearance_max_pair_history_output_index=10,
            appearance_run3_score=0.68,
            appearance_run3_history_output_index=10,
            appearance_run3_direction=1,
            appearance_run5_score=0.67,
            appearance_run5_history_output_index=10,
            appearance_run5_direction=1,
        )
        indices = candidate_source_indices(candidate)
        self.assertEqual(len(indices), OUTPUT_FRAMES)
        self.assertEqual(indices[0], candidate.start_index)
        self.assertEqual(indices[EVENT_OUTPUT_INDEX], candidate.current_index)
        self.assertEqual(indices[-1], candidate.end_index)
        self.assertEqual(indices, sorted(set(indices)))

    def test_quaternion_angle_is_sign_invariant(self) -> None:
        identity = (0.0, 0.0, 0.0, 1.0)
        negated = tuple(-value for value in identity)
        self.assertAlmostEqual(quaternion_angle(identity, negated), 0.0)

    def test_appearance_overlap_thresholds_fail_closed(self) -> None:
        self.assertTrue(appearance_overlap(0.90, 0.10, 0.10))
        self.assertTrue(appearance_overlap(0.10, 0.85, 0.10))
        self.assertTrue(appearance_overlap(0.84, 0.10, 0.80))
        self.assertFalse(appearance_overlap(0.839, 0.849, 0.80))

    def test_negative_pose_screen_covers_visible_final_five_frames(self) -> None:
        frames = tuple(
            FrameRecord(
                source_index=index,
                source_id=f"{index / 10:.1f}",
                source_time_seconds=index / 10,
                member=f"rgb/{index:06d}.png",
                pose=(index * 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            )
            for index in range(151)
        )
        source = SourceSequence(
            sequence="test",
            archive_name="test.tgz",
            archive_root="test",
            frames=frames,
        )
        _, negatives = enumerate_source_candidates(source)
        self.assertEqual(len(negatives), 1)
        candidate = negatives[0]
        indices = candidate_source_indices(candidate)
        self.assertEqual(candidate.current_index, indices[EVENT_OUTPUT_INDEX])
        self.assertIn(candidate.nearest_query_index, indices[EVENT_OUTPUT_INDEX:])
        self.assertGreater(candidate.eligible_history_pairs, 0)
        self.assertGreater(candidate.nearest_history_distance_meters, 2.0)


if __name__ == "__main__":
    unittest.main()

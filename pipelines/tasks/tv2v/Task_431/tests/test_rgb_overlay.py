import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.pipeline import config
from src.pipeline.generation import (
    FrameGaze, GenerationError, render_gaze_target, validate_decoded_frames,
    encode_h264_video, decode_rgb_video, validate_visible_source_window,
    _validate_target_current_points, annotation_window_sha256,
    GazeObservation, prepare_labels_for_candidate,
)
from test_gate_b_scaffold import _labels, _input_frames, _candidate


class OverlayTests(unittest.TestCase):
    def test_production_accepts_classified_complete_gaze(self):
        observations = tuple(GazeObservation(i, 200 + i, 300, "Fixation") for i in range(81))
        labels = prepare_labels_for_candidate(_candidate(valid=81), observations)
        self.assertTrue(all(p.valid for p in labels))

    def test_production_rejects_nonzero_blink_even_before_valid_same_frame_row(self):
        rows = [GazeObservation(i, 200, 300, "Fixation") for i in range(81)]
        for state in ("Blink", "-", "unknown"):
            with self.subTest(state=state), self.assertRaisesRegex(GenerationError, "unclassified"):
                prepare_labels_for_candidate(
                    _candidate(valid=81), [GazeObservation(0, 600, 700, state), *rows]
                )

    def test_production_rejects_invalid_classified_row(self):
        rows = [GazeObservation(i, 200, 300, "Fixation") for i in range(81)]
        for xy in ((float('nan'), 300), (1280, 300), (200, -1)):
            with self.subTest(xy=xy), self.assertRaisesRegex(GenerationError, "invalid source"):
                prepare_labels_for_candidate(
                    _candidate(valid=81), [GazeObservation(0, *xy, "Saccade"), *rows]
                )

    def test_production_rejects_missing_frame_instead_of_interpolating(self):
        rows = [GazeObservation(i, 200, 300, "Fixation") for i in range(80)]
        with self.assertRaisesRegex(GenerationError, "every production frame"):
            prepare_labels_for_candidate(_candidate(valid=80), rows)

    def test_production_jump_ceiling_is_in_video_pixels(self):
        for step, accepted in ((160, True), (162, False)):
            rows = [GazeObservation(i, 200 + step * (i % 2), 300, "Saccade") for i in range(81)]
            if accepted:
                prepare_labels_for_candidate(_candidate(valid=81), rows)
            else:
                with self.assertRaisesRegex(GenerationError, "80 pixel"):
                    prepare_labels_for_candidate(_candidate(valid=81), rows)

    def test_production_quality_does_not_read_outside_window(self):
        rows = [GazeObservation(i, 200, 300, "Fixation") for i in range(81)]
        rows += [GazeObservation(-1, 600, 600, "Blink"), GazeObservation(81, 600, 600, "-")]
        prepare_labels_for_candidate(_candidate(valid=81), rows)

    def test_prompt_declares_one_cyan_color_and_opacity_only_fading(self):
        self.assertEqual(config.GAZE_COLOR_RGB, (0, 255, 255))
        self.assertIn(
            "same cyan color for every gaze point and connecting segment", config.PROMPT
        )
        self.assertIn("reducing opacity, not by changing color", config.PROMPT)
        self.assertIn("Do not encode gaze type or confidence using color", config.PROMPT)
        self.assertNotIn("orange", config.PROMPT)
        self.assertNotIn("gray", config.PROMPT)

    def test_rendering_and_color_validation_are_independent_of_source_state(self):
        labels = tuple(
            FrameGaze(i, i, 100 + i * 20, 200, state)
            for i, state in enumerate(("fixation", "saccade", "unknown"))
        )
        fixation_only = tuple(
            FrameGaze(p.relative_frame_index, p.source_frame_index, p.x, p.y, "fixation")
            for p in labels
        )
        frames = render_gaze_target(labels)
        np.testing.assert_array_equal(frames, render_gaze_target(fixation_only))
        for i, point in enumerate(labels):
            self.assertEqual(tuple(frames[i, point.y, point.x]), config.GAZE_COLOR_RGB)
        # Sample the history disk outside the overlapping connecting line.
        # Repeated alpha-composited primitives can saturate at their overlap.
        faded = frames[2, 203, 100]
        self.assertEqual(int(faded[0]), 0)
        self.assertGreater(int(faded[1]), 0)
        self.assertLess(int(faded[1]), 255)
        self.assertEqual(int(faded[1]), int(faded[2]))
        _validate_target_current_points(frames, labels, frames)
        # Retain measured state in provenance, not in the visible answer.
        self.assertNotEqual(
            annotation_window_sha256(labels), annotation_window_sha256(fixation_only)
        )

    def test_current_point_validator_rejects_legacy_orange_and_gray(self):
        labels = (FrameGaze(0, 0, 100, 200, "unknown"),)
        expected = render_gaze_target(labels)
        for color in ((255, 165, 0), (160, 160, 160)):
            with self.subTest(color=color):
                wrong = expected.copy()
                wrong[0, 197:204, 97:104] = color
                with self.assertRaisesRegex(GenerationError, "not cyan"):
                    _validate_target_current_points(wrong, labels, expected)

    def test_privacy_black_frame_is_rejected_without_repair(self):
        rgb = _input_frames()
        rgb[40] = 15
        before = rgb.copy()
        with self.assertRaisesRegex(GenerationError, "blank frames: 40"):
            validate_visible_source_window(rgb)
        np.testing.assert_array_equal(rgb, before)

    def test_nonblank_boundary_is_not_rejected(self):
        rgb = _input_frames()
        rgb[40] = 15
        rgb[40, 0, 0, 0] = 16
        validate_visible_source_window(rgb)

    def test_preserves_scene_and_source_array(self):
        rgb = _input_frames()
        original = rgb.copy()
        labels = _labels()
        target = render_gaze_target(labels, rgb)
        support = np.any(render_gaze_target(labels) != 0, axis=3)
        np.testing.assert_array_equal(rgb, original)
        np.testing.assert_array_equal(target[~support], rgb[~support])
        self.assertFalse(np.array_equal(target, rgb))

    def test_missing_gaze_keeps_rgb_without_inventing_points(self):
        labels = tuple(FrameGaze(i, i, None, None, None) for i in range(81))
        rgb = _input_frames()
        np.testing.assert_array_equal(render_gaze_target(labels, rgb), rgb)

    def test_raw_background_and_erased_points_fail(self):
        rgb, labels = _input_frames(), _labels()
        target = render_gaze_target(labels, rgb)
        wrong = target.copy()
        wrong[:, :32, :32] = 0
        with self.assertRaises(GenerationError):
            validate_decoded_frames(wrong, wrong, role='target', labels=labels, source_frames=rgb)
        with self.assertRaises(GenerationError):
            validate_decoded_frames(wrong, target, role='target', labels=labels, source_frames=rgb)
        with self.assertRaises(GenerationError):
            validate_decoded_frames(rgb, target, role='target', labels=labels, source_frames=rgb)

    def test_encoded_overlay_validates(self):
        rgb, labels = _input_frames(), _labels()
        target = render_gaze_target(labels, rgb)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'target.mp4'
            encode_h264_video(target, path)
            validate_decoded_frames(decode_rgb_video(path), target, role='target',
                                    labels=labels, source_frames=rgb)

    def test_frame_swap_and_shifted_marker_fail(self):
        rgb, labels = _input_frames(), _labels()
        target = render_gaze_target(labels, rgb)
        wrong = target.copy()
        wrong[[0, 40]] = wrong[[40, 0]]
        with self.assertRaises(GenerationError):
            validate_decoded_frames(wrong, target, role='target', labels=labels, source_frames=rgb)
        shifted = tuple(FrameGaze(p.relative_frame_index, p.source_frame_index,
                                 p.x + 1, p.y, p.state) if p.valid else p for p in labels)
        with self.assertRaises(GenerationError):
            validate_decoded_frames(render_gaze_target(shifted, rgb), target,
                                    role='target', labels=labels, source_frames=rgb)

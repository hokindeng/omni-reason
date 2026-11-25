from __future__ import annotations

import tempfile
import unittest
import sys
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.camera import build_prompt  # noqa: E402
from src.pipeline.candidates import ShotSegment, candidate_from_index  # noqa: E402
from src.pipeline.composition import (  # noqa: E402
    IneligibleCandidateError,
    PersonBox,
    _evaluate_plan,
    _segment_composition,
    select_target_cameras,
)
from src.pipeline.config import (  # noqa: E402
    CAMERAS,
    CAMERA_CONFIGURATIONS,
    CORRECTION_REGRESSION_CANDIDATES,
    GATE_B_SCREENING_SCENES,
    MAX_ELEVATION_PERCENTILE,
    MIN_FULL_FRAME_LIMITED_Y_MEAN,
    MIN_PERFORMER_ROI_LIMITED_Y_MEAN,
    SCENES_PER_CONFIGURATION,
    VISUAL_ANALYSIS_SIZE,
)
from src.pipeline.visual import (
    VideoVisualAnalyzer,
    segment_visual_metrics,
)  # noqa: E402


def box(
    left: float = 0.32,
    top: float = 0.18,
    right: float = 0.68,
    bottom: float = 0.82,
) -> PersonBox:
    return PersonBox(0.9, left, top, right, bottom)


class FakeDetector:
    def detect_video(
        self, video_path: Path, frame_indices: tuple[int, ...]
    ) -> dict[int, PersonBox | None]:
        camera_number = int(video_path.stem.removeprefix("cam"))
        offset = (camera_number - 1) * 0.003
        return {
            frame: box(0.32 + offset, 0.18, 0.68 + offset, 0.82)
            for frame in frame_indices
        }


class BadInputDetector(FakeDetector):
    def detect_video(
        self, video_path: Path, frame_indices: tuple[int, ...]
    ) -> dict[int, PersonBox | None]:
        if video_path.stem == "cam02":
            return {frame: box(0.76, 0.70, 0.995, 0.998) for frame in frame_indices}
        return super().detect_video(video_path, frame_indices)


class FakeVisualAnalyzer:
    def __init__(
        self,
        *,
        dark_cameras: tuple[str, ...] = (),
        motion_by_camera: dict[str, float] | None = None,
    ):
        self.dark_cameras = set(dark_cameras)
        self.motion_by_camera = motion_by_camera or {}

    def analyze_segment(
        self,
        video_path: Path,
        segment: ShotSegment,
        detections: dict[int, PersonBox | None],
    ) -> dict[str, object]:
        camera = video_path.stem
        brightness = 30.0 if camera in self.dark_cameras else 80.0
        motion = float(self.motion_by_camera.get(camera, 0.0))
        return visual(brightness=brightness, motion=motion)


def visual(*, brightness: float = 80.0, motion: float = 0.0) -> dict[str, object]:
    return {
        "limited_range_y": {
            "anchor_frames": [0, 20, 40],
            "full_frame_means": [brightness, brightness, brightness],
            "performer_roi_means": [brightness, brightness, brightness],
            "minimum_full_frame_mean": brightness,
            "minimum_performer_roi_mean": brightness,
        },
        "visible_motion": {
            "metric": "median_adjacent_frame_p75_absolute_limited_y_delta",
            "score": motion,
            "adjacent_pair_count": 40,
        },
    }


def trajectory(motion_class: str = "locked") -> dict[str, object]:
    return {"motion_class": motion_class}


def extrinsics() -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for frame in range(81):
        result[f"frame{frame}"] = {
            camera: ("[[1,0,0,0],[0,1,0,0],[0,0,1,0]," f"[0,0,{camera_number},1]]")
            for camera_number, camera in enumerate(CAMERAS, start=1)
        }
    return result


class CompositionPolicyTests(unittest.TestCase):
    def test_gate_b_screening_pool_has_eight_fixed_strata(self) -> None:
        self.assertEqual(set(GATE_B_SCREENING_SCENES), set(CAMERA_CONFIGURATIONS))
        for configuration_index, configuration in enumerate(CAMERA_CONFIGURATIONS):
            strata = GATE_B_SCREENING_SCENES[configuration]
            self.assertEqual(set(strata), {"early_three_shot", "late_two_shot"})
            for stratum, expected_shots in (
                ("early_three_shot", 3),
                ("late_two_shot", 2),
            ):
                self.assertEqual(len(strata[stratum]), 6)
                for scene_number in strata[stratum]:
                    index = configuration_index * SCENES_PER_CONFIGURATION * len(
                        CAMERAS
                    ) + (scene_number - 1) * len(CAMERAS)
                    self.assertEqual(
                        len(candidate_from_index(index).segments), expected_shots
                    )

    def test_centered_human_scale_framing_is_accepted(self) -> None:
        segment = ShotSegment("cam01", 0, 40)
        result = _segment_composition(
            camera="cam01",
            segment=segment,
            detections={0: box(), 20: box(), 40: box()},
            elevation_percentile=0.33,
            visual=visual(),
            trajectory=trajectory(),
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["rejections"], [])

    def test_legacy_gate_b_edge_framing_is_rejected(self) -> None:
        segment = ShotSegment("legacy-cam08", 40, 80)
        detections = {
            40: box(0.430010, 0.693709, 0.750142, 0.998585),
            60: box(0.607497, 0.721568, 0.911245, 0.997818),
            80: box(0.798840, 0.769092, 0.995233, 0.997168),
        }
        result = _segment_composition(
            camera="legacy-cam08",
            segment=segment,
            detections=detections,
            elevation_percentile=0.50,
            visual=visual(),
            trajectory=trajectory(),
        )
        self.assertFalse(result["accepted"])
        self.assertIn("performer_touches_horizontal_safe_margin", result["rejections"])
        self.assertIn("performer_touches_vertical_safe_margin", result["rejections"])
        self.assertIn("performer_off_center_horizontally", result["rejections"])
        self.assertIn("performer_off_center_vertically", result["rejections"])

    def test_high_overhead_height_is_rejected_even_if_centered(self) -> None:
        segment = ShotSegment("cam10", 0, 40)
        result = _segment_composition(
            camera="cam10",
            segment=segment,
            detections={0: box(), 20: box(), 40: box()},
            elevation_percentile=MAX_ELEVATION_PERCENTILE + 0.01,
            visual=visual(),
            trajectory=trajectory(),
        )
        self.assertFalse(result["accepted"])
        self.assertEqual(result["rejections"], ["overhead_camera_height"])

    def test_selection_uses_distinct_non_input_non_overhead_cameras(self) -> None:
        candidate = candidate_from_index(4_241)
        with tempfile.TemporaryDirectory() as temporary:
            videos = Path(temporary)
            (
                resolved,
                input_compositions,
                compositions,
                selection_audit,
            ) = select_target_cameras(
                candidate=candidate,
                scene_videos=videos,
                extrinsics=extrinsics(),
                detector=FakeDetector(),
                visual_analyzer=FakeVisualAnalyzer(),
            )
        self.assertNotIn(resolved.source_camera, resolved.target_cameras)
        self.assertEqual(
            len(set(resolved.target_cameras)), len(resolved.target_cameras)
        )
        self.assertTrue(all(item["accepted"] for item in compositions))
        self.assertTrue(all(item["accepted"] for item in input_compositions))
        self.assertTrue(selection_audit["selected_plan"]["accepted"])
        self.assertTrue(
            all(
                item["elevation_percentile"] <= MAX_ELEVATION_PERCENTILE
                for item in compositions
            )
        )

    def test_unacceptable_input_camera_excludes_candidate(self) -> None:
        candidate = candidate_from_index(4_241)
        self.assertEqual(candidate.source_camera, "cam02")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(
                IneligibleCandidateError, "input camera is unacceptable"
            ):
                select_target_cameras(
                    candidate=candidate,
                    scene_videos=Path(temporary),
                    extrinsics=extrinsics(),
                    detector=BadInputDetector(),
                    visual_analyzer=FakeVisualAnalyzer(),
                )

    def test_dark_input_is_rejected_at_exact_limited_y_thresholds(self) -> None:
        segment = ShotSegment("cam01", 0, 40)
        result = _segment_composition(
            camera="cam01",
            segment=segment,
            detections={0: box(), 20: box(), 40: box()},
            elevation_percentile=0.33,
            visual=visual(
                brightness=min(
                    MIN_FULL_FRAME_LIMITED_Y_MEAN,
                    MIN_PERFORMER_ROI_LIMITED_Y_MEAN,
                )
                - 0.01
            ),
            trajectory=trajectory(),
        )
        self.assertFalse(result["accepted"])
        self.assertIn("full_frame_too_dark", result["rejections"])
        self.assertIn("performer_roi_too_dark", result["rejections"])

    def test_declared_motion_must_be_visible_in_pixels(self) -> None:
        segment = ShotSegment("cam01", 0, 40)
        result = _segment_composition(
            camera="cam01",
            segment=segment,
            detections={0: box(), 20: box(), 40: box()},
            elevation_percentile=0.33,
            visual=visual(motion=0.0),
            trajectory=trajectory("dolly"),
        )
        self.assertFalse(result["accepted"])
        self.assertIn("described_camera_motion_not_visible", result["rejections"])

    def test_plan_rejects_static_target_that_replaces_coherent_input_motion(
        self,
    ) -> None:
        def composition(
            camera: str, elevation: float, motion: float, motion_class: str
        ) -> dict[str, object]:
            return {
                "camera": camera,
                "quality_score": 0.5,
                "median_subject_height_ratio": 0.48,
                "elevation_percentile": elevation,
                "trajectory": trajectory(motion_class),
                "visual": visual(motion=motion),
            }

        inputs = (
            composition("cam01", 0.10, 5.0, "dolly"),
            composition("cam01", 0.10, 5.0, "dolly"),
            composition("cam01", 0.10, 5.0, "dolly"),
        )
        targets = (
            composition("cam02", 0.30, 0.0, "locked"),
            composition("cam03", 0.45, 0.0, "locked"),
            composition("cam04", 0.60, 0.0, "locked"),
        )
        result = _evaluate_plan(
            cameras=("cam02", "cam03", "cam04"),
            input_compositions=inputs,
            target_compositions=targets,
            cut_before_frames=(25, 53),
        )
        self.assertFalse(result["accepted"])
        self.assertIn(
            "target_materially_reduces_visible_camera_motion",
            result["rejections"],
        )
        self.assertIn(
            "target_replaces_coherent_input_motion_with_static_shots",
            result["rejections"],
        )

    def test_each_target_shot_must_retain_input_motion(self) -> None:
        def composition(
            camera: str, elevation: float, motion: float, motion_class: str
        ) -> dict[str, object]:
            return {
                "camera": camera,
                "quality_score": 0.5,
                "median_subject_height_ratio": 0.48,
                "elevation_percentile": elevation,
                "trajectory": trajectory(motion_class),
                "visual": visual(motion=motion),
            }

        inputs = (
            composition("cam07", 0.10, 8.0, "dolly"),
            composition("cam07", 0.10, 3.0, "dolly"),
            composition("cam07", 0.10, 1.0, "locked"),
        )
        targets = (
            composition("cam09", 0.30, 5.0, "dolly"),
            composition("cam06", 0.45, 3.0, "lateral_track"),
            composition("cam10", 0.60, 0.0, "locked"),
        )
        result = _evaluate_plan(
            cameras=("cam09", "cam06", "cam10"),
            input_compositions=inputs,
            target_compositions=targets,
            cut_before_frames=(25, 53),
        )
        self.assertFalse(result["accepted"])
        self.assertIn(
            "target_shot_materially_reduces_input_visible_motion",
            result["shot_values"][0]["rejections"],
        )
        self.assertEqual(
            result["shot_values"][0]["target_input_visible_motion_ratio"],
            0.625,
        )

    def test_limited_y_metrics_measure_anchor_exposure_and_broad_motion(self) -> None:
        frames = np.full(
            (81, VISUAL_ANALYSIS_SIZE, VISUAL_ANALYSIS_SIZE), 64, dtype=np.uint8
        )
        frames[1::2, :, :] = 72
        segment = ShotSegment("cam01", 0, 40)
        detections = {0: box(), 20: box(), 40: box()}
        result = segment_visual_metrics(frames, segment, detections)
        self.assertEqual(result["limited_range_y"]["minimum_full_frame_mean"], 64.0)
        self.assertEqual(result["visible_motion"]["score"], 8.0)

    def test_decoder_preserves_limited_range_black_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            video = Path(temporary) / "black.mp4"
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=1280x1280:r=15:d=5.4",
                    "-frames:v",
                    "81",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    "libx264",
                    str(video),
                ],
                check=True,
            )
            segment = ShotSegment("cam01", 0, 80)
            detections = {0: box(), 40: box(), 80: box()}
            result = VideoVisualAnalyzer().analyze_segment(video, segment, detections)
        self.assertEqual(
            result["limited_range_y"]["full_frame_means"], [16.0, 16.0, 16.0]
        )
        self.assertEqual(result["visible_motion"]["score"], 0.0)

    def test_correction_regression_scope_is_exact(self) -> None:
        self.assertEqual(
            CORRECTION_REGRESSION_CANDIDATES,
            (62, 11422, 13385, 15950, 16215, 37006, 79602, 135439),
        )

    def test_prompt_is_concise_and_preserves_the_exact_shot_plan(self) -> None:
        prompt = build_prompt(
            {
                "shot_count": 2,
                "cut_before_frames": [41],
                "segments": [
                    {
                        "start_frame": 0,
                        "end_frame": 40,
                        "movement_description": "hold a locked-off viewpoint",
                        "composition": {
                            "shot_scale": "balanced full-body performer view",
                            "viewpoint": "eye-level human-operated viewpoint",
                        },
                    },
                    {
                        "start_frame": 41,
                        "end_frame": 80,
                        "movement_description": "use a smooth forward dolly move",
                        "composition": {
                            "shot_scale": "medium-full performer view",
                            "viewpoint": "slightly low human-operated viewpoint",
                        },
                    },
                ],
            }
        )
        self.assertEqual(
            prompt,
            """Create one synchronized 81-frame, 15-fps target video from the input, following this 2-shot plan.

Shot 1, frames 1\u201341:
Balanced full-body performer view, eye-level angle.
Hold a locked-off viewpoint.
Hard cut before frame 42.

Shot 2, frames 42\u201381:
Medium-full performer view, slightly low angle.
Use a smooth forward dolly move.

Preserve subject identity, scene, action, chronology, and frame timing; change only camera viewpoint, framing, and movement. Keep one full-frame view throughout; use only the listed hard cuts. No invented or reordered events; no duplicated, dropped, or interpolated frames; no slow motion, mosaics, split screens, option grids, labels, borders, or UI.""",
        )
        self.assertLess(len(prompt), 700)
        self.assertEqual(prompt.count("Keep one full-frame view"), 1)


if __name__ == "__main__":
    unittest.main()

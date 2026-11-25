"""Regression checks for whole-scene and stride-one window selection."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from src.pipeline.pipeline import PipelineConfig, TaskPipeline, build_window_candidates, _metadata
from test_bsrsc_source_delta import MetadataRegressionTests


class WindowTests(unittest.TestCase):
    def test_all_windows_have_aligned_unique_source_identity(self):
        base = MetadataRegressionTests._carla_scene()
        scenes = [replace(base, scene=f"seq_{i}") for i in range(250)]
        windows = build_window_candidates(scenes)
        self.assertEqual(len(windows), 1500)
        self.assertEqual(len({w.stable_key for w in windows}), 1500)
        self.assertEqual(windows[0].frame_ids, tuple(f"{i:04d}" for i in range(5)))
        self.assertEqual(windows[5].frame_ids, tuple(f"{i:04d}" for i in range(5, 10)))
        self.assertEqual(windows[6].stable_key, "train/Carla_town01/seq_1/frames_0000_0004")
        self.assertEqual(len(base.frame_ids), 10)

    def test_bs_rsc_scenes_are_not_windowed(self):
        base = MetadataRegressionTests._carla_scene()
        self.assertEqual(build_window_candidates([replace(base, dataset="BS-RSC")]), [])

    def test_selection_retains_each_modes_original_index_base(self):
        base = MetadataRegressionTests._carla_scene()
        config = PipelineConfig(Path("/raw"), Path("/output"), candidate_indices=(0,), mode="carla-windows")
        pipeline = TaskPipeline(config)
        selected = pipeline._select(list(enumerate(build_window_candidates([base]))))
        self.assertEqual(selected[0][0], 0)
        self.assertEqual(len(selected), 1)
        with self.assertRaisesRegex(ValueError, "starting at 1"):
            replace(config, mode="scenes").validate()
        with self.assertRaisesRegex(ValueError, "unavailable"):
            replace_pipeline = TaskPipeline(replace(config, candidate_indices=(6,)))
            replace_pipeline._select(list(enumerate(build_window_candidates([base]))))

    def test_window_metadata_matches_source_window_and_not_whole_scene(self):
        base = MetadataRegressionTests._carla_scene()
        window = build_window_candidates([base])[5]
        media = {"width": 640, "height": 448, "fps": 20.0, "num_frames": 5}
        with patch("src.pipeline.pipeline.video_metadata", return_value=media):
            metadata = _metadata("Task_119_rolling_shutter_correction_000000005",
                                 window, Path("input.mp4"), Path("target.mp4"))
        self.assertEqual(metadata["source"]["sample_id"], base.stable_key + "/frames_0005_0009")
        self.assertTrue(metadata["source"]["uri"].endswith("/seq_1/0005_rs.png-0009_rs.png"))
        self.assertEqual(metadata["optional"]["source_window"]["scene"], "seq_1")
        self.assertEqual(metadata["optional"]["source_window"]["num_frames"], 5)
        self.assertEqual(metadata["pipeline"]["version"], "1.2.0-full-window-expansion")


if __name__ == "__main__":
    unittest.main()

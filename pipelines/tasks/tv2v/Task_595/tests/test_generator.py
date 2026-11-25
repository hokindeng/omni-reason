from __future__ import annotations

import sys
import unittest
from collections import OrderedDict
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata  # noqa: E402
from src import config  # noqa: E402
from src.generator import _build_metadata  # noqa: E402
from src.source import PROMPT_POLICY, Candidate  # noqa: E402


class GeneratorTests(unittest.TestCase):
    def test_sample_id_preserves_source_row_index(self) -> None:
        self.assertEqual(config.sample_id(931), config.TASK_PREFIX + "_000000931")

    def test_metadata_binds_source_condition_and_commit(self) -> None:
        candidate = Candidate(2, "row-000002-abcdef123456", "a" * 64, "b" * 64, "c" * 64, "Demo", "direct_animation", "Create a Manim animation.")
        commit = "d" * 40
        input_media = OrderedDict([("file", "input_video.mp4"), ("width", 1920), ("height", 1080), ("fps", 30.0), ("num_frames", 75)])
        target_media = OrderedDict([("file", "target_video.mp4"), ("width", 1920), ("height", 1080), ("fps", 30.0), ("num_frames", 75)])
        facts = {
            "fps_fraction": "30/1", "codec": "h264", "pixel_format": "yuv420p", "audio_streams": 0,
            "first_frame_rgb_sha256": "e" * 64, "last_frame_rgb_sha256": "f" * 64,
            "decoded_sequence_sha256": "1" * 64, "unique_decoded_frames": 10,
            "minimum_rgb_stdev": 2.0, "nonblank_frame_fraction": 1.0,
        }
        metadata = _build_metadata(
            candidate=candidate,
            commit=commit,
            input_media=input_media,
            target_media=target_media,
            input_facts=facts,
            target_facts={**facts, "decoded_sequence_sha256": "2" * 64},
            render_order={"policy": "text-first-math-second-v1", "source_code_sha256": "c" * 64, "transformed_code_sha256": "9" * 64, "text_base_expressions": ["title"], "source_play_calls": 2, "text_play_calls": 1, "math_play_calls": 1},
            split={"method": "semantic-text-first-boundary", "decoded_frames": 150, "split_marker_seconds": 2.5, "split_frame": 75, "input_frames": 75, "target_frames": 75, "source_full_video_sha256": "3" * 64, "source_input_endpoint_rgb_sha256": "4" * 64, "source_target_start_rgb_sha256": "4" * 64},
            artifacts={"input_video.mp4": "6" * 64, "target_video.mp4": "7" * 64, "prompt.txt": "8" * 64},
        )
        validate_metadata(metadata, sample_id=config.sample_id(2), expected_commit=commit)
        self.assertEqual(metadata["source"]["uri"], config.SOURCE_URI)
        self.assertEqual(metadata["optional"]["source_binding"]["raw_version_id"], config.SOURCE_VERSION_ID)
        self.assertEqual(metadata["optional"]["source_binding"]["prompt_transformations"], [])
        self.assertEqual(metadata["optional"]["prompt_policy"], PROMPT_POLICY)
        self.assertEqual(metadata["optional"]["render_order"]["policy"], "text-first-math-second-v1")
        self.assertEqual(len(metadata["optional"]["condition_key_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()

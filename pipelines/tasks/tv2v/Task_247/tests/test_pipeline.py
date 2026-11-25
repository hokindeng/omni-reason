import unittest
import numpy as np
from src.pipeline.config import PROMPT, SAMPLE_KEYS, SOURCE_REVISION, source_url
from src.pipeline.source import load_aligned_pair
from src.pipeline.renderer import render_frame, robust_bounds, viewport_sequence


class PipelineTests(unittest.TestCase):
    def test_frozen_validation_ids_are_unique(self) -> None:
        self.assertEqual((len(SAMPLE_KEYS), len(set(SAMPLE_KEYS))), (8, 8))

    def test_urls_are_public_and_revision_pinned(self) -> None:
        url = source_url("001", "input")
        self.assertIn(SOURCE_REVISION, url)
        self.assertNotIn("token", url.lower())

    def test_prompt_states_roles_and_non_copy_semantics(self) -> None:
        for phrase in ("Input", "Target", "current", "IR-drop", "not a copy"):
            self.assertIn(phrase, PROMPT)

    def test_robust_bounds_are_ordered(self) -> None:
        low, high = robust_bounds(np.arange(100, dtype=np.float32).reshape(10, 10))
        self.assertLess(low, high)

    def test_spatial_scan_changes_frames_and_preserves_shared_path(self) -> None:
        field = np.arange(10000, dtype=np.float32).reshape(100, 100)
        path = viewport_sequence(field.shape)
        self.assertEqual(len(path), 24)
        self.assertNotEqual(path[0], path[-1])
        first = render_frame(field, title="INPUT", unit="current", bounds=robust_bounds(field),
                             viewport=path[0], frame_index=0)
        last = render_frame(field, title="INPUT", unit="current", bounds=robust_bounds(field),
                            viewport=path[-1], frame_index=23)
        self.assertFalse(np.array_equal(first, last))


if __name__ == "__main__":
    unittest.main()

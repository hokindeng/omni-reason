import json
from pathlib import Path
import tempfile
import unittest

from src.pipeline.config import FPS, NUM_FRAMES, PROMPT, REVISION
from src.pipeline.source import canonical_url, load_manifest


class ContractTest(unittest.TestCase):
    def test_prompt_and_media_constants(self):
        self.assertEqual((NUM_FRAMES, FPS), (81, 15))
        self.assertIn("depth_m=0.1*", PROMPT)
        self.assertTrue(PROMPT.endswith("\n"))

    def test_revision_bound_url(self):
        url = canonical_url("train/IPD_Gaussian/Map/scene_000001", "cam_00_rgb.mp4")
        self.assertIn(REVISION, url)
        self.assertTrue(url.endswith("cam_00_rgb.mp4?download=true"))

    def test_reject_wrong_manifest_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(json.dumps({"schema": "wrong"}))
            with self.assertRaises(ValueError): load_manifest(path, "validation")


if __name__ == "__main__": unittest.main()

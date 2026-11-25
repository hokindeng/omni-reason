import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample_directory
from core.sample import build_sample, verify_existing_sample
from src.pipeline.inventory import canonical_sha256


class SampleTest(unittest.TestCase):
    def setUp(self):
        self.commit = "a" * 40

    def make_fixture(self, root: Path):
        relative = {}
        raw = []
        for offset, view in enumerate(("top", "left", "right")):
            path = root / f"{view}.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                f"testsrc2=size=64x48:rate=30,eq=brightness={offset / 10}",
                "-frames:v", "4", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-y", str(path),
            ], check=True)
            relative[view] = {
                "relative_path": path.relative_to(root).as_posix(),
                "from_timestamp": 0.0,
                "to_timestamp": 4 / 30,
            }
            raw.append({
                "relative_path": path.relative_to(root).as_posix(),
                "s3_uri": f"s3://__OMNI_TV2V_BUCKET__/raw/task421/{view}.mp4",
                "version_id": f"version-{view}",
                "sha256": "b" * 64,
                "bytes": path.stat().st_size,
            })
        candidate = {
            "candidate_index": 0,
            "episode_index": 0,
            "garment_stratum": "top_short",
            "direction": "left-to-right",
            "input_view": "left",
            "target_view": "right",
            "length": 4,
            "fps": 30,
            "width": 64,
            "height": 48,
            "reference": relative["top"],
            "input": relative["left"],
            "target": relative["right"],
        }
        inventory = {
            "inventory_sha256": "c" * 64,
            "task421_inventory_sha256": "d" * 64,
            "raw_objects": raw,
        }
        return candidate, inventory

    def test_builds_reference_video_sample_and_detects_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate, inventory = self.make_fixture(root)
            output_root = root / "output"
            sample = build_sample(
                candidate=candidate, inventory=inventory, source_root=root,
                output_root=output_root, producing_commit=self.commit,
            )
            validate_sample_directory(sample, expected_commit=self.commit)
            self.assertTrue((sample / "reference/reference_video.mp4").is_file())
            metadata = json.loads((sample / "metadata.json").read_text())
            self.assertEqual(metadata["task"]["modality"], "rv2v")
            self.assertEqual(metadata["optional"]["direction"], "left-to-right")
            self.assertEqual(
                verify_existing_sample(
                    candidate=candidate, inventory=inventory, output_root=output_root,
                    producing_commit=self.commit,
                ),
                sample,
            )
            with (sample / "reference/reference_video.mp4").open("ab") as handle:
                handle.write(b"drift")
            with self.assertRaisesRegex(ValueError, "reference byte count differs|encoded payload drift"):
                verify_existing_sample(
                    candidate=candidate, inventory=inventory, output_root=output_root,
                    producing_commit=self.commit,
                )


if __name__ == "__main__":
    unittest.main()

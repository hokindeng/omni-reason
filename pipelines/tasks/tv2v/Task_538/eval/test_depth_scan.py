from __future__ import annotations

import hashlib
import importlib.util
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


TASK_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "task538_scan_depth_validity", TASK_ROOT / "scripts" / "scan_depth_validity.py"
)
assert SPEC and SPEC.loader
SCAN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCAN)


class Task538DepthScanTests(unittest.TestCase):
    def test_window_rejects_one_frame_below_validity_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            raw_root = Path(temporary)
            archive_path = raw_root / "Env" / "Data_easy" / "depth_lcam_front.zip"
            archive_path.parent.mkdir(parents=True)
            valid = np.ones((640, 640), dtype="<f4")
            invalid = valid.copy()
            invalid[:64] = 0.0
            payloads = {}
            for label, depth in (("valid", valid), ("invalid", invalid)):
                stream = io.BytesIO()
                Image.fromarray(depth[..., None].view("u1"), mode="RGBA").save(stream, format="PNG")
                payloads[label] = stream.getvalue()
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as target:
                target.writestr("Env/Data_easy/P000/pose_lcam_front.txt", "0 0 0 0 0 0 1\n" * 50)
                for frame_id in range(50):
                    target.writestr(
                        f"Env/Data_easy/P000/depth_lcam_front/{frame_id:06d}_lcam_front_depth.png",
                        payloads["invalid" if frame_id == 17 else "valid"],
                    )
            archive = {
                "path": "Env/Data_easy/depth_lcam_front.zip",
                "bytes": archive_path.stat().st_size,
                "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            }
            row = {
                "source_id": "Env/Data_easy/P000",
                "environment": "Env",
                "difficulty": "easy",
                "trajectory": "P000",
                "split": "train",
                "first_frame_id": 0,
                "last_frame_id": 49,
                "synchronized_frame_count": 50,
            }
            group, windows = SCAN.inspect_group(
                "Env/Data_easy", archive, [row], raw_root
            )
            self.assertEqual(group, "Env/Data_easy")
            self.assertEqual(len(windows), 1)
            self.assertFalse(windows[0]["accepted"])
            self.assertAlmostEqual(windows[0]["minimum_valid_depth_fraction"], 0.9)
            self.assertEqual(
                windows[0]["rejection_reason"],
                "frame-below-valid-depth-threshold",
            )


if __name__ == "__main__":
    unittest.main()

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import sys


TASK_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = TASK_ROOT / "design" / "start_raw_manifest.json"
SCRIPT = TASK_ROOT / "scripts" / "generate.py"
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import load_windows, select_validation
from src.pipeline.start_plan import TASK_ID, TASK_NAME
from src.pipeline.generation import validate_browser_video_probe


class StartPlanTests(unittest.TestCase):
    def test_browser_video_contract_accepts_avc1_high(self):
        validate_browser_video_probe({
            "codec": "h264",
            "codec_tag": "avc1",
            "profile": "High",
            "pixel_format": "yuv420p",
            "level": 50,
            "container": "mov,mp4,m4a,3gp,3g2,mj2",
        })

    def test_browser_video_contract_rejects_lossless_high444(self):
        with self.assertRaises(ValueError):
            validate_browser_video_probe({
                "codec": "h264",
                "codec_tag": "avc1",
                "profile": "High 4:4:4 Predictive",
                "pixel_format": "yuv420p",
                "level": 50,
                "container": "mov,mp4,m4a,3gp,3g2,mj2",
            })

    def test_plan_is_read_only_and_preserves_rv2v_contract(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            before = set(Path(temporary_directory).iterdir())
            completed = subprocess.run(
                [
                    "python3",
                    str(SCRIPT),
                    "--plan-only",
                    "--manifest",
                    str(MANIFEST),
                ],
                check=True,
                capture_output=True,
                text=True,
                cwd=temporary_directory,
            )
            after = set(Path(temporary_directory).iterdir())

        plan = json.loads(completed.stdout)
        self.assertEqual(before, after)
        self.assertEqual(plan["task_id"], "Task_303")
        self.assertEqual(plan["modality"], "rv2v")
        self.assertEqual(plan["status"], "VALIDATION_IMPLEMENTED")
        self.assertEqual(plan["frame_contract"]["mask_frames"], [68, 92])
        self.assertIn("third-person reference video", plan["prompt"])
        self.assertEqual(
            plan["gate_b_draft"]["machine_audited_candidate_pool"], 24
        )
        self.assertEqual(
            plan["gate_b_draft"]["formal_validation_selection"], 8
        )

    def test_mode_is_required(self):
        completed = subprocess.run(
            ["python3", str(SCRIPT), "--manifest", str(MANIFEST)],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("one of the arguments", completed.stderr)

    def test_candidate_census_and_formal_selection(self):
        annotation = Path(
            "__OMNI_WORKSPACE_HOME__/Desktop/python/vendor/ENIGMA-360/annotations/raw_json/43.json"
        )
        if not annotation.exists():
            self.skipTest("local pinned annotation fixture is unavailable")
        windows = load_windows(annotation)
        selected = select_validation(windows, TASK_ROOT / "design" / "gate_b_selection.json")
        self.assertEqual(len(windows), 24)
        self.assertEqual(len(selected), 8)
        self.assertEqual(len({(item.start, item.end) for item in windows}), 24)
        self.assertEqual(
            [item.sample_id for item in windows],
            [f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}" for ordinal in range(24)],
        )
        self.assertEqual(len({item["window"].sample_id for item in selected}), 8)

    def test_canonical_sample_id_keeps_source_identity_separate(self):
        from src.pipeline.generation import Window

        window = Window(
            ordinal=7,
            clip_id="43_10",
            action="Adjusts the power supply voltage knob",
            start=117.067,
            end=123.067,
            alignment="start",
        )
        self.assertEqual(
            window.sample_id,
            f"{TASK_ID}_{TASK_NAME}_000000007",
        )


if __name__ == "__main__":
    unittest.main()

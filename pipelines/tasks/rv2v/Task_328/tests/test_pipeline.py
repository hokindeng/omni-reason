import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline.config import (
    EXPECTED_FULL_UNITS,
    FORMAL_GATE_B_UNITS,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    REVIEW_LANGUAGE,
    SOURCE_INVENTORY_SHA256,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.panel import STATUSES, compose, exercise_layout, render_panel
from scripts.generate import validate_selection


ROOT = Path(__file__).resolve().parents[1]
if Path("/System/Library/Fonts/Supplemental/Arial.ttf").is_file():
    os.environ["TASK328_FONT_REGULAR"] = "/System/Library/Fonts/Supplemental/Arial.ttf"
    os.environ["TASK328_FONT_BOLD"] = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


class Task328ContractTests(unittest.TestCase):
    def test_prompt_is_frozen(self):
        prompt = (ROOT / "prompt.txt").read_bytes()
        self.assertEqual(
            hashlib.sha256(prompt).hexdigest(),
            "e048eccb6a83a12b0aa28e9c97ebb5a13dbc609d34ce766256bc84c9fd1df892",
        )
        self.assertNotIn(b"CONTACT", prompt)
        self.assertNotIn(b"UNKNOWN", prompt)

    def test_panel_layout_and_source_region(self):
        names = ("Dark flat tool", "Light board")
        blank = render_panel(names)
        answers = {
            "left": {"object": "Light board", "status": "NOT GRASPING"},
            "right": {"object": "Dark flat tool", "status": "GRASPING"},
        }
        selected = render_panel(names, answers)
        self.assertEqual(blank.size, (512, 512))
        self.assertEqual(selected.size, (512, 512))
        self.assertNotEqual(blank.tobytes(), selected.tobytes())
        source = Image.new("RGB", (512, 512), (12, 34, 56))
        combined = compose(source, selected)
        self.assertEqual(combined.size, (1024, 512))
        self.assertEqual(combined.crop((0, 0, 512, 512)).tobytes(), source.tobytes())

    def test_unsupported_labels_are_rejected(self):
        names = ("Brush", "Bowl")
        for invalid in ("GRIP", "CONTACT", "NEAR", "UNKNOWN", "NO CONTACT"):
            with self.assertRaises(ValueError):
                render_panel(
                    names,
                    {
                        "left": {"object": "Bowl", "status": invalid},
                        "right": {"object": "Brush", "status": "GRASPING"},
                    },
                )
        self.assertEqual(set(STATUSES), {"GRASPING", "NOT GRASPING"})

    def test_all_answer_combinations_render(self):
        self.assertEqual(
            exercise_layout(
                [
                    ("Brush", "Bowl"),
                    ("Large pitcher", "Small cup"),
                    ("Green handled tool", "Red tray"),
                ]
            ),
            51,
        )

    def test_population_and_gate_b_counts_are_frozen(self):
        self.assertEqual(EXPECTED_FULL_UNITS, 70_720)
        self.assertEqual(FORMAL_GATE_B_UNITS, 8)
        self.assertEqual(
            SOURCE_INVENTORY_SHA256,
            "b864ef835946eb68b409b0f59e29d289d46ba93351f80babcc69f9d1792ac613",
        )

    def test_committed_gate_b_selection(self):
        selection = json.loads(
            (ROOT / "verification" / "gate_b_selection.json").read_text(encoding="utf-8")
        )
        samples = validate_selection(selection)
        self.assertEqual(len(samples), 8)
        self.assertEqual([row["sample_index"] for row in samples], list(range(8)))
        self.assertEqual(
            {row["candidate_ordinal"] for row in samples[3:]},
            {702, 35582, 53422, 62422, 64982},
        )
        self.assertEqual(
            {row["strata"]["action"] for row in samples},
            {"brush", "cut", "dust", "empty", "hit", "measure", "pour_in_some"},
        )
        self.assertGreaterEqual(sum(len(row["answer_spans"]) > 1 for row in samples), 2)
        self.assertEqual(REVIEW_LANGUAGE, "English")

    def test_crossed_arm_handedness_regressions(self):
        selection = json.loads(
            (ROOT / "verification" / "gate_b_selection.json").read_text(encoding="utf-8")
        )
        samples = {row["sample_index"]: row for row in validate_selection(selection)}

        self.assertEqual(
            samples[5]["answer_spans"],
            [
                {
                    "start": 0,
                    "stop": 55,
                    "answers": {
                        "left": {"object": "Cup", "status": "NOT GRASPING"},
                        "right": {"object": "Ruler", "status": "NOT GRASPING"},
                    },
                },
                {
                    "start": 55,
                    "stop": 80,
                    "answers": {
                        "left": {"object": "Ruler", "status": "GRASPING"},
                        "right": {"object": "Ruler", "status": "NOT GRASPING"},
                    },
                },
            ],
        )
        self.assertEqual(
            samples[6]["answer_spans"],
            [
                {
                    "start": 0,
                    "stop": 80,
                    "answers": {
                        "left": {"object": "Bowl", "status": "GRASPING"},
                        "right": {"object": "Kettle", "status": "GRASPING"},
                    },
                }
            ],
        )
        self.assertIn("shoulder", samples[5]["visual_review"]["note"].lower())
        self.assertIn("anatomical left", samples[6]["visual_review"]["note"].lower())

    def test_human_facing_task_text_is_english_only(self):
        han = __import__("re").compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
        for relative in ("prompt.txt", "README.md", "DATA_MANIFEST.md", "eval/EVAL.md"):
            self.assertIsNone(han.search((ROOT / relative).read_text(encoding="utf-8")), relative)

    def test_metadata_shape(self):
        metadata = {
            "schema_version": "1.0",
            "sample_id": f"{TASK_ID}_{TASK_NAME}_000000000",
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
            "source": {
                "dataset": "nvidia/video-to-data-robot-dexterity-task-library-and-dataset",
                "split": "complete-six-rgb",
                "sample_id": "candidate-000000000",
                "uri": "s3://example/source/",
            },
            "media": {
                "input": {"file": "input_video.mp4", "width": 1024, "height": 512, "fps": 30, "num_frames": 80},
                "target": {"file": "target_video.mp4", "width": 1024, "height": 512, "fps": 30, "num_frames": 80},
            },
            "reference": {
                "directory": "reference",
                "assets": [
                    {
                        "path": "reference/auxiliary.mp4",
                        "mime_type": "video/mp4",
                        "bytes": 1,
                        "sha256": "1" * 64,
                        "properties": {"width": 512, "height": 512, "fps": 30, "num_frames": 80},
                    }
                ],
            },
            "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": "a" * 40},
            "optional": {"answers": {"left": "test", "right": "test"}},
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, expected_commit="a" * 40)


if __name__ == "__main__":
    unittest.main()

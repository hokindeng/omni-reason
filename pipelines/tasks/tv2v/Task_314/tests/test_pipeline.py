from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from src import config  # noqa: E402
from src.contracts import build_sample  # noqa: E402
from src.selection import (  # noqa: E402
    TRANSITION,
    load_gate_b_selection,
    load_source_inventory,
    plan_starts,
)


INVENTORY = PIPELINE_ROOT / "eval" / "source-inventory.json"
SELECTION = PIPELINE_ROOT / "gate_b_selection.json"


class CoverageTests(unittest.TestCase):
    def test_full_inventory_uses_every_frame_with_minimum_reuse(self) -> None:
        value = json.loads(INVENTORY.read_text(encoding="utf-8"))
        windows = load_source_inventory(INVENTORY)
        aggregate = value["aggregate"]
        self.assertEqual(len(windows), 8_871)
        self.assertEqual(aggregate["demo_count"], 1_000)
        self.assertEqual(aggregate["source_frame_count"], 677_340)
        self.assertEqual(aggregate["minimum_duplicate_appearances"], 41_211)
        self.assertEqual(aggregate["maximum_source_frame_multiplicity"], 2)
        self.assertTrue(all(value["checks"].values()))

    def test_endpoint_anchored_plan_has_exact_lower_bound(self) -> None:
        for length in (81, 82, 591, 725, 805):
            starts = plan_starts(length)
            coverage = [0] * length
            for start in starts:
                for index in range(start, start + config.WINDOW_FRAMES):
                    coverage[index] += 1
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1], length - config.WINDOW_FRAMES)
            self.assertTrue(all(value >= 1 for value in coverage))
            self.assertEqual(sum(value - 1 for value in coverage), len(starts) * 81 - length)
            self.assertLessEqual(max(coverage), 2)


class GateBSelectionTests(unittest.TestCase):
    def test_frozen_selection_is_canonical_and_risk_diverse(self) -> None:
        windows = load_gate_b_selection(SELECTION, INVENTORY)
        self.assertEqual(len(windows), 8)
        self.assertEqual([item.sample_index for item in windows], [0, 1, 3, 13, 23, 33, 42, 26])
        self.assertTrue(all(len(item.source_steps) == 81 for item in windows))
        self.assertEqual(
            {name for item in windows for name in item.strata if name.startswith("object_")},
            {"object_milk", "object_cereal", "object_bread", "object_can"},
        )
        for window in windows:
            for transition in window.transitions:
                match = TRANSITION.fullmatch(transition)
                self.assertIsNotNone(match)
                assert match is not None
                self.assertLessEqual(window.start_step, int(match.group(1)))
                self.assertLess(int(match.group(1)), window.stop_step_exclusive)
        with self.assertRaisesRegex(ValueError, "first-N"):
            load_gate_b_selection(SELECTION, INVENTORY, first_n=0)


class FourFileContractTests(unittest.TestCase):
    @staticmethod
    def reports(window):
        annotation = {
            "demo": window.demo,
            "indices": list(window.source_steps),
            "action_playback_used": False,
            "all_outside_annotation_support_rgb_exact": True,
            "records": [{} for _ in window.source_steps],
        }
        facts = {
            "width": 512,
            "height": 512,
            "average_rate": "20",
            "num_frames": 81,
            "video_stream_count": 1,
            "audio_stream_count": 0,
            "pts_strictly_increasing": True,
        }
        media = {
            "status": "PASS",
            "input": dict(facts),
            "target": dict(facts),
            "checks": {"all": True},
        }
        return annotation, media

    def test_build_writes_exact_tv2v_four_file_packet(self) -> None:
        window = load_gate_b_selection(SELECTION, INVENTORY)[0]
        annotation, media = self.reports(window)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            media_root = root / "media"
            media_root.mkdir()
            (media_root / "input_video.mp4").write_bytes(b"input")
            (media_root / "target_video.mp4").write_bytes(b"target")
            result = build_sample(
                output_root=root / "output",
                window=window,
                media_root=media_root,
                annotation_report=annotation,
                media_report=media,
                pipeline_commit="a" * 40,
            )
            self.assertFalse(result["resumed"])
            sample = root / "output" / window.sample_id
            self.assertEqual(
                {item.name for item in sample.iterdir()},
                {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
            )
            metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["schema_version"], "1.2")
            self.assertEqual(metadata["task"]["modality"], "v2v")
            self.assertEqual(metadata["source"]["uri"], config.RAW_URI)
            self.assertFalse(metadata["optional"]["rendering"]["reference_media"])
            self.assertEqual(metadata["media"]["input"]["num_frames"], 81)


class PromptTests(unittest.TestCase):
    def test_prompt_is_self_contained_tv2v(self) -> None:
        value = config.PROMPT
        self.assertIn("status band along the bottom", value)
        self.assertIn("ACTIVE OBJECT: NONE", value)
        self.assertIn("Keep future frames dark", value)
        self.assertIn("Preserve the original camera, motion, timing, frame count", value)
        self.assertIn("no reference-dependent style", value)
        self.assertNotIn("Use the reference image", value)


if __name__ == "__main__":
    unittest.main()

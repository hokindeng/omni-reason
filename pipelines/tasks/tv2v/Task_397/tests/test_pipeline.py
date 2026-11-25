from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.base import canonical_fingerprint
from scripts.publish_samples import validate_prefix
from src.pipeline.config import PROMPT, TASK_ID, TASK_NAME
from src.pipeline.pipeline import (
    percentile,
    read_ppg,
    render_canvas_frames,
    select_ordinals,
    trace_scale,
)


class PipelineTest(unittest.TestCase):
    def test_selection_contract(self) -> None:
        self.assertEqual(select_ordinals(10, [0, 5, 9], None), [0, 5, 9])
        self.assertEqual(select_ordinals(10, None, 3), [0, 1, 2])
        with self.assertRaises(ValueError):
            select_ordinals(10, [1, 1], None)
        with self.assertRaises(ValueError):
            select_ordinals(10, [10], None)

    def test_ppg_parser_uses_first_column(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "ppg.txt"
            path.write_text("1.25 0\n-2.5 1\n3 2\n", encoding="utf-8")
            self.assertEqual(read_ppg(path), [1.25, -2.5, 3.0])

    def test_robust_scale(self) -> None:
        values = list(range(101))
        self.assertEqual(percentile(values, 5), 5)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(trace_scale([4.0, 4.0]), (3.5, 4.5))

    def test_renderer_preserves_source_region(self) -> None:
        width, height = 64, 48
        source_frames = [
            bytes((index + frame) % 256 for index in range(width * height * 3))
            for frame in range(8)
        ]
        ppg = [0.0, 1.0, 0.5, -0.5, -1.0, 0.2, 0.8, 0.0]
        inputs, targets, diagnostics = render_canvas_frames(
            source_frames, width, height, ppg
        )
        source_size = width * height * 3
        self.assertTrue(diagnostics["preencode_source_region_preserved"])
        self.assertEqual(len(inputs), len(source_frames))
        self.assertEqual(len(targets), len(source_frames))
        for source, input_frame, target_frame in zip(source_frames, inputs, targets):
            self.assertEqual(input_frame[:source_size], source)
            self.assertEqual(target_frame[:source_size], source)
            self.assertNotEqual(input_frame[source_size:], target_frame[source_size:])

    def test_prompt_and_identity_contract(self) -> None:
        self.assertIn("ground-truth finger PPG", PROMPT)
        self.assertIn("Do not add a heart-rate number", PROMPT)
        task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
        source = {
            "dataset": "MCD-rPPG",
            "split": "all",
            "sample_id": "x",
            "uri": "s3://x",
        }
        optional = {"camera": "USBVideo"}
        self.assertEqual(
            canonical_fingerprint(task, source, optional),
            canonical_fingerprint(task, source, optional),
        )

    def test_stage_publication_prefixes(self) -> None:
        run_id = "a" * 64
        validation = f"validation/Task_397_facepulse_trace/runs/{run_id}/gate-b"
        self.assertEqual(validate_prefix(validation, "Validation"), validation)
        final = "final/taxonomy/Task_397_facepulse_trace"
        self.assertEqual(validate_prefix(final, "Final"), final)
        with self.assertRaises(ValueError):
            validate_prefix(
                "validation/Task_397_facepulse_trace/unbound/gate-b",
                "Validation",
            )
        with self.assertRaises(ValueError):
            validate_prefix("final/taxonomy/Task_397_other", "Final")


if __name__ == "__main__":
    unittest.main()

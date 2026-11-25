from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))
sys.path.append(str(REPOSITORY_ROOT))

from core.base import TaskSample, validate_sample, write_sample
from reference.metadata_contract.core.base import compute_sample_fingerprint
from src.pipeline.config import (
    CLRS_30_ALGORITHMS,
    PROBE_SCHEMAS,
    SOURCE_URI,
    PIPELINE_VERSION,
    candidate_ordinal,
    sample_id_for,
)
from src.pipeline.pairing import choose_anchor, input_fingerprint, reserve_anchors, target_is_eligible
from src.pipeline.render import encode_video, predecessor_order, render_frame
from src.pipeline.semantics import algorithm_semantics, build_prompt
from src.pipeline.source import TraceRecord
from src.pipeline.timeline import (
    input_frame_map,
    ratio_for_candidate,
    reference_frame_map,
    semantic_cut,
    target_frame_map,
    validate_frame_map,
)


def synthetic_record(index: int, *, length: int = 4) -> TraceRecord:
    values = np.array([index + 0.1, index + 0.2, index + 0.3, index + 0.4])
    inputs = {"key": values, "pos": np.arange(4) / 4}
    base_pointer = np.array([0, 0, 1, 2])
    hints = {
        "pred_h": np.stack([base_pointer for _ in range(length)]),
        "i": np.eye(4)[np.arange(length) % 4],
        "j": np.eye(4)[(np.arange(length) + 1) % 4],
    }
    spec = {
        "pos": ("input", "node", "scalar"),
        "key": ("input", "node", "scalar"),
        "pred_h": ("hint", "node", "pointer"),
        "i": ("hint", "node", "mask_one"),
        "j": ("hint", "node", "mask_one"),
        "pred": ("output", "node", "pointer"),
    }
    return TraceRecord(
        "insertion_sort",
        index,
        inputs,
        hints,
        {"pred": base_pointer},
        length,
        spec,
    )


class TimelineTests(unittest.TestCase):
    def test_minimum_length_cut_keeps_two_states_on_each_side(self) -> None:
        for ratio in (35, 50, 65):
            self.assertEqual(
                semantic_cut(4, ratio),
                {"ratio_percent": ratio, "prefix_state_count": 2, "boundary_hint": 1},
            )

    def test_short_trajectory_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "length >= 4"):
            semantic_cut(3, 50)

    def test_input_never_maps_after_boundary_and_target_continues(self) -> None:
        cut = semantic_cut(188, 65)
        boundary = cut["boundary_hint"]
        inputs = input_frame_map(boundary)
        targets = target_frame_map(boundary, 188)
        validate_frame_map(inputs, 48)
        validate_frame_map(targets, 48)
        input_hints = [frame["source_hint_end"] for frame in inputs if frame["kind"] == "hint"]
        self.assertLessEqual(max(input_hints), boundary)
        suffix = targets[6:-12]
        self.assertGreater(min(frame["source_hint_start"] for frame in suffix), boundary)
        self.assertTrue(all(frame["kind"] == "output" for frame in targets[-12:]))

    def test_candidate_ratio_is_deterministic(self) -> None:
        identity = "bfs/train/17"
        self.assertEqual(ratio_for_candidate(identity), ratio_for_candidate(identity))
        self.assertIn(ratio_for_candidate(identity), {35, 50, 65})

    def test_reference_map_covers_complete_trace_and_output(self) -> None:
        frames = reference_frame_map(188)
        validate_frame_map(frames, 96)
        hint_ranges = [frame for frame in frames if frame["kind"] == "hint"]
        covered = {
            hint
            for frame in hint_ranges
            for hint in range(frame["source_hint_start"], frame["source_hint_end"] + 1)
        }
        self.assertEqual(covered, set(range(188)))


class PairingAndPromptTests(unittest.TestCase):
    def test_anchor_bank_is_reserved_and_target_is_isolated(self) -> None:
        records = [synthetic_record(index) for index in range(10)]
        anchors = reserve_anchors(records)
        self.assertEqual([anchor.record.index for anchor in anchors], list(range(8)))
        self.assertFalse(target_is_eligible(records[0], anchors))
        self.assertTrue(target_is_eligible(records[9], anchors))
        chosen = choose_anchor(records[9], anchors)
        self.assertNotEqual(chosen.record.index, records[9].index)
        self.assertNotEqual(chosen.input_sha256, input_fingerprint(records[9]))

    def test_semantics_and_prompt_cover_every_algorithm(self) -> None:
        semantics = algorithm_semantics()
        self.assertEqual(tuple(semantics), CLRS_30_ALGORITHMS)
        for algorithm in CLRS_30_ALGORITHMS:
            prompt = build_prompt(algorithm, 2)
            for heading in (
                "Algorithm goal:",
                "Visible inputs:",
                "State invariant:",
                "Transition and tie-breaking:",
                "Termination and output rule:",
                "Current visible boundary:",
                "Reference role:",
            ):
                self.assertIn(heading, prompt)
            self.assertIn("different isolated training record", prompt)

    def test_probe_catalog_is_complete(self) -> None:
        self.assertEqual(tuple(PROBE_SCHEMAS), CLRS_30_ALGORITHMS)
        self.assertTrue(SOURCE_URI.startswith(("s3://", "generator://")))

    def test_algorithm_major_ids_are_stable_and_ordered(self) -> None:
        self.assertEqual(candidate_ordinal("articulation_points", 0), 0)
        self.assertEqual(candidate_ordinal("activity_selector", 0), 1000)
        self.assertEqual(candidate_ordinal("topological_sort", 999), 29999)
        self.assertTrue(sample_id_for("bfs", 9).endswith("000003009"))


class RendererAndWriterTests(unittest.TestCase):
    def test_predecessor_probe_inverts_to_linear_order(self) -> None:
        self.assertEqual(
            predecessor_order(np.array([1, 1, 3, 0])).tolist(),
            [1, 0, 3, 2],
        )

    def test_output_is_visually_hidden_until_explicit_reveal(self) -> None:
        record = synthetic_record(9)
        hidden = render_frame(record, record.length - 1)
        revealed = render_frame(record, record.length - 1, reveal_output=True)
        self.assertIsNotNone(ImageChops.difference(hidden, revealed).getbbox())

    def test_input_renderer_does_not_read_official_output_tensor(self) -> None:
        class PoisonOutputs(dict):
            def __getitem__(self, key):
                raise AssertionError(f"output tensor was read: {key}")

        record = TraceRecord(
            "binary_search",
            9,
            {
                "pos": np.arange(4) / 4,
                "key": np.array([0.1, 0.2, 0.3, 0.4]),
                "target": np.array(0.25),
            },
            {
                "pred_h": np.stack([np.array([0, 0, 1, 2])] * 4),
                "low": np.eye(4)[[0, 0, 2, 2]],
                "high": np.eye(4)[[3, 1, 3, 2]],
                "mid": np.eye(4)[[1, 0, 2, 2]],
            },
            PoisonOutputs(),
            4,
            {},
        )
        image = render_frame(record, 1)
        self.assertEqual(image.size, (960, 540))

    def test_writer_emits_canonical_five_part_sample_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            root = Path(temporary_name)
            source = root / "source"
            source.mkdir()
            input_video = source / "input.mp4"
            target_video = source / "target.mp4"
            reference_video = source / "demo.mp4"
            encode_video([Image.new("RGB", (960, 540), (10, 20, 30))] * 2, input_video, 2)
            encode_video([Image.new("RGB", (960, 540), (40, 50, 60))] * 2, target_video, 2)
            encode_video([Image.new("RGB", (960, 540), (70, 80, 90))] * 2, reference_video, 2)
            legend = source / "legend.png"
            Image.new("RGB", (64, 32), (100, 110, 120)).save(legend)
            sample = TaskSample(
                "sample",
                input_video,
                target_video,
                "Continue the visible prefix.",
                {
                    "reference/algorithm_demo.mp4": reference_video,
                    "reference/probe_legend.png": legend,
                },
                {"id": "Task_241", "name": "classical_algorithm_execution_trace_visualization", "modality": "rv2v"},
                {"dataset": "CLRS-30", "split": "train", "sample_id": "bfs/train/9", "uri": SOURCE_URI},
                {"name": "task241-test", "version": PIPELINE_VERSION, "commit": "a" * 40},
                {"algorithm": "bfs", "record_index": 9},
            )
            status, destination = write_sample(sample, root / "output")
            self.assertEqual(status, "written")
            metadata = validate_sample(destination, "a" * 40)
            self.assertEqual(
                set(path.name for path in destination.iterdir()),
                {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json", "reference"},
            )
            self.assertEqual(len(metadata["reference"]["assets"]), 2)
            self.assertEqual(metadata["identity"]["sample_fingerprint"], compute_sample_fingerprint(metadata))
            resumed, _ = write_sample(sample, root / "output")
            self.assertEqual(resumed, "skipped")
            Image.new("RGB", (64, 32), (121, 111, 101)).save(legend)
            with self.assertRaisesRegex(ValueError, "Reference inventory differs"):
                write_sample(sample, root / "output")

    def test_reference_inventory_changes_logical_fingerprint(self) -> None:
        metadata = {
            "task": {"id": "Task_241", "name": "task", "modality": "rv2v"},
            "source": {"dataset": "CLRS-30", "split": "train", "sample_id": "bfs/train/9", "uri": SOURCE_URI},
            "reference": {
                "directory": "reference",
                "assets": [{
                    "path": "reference/demo.mp4",
                    "mime_type": "video/mp4",
                    "bytes": 1,
                    "sha256": "1" * 64,
                    "properties": {"width": 1, "height": 1, "fps": 1.0, "num_frames": 1},
                }],
            },
            "optional": {},
        }
        first = compute_sample_fingerprint(metadata)
        metadata["reference"]["assets"][0]["sha256"] = "2" * 64
        self.assertNotEqual(first, compute_sample_fingerprint(metadata))


if __name__ == "__main__":
    unittest.main()

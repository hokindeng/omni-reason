from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.config import DEFAULT_CONFIG, SOURCE_SHARDS
from src.pipeline.pipeline import GenerateOptions, generate_dataset, validate_sample
from src.pipeline.render import filter_graph, zoom_expression
from src.pipeline.source import (
    PipelineError,
    build_candidate_inventory,
    load_candidates,
    output_geometry,
)
from core import compute_sample_fingerprint


class Task658UnitTests(unittest.TestCase):
    def test_frozen_config_and_source_subset(self) -> None:
        DEFAULT_CONFIG.validate()
        self.assertEqual(DEFAULT_CONFIG.expected_final_samples, 3_200)
        self.assertEqual(DEFAULT_CONFIG.window_frames, 96)
        self.assertEqual(sum(item.size_bytes for item in SOURCE_SHARDS), 50_679_408_640)
        self.assertEqual(
            [DEFAULT_CONFIG.amplitude_percent(index) for index in range(8)],
            [12, 16, 20, 24, 12, 16, 20, 24],
        )

    def test_output_geometry_never_upsamples_and_is_even(self) -> None:
        self.assertEqual(output_geometry(1080, 1920, 768), (432, 768))
        self.assertEqual(output_geometry(1920, 1080, 768), (768, 432))
        self.assertEqual(output_geometry(641, 481, 768), (640, 480))

    def test_filter_is_wide_tight_wide_and_target_is_fixed(self) -> None:
        candidate = {
            "source_start_frame": 12,
            "source_end_frame_exclusive": 108,
            "output_width": 320,
            "output_height": 240,
            "breathing_amplitude_percent": 20,
        }
        graph = filter_graph(candidate)
        self.assertIn("trim=start_frame=12:end_frame=108", graph)
        self.assertIn(zoom_expression(20, 96), graph)
        self.assertIn("zoompan=z='1.20'", graph)
        self.assertIn("d=1:s=320x240:fps=24", graph)

    def test_load_candidates_rejects_tampered_amplitude(self) -> None:
        with tempfile.TemporaryDirectory() as temp_text:
            path = Path(temp_text) / "inventory.jsonl"
            row = {
                "candidate_index": 0,
                "sample_id": DEFAULT_CONFIG.sample_id(0),
                "prompt": DEFAULT_CONFIG.prompt(),
                "source_start_frame": 0,
                "source_end_frame_exclusive": 96,
                "breathing_amplitude_percent": 10,
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(PipelineError, "amplitude"):
                load_candidates(path)


class Task658IntegrationTests(unittest.TestCase):
    def test_inventory_generation_validation_and_repeat_skip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_text:
            root = Path(temp_text)
            raw = root / "raw"
            raw.mkdir()
            source = root / "sav_000001.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=320x240:rate=24:duration=5",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "1",
                    str(source),
                ],
                check=True,
            )
            with tarfile.open(raw / "sav_000.tar", mode="w") as archive:
                archive.add(
                    source,
                    arcname="sav_train/sav_000/sav_000001.mp4",
                )
            inventory = root / "inventory.jsonl"
            summary = root / "summary.json"
            census = build_candidate_inventory(
                raw_root=raw,
                output=inventory,
                summary_output=summary,
                requested_samples=1,
            )
            self.assertEqual(census["candidate_count"], 1)
            rows = load_candidates(inventory, summary)
            self.assertEqual(rows[0]["source_start_frame"], 12)
            self.assertEqual(rows[0]["breathing_amplitude_percent"], 12)
            self.assertEqual(rows[0]["source_type"], "tar")
            self.assertIsInstance(rows[0]["tar_offset_data"], int)
            self.assertGreater(rows[0]["source_proxy_temporal_mae"], 0)
            self.assertEqual(census["discovered_source_count"], 1)
            self.assertEqual(census["eligible_source_count"], 1)

            duplicate = dict(rows[0])
            duplicate["candidate_index"] = 1
            duplicate["sample_id"] = DEFAULT_CONFIG.sample_id(1)
            duplicate["breathing_amplitude_percent"] = 16
            duplicate_inventory = root / "duplicate-inventory.jsonl"
            duplicate_inventory.write_text(
                "\n".join(json.dumps(row) for row in (rows[0], duplicate)) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(PipelineError, "duplicate source"):
                load_candidates(duplicate_inventory)

            output = root / "output"
            options = GenerateOptions(
                raw_root=raw,
                output_root=output,
                expected_commit="a" * 40,
                candidate_summary=summary,
            )
            first = generate_dataset(inventory, options)
            self.assertEqual((first["created"], first["skipped"], first["rejected"]), (1, 0, 0))
            second = generate_dataset(inventory, options)
            self.assertEqual((second["created"], second["skipped"], second["rejected"]), (0, 1, 0))

            sample = output / rows[0]["sample_id"]
            report = validate_sample(
                sample,
                rows[0],
                expected_commit="a" * 40,
                deep=True,
            )
            self.assertEqual(report["breathing_trajectory_check"], "PASS")
            self.assertEqual({item.name for item in sample.iterdir()}, {
                "input_video.mp4",
                "target_video.mp4",
                "prompt.txt",
                "metadata.json",
            })
            metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["media"]["input"]["num_frames"], 96)
            self.assertEqual(metadata["media"]["target"]["num_frames"], 96)
            self.assertEqual(metadata["optional"]["breathing_amplitude_percent"], 12)
            self.assertFalse((sample / "prompt.txt").read_bytes().endswith(b"\n"))
            fingerprint = metadata["identity"]["sample_fingerprint"]
            metadata["pipeline"]["commit"] = "b" * 40
            self.assertEqual(compute_sample_fingerprint(metadata), fingerprint)
            metadata["optional"]["breathing_amplitude_percent"] = 16
            self.assertNotEqual(compute_sample_fingerprint(metadata), fingerprint)
            (sample / "unexpected.txt").write_text("unexpected", encoding="utf-8")
            with self.assertRaisesRegex(PipelineError, "exactly four"):
                validate_sample(
                    sample,
                    rows[0],
                    expected_commit="a" * 40,
                )


if __name__ == "__main__":
    unittest.main()

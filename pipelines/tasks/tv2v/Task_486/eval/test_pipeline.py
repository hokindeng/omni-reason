import gzip
import hashlib
import io
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from tfrecord import example_pb2

from core.base import validate_metadata
from src.pipeline.config import (
    HEIGHT,
    PROMPT,
    SCREEN_FRAMES,
    TAIL_FRAMES,
    WIDTH,
    intent_family,
    template,
)
from src.pipeline.media import frames, letterbox, overlay, transform_yx
from src.pipeline.pipeline import generate, metadata, verify_raw_object
from src.pipeline.source import masked_crc, records


class Task486Tests(unittest.TestCase):
    def test_standalone_checkout_reaches_identity_check_without_old_layout(self):
        task_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as output:
            with patch("src.pipeline.pipeline.resolve_clean_commit",
                       side_effect=RuntimeError("reached clean-code check")):
                with self.assertRaisesRegex(RuntimeError, "reached clean-code check"):
                    generate(task_root, "missing-manifest", "missing-input",
                             output, "missing-receipt")
            with self.assertRaisesRegex(ValueError, "does not belong"):
                generate(task_root / "unrelated", "missing-manifest", "missing-input",
                         output, "missing-receipt")

    def test_one_minute_boundary_rejected_before_source_or_output(self):
        from src.pipeline.config import require_bounded_history
        from src.pipeline.pipeline import make_media

        row = {
            "action_type": 4,
            "mode": "tap",
            "yx_touch": [0.5, 0.5],
            "yx_lift": [0.5, 0.5],
            "history_records": [{}] * 58,
        }
        require_bounded_history(row)
        for n in [59, 60, 131]:
            row["history_records"] = [{}] * n
            with self.assertRaisesRegex(ValueError, "<=60 seconds"):
                require_bounded_history(row)
            with self.assertRaisesRegex(ValueError, "<=60 seconds"):
                make_media(row, Path("absent"), Path("absent"))

    def test_record_crc_and_empty_optional(self):
        ex = example_pb2.Example()
        ex.features.feature["episode_id"].bytes_list.value.append(b"123")
        ex.features.feature["empty_optional"].SetInParent()
        data = ex.SerializeToString()
        size = struct.pack("<Q", len(data))
        wire = (
            size
            + struct.pack("<I", masked_crc(size))
            + data
            + struct.pack("<I", masked_crc(data))
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data.gz"
            with gzip.open(p, "wb") as f:
                f.write(wire)
            decoded = list(records(p))
            self.assertEqual(
                bytes(decoded[0]["episode_id"].bytes_list.value[0]), b"123"
            )
            self.assertFalse(decoded[0]["empty_optional"].ListFields())
            with gzip.open(p, "wb") as f:
                f.write(wire[:-1] + bytes([wire[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "payload/CRC"):
                list(records(p))

    def test_letterbox_independent_coordinate_oracle(self):
        raw = bytes([23, 51, 79]) * (540 * 1080)
        canvas, g = letterbox(raw, 540, 1080)
        self.assertEqual(canvas.shape, (1600, 720, 3))
        self.assertEqual(
            (g["resized_width"], g["resized_height"], g["x_padding"], g["y_padding"]),
            (720, 1440, 0, 80),
        )
        self.assertEqual(transform_yx([0.25, 0.5], g), (360.0, 440.0))
        self.assertEqual(transform_yx([1, 1], g), (720, 1520))
        self.assertTrue(np.all(canvas[:80] == 0))
        self.assertTrue(np.all(canvas[80:1520] == [23, 51, 79]))

    def test_float_coordinates_not_quantized(self):
        g = {
            "x_padding": 10,
            "y_padding": 20,
            "resized_width": 600,
            "resized_height": 1200,
        }
        point = transform_yx([0.12345, 0.23456], g)
        self.assertAlmostEqual(point[0], 150.736)
        self.assertAlmostEqual(point[1], 168.14)
        with self.assertRaises(ValueError):
            transform_yx([float("nan"), 0.5], g)

    def test_tap_ring_center_and_exact_background(self):
        current = np.full((HEIGHT, WIDTH, 3), 137, np.uint8)
        g = {
            "x_padding": 0,
            "y_padding": 0,
            "resized_width": WIDTH,
            "resized_height": HEIGHT,
        }
        row = {
            "action_type": 4,
            "mode": "tap",
            "yx_touch": [0.25, 0.25],
            "yx_lift": [0.25, 0.25],
        }
        rendered, mask, facts = overlay(current, row, g, TAIL_FRAMES - 1)
        self.assertTrue(np.array_equal(rendered[~mask], current[~mask]))
        self.assertTrue(mask[400, 214])
        self.assertTrue(mask[400, 146])
        self.assertFalse(mask[800, 360])
        self.assertEqual(facts["start_xy"], [180.0, 400.0])
        self.assertEqual(facts["coordinate_error_pixels"], 0)

    def test_swipes_and_forged_tap_labels_rejected(self):
        from src.pipeline.config import require_tap_target
        from src.pipeline.pipeline import make_media

        for mode, action in [("swipe", 4), ("tap", 4), ("tap", 1)]:
            row = {
                "action_type": action,
                "mode": mode,
                "yx_touch": [0.2, 0.2],
                "yx_lift": [0.8, 0.8],
            }
            with self.assertRaisesRegex(ValueError, "tap-only"):
                require_tap_target(row)
            with self.assertRaisesRegex(ValueError, "tap-only"):
                make_media(row, Path("absent"), Path("absent"))
        self.assertNotIn("arrow", PROMPT)
        self.assertNotIn("swipe", PROMPT)

    def test_history_prefix_and_fixed_tail(self):
        a = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        b = np.full_like(a, 100)
        g = {
            "x_padding": 0,
            "y_padding": 0,
            "resized_width": WIDTH,
            "resized_height": HEIGHT,
        }
        row = {
            "action_type": 4,
            "mode": "tap",
            "yx_touch": [0.5, 0.5],
            "yx_lift": [0.5, 0.5],
        }
        source = list(frames([a, b], row, g, False))
        target = list(frames([a, b], row, g, True))
        self.assertEqual(len(source), 2 * SCREEN_FRAMES)
        self.assertEqual(len(target), len(source) + TAIL_FRAMES)
        for x, y in zip(source, target):
            self.assertTrue(np.array_equal(x, y))
        self.assertTrue(np.array_equal(source[0], a))
        self.assertTrue(np.array_equal(source[-1], b))

    def test_template_and_unquoted_subject_isolation(self):
        self.assertEqual(
            template('Search for "hotels" in 2026'),
            template('Search for "cafes" in 2025'),
        )
        self.assertEqual(
            intent_family("search for hotels in New York"),
            intent_family("find restaurants in Boston"),
        )
        self.assertEqual(intent_family("open Chrome"), intent_family("open Settings"))
        self.assertEqual(PROMPT.count("{instruction}"), 1)

    def test_producing_repository_mismatch_fails_before_output(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            with self.assertRaisesRegex(ValueError, "producing repository"):
                generate(
                    directory,
                    directory / "manifest.json",
                    directory / "raw",
                    directory / "output",
                    directory / "publication.json",
                )
            self.assertFalse((directory / "output").exists())

    def test_raw_full_readback_rejects_corruption_and_version_drift(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            (directory / "selected-episodes").mkdir()
            (directory / "selected-episodes/1.tfrecord.gz").write_bytes(b"ABC")
            key = "raw/taxonomy/Task_486_mobile_ui_next_action_prediction_data-pipeline/selected-episodes/1.tfrecord.gz"
            receipt = {
                "objects": [
                    {
                        "bucket": "__OMNI_TV2V_BUCKET__",
                        "key": key,
                        "version_id": "v1",
                        "bytes": 3,
                        "sha256": hashlib.sha256(b"ABC").hexdigest(),
                    }
                ]
            }
            client = Mock()
            client.get_object.return_value = {
                "VersionId": "v1",
                "Body": io.BytesIO(b"ABD"),
            }
            with self.assertRaisesRegex(ValueError, "readback mismatch"):
                verify_raw_object(
                    {"episode_id": "1"}, receipt, directory, client, set()
                )
            client.get_object.return_value = {
                "VersionId": "v2",
                "Body": io.BytesIO(b"ABC"),
            }
            with self.assertRaisesRegex(ValueError, "version response mismatch"):
                verify_raw_object(
                    {"episode_id": "1"}, receipt, directory, client, set()
                )

    def test_metadata_shared_contract_and_tamper_rejection(self):
        row = {
            "sample_id": "Task_486_mobile_ui_next_action_prediction_000000001",
            "instruction": "Open Chrome",
            "subset": "general",
            "episode_id": "1",
            "step_id": 1,
            "action_type": 4,
            "mode": "tap",
            "yx_touch": [0.5, 0.5],
            "yx_lift": [0.5, 0.5],
            "history_records": [{"step_id": 0}, {"step_id": 1}],
            "source_generation": "123",
            "instruction_template": "open chrome",
            "split_group": "open",
            "split": "train",
        }
        g = {
            "x_padding": 0,
            "y_padding": 0,
            "resized_width": WIDTH,
            "resized_height": HEIGHT,
        }
        m = metadata(
            row, g, "a" * 40, "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/fixture/episode.tfrecord.gz"
        )
        self.assertEqual(
            m["media"]["target"]["num_frames"] - m["media"]["input"]["num_frames"], 20
        )
        m["optional"]["step_id"] = 2
        with self.assertRaises(ValueError):
            validate_metadata(m, expected_commit="a" * 40, require_1_2=True)


if __name__ == "__main__":
    unittest.main()

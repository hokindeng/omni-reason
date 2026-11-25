"""Unit and synthetic-media tests for the frozen Task 345 contract."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline.config import DEFAULT_CONFIG, PROMPT_PREFIX
from src.pipeline.inventory import (
    _source_reason,
    annotation_quality_reason,
    normalize_sentence,
    outward_frame_bounds,
)
from src.pipeline.media import (
    _independent_yuv420p_frame,
    encode_pair,
    output_frame_count,
    probe_cadence,
    probe_output,
    probe_source,
    sha256_file,
)
from src.pipeline.models import Candidate, SourceVideo
from src.pipeline.pipeline import build_metadata, select_candidates


def source_record(**overrides: object) -> SourceVideo:
    values: dict[str, object] = {
        "video_id": "v_example", "relative_path": "Source_Quality_Videos/v_example.mp4",
        "size_bytes": 123, "sha256": "a" * 64, "container_format": "mov,mp4",
        "codec_name": "mpeg4", "pixel_format": "yuv420p", "width": 64,
        "height": 48, "fps_numerator": 30, "fps_denominator": 1,
        "num_frames": 120, "duration_seconds": 4.0, "audio_streams": 1,
        "complete_decode": True, "pts_strictly_monotonic": True,
    }
    values.update(overrides)
    return SourceVideo(**values)  # type: ignore[arg-type]


def candidate_record(index: int = 0, **overrides: object) -> Candidate:
    sentence = str(overrides.pop("sentence", "A person opens a door."))
    values: dict[str, object] = {
        "index": index, "split": "train", "video_id": "v_example",
        "annotation_index": 0, "sentence": sentence, "prompt": PROMPT_PREFIX + sentence,
        "annotation_start_seconds": 1.0, "annotation_stop_seconds": 2.0,
        "annotation_duration_seconds": 4.0, "start_frame": 12,
        "stop_frame_exclusive": 24, "annotation_file": "train.json",
        "annotation_sha256": "b" * 64, "source": source_record(),
        "source_s3_key": (
            "raw/taxonomy/Task_345_activitynet_caption_guided_event_clip_extraction_data-pipeline/"
            "upstream/source-quality-mirror/" + "c" * 40 + "/videos/v_example.mp4"
        ),
        "source_s3_version_id": "version-1",
        "source_upstream_url": "https://example.test/v_example.mp4",
        "source_upstream_revision": "c" * 40,
    }
    values.update(overrides)
    return Candidate(**values)  # type: ignore[arg-type]


class ContractTests(unittest.TestCase):
    def test_frozen_config(self) -> None:
        DEFAULT_CONFIG.validate()

    def test_sentence_normalization_and_no_location_leak(self) -> None:
        self.assertEqual(normalize_sentence("  A\tperson  opens a door.\n"),
                         "A person opens a door.")
        self.assertRaises(ValueError, normalize_sentence, "hello\u200bworld")

    def test_outward_frame_bounds(self) -> None:
        self.assertEqual(outward_frame_bounds(Decimal("4.96"), Decimal("11.03"), 12),
                         (59, 133))
        self.assertEqual(outward_frame_bounds(Decimal("1"), Decimal("2"), 12), (12, 24))
        self.assertRaises(ValueError, outward_frame_bounds, Decimal("2"), Decimal("2"), 12)

    def test_annotation_quality_rejects_reported_failure_modes(self) -> None:
        accepted = annotation_quality_reason(
            "A person opens a wooden door.",
            Decimal("4"), Decimal("9"), Decimal("20"),
        )
        self.assertIsNone(accepted)
        cases = (
            ("A man stands in a garage.", "20.62", "20.83", "20.83",
             "target-duration-below-2-seconds"),
            ("A person is shaving their legs.", "0", "191.15", "191.15",
             "target-duration-above-120-seconds"),
            ("A person stands beside a wall.", "13.45", "191.12", "192.08",
             "target-duration-above-120-seconds"),
            ("They are doing various moves, kicks, and sticks.", "181.24", "197", "197",
             "prompt-has-ambiguous-pronoun-subject"),
            ("A camera pans around a woman.", "0.44", "5.58", "29.35",
             "prompt-uses-ambiguous-camera-motion"),
            ("A person does various moves.", "4", "9", "20",
             "prompt-has-vague-event-language"),
            ("More scenes of rafting activities are shown.", "4", "9", "20",
             "prompt-has-vague-event-language"),
            ("A man then cuts the grass.", "4", "9", "20",
             "prompt-depends-on-outside-temporal-context"),
            ("A man cooks while a woman washes dishes.", "4", "9", "20",
             "prompt-depends-on-outside-temporal-context"),
            ("A cat is shown climbing a tree.", "4", "9", "20",
             "prompt-describes-video-presentation-not-event"),
            ("The video begins with a title slide.", "4", "9", "20",
             "prompt-describes-video-presentation-not-event"),
            ("Two people are wearing black aprons.", "4", "9", "20",
             "prompt-describes-static-state-not-event"),
            ("A woman stands in front of a bike.", "4", "9", "20",
             "prompt-describes-static-state-not-event"),
            ("A man is seated beside a window.", "4", "9", "20",
             "prompt-describes-static-state-not-event"),
            ("A man talks about repairing a bicycle.", "4", "9", "20",
             "prompt-depends-on-discarded-speech"),
        )
        for sentence, start, stop, duration, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(
                    annotation_quality_reason(
                        sentence, Decimal(start), Decimal(stop), Decimal(duration),
                    ),
                    expected,
                )

    def test_annotation_quality_rejects_near_full_input_target(self) -> None:
        self.assertEqual(
            annotation_quality_reason(
                "A person walks around a room.",
                Decimal("2"), Decimal("20"), Decimal("20"),
            ),
            "target-covers-over-85-percent-of-input",
        )

    def test_source_too_short_for_temporal_grounding_is_rejected(self) -> None:
        self.assertEqual(
            _source_reason(source_record(duration_seconds=4.99), DEFAULT_CONFIG),
            "source-too-short-for-temporal-grounding",
        )
        self.assertIsNone(
            _source_reason(source_record(duration_seconds=5.0), DEFAULT_CONFIG)
        )

    def test_source_flags_are_typed(self) -> None:
        payload = source_record().to_dict()
        payload["complete_decode"] = "false"
        self.assertRaises(TypeError, SourceVideo.from_dict, payload)

    def test_output_frame_count_clamps_to_decoded_source_end(self) -> None:
        source = source_record(
            fps_numerator=25, fps_denominator=1, num_frames=4912,
            duration_seconds=196.48,
        )
        self.assertEqual(output_frame_count(source, 12), 2358)

    def test_candidate_identity_round_trip(self) -> None:
        candidate = candidate_record(17)
        candidate.validate()
        self.assertEqual(candidate.sample_id,
                         "Task_345_activitynet_caption_guided_event_clip_extraction_000000017")
        self.assertEqual(Candidate.from_dict(candidate.to_dict()), candidate)

    def test_selection_contract(self) -> None:
        values = [candidate_record(index, annotation_index=index) for index in range(3)]
        self.assertEqual([item.index for item in select_candidates(
            values, num_samples=2, selected_indexes=[])], [0, 1])
        self.assertEqual([item.index for item in select_candidates(
            values, num_samples=None, selected_indexes=[2, 0, 2])], [0, 2])
        self.assertRaises(ValueError, select_candidates, values,
                          num_samples=1, selected_indexes=[0])

    def test_metadata_1_2(self) -> None:
        probe = probe_stub = type("Probe", (), {
            "media_dict": lambda self, name: {
                "file": name, "width": 64, "height": 48, "fps": 12.0,
                "num_frames": 48 if name.startswith("input") else 12,
            }
        })()
        metadata = build_metadata(candidate_record(), commit="c" * 40,
                                  input_probe=probe, target_probe=probe_stub)  # type: ignore[arg-type]
        validate_metadata(metadata, sample_id=metadata["sample_id"], expected_commit="c" * 40)
        self.assertEqual(metadata["identity"]["sample_fingerprint"],
                         compute_sample_fingerprint(metadata))
        self.assertEqual(metadata["optional"]["temporal_quantization"]["output_fps"], 12)
        self.assertEqual(
            metadata["optional"]["media_policy"]["frame_replication"], "none",
        )


class SyntheticMediaTests(unittest.TestCase):
    def test_independent_frame_uses_deterministic_video_black_padding(self) -> None:
        try:
            import av
        except ImportError:
            self.skipTest("PyAV is not installed")
        source = av.VideoFrame(202, 360, "yuv420p")
        for plane_index, plane in enumerate(source.planes):
            plane.update(bytes([80 + plane_index]) * plane.buffer_size)
        copied = _independent_yuv420p_frame(source, width=202, height=360)
        for plane_index, plane in enumerate(copied.planes):
            expected_padding = 16 if plane_index == 0 else 128
            data = bytes(plane)
            for row in range(plane.height):
                start = row * plane.line_size
                self.assertEqual(
                    data[start:start + plane.width],
                    bytes([80 + plane_index]) * plane.width,
                )
                self.assertEqual(
                    data[start + plane.width:start + plane.line_size],
                    bytes([expected_padding]) * (plane.line_size - plane.width),
                )

    def test_complete_probe_and_pair_encoding(self) -> None:
        try:
            import av
        except ImportError:
            self.skipTest("PyAV is not installed")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_path = root / "v_synthetic.mp4"
            with av.open(str(source_path), mode="w", format="mp4") as container:
                stream = container.add_stream("mpeg4", rate=Fraction(30, 1))
                stream.width = 64
                stream.height = 48
                stream.pix_fmt = "yuv420p"
                for index in range(120):
                    frame = av.VideoFrame(64, 48, "yuv420p")
                    for plane_number, plane in enumerate(frame.planes):
                        plane.update(bytes([(index * 13 + plane_number * 40) % 256]) * plane.buffer_size)
                    frame.pts = index
                    frame.time_base = Fraction(1, 30)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode(None):
                    container.mux(packet)
            source = probe_source(source_path)
            self.assertEqual(source.num_frames, 120)
            self.assertEqual((source.fps_numerator, source.fps_denominator), (30, 1))
            input_path, target_path = root / "input_video.mp4", root / "target_video.mp4"
            input_probe, target_probe = encode_pair(
                source_path, input_path, target_path, source=source,
                start_frame=12, stop_frame_exclusive=24,
            )
            second_input = root / "second_input_video.mp4"
            second_target = root / "second_target_video.mp4"
            encode_pair(
                source_path, second_input, second_target, source=source,
                start_frame=12, stop_frame_exclusive=24,
            )
            self.assertEqual(
                (input_probe.fps_numerator, input_probe.fps_denominator), (12, 1)
            )
            self.assertEqual(
                (target_probe.fps_numerator, target_probe.fps_denominator), (12, 1)
            )
            self.assertEqual(input_probe.num_frames, 48)
            self.assertEqual(target_probe.num_frames, 12)
            self.assertAlmostEqual(input_probe.duration_seconds, source.duration_seconds)
            self.assertAlmostEqual(target_probe.duration_seconds, 1.0)
            self.assertEqual(probe_output(target_path).codec_name, "h264")
            self.assertEqual(sha256_file(input_path), sha256_file(second_input))
            self.assertEqual(sha256_file(target_path), sha256_file(second_target))
            with av.open(str(input_path), mode="r") as container:
                frames = [
                    hashlib.sha256(b"".join(bytes(plane) for plane in frame.planes)).hexdigest()
                    for frame in container.decode(container.streams.video[0])
                ]
            self.assertEqual(len(frames), 48)
            self.assertEqual(len(frames), len(set(frames)))
            cadence = probe_cadence(input_path)
            self.assertEqual(cadence.num_frames, 48)
            self.assertEqual(cadence.exact_changed_pairs, 47)
            self.assertEqual(cadence.exact_duplicate_pairs, 0)


if __name__ == "__main__":
    unittest.main()

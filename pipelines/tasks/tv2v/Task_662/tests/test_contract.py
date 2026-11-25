from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata  # noqa: E402
from src.generator import config  # noqa: E402
from src.generator.contract import validate_sample_directory  # noqa: E402
from src.generator.generator import _generate_one, build_metadata, validate_sample  # noqa: E402
from src.generator.media import _raw_pair_invariants  # noqa: E402
from src.generator.physics import scene_state, validate_candidate_physics  # noqa: E402
from src.generator.render import render_frame_bytes  # noqa: E402


COMMIT = "2" * 40


class ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _generate(self, candidate_index: int = 0) -> Path:
        action, audit = _generate_one(
            output_root=self.root,
            candidate_index=candidate_index,
            commit=COMMIT,
            profile_name="preview",
            ffmpeg="ffmpeg",
            ffprobe="ffprobe",
        )
        self.assertEqual(action, "generated")
        self.assertEqual(audit["status"], "PASS")
        return self.root / config.sample_id(candidate_index)

    def test_population_is_complete_balanced_and_unique(self) -> None:
        defects: Counter[str] = Counter()
        scenarios: Counter[str] = Counter()
        shifts: Counter[int] = Counter()
        palettes: Counter[str] = Counter()
        identifiers: set[str] = set()
        digests: set[str] = set()
        for index in range(config.EXPECTED_FULL_SAMPLES):
            candidate = config.candidate_mapping(index)
            validate_candidate_physics(index, "formal")
            defects[candidate.defect] += 1
            scenarios[candidate.scenario] += 1
            shifts[candidate.timing_shift_frames] += 1
            palettes[candidate.palette.key] += 1
            identifiers.add(config.candidate_id(index))
            digests.add(config.candidate_configuration_sha256(index, "formal"))
        self.assertEqual(set(defects.values()), {512})
        self.assertEqual(set(scenarios.values()), {256})
        self.assertEqual(set(shifts.values()), {1024})
        self.assertEqual(set(palettes.values()), {256})
        self.assertEqual(len(identifiers), config.EXPECTED_FULL_SAMPLES)
        self.assertEqual(len(digests), config.EXPECTED_FULL_SAMPLES)

    def test_gate_b_set_covers_material_strata(self) -> None:
        candidates = [
            config.candidate_mapping(index)
            for index in config.GATE_B_REVIEW_INDICES
        ]
        self.assertEqual({item.defect for item in candidates}, set(config.DEFECTS))
        self.assertEqual({item.scenario for item in candidates}, set(config.SCENARIOS))
        self.assertEqual(
            {item.timing_shift_frames for item in candidates},
            set(config.TIMING_SHIFT_FRAMES),
        )
        self.assertEqual(
            {item.palette.key for item in candidates},
            {item.key for item in config.PALETTES},
        )

    def test_every_retained_candidate_has_half_second_clarity_floor(self) -> None:
        self.assertEqual(config.TIMING_SHIFT_FRAMES, (6,))
        for index in range(config.EXPECTED_FULL_SAMPLES):
            candidate = config.candidate_mapping(index)
            self.assertGreaterEqual(
                candidate.timing_shift_frames / config.FORMAL_FPS,
                0.5,
            )

    def test_target_starts_on_contact_and_defect_direction_is_exact(self) -> None:
        for index in config.GATE_B_REVIEW_INDICES:
            candidate = config.candidate_mapping(index)
            at_contact = scene_state(
                index,
                role="target",
                frame_index=candidate.contact_frame,
                profile_name="preview",
            )
            self.assertEqual(at_contact.response_progress, 0.0)
            target_after = scene_state(
                index,
                role="target",
                frame_index=candidate.contact_frame + 1,
                profile_name="preview",
            )
            input_after = scene_state(
                index,
                role="input",
                frame_index=candidate.contact_frame + 1,
                profile_name="preview",
            )
            self.assertGreater(target_after.response_progress, 0.0)
            if candidate.defect == "premature":
                self.assertGreater(input_after.response_progress, target_after.response_progress)
            else:
                self.assertEqual(input_after.response_progress, 0.0)

    def test_raw_render_changes_only_responder_region_and_converges(self) -> None:
        for index in config.GATE_B_REVIEW_INDICES:
            result = _raw_pair_invariants(index, "preview")
            self.assertEqual(
                result["changed_pixels_outside_responder_swept_bbox"], 0
            )
            self.assertTrue(result["final_frames_equal"])
            self.assertGreater(result["changed_frame_count"], 0)

    def test_render_is_deterministic_and_role_specific(self) -> None:
        candidate = config.candidate_mapping(0)
        frame = candidate.contact_frame + 1
        first = render_frame_bytes(0, "input", frame, "preview")
        second = render_frame_bytes(0, "input", frame, "preview")
        target = render_frame_bytes(0, "target", frame, "preview")
        self.assertEqual(first, second)
        self.assertNotEqual(first, target)
        profile = config.render_profile("preview")
        self.assertEqual(
            len(first), int(profile["width"]) * int(profile["height"]) * 3
        )

    def test_metadata_12_exact_identity(self) -> None:
        profile = config.render_profile("preview")
        media = {
            "file": "input_video.mp4",
            "width": int(profile["width"]),
            "height": int(profile["height"]),
            "fps": int(profile["fps"]),
            "num_frames": int(profile["frames"]),
        }
        target_media = dict(media)
        target_media["file"] = "target_video.mp4"
        metadata = build_metadata(
            candidate_index=0,
            commit=COMMIT,
            profile_name="preview",
            input_media=media,
            target_media=target_media,
        )
        validate_metadata(
            metadata,
            sample_id=config.sample_id(0),
            expected_commit=COMMIT,
        )
        self.assertEqual(
            metadata["source"]["uri"],
            f"generator://{config.TASK_ID}/{config.candidate_id(0)}",
        )

    def test_valid_sample_resume_and_tamper_rejection(self) -> None:
        sample = self._generate()
        before = {path.name: path.read_bytes() for path in sample.iterdir()}
        action, audit = _generate_one(
            output_root=self.root,
            candidate_index=0,
            commit=COMMIT,
            profile_name="preview",
            ffmpeg="ffmpeg",
            ffprobe="ffprobe",
        )
        after = {path.name: path.read_bytes() for path in sample.iterdir()}
        self.assertEqual(action, "verified-existing")
        self.assertEqual(audit["status"], "PASS")
        self.assertEqual(before, after)

        metadata_path = sample / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["optional"]["contact_frame"] += 1
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate_sample(
                sample,
                candidate_index=0,
                commit=COMMIT,
                profile_name="preview",
                ffmpeg="ffmpeg",
                ffprobe="ffprobe",
            )

    def test_no_op_media_and_extra_entry_fail(self) -> None:
        sample = self._generate(114)
        shutil.copyfile(sample / "input_video.mp4", sample / "target_video.mp4")
        with self.assertRaises(ValueError):
            validate_sample(
                sample,
                candidate_index=114,
                commit=COMMIT,
                profile_name="preview",
                ffmpeg="ffmpeg",
                ffprobe="ffprobe",
            )
        (sample / "extra").mkdir()
        with self.assertRaisesRegex(ValueError, "exactly four"):
            validate_sample_directory(sample)


if __name__ == "__main__":
    unittest.main()

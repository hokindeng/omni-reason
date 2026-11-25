from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample_directory  # noqa: E402
from src.pipeline.camera import build_camera_pose_reference  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    EXPECTED_CANDIDATES,
    PIPELINE_VERSION,
    PROMPT_TEXT,
    REFERENCE_PATH,
    REFERENCE_SCHEMA,
    candidate_ordinal,
    canonical_sample_id,
    sample_id_for,
)
from src.pipeline import pipeline as pipeline_module  # noqa: E402
from src.pipeline.selection import load_gate_b_selection  # noqa: E402

from scripts.audit_validation import _write_create_only  # noqa: E402


COMMIT = "a" * 40
POSE = [
    [1.0, 0.0, 0.0, 0.25],
    [0.0, 1.0, 0.0, -0.5],
    [0.0, 0.0, 1.0, 0.75],
    [0.0, 0.0, 0.0, 1.0],
]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _candidate(input_bytes: bytes, target_bytes: bytes) -> dict[str, object]:
    return {
        "scene_id": "scene473",
        "split": "train",
        "target_camera": "cam10",
        "camera_metadata": {
            "member": "train/f24_aperture5/scene473/camera_extrinsics.json",
            "sha256": "1" * 64,
        },
        "input": {
            "member": "train/f24_aperture5/scene473/cam01.mp4",
            "sha256": _sha256(input_bytes),
            "bytes": len(input_bytes),
            "extrinsic": POSE,
        },
        "target": {
            "member": "train/f24_aperture5/scene473/cam10.mp4",
            "sha256": _sha256(target_bytes),
            "bytes": len(target_bytes),
            "extrinsic": POSE,
            "relative_camera_pose": POSE,
        },
    }


class Task290Rv2vTests(unittest.TestCase):
    def test_canonical_sample_ids_cover_the_frozen_full_range(self) -> None:
        prefix = "Task_290_camera_conditioned_novel_view_video_rerendering_"
        self.assertEqual(PIPELINE_VERSION, "0.3.0")
        self.assertEqual(EXPECTED_CANDIDATES, 30_600)
        self.assertEqual(candidate_ordinal("scene1", "cam02"), 0)
        self.assertEqual(candidate_ordinal("scene473", "cam10"), 4256)
        self.assertEqual(candidate_ordinal("scene3400", "cam10"), 30_599)
        self.assertEqual(canonical_sample_id(0), prefix + "000000000")
        self.assertEqual(canonical_sample_id(30_599), prefix + "000030599")
        self.assertEqual(
            sample_id_for("scene473", "cam10"),
            prefix + "000004256",
        )
        for invalid in (-1, 30_600, True):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "frozen Full range"):
                    canonical_sample_id(invalid)
        for scene_id, target_camera in (
            ("scene0", "cam02"),
            ("scene01", "cam02"),
            ("scene3401", "cam02"),
            ("scene1", "cam01"),
        ):
            with self.subTest(scene_id=scene_id, target_camera=target_camera):
                with self.assertRaisesRegex(ValueError, "frozen"):
                    sample_id_for(scene_id, target_camera)

    def test_gate_b_selection_is_deterministic_and_complete(self) -> None:
        selection_path = ROOT / "gate_b_selection.json"
        selection = json.loads(selection_path.read_text("utf-8"))
        samples = selection["samples"]
        ordinals = selection["candidate_ordinals"]
        self.assertEqual(selection["formal_validation_sample_count"], 17)
        self.assertEqual(len(samples), 17)
        self.assertEqual(ordinals, sorted(ordinals))
        self.assertEqual(len(ordinals), len(set(ordinals)))
        self.assertEqual(ordinals, [sample["candidate_ordinal"] for sample in samples])
        self.assertEqual(
            selection["source_inventory"],
            {
                "sha256": "1cb623fb003dca28a38cb5031a3c2e93eb41dc1a25942a13c25e549cd34b5ecd",
                "scene_count": 3400,
                "candidate_count": 30600,
            },
        )
        sample_ids = set()
        scene473_targets = set()
        all_targets = set()
        for sample in samples:
            scene_number = int(sample["scene_id"].removeprefix("scene"))
            camera_number = int(sample["target_camera"].removeprefix("cam"))
            expected_ordinal = (scene_number - 1) * 9 + (camera_number - 2)
            expected_id = (
                "Task_290_camera_conditioned_novel_view_video_rerendering_"
                f"{expected_ordinal:09d}"
            )
            self.assertEqual(sample["candidate_ordinal"], expected_ordinal)
            self.assertEqual(sample["sample_id"], expected_id)
            self.assertTrue(sample["strata"])
            self.assertEqual(len(sample["strata"]), len(set(sample["strata"])))
            self.assertEqual(len(sample["viewing_cues"]), 3)
            self.assertIn("camera_pose.json", sample["viewing_cues"][0])
            sample_ids.add(sample["sample_id"])
            all_targets.add(sample["target_camera"])
            if sample["scene_id"] == "scene473":
                scene473_targets.add(sample["target_camera"])
        expected_targets = {f"cam{index:02d}" for index in range(2, 11)}
        self.assertEqual(len(sample_ids), 17)
        self.assertEqual(all_targets, expected_targets)
        self.assertEqual(scene473_targets, expected_targets)
        validated = load_gate_b_selection(
            selection_path,
            "1cb623fb003dca28a38cb5031a3c2e93eb41dc1a25942a13c25e549cd34b5ecd",
        )
        self.assertEqual(validated["candidate_ordinals"], ordinals)
        self.assertEqual(validated["formal_validation_sample_count"], 17)
        self.assertRegex(validated["selection_sha256"], r"^[0-9a-f]{64}$")

    def test_gate_b_selection_rejects_inventory_drift(self) -> None:
        with self.assertRaisesRegex(ValueError, "source inventory mismatch"):
            load_gate_b_selection(ROOT / "gate_b_selection.json", "0" * 64)

    def test_gate_b_selection_rejects_split_complete_set(self) -> None:
        selection = json.loads((ROOT / "gate_b_selection.json").read_text("utf-8"))
        selection["samples"][2]["scene_id"] = "scene472"
        selection["samples"][2]["candidate_ordinal"] = 4239
        selection["samples"][2]["sample_id"] = (
            "Task_290_camera_conditioned_novel_view_video_rerendering_"
            "000004239"
        )
        selection["candidate_ordinals"][2] = 4239
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "selection.json"
            path.write_text(json.dumps(selection), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "complete nine-target set"):
                load_gate_b_selection(
                    path,
                    "1cb623fb003dca28a38cb5031a3c2e93eb41dc1a25942a13c25e549cd34b5ecd",
                )

    def test_gate_b_selection_rejects_noncanonical_id_width(self) -> None:
        selection = json.loads((ROOT / "gate_b_selection.json").read_text("utf-8"))
        selection["samples"][0]["sample_id"] = (
            "Task_290_camera_conditioned_novel_view_video_rerendering_00000002"
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "selection.json"
            path.write_text(json.dumps(selection), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sample ID disagrees"):
                load_gate_b_selection(
                    path,
                    "1cb623fb003dca28a38cb5031a3c2e93eb41dc1a25942a13c25e549cd34b5ecd",
                )

    def test_audit_write_is_create_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "audit.json"
            self.assertEqual(_write_create_only(path, b"first\n"), "written")
            self.assertEqual(_write_create_only(path, b"first\n"), "verified-existing")
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                _write_create_only(path, b"second\n")
            self.assertEqual(path.read_bytes(), b"first\n")

    def test_audit_write_handles_create_race_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "audit.json"

            def create_competing_file(_source: Path, destination: Path) -> None:
                destination.write_bytes(b"competing\n")
                raise FileExistsError

            with mock.patch("scripts.audit_validation.os.link", create_competing_file):
                with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                    _write_create_only(path, b"ours\n")
            self.assertEqual(path.read_bytes(), b"competing\n")

    def test_prompt_is_exact_natural_language_contract(self) -> None:
        self.assertEqual(
            PROMPT_TEXT,
            "Rerender the complete input video from the stationary target camera "
            "specified by the camera reference. Preserve the same scene, subjects, "
            "action, geometry, lighting, frame count, and timing.",
        )
        self.assertNotIn("4x4", PROMPT_TEXT)
        self.assertNotIn("[[", PROMPT_TEXT)

    def test_camera_pose_reference_is_structured_and_target_pixel_free(self) -> None:
        reference = build_camera_pose_reference("cam10", POSE)
        self.assertEqual(reference["schema_version"], REFERENCE_SCHEMA)
        self.assertEqual(reference["reference_type"], "stationary_target_camera_pose")
        self.assertEqual(reference["source_camera"], "cam01")
        self.assertEqual(reference["target_camera"], "cam10")
        self.assertEqual(reference["camera_to_world"], POSE)
        self.assertTrue(reference["stationary"])
        self.assertEqual(
            reference["coordinate_system"]["axis_transform_from_publisher"],
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        )
        self.assertNotIn("image", reference)
        self.assertNotIn("target_video", reference)

    def test_camera_pose_reference_rejects_invalid_pose(self) -> None:
        with self.assertRaisesRegex(ValueError, "4x4"):
            build_camera_pose_reference("cam02", POSE[:3])
        invalid = [row[:] for row in POSE]
        invalid[0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            build_camera_pose_reference("cam02", invalid)
        with self.assertRaisesRegex(ValueError, "unsupported target"):
            build_camera_pose_reference("cam01", POSE)

    def test_write_validate_resume_and_reference_tamper_rejection(self) -> None:
        input_bytes = b"synthetic-input-mp4"
        target_bytes = b"synthetic-target-mp4"
        candidate = _candidate(input_bytes, target_bytes)
        probe = {
            "has_audio": False,
            "codec": "avc1",
            "width": 1280,
            "height": 1280,
            "num_frames": 81,
            "fps": 15.0,
            "duration_seconds": 5.4,
        }
        with tempfile.TemporaryDirectory() as temporary_name:
            temporary = Path(temporary_name)
            input_path = temporary / "input.mp4"
            target_path = temporary / "target.mp4"
            output = temporary / "output"
            input_path.write_bytes(input_bytes)
            target_path.write_bytes(target_bytes)
            with mock.patch.object(pipeline_module, "probe_mp4", return_value=probe):
                status, sample = pipeline_module._write_sample(
                    candidate,
                    input_path,
                    target_path,
                    output,
                    COMMIT,
                    False,
                )
                self.assertEqual(status, "written")
                self.assertEqual(
                    {path.name for path in sample.iterdir()},
                    {
                        "input_video.mp4",
                        "target_video.mp4",
                        "prompt.txt",
                        "metadata.json",
                        "reference",
                    },
                )
                validation = validate_sample_directory(sample, expected_commit=COMMIT)
                self.assertEqual(validation["reference_object_count"], 1)
                self.assertEqual(validation["payload_object_count"], 5)
                metadata = json.loads((sample / "metadata.json").read_text("utf-8"))
                self.assertEqual(
                    sample.name,
                    "Task_290_camera_conditioned_novel_view_video_rerendering_"
                    "000004256",
                )
                self.assertEqual(metadata["schema_version"], "1.0")
                self.assertEqual(metadata["task"]["modality"], "rv2v")
                self.assertEqual(metadata["source"]["sample_id"], "scene473")
                self.assertEqual(metadata["optional"]["candidate_ordinal"], 4256)
                self.assertEqual(metadata["optional"]["target_camera"], "cam10")
                self.assertEqual(
                    metadata["reference"]["assets"][0]["path"], REFERENCE_PATH
                )
                self.assertEqual(
                    (sample / "prompt.txt").read_text("utf-8"), PROMPT_TEXT + "\n"
                )
                reference = json.loads((sample / REFERENCE_PATH).read_text("utf-8"))
                self.assertEqual(reference["camera_to_world"], POSE)
                status, resumed = pipeline_module._write_sample(
                    candidate,
                    input_path,
                    target_path,
                    output,
                    COMMIT,
                    False,
                )
                self.assertEqual((status, resumed), ("skipped", sample))
                (sample / REFERENCE_PATH).write_text("{}\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "reference byte count differs"):
                    pipeline_module.validate_sample(
                        sample,
                        expected_commit=COMMIT,
                        expected_candidate=candidate,
                        decode_media=False,
                    )


if __name__ == "__main__":
    unittest.main()

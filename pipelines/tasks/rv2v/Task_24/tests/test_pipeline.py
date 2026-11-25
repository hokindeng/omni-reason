from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core.sample import build_sample, decoded_first_frame_sha256  # noqa: E402
from reference.metadata_contract.core.base import validate_sample_directory  # noqa: E402
from scripts.generate import generation_stage, validate_destination_prefix  # noqa: E402
from src.config import (  # noqa: E402
    EXPECTED_FULL_UNITS,
    FULL_SELECTION_SCHEMA,
    REFERENCE_PATH,
    SOURCE_INVENTORY_SHA256,
    TASK_NAME,
)
from src.source import (  # noqa: E402
    canonical_sample_id,
    load_selection_manifest,
    sha256_file,
    validate_full_manifest,
)


COMMIT = "1" * 40


class Task24PipelineTests(unittest.TestCase):
    def test_full_manifest_is_complete_sorted_and_uses_canonical_final(self) -> None:
        repo_id = "RoboCOIN/Airbot_MMK2_fixture"
        revision = "2" * 40
        samples = []
        for episode_index in range(EXPECTED_FULL_UNITS):
            samples.append(
                {
                    "sample_id": canonical_sample_id(episode_index),
                    "canonical_index": episode_index,
                    "repo_id": repo_id,
                    "revision": revision,
                    "episode_index": episode_index,
                    "episode_length": 2,
                    "strata": ["source-action/fixture"],
                    "selection_reason": "complete fixture",
                    "input": {
                        "path": (
                            f"videos/chunk-{episode_index // 1000:03d}/"
                            "observation.images.cam_front_rgb/"
                            f"episode_{episode_index:06d}.mp4"
                        ),
                        "bytes": 1,
                        "sha256": "3" * 64,
                    },
                    "target": {
                        "path": (
                            f"videos/chunk-{episode_index // 1000:03d}/"
                            "observation.images.cam_head_rgb/"
                            f"episode_{episode_index:06d}.mp4"
                        ),
                        "bytes": 1,
                        "sha256": "4" * 64,
                    },
                }
            )
        manifest = {
            "schema_version": FULL_SELECTION_SCHEMA,
            "task": f"Task_24_{TASK_NAME}",
            "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
            "source_full_unit_count": EXPECTED_FULL_UNITS,
            "full_sample_count": EXPECTED_FULL_UNITS,
            "selection_policy": "complete fixture",
            "samples": samples,
        }
        self.assertIs(validate_full_manifest(manifest), manifest)
        self.assertEqual(
            manifest["samples"][0]["sample_id"],
            "Task_24_reference_guided_bimanual_robot_exo_to_head_ego_translation_000000000",
        )
        self.assertEqual(
            manifest["samples"][-1]["sample_id"],
            "Task_24_reference_guided_bimanual_robot_exo_to_head_ego_translation_000008950",
        )
        self.assertEqual(generation_stage(manifest), "full-final")
        validate_destination_prefix(
            "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/"
            "Task_24_reference_guided_bimanual_robot_exo_to_head_ego_translation/",
            stage="full-final",
        )
        with self.assertRaisesRegex(ValueError, "canonical Task 24 Final"):
            validate_destination_prefix(
                "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/Task_24_wrong/",
                stage="full-final",
            )

    def test_sealed_selection_is_exact_and_diverse(self) -> None:
        manifest = load_selection_manifest(
            PIPELINE_ROOT / "eval" / "2026-08-12_gate-b-selection.json"
        )
        samples = manifest["samples"]
        self.assertEqual(len(samples), 8)
        self.assertEqual(
            [sample["sample_id"] for sample in samples],
            sorted(sample["sample_id"] for sample in samples),
        )
        self.assertEqual(len({sample["canonical_index"] for sample in samples}), 8)
        self.assertEqual(len({item for sample in samples for item in sample["strata"]}), 8)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg unavailable")
    def test_sample_preserves_media_and_masks_target_frame_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_id = (
                "Task_24_reference_guided_bimanual_robot_exo_to_head_ego_translation_"
                "fixture"
            )
            sample_root = root / sample_id
            sample_root.mkdir()
            for role, source in (("input", "testsrc"), ("target", "testsrc2")):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"{source}=size=640x480:rate=30",
                        "-frames:v",
                        "3",
                        "-c:v",
                        "mpeg4",
                        "-pix_fmt",
                        "yuv420p",
                        str(sample_root / f"{role}_video.mp4"),
                    ],
                    check=True,
                )
            original = {
                role: sha256_file(sample_root / f"{role}_video.mp4")
                for role in ("input", "target")
            }
            selected = {
                "sample_id": sample_id,
                "canonical_index": 0,
                "repo_id": "RoboCOIN/Airbot_MMK2_fixture",
                "revision": "2" * 40,
                "episode_index": 0,
                "episode_length": 3,
                "strata": ["fixture"],
                "selection_reason": "fixture",
                "input": {
                    "path": "videos/chunk-000/observation.images.cam_front_rgb/episode_000000.mp4",
                    "bytes": (sample_root / "input_video.mp4").stat().st_size,
                    "sha256": original["input"],
                },
                "target": {
                    "path": "videos/chunk-000/observation.images.cam_head_rgb/episode_000000.mp4",
                    "bytes": (sample_root / "target_video.mp4").stat().st_size,
                    "sha256": original["target"],
                },
            }
            source_identity = {
                "sample_uri": "s3://__OMNI_RV2V_BUCKET__/raw/fixture/",
                "objects": {
                    role: {
                        "uri": f"s3://__OMNI_RV2V_BUCKET__/raw/{role}.mp4",
                        "version_id": "version",
                        "etag": '"etag"',
                        "checksum_sha256": "checksum",
                        "bytes": selected[role]["bytes"],
                        "sha256": selected[role]["sha256"],
                    }
                    for role in ("input", "target")
                },
            }
            metadata = build_sample(
                sample_root=sample_root,
                selected=selected,
                source_identity=source_identity,
                pipeline_commit=COMMIT,
            )
            validate_sample_directory(sample_root, expected_commit=COMMIT)
            self.assertEqual(sha256_file(sample_root / "input_video.mp4"), original["input"])
            self.assertEqual(sha256_file(sample_root / "target_video.mp4"), original["target"])
            self.assertEqual(
                decoded_first_frame_sha256(sample_root / "target_video.mp4"),
                decoded_first_frame_sha256(sample_root / REFERENCE_PATH),
            )
            self.assertEqual(
                metadata["optional"]["evaluation"],
                {
                    "target_video_scored_frame_start": 1,
                    "target_video_scored_frame_end_exclusive": 3,
                    "scored_target_frame_count": 2,
                },
            )

    def test_selection_rejects_non_canonical_sample_id(self) -> None:
        source = PIPELINE_ROOT / "eval" / "2026-08-12_gate-b-selection.json"
        manifest = json.loads(source.read_text(encoding="utf-8"))
        manifest["samples"][0]["sample_id"] += "x"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not canonical"):
                load_selection_manifest(path)

    def test_canonical_sample_id_rejects_out_of_range_indices(self) -> None:
        for value in (-1, EXPECTED_FULL_UNITS, True):
            with self.assertRaisesRegex(ValueError, "outside the frozen Full range"):
                canonical_sample_id(value)


if __name__ == "__main__":
    unittest.main()

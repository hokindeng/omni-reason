from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
COMMIT = "1" * 40
sys.path.insert(0, str(PIPELINE_ROOT))

from core.sample import validate_source_metadata  # noqa: E402
from src.config import REFERENCE_PATH, TV2V_PRODUCING_COMMIT, TV2V_TASK_TREE  # noqa: E402
from src.source import (  # noqa: E402
    assert_s3_source_stable,
    load_selection_manifest,
    selected_sample_ids,
)

GENERATOR_SPEC = importlib.util.spec_from_file_location(
    "task251_generate",
    PIPELINE_ROOT / "scripts" / "generate.py",
)
GENERATOR = importlib.util.module_from_spec(GENERATOR_SPEC)
GENERATOR_SPEC.loader.exec_module(GENERATOR)


class StableIdentityClient:
    def __init__(self, version: str = "v1") -> None:
        self.version = version

    def head_object(self, *, Bucket: str, Key: str) -> dict:  # noqa: N803
        return {
            "VersionId": self.version,
            "ETag": '"etag"',
            "ContentLength": 1,
        }


class NotFoundError(Exception):
    response = {"Error": {"Code": "404"}}


class ByteBody:
    def __init__(self, value: bytes) -> None:
        self.value = value

    def read(self) -> bytes:
        return self.value


class ResumeClient:
    def __init__(self, heads: dict[str, dict], bodies: dict[str, bytes]) -> None:
        self.heads = heads
        self.bodies = bodies

    def head_object(self, *, Bucket: str, Key: str) -> dict:  # noqa: N803
        try:
            return self.heads[f"{Bucket}/{Key}"]
        except KeyError as error:
            raise NotFoundError from error

    def get_object(self, *, Bucket: str, Key: str) -> dict:  # noqa: N803
        return {"Body": ByteBody(self.bodies[f"{Bucket}/{Key}"])}


class Task251PipelineTests(unittest.TestCase):
    @staticmethod
    def decoded_first_frame_md5(path: Path) -> str:
        return subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "md5",
                "-",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def test_local_generation_preserves_media_and_masks_frame_zero(self) -> None:
        source_fixture = Path(
            "__OMNI_WORKSPACE_HOME__/Downloads/2026-08-11_task251-final-20-samples/"
            "Task_251_real_robot_cross_view_translation_000000000"
        )
        if not source_fixture.is_dir():
            self.skipTest("local Task 251 fixture is unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_root = root / "source"
            source_root.mkdir()
            (source_root / source_fixture.name).symlink_to(
                source_fixture,
                target_is_directory=True,
            )
            output = root / "output"
            subprocess.run(
                [
                    sys.executable,
                    str(PIPELINE_ROOT / "scripts" / "generate.py"),
                    "--local-source",
                    str(source_root),
                    "--local-output",
                    str(output),
                    "--limit",
                    "1",
                    "--workers",
                    "1",
                    "--pipeline-commit",
                    COMMIT,
                ],
                check=True,
                cwd=REPOSITORY_ROOT,
                capture_output=True,
                text=True,
            )
            sample = output / source_fixture.name
            metadata = json.loads((sample / "metadata.json").read_text())
            self.assertEqual(
                (sample / "input_video.mp4").read_bytes(),
                (source_fixture / "input_video.mp4").read_bytes(),
            )
            self.assertEqual(
                (sample / "target_video.mp4").read_bytes(),
                (source_fixture / "target_video.mp4").read_bytes(),
            )
            self.assertEqual(metadata["media"]["input"]["num_frames"], 60)
            self.assertEqual(metadata["media"]["target"]["num_frames"], 60)
            self.assertEqual(
                metadata["optional"]["evaluation"]["target_video_scored_frame_start"],
                1,
            )
            self.assertEqual(
                metadata["optional"]["conditioning"]["known_target_prefix_frames"],
                1,
            )
            self.assertEqual(
                metadata["optional"]["source_tv2v"]["producing_commit"],
                TV2V_PRODUCING_COMMIT,
            )
            self.assertEqual(
                metadata["optional"]["source_tv2v"]["task_tree"],
                TV2V_TASK_TREE,
            )
            self.assertEqual(
                self.decoded_first_frame_md5(source_fixture / "target_video.mp4"),
                self.decoded_first_frame_md5(sample / REFERENCE_PATH),
            )

    def test_source_metadata_rejects_wrong_tv2v_commit(self) -> None:
        fixture = Path(
            "__OMNI_WORKSPACE_HOME__/Downloads/2026-08-11_task251-final-20-samples/"
            "Task_251_real_robot_cross_view_translation_000000000/metadata.json"
        )
        if not fixture.is_file():
            self.skipTest("local Task 251 fixture is unavailable")
        metadata = json.loads(fixture.read_text())
        metadata["pipeline"]["commit"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "producing commit drift"):
            validate_source_metadata(metadata)

    def test_s3_identity_rejects_version_drift(self) -> None:
        identity = {
            "bucket": "source",
            "objects": {
                "metadata.json": {
                    "key": "prefix/sample/metadata.json",
                    "version_id": "v1",
                    "etag": "etag",
                    "bytes": 1,
                }
            },
        }
        assert_s3_source_stable(StableIdentityClient(), identity)
        with self.assertRaisesRegex(RuntimeError, "changed in flight"):
            assert_s3_source_stable(StableIdentityClient("v2"), identity)

    def test_v2_selection_is_exact_unique_and_sorted(self) -> None:
        manifest_path = PIPELINE_ROOT / "eval" / "2026-08-11_gate-b-v2-selection.json"
        manifest = load_selection_manifest(manifest_path)
        sample_ids = selected_sample_ids(manifest)
        self.assertEqual(len(sample_ids), 8)
        self.assertEqual(sample_ids, sorted(sample_ids))
        self.assertEqual(len(sample_ids), len(set(sample_ids)))
        self.assertEqual(manifest["machine_audit"]["sample_count"], 100)

    def test_selection_rejects_duplicate_sample_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": "rv2v-task251-validation-selection/1",
                        "task": "Task_251_real_robot_cross_view_translation",
                        "source_sample_count": 2,
                        "machine_audit": {
                            "run_id": "a" * 64,
                            "sample_count": 2,
                            "receipt_sha256": "b" * 64,
                        },
                        "formal_validation_sample_count": 2,
                        "selection_policy": "test",
                        "samples": [
                            {
                                "sample_id": "Task_251_real_robot_cross_view_translation_duplicate",
                                "machine_audit_ordinal": 0,
                                "episode_index": 0,
                                "source_common_frames": 60,
                                "strata": ["test"],
                                "selection_reason": "test",
                            },
                            {
                                "sample_id": "Task_251_real_robot_cross_view_translation_duplicate",
                                "machine_audit_ordinal": 1,
                                "episode_index": 1,
                                "source_common_frames": 60,
                                "strata": ["test"],
                                "selection_reason": "test",
                            },
                        ],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "unique and sorted"):
                load_selection_manifest(path)

    def test_s3_resume_verifies_complete_sample_without_writes(self) -> None:
        sample_id = "sample"
        destination_prefix = "s3://destination/run"
        with tempfile.TemporaryDirectory() as directory:
            sample_root = Path(directory) / sample_id
            (sample_root / "reference").mkdir(parents=True)
            contents = {
                "input_video.mp4": b"input",
                "target_video.mp4": b"target",
                "prompt.txt": b"prompt",
                "metadata.json": b"metadata",
                "reference/reference_image1.png": b"reference",
            }
            for name, body in contents.items():
                path = sample_root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(body)
            heads = {}
            bodies = {}
            for name, body in contents.items():
                key = f"destination/run/{sample_id}/{name}"
                etag = "input-etag" if name == "input_video.mp4" else "target-etag"
                heads[key] = {"ContentLength": len(body), "ETag": f'"{etag}"'}
                bodies[key] = body
            source_identity = {
                "bucket": "source",
                "objects": {
                    "input_video.mp4": {
                        "key": "source/input_video.mp4",
                        "version_id": "v1",
                        "etag": "input-etag",
                        "bytes": len(contents["input_video.mp4"]),
                    },
                    "target_video.mp4": {
                        "key": "source/target_video.mp4",
                        "version_id": "v1",
                        "etag": "target-etag",
                        "bytes": len(contents["target_video.mp4"]),
                    },
                    "metadata.json": {
                        "key": "source/metadata.json",
                        "version_id": "v1",
                        "etag": "source-metadata-etag",
                        "bytes": 1,
                    },
                },
            }
            for source in source_identity["objects"].values():
                heads[f"source/{source['key']}"] = {
                    "ContentLength": source["bytes"],
                    "ETag": f'"{source["etag"]}"',
                    "VersionId": source["version_id"],
                }
            client = ResumeClient(heads, bodies)
            inventory = GENERATOR.destination_inventory(
                client,
                bucket="destination",
                prefix="run",
                sample_id=sample_id,
            )
            result = GENERATOR.verify_completed_s3_sample(
                client,
                sample_root=sample_root,
                source_identity=source_identity,
                destination_prefix=destination_prefix,
                inventory=inventory,
            )
            self.assertTrue(result["resumed"])
            self.assertEqual(result["payload_object_count"], 5)

    def test_s3_resume_rejects_partial_sample(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sample_root = Path(directory) / "sample"
            sample_root.mkdir()
            with self.assertRaisesRegex(FileExistsError, "partial destination"):
                GENERATOR.verify_completed_s3_sample(
                    ResumeClient({}, {}),
                    sample_root=sample_root,
                    source_identity={},
                    destination_prefix="s3://destination/run",
                    inventory={"input_video.mp4": {"ContentLength": 1}},
                )


if __name__ == "__main__":
    unittest.main()

"""Task 157 contract, derivation, and synthetic four-file tests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.artifacts import validate_sample  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    CONTACT_LABEL_PROVENANCE,
    CONTACT_MASK_SCOPE,
    DERIVATION_RULE_VERSION,
    PROMPT_TEXT,
    generation_manifest_contract,
)
from src.pipeline.contact import (  # noqa: E402
    HandState,
    SemanticEntity,
    adjacent_object_mask,
    derive_frame_masks,
    dilate_cross,
    rasterize,
    resolve_hand_state,
)
from src.pipeline.pipeline import Task157Pipeline  # noqa: E402
from src.pipeline.source import SourceAsset, obtain_asset, sha256_file  # noqa: E402


class ContactDerivationTest(unittest.TestCase):
    def test_frozen_v2_prompt_and_manifest_contract(self) -> None:
        encoded = PROMPT_TEXT.encode("utf-8")
        self.assertEqual(len(encoded), 356)
        self.assertEqual(
            hashlib.sha256(encoded).hexdigest(),
            "4bdc812b882904801a327c430eeb8c2e3f4068aee210d75ed8aa6fc386eca01c",
        )
        manifest = generation_manifest_contract("config-digest")
        self.assertEqual(
            manifest["contact_label_provenance"],
            "derived (sparse-anchor propagation + mask adjacency)",
        )
        self.assertEqual(manifest["contact_label_provenance"], CONTACT_LABEL_PROVENANCE)
        self.assertEqual(manifest["contact_mask_scope"], CONTACT_MASK_SCOPE)
        self.assertEqual(
            manifest["contact_derivation_rule_version"], DERIVATION_RULE_VERSION
        )

    def test_cross_dilation_is_manhattan_radius(self) -> None:
        mask = np.zeros((15, 15), dtype=np.uint8)
        mask[7, 7] = 1
        dilated = dilate_cross(mask, iterations=5)
        self.assertTrue(dilated[7, 12])
        self.assertFalse(dilated[12, 12])

    def test_direct_contact_and_invalid_relation(self) -> None:
        direct = {
            "annotations": [
                {
                    "id": "hand",
                    "name": "left hand",
                    "class_id": 300,
                    "in_contact_object": "object",
                },
                {"id": "object", "name": "knife", "class_id": 4},
            ]
        }
        state = resolve_hand_state(direct, "left")
        self.assertEqual(state.kind, "contact")
        self.assertEqual(state.contact.name, "knife")
        invalid = {
            "annotations": [
                {
                    "id": "hand",
                    "name": "right hand",
                    "class_id": 301,
                    "in_contact_object": "inconclusive",
                }
            ]
        }
        self.assertEqual(resolve_hand_state(invalid, "right").kind, "invalid")

    def test_on_hand_glove_resolves_external_object(self) -> None:
        frame = {
            "annotations": [
                {
                    "id": "hand",
                    "name": "right hand",
                    "class_id": 301,
                    "in_contact_object": "glove",
                },
                {
                    "id": "glove",
                    "name": "oven glove",
                    "class_id": 14,
                    "on_which_hand": ["right hand"],
                    "in_contact_object": "tray",
                },
                {"id": "tray", "name": "baking tray", "class_id": 75},
            ]
        }
        state = resolve_hand_state(frame, "right")
        self.assertEqual(state.kind, "contact")
        self.assertEqual(state.contact.name, "baking tray")
        self.assertEqual(state.on_hand_gloves[0].name, "oven glove")

    def test_render_uses_full_entity_after_adjacency_validation(self) -> None:
        annotations = [
            {
                "id": "hand",
                "name": "left hand",
                "class_id": 300,
                "segments": [[(10, 10), (20, 10), (20, 20), (10, 20)]],
            },
            {
                "id": "entity",
                "name": "pancake",
                "class_id": 184,
                "segments": [
                    [(21, 10), (31, 10), (31, 20), (21, 20)],
                    [(100, 100), (110, 100), (110, 110), (100, 110)],
                ],
            },
        ]
        state = HandState("contact", contact=SemanticEntity(184, "pancake"))
        hand_mask = rasterize(annotations[0]["segments"])
        adjacent = adjacent_object_mask(annotations, hand_mask, state.contact)
        layers = derive_frame_masks(annotations, state, HandState("absent"))
        self.assertEqual(int(adjacent[105, 105]), 0)
        self.assertEqual(int(layers["object"][105, 105]), 1)


class PipelineIntegrationTest(unittest.TestCase):
    def test_versioned_s3_download_uses_transfer_extra_args(self) -> None:
        payload = b"versioned-source"
        asset = SourceAsset(
            uri="s3://fixture/source.bin",
            bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            etag='"fixture"',
            version_id="version-1",
        )
        client = MagicMock()

        def download_fileobj(**kwargs: object) -> None:
            kwargs["Fileobj"].write(payload)

        client.download_fileobj.side_effect = download_fileobj
        session = MagicMock()
        session.client.return_value = client
        with tempfile.TemporaryDirectory(prefix="task157-source-test-") as name:
            destination = Path(name) / "source.bin"
            with patch("src.pipeline.source.boto3.Session", return_value=session):
                self.assertEqual(
                    obtain_asset(
                        asset,
                        destination,
                        download_raw=True,
                        profile="fixture-profile",
                    ),
                    destination,
                )
        call = client.download_fileobj.call_args.kwargs
        self.assertEqual(call["Bucket"], "fixture")
        self.assertEqual(call["Key"], "source.bin")
        self.assertEqual(call["ExtraArgs"], {"VersionId": "version-1"})

    @staticmethod
    def _annotation_frame(video_id: str, number: int) -> dict:
        return {
            "image": {
                "image_path": f"{video_id}/{video_id}_frame_{number:010d}.jpg",
                "name": f"{video_id}_frame_{number:010d}.jpg",
                "subsequence": f"{video_id}_seq_00001",
                "video": video_id,
            },
            "annotations": [
                {
                    "id": "hand",
                    "name": "left hand",
                    "class_id": 300,
                    "in_contact_object": "object",
                    "segments": [],
                },
                {"id": "object", "name": "cup", "class_id": 7, "segments": []},
            ],
        }

    @staticmethod
    def _dense_frame(video_id: str, number: int) -> dict:
        interpolation = f"{video_id}_0001"
        return {
            "image": {
                "image_path": f"{video_id}/{video_id}_frame_{number:010d}.png",
                "name": f"{video_id}_frame_{number:010d}.png",
                "interpolation": interpolation,
                "video": video_id,
                # Deliberately stale release fields: deterministic correction must
                # rebuild the true 1..5 boundary from interpolation membership.
                "interpolation_start_frame": f"{video_id}_frame_{999:010d}.png",
                "interpolation_end_frame": f"{video_id}_frame_{1000:010d}.png",
            },
            "annotations": [
                {
                    "id": f"hand-{number}",
                    "name": "left hand",
                    "class_id": 300,
                    "type": int(number in (1, 5)),
                    "segments": [[[100, 180], [150, 180], [150, 230], [100, 230]]],
                },
                {
                    "id": f"object-{number}",
                    "name": "cup",
                    "class_id": 7,
                    "type": int(number in (1, 5)),
                    "segments": [
                        [[151, 180], [205, 180], [205, 235], [151, 235]],
                        [[500, 100], [530, 100], [530, 130], [500, 130]],
                    ],
                },
            ],
        }

    def test_four_file_generation_and_exact_resume(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task157-test-") as temporary_name:
            root = Path(temporary_name)
            video_id = "P99_99"
            cache = root / "raw" / video_id
            cache.mkdir(parents=True)
            video = cache / f"{video_id}.MP4"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (320, 180)
            )
            for index in range(10):
                frame = np.full((180, 320, 3), (index * 15) % 255, dtype=np.uint8)
                cv2.circle(frame, (120 + index, 90), 20, (20, 100, 220), -1)
                writer.write(frame)
            writer.release()
            sparse = cache / f"{video_id}.json"
            sparse.write_text(
                json.dumps(
                    {
                        "info": {"Dataset Name": "VISOR"},
                        "video_annotations": [
                            self._annotation_frame(video_id, 1),
                            self._annotation_frame(video_id, 5),
                        ],
                    }
                ),
                encoding="utf-8",
            )
            dense = cache / f"{video_id}_interpolations.zip"
            with zipfile.ZipFile(dense, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(
                    f"{video_id}_interpolations.json",
                    json.dumps(
                        {
                            "info": {"Dataset Name": "VISOR"},
                            "video_annotations": [
                                self._dense_frame(video_id, number) for number in range(1, 6)
                            ],
                        }
                    ),
                )
            sparse_rgb = cache / f"{video_id}_sparse_rgb.zip"
            with zipfile.ZipFile(sparse_rgb, "w") as archive:
                for number in (1, 5):
                    image = np.full((180, 320, 3), number * 20, dtype=np.uint8)
                    ok, encoded = cv2.imencode(".jpg", image)
                    self.assertTrue(ok)
                    archive.writestr(
                        f"{video_id}_frame_{number:010d}.jpg", encoded.tobytes()
                    )
            assets = {
                "video": video,
                "sparse_annotations": sparse,
                "dense_annotations": dense,
                "sparse_rgb": sparse_rgb,
            }
            inventory = root / "source_inventory.json"
            inventory.write_text(
                json.dumps(
                    {
                        "schema_version": "task157-visor-source-inventory/1",
                        "records": [
                            {
                                "split": "train",
                                "video_id": video_id,
                                **{
                                    name: {
                                        "uri": f"s3://fixture/{path.name}",
                                        "bytes": path.stat().st_size,
                                        "sha256": sha256_file(path),
                                        "etag": f"fixture-etag-{name}",
                                        "version_id": f"fixture-{name}",
                                    }
                                    for name, path in assets.items()
                                },
                            }
                        ],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            manifest = root / "candidate_manifest.json"
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(ROOT)
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "build_candidate_manifest.py"),
                    "--source-inventory",
                    str(inventory),
                    "--raw-cache",
                    str(root / "raw"),
                    "--output",
                    str(manifest),
                    "--workers",
                    "2",
                ],
                check=True,
                env=environment,
                capture_output=True,
            )
            first_manifest_bytes = manifest.read_bytes()
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "build_candidate_manifest.py"),
                    "--source-inventory",
                    str(inventory),
                    "--raw-cache",
                    str(root / "raw"),
                    "--output",
                    str(manifest),
                ],
                check=True,
                env=environment,
                capture_output=True,
            )
            self.assertEqual(first_manifest_bytes, manifest.read_bytes())
            pipeline = Task157Pipeline(
                inventory,
                manifest,
                root / "raw",
                root / "output",
                commit="a" * 40,
            )
            first = pipeline.run(num_samples=1)
            self.assertEqual(first["processed"], 1)
            self.assertEqual(first["skipped"], 0)
            sample = root / "output" / "Task_157_hand_object_interaction_segmentation_000000000"
            validate_sample(sample, "a" * 40)
            pipeline.validate_task_sample(sample)
            self.assertEqual((sample / "prompt.txt").read_bytes(), PROMPT_TEXT.encode())
            metadata = json.loads((sample / "metadata.json").read_text())
            self.assertEqual(metadata["schema_version"], "1.2")
            self.assertEqual(metadata["pipeline"]["commit"], "a" * 40)
            self.assertEqual(metadata["optional"]["mask_exterior_max_channel_delta"], 0)
            self.assertGreater(metadata["optional"]["changed_mask_pixels"], 0)
            before = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sample.iterdir()
            }
            second = pipeline.run(num_samples=1)
            self.assertEqual(second["processed"], 0)
            self.assertEqual(second["skipped"], 1)
            after = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sample.iterdir()
            }
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()

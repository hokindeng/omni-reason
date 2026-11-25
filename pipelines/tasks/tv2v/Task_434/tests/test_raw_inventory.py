from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src.pipeline.acquisition import (
    ACQUISITION_PROTOCOL,
    ACQUISITION_SCHEMA,
    EXPECTED_TAGS,
)
from src.pipeline.raw_inventory import (
    EXPECTED_RAW_HDF5_BYTES,
    EXPECTED_RAW_OBJECT_COUNT,
    RAW_INVENTORY_PUBLICATION_PROTOCOL,
    RawInventoryError,
    build_raw_inventory,
    verify_raw_inventory_publication,
)


MANIFEST_SHA256 = "b" * 64


def _candidates() -> tuple[dict[str, object], ...]:
    return (
        {
            "modalities": {
                "ir069": {"file_name": "ir069/2018/ir069.h5"},
                "ir107": {"file_name": "ir107/2018/ir107.h5"},
                "vil": {"file_name": "vil/2018/vil.h5"},
            }
        },
    )


def _write_sources(root: Path) -> dict[str, bytes]:
    values = {
        "ir069/2018/ir069.h5": b"ir069 fixture bytes",
        "ir107/2018/ir107.h5": b"ir107 fixture bytes",
        "vil/2018/vil.h5": b"vil fixture bytes",
    }
    for relative, payload in values.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return values


def _write_receipt(
    path: Path,
    source_values: dict[str, bytes],
    *,
    manifest_sha256: str = MANIFEST_SHA256,
) -> str:
    objects = []
    all_values = {"CATALOG.csv": b"catalog fixture"}
    all_values.update({f"data/{key}": value for key, value in source_values.items()})
    for index, (relative_key, payload) in enumerate(sorted(all_values.items()), start=1):
        objects.append(
            {
                "relative_key": relative_key,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "source": {
                    "bucket": "sevir",
                    "key": relative_key,
                    "etag": f"{index:032x}",
                    "last_modified": "2020-04-15T02:17:13Z",
                },
                "raw": {
                    "bucket": "__OMNI_TV2V_BUCKET__",
                    "key": (
                        "raw/taxonomy/"
                        "Task_434_dual_ir_satellite_to_radar_video_translation_data-pipeline/"
                        + relative_key
                    ),
                    "version_id": f"version-{index}",
                    "etag": f"{index + 100:032x}",
                    "checksum_sha256": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
                    "checksum_type": "FULL_OBJECT",
                    "server_side_encryption": "AES256",
                    "tags": dict(EXPECTED_TAGS),
                },
            }
        )
    value = {
        "schema_version": ACQUISITION_SCHEMA,
        "task": "Task_434",
        "owner": "task-owner",
        "source_manifest_sha256": manifest_sha256,
        "source": {"bucket": "sevir", "region": "us-west-2"},
        "raw": {
            "bucket": "__OMNI_TV2V_BUCKET__",
            "expected_bucket_owner": "__OMNI_AWS_ACCOUNT__",
            "prefix": (
                "raw/taxonomy/"
                "Task_434_dual_ir_satellite_to_radar_video_translation_data-pipeline/"
            ),
            "region": "us-east-2",
            "required_tags": dict(EXPECTED_TAGS),
        },
        "objects": objects,
        "summary": {
            "object_count": len(objects),
            "total_bytes": sum(item["bytes"] for item in objects),
        },
    }
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    marker = {
        "schema_version": "1.0",
        "protocol": ACQUISITION_PROTOCOL,
        "state": "COMMITTED",
        "receipt": {"file": path.name, "bytes": len(payload), "sha256": digest},
    }
    path.with_name(f"{path.name}.commit.json").write_bytes(
        (json.dumps(marker, indent=2, sort_keys=True) + "\n").encode()
    )
    return digest


class RawInventoryTests(unittest.TestCase):
    def test_frozen_production_census_constants(self) -> None:
        self.assertEqual(EXPECTED_RAW_OBJECT_COUNT, 30)
        self.assertEqual(EXPECTED_RAW_HDF5_BYTES, 214_748_888_640)

    def test_build_is_exact_create_only_committed_and_idempotent(self) -> None:
        candidates = _candidates()
        publication = SimpleNamespace(
            candidates=candidates,
            audit={"manifest_sha256": MANIFEST_SHA256},
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_root = root / "dataset"
            dataset_root.mkdir()
            source_values = _write_sources(dataset_root)
            receipt = root / "acquisition.json"
            receipt_digest = _write_receipt(receipt, source_values)
            # An unrelated file must not leak into the exact manifest-derived set.
            (dataset_root / "unreferenced.h5").write_bytes(b"not inventoried")
            output = root / "raw-inventory.json"
            with mock.patch(
                "src.pipeline.raw_inventory.verify_manifest_publication",
                return_value=publication,
            ):
                result = build_raw_inventory(
                    root / "manifest.jsonl",
                    root / "audit.json",
                    receipt,
                    dataset_root,
                    output,
                    require_frozen_catalog=False,
                    expected_object_count=3,
                    expected_total_bytes=sum(map(len, source_values.values())),
                )
                repeated = build_raw_inventory(
                    root / "manifest.jsonl",
                    root / "audit.json",
                    receipt,
                    dataset_root,
                    output,
                    require_frozen_catalog=False,
                    expected_object_count=3,
                    expected_total_bytes=sum(map(len, source_values.values())),
                )
            self.assertEqual(result, repeated)
            payload = json.loads(output.read_bytes())
            self.assertEqual(
                [entry["file_name"] for entry in payload["entries"]],
                sorted(source_values),
            )
            self.assertEqual(result["object_count"], 3)
            self.assertEqual(result["total_bytes"], sum(map(len, source_values.values())))
            self.assertEqual(result["acquisition_receipt_sha256"], receipt_digest)
            self.assertEqual(payload["schema_version"], "task434-raw-inventory/2")
            self.assertEqual(payload["acquisition_receipt_sha256"], receipt_digest)
            marker = output.with_name(f"{output.name}.commit.json")
            self.assertTrue(marker.is_file())
            verified = verify_raw_inventory_publication(
                output,
                expected_sha256=result["inventory_sha256"],
                expected_acquisition_receipt_sha256=receipt_digest,
                expected_manifest_sha256=MANIFEST_SHA256,
                expected_files=set(source_values),
            )
            self.assertEqual(set(verified.entries), set(source_values))
            vil = verified.entries["vil/2018/vil.h5"]
            self.assertEqual(vil.source_key, "data/vil/2018/vil.h5")
            self.assertEqual(vil.raw_version_id, "version-4")
            self.assertTrue(vil.versioned_raw_uri.endswith("?versionId=version-4"))

            tampered = copy.deepcopy(payload)
            tampered["entries"][0]["raw"]["key"] = "raw/other-task/object.h5"
            tampered_path = root / "tampered-inventory.json"
            tampered_bytes = (
                json.dumps(tampered, indent=2, sort_keys=True) + "\n"
            ).encode()
            tampered_path.write_bytes(tampered_bytes)
            tampered_digest = hashlib.sha256(tampered_bytes).hexdigest()
            tampered_marker = {
                "schema_version": "1.0",
                "protocol": RAW_INVENTORY_PUBLICATION_PROTOCOL,
                "state": "COMMITTED",
                "inventory": {
                    "file": tampered_path.name,
                    "bytes": len(tampered_bytes),
                    "sha256": tampered_digest,
                },
            }
            tampered_path.with_name(
                f"{tampered_path.name}.commit.json"
            ).write_bytes(
                (json.dumps(tampered_marker, indent=2, sort_keys=True) + "\n").encode()
            )
            with self.assertRaisesRegex(
                RawInventoryError, "canonical acquisition identity"
            ):
                verify_raw_inventory_publication(
                    tampered_path,
                    expected_sha256=tampered_digest,
                    expected_acquisition_receipt_sha256=receipt_digest,
                    expected_manifest_sha256=MANIFEST_SHA256,
                    expected_files=set(source_values),
                )

    def test_local_hdf5_must_match_exact_version_receipt_hash(self) -> None:
        publication = SimpleNamespace(
            candidates=_candidates(),
            audit={"manifest_sha256": MANIFEST_SHA256},
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_root = root / "dataset"
            dataset_root.mkdir()
            values = _write_sources(dataset_root)
            receipt = root / "acquisition.json"
            _write_receipt(receipt, values)
            changed = dataset_root / "vil/2018/vil.h5"
            changed.write_bytes(b"X" + changed.read_bytes()[1:])
            with mock.patch(
                "src.pipeline.raw_inventory.verify_manifest_publication",
                return_value=publication,
            ), self.assertRaisesRegex(
                RawInventoryError, "differs from exact-VersionId acquisition receipt"
            ):
                build_raw_inventory(
                    root / "manifest.jsonl",
                    root / "audit.json",
                    receipt,
                    dataset_root,
                    root / "raw-inventory.json",
                    require_frozen_catalog=False,
                    expected_object_count=3,
                    expected_total_bytes=sum(map(len, values.values())),
                )

    def test_uncommitted_payload_and_symlinked_source_fail_closed(self) -> None:
        candidates = _candidates()
        publication = SimpleNamespace(
            candidates=candidates,
            audit={"manifest_sha256": MANIFEST_SHA256},
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_root = root / "dataset"
            dataset_root.mkdir()
            values = _write_sources(dataset_root)
            receipt = root / "acquisition.json"
            _write_receipt(receipt, values)
            target = dataset_root / "ir069/2018/real.h5"
            target.write_bytes(values["ir069/2018/ir069.h5"])
            source = dataset_root / "ir069/2018/ir069.h5"
            source.unlink()
            source.symlink_to(target.name)
            output = root / "raw-inventory.json"
            with mock.patch(
                "src.pipeline.raw_inventory.verify_manifest_publication",
                return_value=publication,
            ):
                with self.assertRaisesRegex(
                    RawInventoryError,
                    "cannot safely open|not a non-empty regular file",
                ):
                    build_raw_inventory(
                        root / "manifest.jsonl",
                        root / "audit.json",
                        receipt,
                        dataset_root,
                        output,
                        require_frozen_catalog=False,
                        expected_object_count=3,
                        expected_total_bytes=None,
                    )
            self.assertFalse(output.exists())

            payload = {
                "schema_version": "task434-raw-inventory/2",
                "dataset": "SEVIR",
                "canonical_raw_prefix": (
                    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                    "Task_434_dual_ir_satellite_to_radar_video_translation_data-pipeline/"
                ),
                "acquisition_receipt_sha256": "d" * 64,
                "source_manifest_sha256": MANIFEST_SHA256,
                "entries": [
                    {
                        "file_name": name,
                        "bytes": len(value),
                        "sha256": "a" * 64,
                        "source": {},
                        "raw": {},
                    }
                    for name, value in sorted(values.items())
                ],
            }
            output.write_bytes(
                (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
            )
            with self.assertRaisesRegex(RawInventoryError, "without a commit marker"):
                verify_raw_inventory_publication(
                    output,
                    expected_sha256="c" * 64,
                    expected_acquisition_receipt_sha256="d" * 64,
                    expected_manifest_sha256=MANIFEST_SHA256,
                    expected_files=set(values),
                )


if __name__ == "__main__":
    unittest.main()

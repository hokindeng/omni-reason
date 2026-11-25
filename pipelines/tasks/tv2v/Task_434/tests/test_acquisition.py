from __future__ import annotations

import base64
import hashlib
import io
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src.pipeline.acquisition import (
    EXPECTED_TAGS,
    RAW_BUCKET,
    RAW_KEY_PREFIX,
    SOURCE_BUCKET,
    AcquisitionError,
    build_acquisition_receipt,
    verify_acquisition_receipt_publication,
)


MANIFEST_SHA256 = "b" * 64


def _candidate() -> dict[str, object]:
    return {
        "modalities": {
            "ir069": {"file_name": "ir069/2018/ir069.h5"},
            "ir107": {"file_name": "ir107/2018/ir107.h5"},
            "vil": {"file_name": "vil/2018/vil.h5"},
        }
    }


def _local_objects(root: Path) -> dict[str, bytes]:
    values = {
        "CATALOG.csv": b"small catalog fixture\n",
        "data/ir069/2018/ir069.h5": b"ir069 exact fixture bytes",
        "data/ir107/2018/ir107.h5": b"ir107 exact fixture bytes",
        "data/vil/2018/vil.h5": b"vil exact fixture bytes",
    }
    for relative_key, payload in values.items():
        path = root / relative_key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return values


def _etag(payload: bytes) -> str:
    return hashlib.md5(payload).hexdigest()


def _checksum(payload: bytes) -> str:
    return base64.b64encode(hashlib.sha256(payload).digest()).decode("ascii")


class _SourceClient:
    def __init__(self, values: dict[str, bytes]) -> None:
        self.values = values
        self.head_calls: list[str] = []

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        if Bucket != SOURCE_BUCKET:
            raise AssertionError(Bucket)
        self.head_calls.append(Key)
        payload = self.values[Key]
        return {
            "ContentLength": len(payload),
            "ETag": f'"{_etag(payload)}"',
            "LastModified": datetime(2020, 4, 15, 2, 17, 13, tzinfo=timezone.utc),
        }


class _RawClient:
    def __init__(self, values: dict[str, bytes]) -> None:
        self.values = values
        self.get_calls: list[tuple[str, str]] = []
        self.version_suffix = ""
        self.list_calls = 0
        self.bad_tag_key: str | None = None
        self.bad_checksum_key: str | None = None
        self.missing_version_key: str | None = None
        self.null_version_key: str | None = None
        self.corrupt_get_key: str | None = None
        self.current_drift_key: str | None = None
        self.late_current_drift_key: str | None = None
        self.extra_remote_key: str | None = None
        self._current_head_counts: dict[str, int] = {}

    def _relative(self, key: str) -> str:
        if not key.startswith(RAW_KEY_PREFIX):
            raise AssertionError(key)
        return key.removeprefix(RAW_KEY_PREFIX)

    def _version(self, relative_key: str) -> str:
        return f"version/+={relative_key}{self.version_suffix}"

    def _metadata(self, relative_key: str) -> dict[str, str]:
        payload = self.values[relative_key]
        return {
            "source-bucket": SOURCE_BUCKET,
            "source-bytes": str(len(payload)),
            "source-etag": _etag(payload),
            "source-key": relative_key,
            "task": "Task_434",
        }

    def _identity(self, relative_key: str) -> dict[str, object]:
        payload = self.values[relative_key]
        value = {
            "ContentLength": len(payload),
            "ETag": f'"{_etag(payload)}"',
            "VersionId": self._version(relative_key),
            "ChecksumSHA256": _checksum(payload),
            "ChecksumType": "FULL_OBJECT",
            "ServerSideEncryption": "AES256",
            "Metadata": self._metadata(relative_key),
        }
        if relative_key == self.bad_checksum_key:
            value["ChecksumSHA256"] = base64.b64encode(bytes(32)).decode("ascii")
        if relative_key == self.missing_version_key:
            value.pop("VersionId")
        if relative_key == self.null_version_key:
            value["VersionId"] = "null"
        return value

    def head_object(self, **kwargs: object) -> dict[str, object]:
        if kwargs["Bucket"] != RAW_BUCKET:
            raise AssertionError(kwargs["Bucket"])
        relative_key = self._relative(str(kwargs["Key"]))
        version_id = kwargs.get("VersionId")
        if version_id is not None and version_id != self._version(relative_key):
            raise AssertionError(version_id)
        value = self._identity(relative_key)
        if "VersionId" not in kwargs:
            count = self._current_head_counts.get(relative_key, 0) + 1
            self._current_head_counts[relative_key] = count
            if relative_key == self.current_drift_key and count >= 2:
                value["VersionId"] = f"{self._version(relative_key)}-new-current"
            if relative_key == self.late_current_drift_key and count >= 3:
                value["VersionId"] = f"{self._version(relative_key)}-late-current"
        return value

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        if kwargs["Bucket"] != RAW_BUCKET or kwargs["Prefix"] != RAW_KEY_PREFIX:
            raise AssertionError(kwargs)
        if "ContinuationToken" in kwargs:
            raise AssertionError("fixture census must fit in one page")
        self.list_calls += 1
        entries = [
            {
                "Key": RAW_KEY_PREFIX + key,
                "Size": len(payload),
                "ETag": f'"{_etag(payload)}"',
                "LastModified": datetime(
                    2026, 9, 5, 0, 0, 0, tzinfo=timezone.utc
                ),
            }
            for key, payload in sorted(self.values.items())
        ]
        if self.extra_remote_key is not None:
            entries.append(
                {
                    "Key": RAW_KEY_PREFIX + self.extra_remote_key,
                    "Size": 1,
                    "ETag": f'"{"0" * 32}"',
                    "LastModified": datetime(
                        2026, 9, 5, 0, 0, 0, tzinfo=timezone.utc
                    ),
                }
            )
        return {
            "Contents": entries,
            "KeyCount": len(entries),
            "IsTruncated": False,
        }

    def get_object(self, **kwargs: object) -> dict[str, object]:
        relative_key = self._relative(str(kwargs["Key"]))
        version_id = str(kwargs["VersionId"])
        if version_id != self._version(relative_key):
            raise AssertionError(version_id)
        self.get_calls.append((relative_key, version_id))
        identity = self._identity(relative_key)
        payload = self.values[relative_key]
        if relative_key == self.corrupt_get_key:
            payload = bytes([payload[0] ^ 1]) + payload[1:]
        return {**identity, "Body": io.BytesIO(payload)}

    def get_object_tagging(self, **kwargs: object) -> dict[str, object]:
        relative_key = self._relative(str(kwargs["Key"]))
        if kwargs["VersionId"] != self._version(relative_key):
            raise AssertionError(kwargs["VersionId"])
        tags = dict(EXPECTED_TAGS)
        if relative_key == self.bad_tag_key:
            tags["Stage"] = "Final"
        return {
            "TagSet": [
                {"Key": key, "Value": value} for key, value in sorted(tags.items())
            ]
        }


class AcquisitionReceiptTests(unittest.TestCase):
    def _build(
        self,
        root: Path,
        raw_root: Path,
        values: dict[str, bytes],
        source: _SourceClient,
        raw: _RawClient,
    ) -> dict[str, object]:
        publication = SimpleNamespace(
            candidates=(_candidate(),),
            audit={"manifest_sha256": MANIFEST_SHA256},
        )
        with mock.patch(
            "src.pipeline.acquisition.verify_manifest_publication",
            return_value=publication,
        ), mock.patch(
            "src.pipeline.acquisition.CATALOG_SHA256",
            hashlib.sha256(values["CATALOG.csv"]).hexdigest(),
        ):
            return build_acquisition_receipt(
                root / "manifest.jsonl",
                root / "audit.json",
                raw_root,
                root / "acquisition.json",
                source_client=source,
                raw_client=raw,
                require_frozen_catalog=False,
                expected_object_count=len(values),
                expected_total_bytes=sum(map(len, values.values())),
            )

    def test_full_exact_version_readback_commits_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_root = root / "raw"
            raw_root.mkdir()
            values = _local_objects(raw_root)
            source = _SourceClient(values)
            raw = _RawClient(values)
            result = self._build(root, raw_root, values, source, raw)
            repeated = self._build(root, raw_root, values, source, raw)

            self.assertEqual(result, repeated)
            self.assertEqual(result["object_count"], 4)
            self.assertEqual(result["total_bytes"], sum(map(len, values.values())))
            self.assertEqual(
                sorted(relative_key for relative_key, _version_id in raw.get_calls),
                sorted(list(values) * 2),
            )
            self.assertEqual(sorted(source.head_calls), sorted(list(values) * 4))
            self.assertEqual(raw.list_calls, 4)
            verified = verify_acquisition_receipt_publication(
                root / "acquisition.json",
                expected_sha256=str(result["receipt_sha256"]),
                expected_source_manifest_sha256=MANIFEST_SHA256,
                expected_relative_keys=set(values),
                expected_total_bytes=sum(map(len, values.values())),
            )
            uri = verified.objects["data/vil/2018/vil.h5"].versioned_raw_uri
            self.assertIn("?versionId=version%2F%2B%3Ddata%2Fvil", uri)

    def test_mismatched_get_tags_and_missing_version_fail_closed(self) -> None:
        failure_modes = (
            ("corrupt_get_key", "data/ir069/2018/ir069.h5", "differs from local"),
            ("bad_tag_key", "data/ir107/2018/ir107.h5", "Raw tags differ"),
            (
                "bad_checksum_key",
                "data/ir107/2018/ir107.h5",
                "FULL_OBJECT checksum differs",
            ),
            ("missing_version_key", "data/vil/2018/vil.h5", "VersionId"),
            (
                "null_version_key",
                "data/vil/2018/vil.h5",
                "immutable version",
            ),
            (
                "current_drift_key",
                "data/vil/2018/vil.h5",
                "no longer the current live object",
            ),
            (
                "late_current_drift_key",
                "data/vil/2018/vil.h5",
                "no longer current",
            ),
        )
        for attribute, relative_key, message in failure_modes:
            with self.subTest(attribute=attribute), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                raw_root = root / "raw"
                raw_root.mkdir()
                values = _local_objects(raw_root)
                source = _SourceClient(values)
                raw = _RawClient(values)
                setattr(raw, attribute, relative_key)
                with self.assertRaisesRegex(AcquisitionError, message):
                    self._build(root, raw_root, values, source, raw)
                self.assertFalse((root / "acquisition.json.commit.json").exists())

    def test_exact_local_set_and_create_only_receipt_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_root = root / "raw"
            raw_root.mkdir()
            values = _local_objects(raw_root)
            source = _SourceClient(values)
            raw = _RawClient(values)
            extra = raw_root / "extra.bin"
            extra.write_bytes(b"not part of the acquisition")
            with self.assertRaisesRegex(AcquisitionError, "exact manifest object set"):
                self._build(root, raw_root, values, source, raw)
            extra.unlink()

            raw.extra_remote_key = "data/vil/2018/unexpected.h5"
            with self.assertRaisesRegex(AcquisitionError, "canonical Raw prefix"):
                self._build(root, raw_root, values, source, raw)
            raw.extra_remote_key = None

            first = self._build(root, raw_root, values, source, raw)
            raw.version_suffix = "-different-version"
            with self.assertRaisesRegex(AcquisitionError, "conflicting acquisition"):
                self._build(root, raw_root, values, source, raw)
            marker = root / "acquisition.json.commit.json"
            marker.unlink()
            with self.assertRaisesRegex(AcquisitionError, "not committed"):
                verify_acquisition_receipt_publication(
                    root / "acquisition.json",
                    expected_sha256=str(first["receipt_sha256"]),
                    expected_source_manifest_sha256=MANIFEST_SHA256,
                    expected_relative_keys=set(values),
                    expected_total_bytes=sum(map(len, values.values())),
                )


if __name__ == "__main__":
    unittest.main()

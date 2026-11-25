from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import config, inventory  # noqa: E402


class _Body:
    def __init__(self, payload: bytes):
        self.payload = payload

    def read(self) -> bytes:
        return self.payload

    def close(self) -> None:
        pass


class _Client:
    def __init__(self, payload: bytes, etag: str):
        self.payload = payload
        self.etag = etag

    def get_object(self, **_kwargs):
        return {
            "Body": _Body(self.payload),
            "ContentLength": len(self.payload),
            "ETag": f'"{self.etag}"',
        }

    def get_paginator(self, operation: str):
        assert operation == "list_objects_v2"
        return _Paginator(self.payload, self.etag)


class _Paginator:
    def __init__(self, payload: bytes, etag: str):
        self.payload = payload
        self.etag = etag

    def paginate(self, **_kwargs):
        yield {
            "Contents": [
                {
                    "Key": (
                        f"{config.SOURCE_INDEX_PREFIX}"
                        "2021_01_01_Batch/PLATE/load_data.csv"
                    ),
                    "Size": len(self.payload),
                    "ETag": f'"{self.etag}"',
                }
            ]
        }


def _index_payload(count: int = 3_456) -> bytes:
    stream = io.StringIO(newline="")
    fieldnames = ["Metadata_Well", "Metadata_Site"] + [
        f"URL_Orig{channel}" for channel in config.CHANNEL_ORDER
    ]
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    for ordinal in range(count):
        well = f"{chr(ord('A') + ordinal // 216)}{(ordinal // 9) % 24 + 1:02d}"
        site = ordinal % 9 + 1
        writer.writerow(
            {
                "Metadata_Well": well,
                "Metadata_Site": site,
                **{
                    f"URL_Orig{channel}": (
                        f"s3://cellpainting-gallery/example/{well}/s{site}/{channel}.tiff"
                    )
                    for channel in config.CHANNEL_ORDER
                },
            }
        )
    return stream.getvalue().encode("utf-8")


def test_frozen_census_arithmetic() -> None:
    assert config.EXPECTED_SOURCE_INDEXES == 277
    assert config.EXPECTED_CANDIDATES == 957_183
    assert len(config.GATE_B_SAMPLE_INDICES) == 8
    assert config.GATE_B_SAMPLE_INDICES[-1] == 957_182


def test_load_candidates_uses_deterministic_field_order(monkeypatch) -> None:
    payload = _index_payload(2)
    etag = hashlib.md5(payload).hexdigest()  # noqa: S324 - emulate S3 ETag
    monkeypatch.setattr(inventory, "EXPECTED_CANDIDATES", 2)
    monkeypatch.setattr(inventory, "EXPECTED_SOURCE_INDEXES", 1)
    source_indexes = (("2021_01_01_Batch", "PLATE", len(payload), etag),)
    digest = hashlib.sha256(
        json.dumps(
            {"expected_candidates": 2, "source_indexes": source_indexes},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    monkeypatch.setattr(inventory, "RAW_INVENTORY_SHA256", digest)
    manifest, candidates = inventory.load_candidates(
        _Client(payload, etag), selected_indices={0, 1}
    )
    assert manifest["counts"]["candidates"] == 2
    assert [candidate.source_id for candidate in candidates] == [
        "source_4/2021_01_01_Batch/PLATE/A01/site-1",
        "source_4/2021_01_01_Batch/PLATE/A01/site-2",
    ]
    assert all(len(candidate.channels) == 5 for candidate in candidates)
    assert manifest["counts"]["candidates"] == 2


def test_load_candidates_selects_deterministic_shard(monkeypatch) -> None:
    payload = _index_payload()
    etag = hashlib.md5(payload).hexdigest()  # noqa: S324 - emulate S3 ETag
    monkeypatch.setattr(inventory, "EXPECTED_CANDIDATES", 3_456)
    monkeypatch.setattr(inventory, "EXPECTED_SOURCE_INDEXES", 1)
    source_indexes = (("2021_01_01_Batch", "PLATE", len(payload), etag),)
    digest = hashlib.sha256(
        json.dumps(
            {"expected_candidates": 3_456, "source_indexes": source_indexes},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    monkeypatch.setattr(inventory, "RAW_INVENTORY_SHA256", digest)
    manifest, candidates = inventory.load_candidates(
        _Client(payload, etag), shard_index=2, num_shards=8
    )
    assert [candidate.ordinal for candidate in candidates[:3]] == [2, 10, 18]
    assert candidates[-1].ordinal == 3_450
    assert len(candidates) == 432
    assert manifest["shard"] == {"index": 2, "count": 8, "rule": "ordinal modulo count"}

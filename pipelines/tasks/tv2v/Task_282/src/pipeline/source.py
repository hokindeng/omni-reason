"""Version-pinned source inventory contract for formal Task 282 runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SourceObject:
    video_id: str
    participant_id: str
    relative_path: str
    s3_uri: str
    s3_key: str
    version_id: str
    etag: str
    size_bytes: int
    sha256: str

    @classmethod
    def from_record(cls, value: Any) -> SourceObject:
        expected = {
            "video_id",
            "participant_id",
            "relative_path",
            "s3_uri",
            "s3_key",
            "version_id",
            "etag",
            "size_bytes",
            "sha256",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise ValueError("source object has unexpected fields")
        record = cls(
            video_id=str(value["video_id"]),
            participant_id=str(value["participant_id"]),
            relative_path=str(value["relative_path"]),
            s3_uri=str(value["s3_uri"]),
            s3_key=str(value["s3_key"]),
            version_id=str(value["version_id"]),
            etag=str(value["etag"]),
            size_bytes=int(value["size_bytes"]),
            sha256=str(value["sha256"]),
        )
        expected_relative = f"{record.participant_id}/videos/{record.video_id}.MP4"
        if (
            not record.video_id.startswith(record.participant_id + "_")
            or Path(record.video_id).name != record.video_id
            or record.relative_path != expected_relative
            or not record.s3_uri.startswith("s3://__OMNI_TV2V_BUCKET__/")
            or record.s3_uri != f"s3://__OMNI_TV2V_BUCKET__/{record.s3_key}"
            or not record.version_id
            or record.size_bytes <= 0
            or len(record.sha256) != 64
            or any(character not in "0123456789abcdef" for character in record.sha256)
        ):
            raise ValueError("source object identity is invalid")
        return record

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "s3_uri": self.s3_uri,
            "version_id": self.version_id,
            "etag": self.etag,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def load_source_inventory(
    path: str | Path,
    *,
    expected_candidate_inventory_sha256: str,
) -> tuple[dict[str, Any], dict[str, SourceObject]]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("source inventory must be a JSON object")
    expected_root = {
        "schema_version",
        "task",
        "candidate_inventory_sha256",
        "selection",
        "source_video_count",
        "source_bytes",
        "objects",
        "source_inventory_sha256",
    }
    if set(value) != expected_root:
        raise ValueError("source inventory has unexpected root fields")
    digest = value.get("source_inventory_sha256")
    digest_input = dict(value)
    digest_input.pop("source_inventory_sha256", None)
    if not isinstance(digest, str) or canonical_sha256(digest_input) != digest:
        raise ValueError("source inventory SHA-256 mismatch")
    if value.get("schema_version") != "task282-source-inventory/1":
        raise ValueError("unsupported source inventory schema")
    if value.get("task") != {
        "id": "Task_282",
        "name": "action_prediction_overlay",
        "modality": "v2v",
    }:
        raise ValueError("source inventory task identity mismatch")
    if value.get("candidate_inventory_sha256") != expected_candidate_inventory_sha256:
        raise ValueError("source and candidate inventories are not bound together")
    raw_objects = value.get("objects")
    if not isinstance(raw_objects, list) or not raw_objects:
        raise ValueError("source inventory contains no objects")
    objects = [SourceObject.from_record(record) for record in raw_objects]
    by_video_id = {record.video_id: record for record in objects}
    if len(by_video_id) != len(objects):
        raise ValueError("source inventory contains duplicate video IDs")
    if list(by_video_id) != sorted(by_video_id):
        raise ValueError("source inventory objects are not sorted by video ID")
    if value.get("source_video_count") != len(objects):
        raise ValueError("source inventory object count mismatch")
    return value, by_video_id

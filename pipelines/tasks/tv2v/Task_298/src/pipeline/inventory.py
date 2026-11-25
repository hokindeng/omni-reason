from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import CAMERA_ROLES, TASK_ID, TASK_NAME
from .models import Candidate


SCHEMA_VERSION = "task298-full-candidate-inventory/1"
IDENTITY_FIELDS = {"uri", "version_id", "etag", "bytes"}
RECORD_FIELDS = {
    "ordinal",
    "manifest_index",
    "camera_role",
    "lab",
    "relative_episode_prefix",
    "metadata_key",
    "trajectory_key",
    "video_key",
    "source_uuid",
    "source_task",
    "raw_objects",
}


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def inventory_digest(value: dict[str, Any]) -> str:
    payload = dict(value)
    payload.pop("inventory_digest", None)
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def seal_inventory(value: dict[str, Any]) -> dict[str, Any]:
    sealed = dict(value)
    sealed["inventory_digest"] = inventory_digest(sealed)
    return sealed


def validate_identity(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != IDENTITY_FIELDS:
        raise ValueError(f"{field}_keys_invalid")
    if not isinstance(value["uri"], str) or not value["uri"].startswith("s3://"):
        raise ValueError(f"{field}_uri_invalid")
    for name in ("version_id", "etag"):
        if not isinstance(value[name], str) or not value[name]:
            raise ValueError(f"{field}_{name}_invalid")
    if not isinstance(value["bytes"], int) or isinstance(value["bytes"], bool) or value["bytes"] < 1:
        raise ValueError(f"{field}_bytes_invalid")
    return value


def load_candidate_inventory(path: Path) -> dict[int, Candidate]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "task",
        "raw_manifest",
        "record_count",
        "records",
        "inventory_digest",
    }:
        raise ValueError("candidate_inventory_keys_invalid")
    if value["schema_version"] != SCHEMA_VERSION:
        raise ValueError("candidate_inventory_schema_invalid")
    if value["task"] != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("candidate_inventory_task_invalid")
    raw_manifest = validate_identity(value["raw_manifest"], "candidate_inventory_manifest")
    if value["inventory_digest"] != inventory_digest(value):
        raise ValueError("candidate_inventory_digest_mismatch")
    records = value["records"]
    if (
        not isinstance(records, list)
        or not records
        or value["record_count"] != len(records)
    ):
        raise ValueError("candidate_inventory_records_invalid")
    indexed: dict[int, Candidate] = {}
    for row in records:
        if not isinstance(row, dict) or set(row) != RECORD_FIELDS:
            raise ValueError("candidate_inventory_record_keys_invalid")
        ordinal = row["ordinal"]
        if not isinstance(ordinal, int) or isinstance(ordinal, bool) or ordinal < 0:
            raise ValueError("candidate_inventory_ordinal_invalid")
        manifest_index, camera_index = divmod(ordinal, len(CAMERA_ROLES))
        if (
            row["manifest_index"] != manifest_index
            or row["camera_role"] != CAMERA_ROLES[camera_index]
        ):
            raise ValueError("candidate_inventory_ordinal_mapping_invalid")
        if ordinal in indexed:
            raise ValueError("candidate_inventory_duplicate_ordinal")
        for field in (
            "lab",
            "relative_episode_prefix",
            "metadata_key",
            "trajectory_key",
            "video_key",
            "source_uuid",
            "source_task",
        ):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"candidate_inventory_{field}_invalid")
        raw_objects = row["raw_objects"]
        if not isinstance(raw_objects, dict) or set(raw_objects) != {
            "metadata",
            "trajectory",
            "video",
        }:
            raise ValueError("candidate_inventory_raw_objects_invalid")
        validated_raw = {
            role: validate_identity(identity, f"candidate_inventory_{role}")
            for role, identity in raw_objects.items()
        }
        if validated_raw["metadata"]["uri"] != f"s3://__OMNI_TV2V_BUCKET__/{row['metadata_key']}":
            raise ValueError("candidate_inventory_metadata_uri_mismatch")
        if validated_raw["trajectory"]["uri"] != f"s3://__OMNI_TV2V_BUCKET__/{row['trajectory_key']}":
            raise ValueError("candidate_inventory_trajectory_uri_mismatch")
        if validated_raw["video"]["uri"] != f"s3://__OMNI_TV2V_BUCKET__/{row['video_key']}":
            raise ValueError("candidate_inventory_video_uri_mismatch")
        indexed[ordinal] = Candidate(
            ordinal=ordinal,
            manifest_index=manifest_index,
            camera_role=row["camera_role"],
            lab=row["lab"],
            relative_episode_prefix=row["relative_episode_prefix"],
            metadata_key=row["metadata_key"],
            trajectory_key=row["trajectory_key"],
            video_key=row["video_key"],
            source_uuid=row["source_uuid"],
            source_task=row["source_task"],
            raw_objects={"manifest": raw_manifest, **validated_raw},
        )
    return indexed

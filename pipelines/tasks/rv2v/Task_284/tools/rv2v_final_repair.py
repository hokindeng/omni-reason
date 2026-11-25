#!/usr/bin/env python3
"""Plan and execute recoverable RV2V canonical Final collision repair."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


WORKFLOW = "engineering-workflow/3.5.0"
PLAN_SCHEMA = "rv2v-final-repair-plan/1"
AUTH_SCHEMA = "rv2v-final-repair-authorization/1"
AUDIT_SCHEMA = "rv2v-final-repair-audit/1"
DECISION = "AUTHORIZE_ARCHIVE_AND_CONTINUE_FULL"
DIGEST = re.compile(r"^[0-9a-f]{64}$")
TASK_ID = re.compile(r"^(Task_[0-9]+|S-[0-9]+)$")
TASK_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
REASON = re.compile(r"^[a-z0-9][a-z0-9-]{0,79}$")
RESERVED = {"_REPAIR_PLAN.json", "_REPAIR_AUTHORIZATION.json", "_ARCHIVE_MANIFEST.json"}


class RepairError(ValueError):
    """Raised when Final collision repair cannot proceed safely."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def exact(value: Any, keys: tuple[str, ...], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise RepairError(f"{field} must contain exactly {', '.join(keys)}")
    return value


def string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RepairError(f"{field} must be a non-empty string")
    return value


def integer(value: Any, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RepairError(f"{field} must be an integer >= {minimum}")
    return value


def digest(value: Any, field: str) -> str:
    value = string(value, field)
    if not DIGEST.fullmatch(value):
        raise RepairError(f"{field} must be lowercase SHA-256")
    return value


def timestamp(value: Any, field: str) -> str:
    value = string(value, field)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise RepairError(f"{field} must be ISO 8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise RepairError(f"{field} must use UTC")
    return value


def parse_s3_uri(value: Any, field: str) -> tuple[str, str]:
    uri = string(value, field)
    if not uri.startswith("s3://") or not uri.endswith("/"):
        raise RepairError(f"{field} must be an s3:// prefix ending in /")
    remainder = uri[5:]
    bucket, separator, prefix = remainder.partition("/")
    if not separator or not bucket or not prefix or "//" in prefix:
        raise RepairError(f"{field} is invalid")
    return bucket, prefix


def normalize_inventory(
    value: Any, source_prefix: str
) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise RepairError("inventory must be a non-empty array")
    _, source_key = parse_s3_uri(source_prefix, "source_prefix")
    records: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        field = f"inventory[{index}]"
        raw_keys = ("key", "version_id", "size", "etag", "last_modified")
        planned_keys = (
            "key",
            "relative_key",
            "version_id",
            "size",
            "etag",
            "last_modified",
        )
        observed_keys = set(item) if isinstance(item, dict) else set()
        if observed_keys != set(raw_keys) and observed_keys != set(planned_keys):
            raise RepairError(f"{field} has an invalid object shape")
        record = item
        key = string(record["key"], f"{field}.key")
        if not key.startswith(source_key):
            raise RepairError(f"{field}.key is outside source_prefix")
        relative = key[len(source_key) :]
        if not relative or relative.startswith("/") or ".." in relative.split("/"):
            raise RepairError(f"{field}.key has an unsafe relative path")
        if relative in RESERVED:
            raise RepairError(f"{field}.key collides with a repair record")
        if "relative_key" in record and record["relative_key"] != relative:
            raise RepairError(f"{field}.relative_key differs from key")
        records.append(
            {
                "key": key,
                "relative_key": relative,
                "version_id": string(record["version_id"], f"{field}.version_id"),
                "size": integer(record["size"], f"{field}.size", 1),
                "etag": string(record["etag"], f"{field}.etag"),
                "last_modified": string(
                    record["last_modified"], f"{field}.last_modified"
                ),
            }
        )
    records.sort(key=lambda item: item["relative_key"])
    relative = [item["relative_key"] for item in records]
    if len(relative) != len(set(relative)):
        raise RepairError("inventory contains duplicate relative keys")
    return records


def build_plan(
    task_id: str,
    task_name: str,
    owner: str,
    source_prefix: str,
    archive_prefix: str,
    reason: str,
    inventory: Any,
    planned_at_utc: str | None = None,
) -> dict[str, Any]:
    if not TASK_ID.fullmatch(string(task_id, "task_id")):
        raise RepairError("task_id is invalid")
    if not TASK_NAME.fullmatch(string(task_name, "task_name")):
        raise RepairError("task_name is invalid")
    string(owner, "owner")
    if not REASON.fullmatch(string(reason, "reason")):
        raise RepairError("reason is invalid")
    source_bucket, source_key = parse_s3_uri(source_prefix, "source_prefix")
    archive_bucket, archive_key = parse_s3_uri(archive_prefix, "archive_prefix")
    expected_leaf = f"{task_id}_{task_name}/"
    if not source_key.endswith(expected_leaf):
        raise RepairError("source_prefix must end in the canonical task identity")
    if source_bucket != archive_bucket:
        raise RepairError("source and archive must use the same versioned bucket")
    if source_key == archive_key or source_key.startswith(archive_key) or archive_key.startswith(source_key):
        raise RepairError("source and archive prefixes must not overlap")
    objects = normalize_inventory(inventory, source_prefix)
    inventory_digest = digest_json(objects)
    plan = {
        "schema_version": PLAN_SCHEMA,
        "workflow": WORKFLOW,
        "task": {"id": task_id, "name": task_name},
        "owner": owner,
        "source_prefix": source_prefix,
        "archive_prefix": archive_prefix,
        "reason": reason,
        "planned_at_utc": planned_at_utc or utc_now(),
        "source_object_count": len(objects),
        "source_total_bytes": sum(item["size"] for item in objects),
        "source_inventory_digest": inventory_digest,
        "objects": objects,
    }
    plan["plan_digest"] = digest_json(plan)
    return validate_plan(plan)


def validate_plan(value: Any) -> dict[str, Any]:
    plan = exact(
        value,
        (
            "schema_version",
            "workflow",
            "task",
            "owner",
            "source_prefix",
            "archive_prefix",
            "reason",
            "planned_at_utc",
            "source_object_count",
            "source_total_bytes",
            "source_inventory_digest",
            "objects",
            "plan_digest",
        ),
        "plan",
    )
    if plan["schema_version"] != PLAN_SCHEMA or plan["workflow"] != WORKFLOW:
        raise RepairError("plan schema/workflow is invalid")
    task = exact(plan["task"], ("id", "name"), "plan.task")
    objects = normalize_inventory(plan["objects"], plan["source_prefix"])
    timestamp(plan["planned_at_utc"], "plan.planned_at_utc")
    string(plan["owner"], "plan.owner")
    if not REASON.fullmatch(string(plan["reason"], "plan.reason")):
        raise RepairError("plan.reason is invalid")
    source_bucket, source_key = parse_s3_uri(plan["source_prefix"], "plan.source_prefix")
    archive_bucket, archive_key = parse_s3_uri(plan["archive_prefix"], "plan.archive_prefix")
    if (
        source_bucket != archive_bucket
        or source_key == archive_key
        or source_key.startswith(archive_key)
        or archive_key.startswith(source_key)
    ):
        raise RepairError("plan prefixes are invalid")
    if not source_key.endswith(f"{task['id']}_{task['name']}/"):
        raise RepairError("plan source prefix task identity differs")
    if plan["objects"] != objects:
        raise RepairError("plan objects must use canonical sorted order")
    if plan["source_object_count"] != len(objects):
        raise RepairError("plan source_object_count differs")
    if plan["source_total_bytes"] != sum(item["size"] for item in objects):
        raise RepairError("plan source_total_bytes differs")
    if plan["source_inventory_digest"] != digest_json(objects):
        raise RepairError("plan source_inventory_digest differs")
    expected_digest = digest_json({key: plan[key] for key in plan if key != "plan_digest"})
    if digest(plan["plan_digest"], "plan.plan_digest") != expected_digest:
        raise RepairError("plan.plan_digest does not match content")
    return plan


def build_authorization(
    plan: dict[str, Any],
    actor: str,
    decision: str,
    authorized_at_utc: str | None = None,
) -> dict[str, Any]:
    validate_plan(plan)
    if actor != plan["owner"]:
        raise RepairError("authorization actor must equal plan owner")
    if decision != DECISION:
        raise RepairError(f"authorization decision must equal {DECISION}")
    authorization = {
        "schema_version": AUTH_SCHEMA,
        "workflow": WORKFLOW,
        "role": "owner",
        "actor": actor,
        "decision": decision,
        "plan_digest": plan["plan_digest"],
        "source_prefix": plan["source_prefix"],
        "archive_prefix": plan["archive_prefix"],
        "source_inventory_digest": plan["source_inventory_digest"],
        "authorized_at_utc": authorized_at_utc or utc_now(),
    }
    authorization["authorization_digest"] = digest_json(authorization)
    return validate_authorization(authorization, plan)


def validate_authorization(value: Any, plan: dict[str, Any]) -> dict[str, Any]:
    validate_plan(plan)
    authorization = exact(
        value,
        (
            "schema_version",
            "workflow",
            "role",
            "actor",
            "decision",
            "plan_digest",
            "source_prefix",
            "archive_prefix",
            "source_inventory_digest",
            "authorized_at_utc",
            "authorization_digest",
        ),
        "authorization",
    )
    if (
        authorization["schema_version"] != AUTH_SCHEMA
        or authorization["workflow"] != WORKFLOW
        or authorization["role"] != "owner"
        or authorization["decision"] != DECISION
    ):
        raise RepairError("authorization schema, role, or decision is invalid")
    expected = {
        "actor": plan["owner"],
        "plan_digest": plan["plan_digest"],
        "source_prefix": plan["source_prefix"],
        "archive_prefix": plan["archive_prefix"],
        "source_inventory_digest": plan["source_inventory_digest"],
    }
    for key, expected_value in expected.items():
        if authorization[key] != expected_value:
            raise RepairError(f"authorization.{key} differs from plan")
    timestamp(authorization["authorized_at_utc"], "authorization.authorized_at_utc")
    candidate = {
        key: authorization[key]
        for key in authorization
        if key != "authorization_digest"
    }
    if digest(authorization["authorization_digest"], "authorization.authorization_digest") != digest_json(candidate):
        raise RepairError("authorization digest does not match content")
    return authorization


def validate_audit(
    value: Any, plan: dict[str, Any], authorization: dict[str, Any]
) -> dict[str, Any]:
    validate_authorization(authorization, plan)
    audit = exact(
        value,
        (
            "schema_version",
            "workflow",
            "task",
            "plan_digest",
            "authorization_digest",
            "owner",
            "reason",
            "source_prefix",
            "archive_prefix",
            "source_inventory_digest",
            "payload_object_count",
            "payload_total_bytes",
            "payload_objects",
            "recoverable_delete_markers",
            "bucket_versioning",
            "permanent_version_deletes",
            "archive_verified",
            "source_empty",
            "completed_at_utc",
            "audit_digest",
        ),
        "audit",
    )
    if audit["schema_version"] != AUDIT_SCHEMA or audit["workflow"] != WORKFLOW:
        raise RepairError("audit schema/workflow is invalid")
    expected = {
        "task": plan["task"],
        "plan_digest": plan["plan_digest"],
        "authorization_digest": authorization["authorization_digest"],
        "owner": plan["owner"],
        "reason": plan["reason"],
        "source_prefix": plan["source_prefix"],
        "archive_prefix": plan["archive_prefix"],
        "source_inventory_digest": plan["source_inventory_digest"],
        "payload_object_count": plan["source_object_count"],
        "payload_total_bytes": plan["source_total_bytes"],
        "bucket_versioning": "Enabled",
        "permanent_version_deletes": 0,
        "archive_verified": True,
        "source_empty": True,
    }
    for key, expected_value in expected.items():
        if audit[key] != expected_value:
            raise RepairError(f"audit.{key} differs from plan or safety contract")
    if not isinstance(audit["payload_objects"], list) or len(audit["payload_objects"]) != len(plan["objects"]):
        raise RepairError("audit payload_objects are incomplete")
    for index, (observed, planned) in enumerate(
        zip(audit["payload_objects"], plan["objects"], strict=True)
    ):
        record = exact(
            observed,
            (
                "relative_key",
                "source_version_id",
                "archive_version_id",
                "size",
                "etag",
            ),
            f"audit.payload_objects[{index}]",
        )
        expected_payload = {
            "relative_key": planned["relative_key"],
            "source_version_id": planned["version_id"],
            "size": planned["size"],
            "etag": planned["etag"],
        }
        for key, expected_value in expected_payload.items():
            if record[key] != expected_value:
                raise RepairError(f"audit.payload_objects[{index}].{key} differs")
        string(record["archive_version_id"], f"audit.payload_objects[{index}].archive_version_id")
    if not isinstance(audit["recoverable_delete_markers"], list) or len(audit["recoverable_delete_markers"]) != len(plan["objects"]):
        raise RepairError("audit delete markers are incomplete")
    for index, (observed, planned) in enumerate(
        zip(audit["recoverable_delete_markers"], plan["objects"], strict=True)
    ):
        record = exact(
            observed,
            ("relative_key", "delete_marker_version_id"),
            f"audit.recoverable_delete_markers[{index}]",
        )
        if record["relative_key"] != planned["relative_key"]:
            raise RepairError(f"audit.recoverable_delete_markers[{index}] differs")
        string(
            record["delete_marker_version_id"],
            f"audit.recoverable_delete_markers[{index}].delete_marker_version_id",
        )
    timestamp(audit["completed_at_utc"], "audit.completed_at_utc")
    candidate = {key: audit[key] for key in audit if key != "audit_digest"}
    if digest(audit["audit_digest"], "audit.audit_digest") != digest_json(candidate):
        raise RepairError("audit digest does not match content")
    return audit


def _same_identity(observed: dict[str, Any], planned: dict[str, Any]) -> bool:
    return observed.get("size") == planned["size"] and observed.get("etag") == planned["etag"]


def execute_repair(
    plan: dict[str, Any],
    authorization: dict[str, Any],
    backend: Any,
    *,
    apply: bool,
) -> dict[str, Any]:
    validate_authorization(authorization, plan)
    if apply is not True:
        raise RepairError("repair execution requires explicit apply=true")
    bucket, source_key = parse_s3_uri(plan["source_prefix"], "source_prefix")
    _, archive_key = parse_s3_uri(plan["archive_prefix"], "archive_prefix")
    if backend.bucket_versioning(bucket) != "Enabled":
        raise RepairError("bucket versioning must be Enabled")
    backend.put_json(bucket, archive_key + "_REPAIR_PLAN.json", plan)
    backend.put_json(
        bucket,
        archive_key + "_REPAIR_AUTHORIZATION.json",
        authorization,
    )
    payload_objects: list[dict[str, Any]] = []
    for planned in plan["objects"]:
        source = backend.head_version(bucket, planned["key"], planned["version_id"])
        if source is None or not _same_identity(source, planned):
            raise RepairError(f"planned source version drifted: {planned['relative_key']}")
        destination_key = archive_key + planned["relative_key"]
        archived = backend.head_current(bucket, destination_key)
        if archived is None:
            archived = backend.copy_version(
                bucket,
                planned["key"],
                planned["version_id"],
                destination_key,
            )
        if not _same_identity(archived, planned):
            raise RepairError(f"archive identity differs: {planned['relative_key']}")
        payload_objects.append(
            {
                "relative_key": planned["relative_key"],
                "source_version_id": planned["version_id"],
                "archive_version_id": string(
                    archived.get("version_id"), "archive.version_id"
                ),
                "size": planned["size"],
                "etag": planned["etag"],
            }
        )
    delete_markers: list[dict[str, Any]] = []
    for planned in plan["objects"]:
        current = backend.head_current(bucket, planned["key"])
        if current is not None:
            if current.get("version_id") != planned["version_id"] or not _same_identity(current, planned):
                raise RepairError(f"current source changed after planning: {planned['relative_key']}")
            marker = backend.delete_current(bucket, planned["key"])
        else:
            marker = backend.latest_delete_marker(bucket, planned["key"])
        marker_id = string(marker, "delete_marker_version_id")
        delete_markers.append(
            {
                "relative_key": planned["relative_key"],
                "delete_marker_version_id": marker_id,
            }
        )
    if backend.list_current(bucket, source_key):
        raise RepairError("canonical source prefix is not empty after repair")
    audit = {
        "schema_version": AUDIT_SCHEMA,
        "workflow": WORKFLOW,
        "task": plan["task"],
        "plan_digest": plan["plan_digest"],
        "authorization_digest": authorization["authorization_digest"],
        "owner": plan["owner"],
        "reason": plan["reason"],
        "source_prefix": plan["source_prefix"],
        "archive_prefix": plan["archive_prefix"],
        "source_inventory_digest": plan["source_inventory_digest"],
        "payload_object_count": plan["source_object_count"],
        "payload_total_bytes": plan["source_total_bytes"],
        "payload_objects": payload_objects,
        "recoverable_delete_markers": delete_markers,
        "bucket_versioning": "Enabled",
        "permanent_version_deletes": 0,
        "archive_verified": True,
        "source_empty": True,
        "completed_at_utc": utc_now(),
    }
    audit["audit_digest"] = digest_json(audit)
    validate_audit(audit, plan, authorization)
    backend.put_json(bucket, archive_key + "_ARCHIVE_MANIFEST.json", audit)
    return audit


def recover_records(backend: Any, archive_prefix: str) -> dict[str, Any]:
    bucket, archive_key = parse_s3_uri(archive_prefix, "archive_prefix")
    plan = backend.get_json(bucket, archive_key + "_REPAIR_PLAN.json")
    authorization = backend.get_json(
        bucket,
        archive_key + "_REPAIR_AUTHORIZATION.json",
    )
    validate_authorization(authorization, plan)
    if plan["archive_prefix"] != archive_prefix:
        raise RepairError("recovered plan archive_prefix differs")
    audit = backend.get_json(bucket, archive_key + "_ARCHIVE_MANIFEST.json", missing_ok=True)
    if audit is not None:
        validate_audit(audit, plan, authorization)
    return {"plan": plan, "authorization": authorization, "audit": audit}


class Boto3Backend:
    """Minimal version-aware S3 backend, instantiated only for explicit CLI use."""

    def __init__(self) -> None:
        try:
            import boto3
            from botocore.exceptions import ClientError
        except ImportError as error:
            raise RepairError("boto3 is required for S3 commands") from error
        self.client = boto3.client("s3")
        self.client_error = ClientError

    def bucket_versioning(self, bucket: str) -> str:
        return self.client.get_bucket_versioning(Bucket=bucket).get("Status", "")

    def list_current(self, bucket: str, prefix: str) -> list[dict[str, Any]]:
        paginator = self.client.get_paginator("list_object_versions")
        records = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for item in page.get("Versions", []):
                if item.get("IsLatest"):
                    records.append(
                        {
                            "key": item["Key"],
                            "version_id": item["VersionId"],
                            "size": item["Size"],
                            "etag": item["ETag"],
                            "last_modified": item["LastModified"].isoformat(),
                        }
                    )
        return sorted(records, key=lambda item: item["key"])

    def head_version(self, bucket: str, key: str, version_id: str) -> dict[str, Any] | None:
        try:
            value = self.client.head_object(Bucket=bucket, Key=key, VersionId=version_id)
        except self.client_error as error:
            if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
                return None
            raise
        return {"version_id": value["VersionId"], "size": value["ContentLength"], "etag": value["ETag"]}

    def head_current(self, bucket: str, key: str) -> dict[str, Any] | None:
        try:
            value = self.client.head_object(Bucket=bucket, Key=key)
        except self.client_error as error:
            if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
                return None
            raise
        return {"version_id": value["VersionId"], "size": value["ContentLength"], "etag": value["ETag"]}

    def copy_version(
        self,
        bucket: str,
        source_key: str,
        source_version_id: str,
        destination_key: str,
    ) -> dict[str, Any]:
        value = self.client.copy_object(
            Bucket=bucket,
            Key=destination_key,
            CopySource={
                "Bucket": bucket,
                "Key": source_key,
                "VersionId": source_version_id,
            },
        )
        observed = self.head_version(bucket, destination_key, value["VersionId"])
        if observed is None:
            raise RepairError(f"copied archive version is missing: {destination_key}")
        return observed

    def delete_current(self, bucket: str, key: str) -> str:
        value = self.client.delete_object(Bucket=bucket, Key=key)
        if value.get("DeleteMarker") is not True:
            raise RepairError(f"S3 did not create a delete marker for {key}")
        return value["VersionId"]

    def latest_delete_marker(self, bucket: str, key: str) -> str:
        value = self.client.list_object_versions(Bucket=bucket, Prefix=key)
        for marker in value.get("DeleteMarkers", []):
            if marker["Key"] == key and marker.get("IsLatest"):
                return marker["VersionId"]
        raise RepairError(f"recoverable delete marker is missing for {key}")

    def put_json(self, bucket: str, key: str, value: dict[str, Any]) -> None:
        self.client.put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n",
            ContentType="application/json",
        )

    def get_json(
        self, bucket: str, key: str, missing_ok: bool = False
    ) -> dict[str, Any] | None:
        try:
            value = self.client.get_object(Bucket=bucket, Key=key)
        except self.client_error as error:
            if (
                missing_ok
                and error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404
            ):
                return None
            raise
        try:
            parsed = json.loads(value["Body"].read())
        except (json.JSONDecodeError, TypeError) as error:
            raise RepairError(f"stored repair record is invalid JSON: {key}") from error
        if not isinstance(parsed, dict):
            raise RepairError(f"stored repair record must be an object: {key}")
        return parsed


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    inventory = subparsers.add_parser("inventory")
    inventory.add_argument("--source-prefix", required=True)
    inventory.add_argument("--output", required=True)
    plan = subparsers.add_parser("plan")
    plan.add_argument("--task-id", required=True)
    plan.add_argument("--task-name", required=True)
    plan.add_argument("--owner", required=True)
    plan.add_argument("--source-prefix", required=True)
    plan.add_argument("--archive-prefix", required=True)
    plan.add_argument("--reason", required=True)
    plan.add_argument("--inventory", required=True)
    plan.add_argument("--output", required=True)
    authorize = subparsers.add_parser("authorize")
    authorize.add_argument("--plan", required=True)
    authorize.add_argument("--actor", required=True)
    authorize.add_argument("--decision", required=True)
    authorize.add_argument("--output", required=True)
    execute = subparsers.add_parser("execute")
    execute.add_argument("--plan", required=True)
    execute.add_argument("--authorization", required=True)
    execute.add_argument("--output", required=True)
    execute.add_argument("--apply", action="store_true")
    recover = subparsers.add_parser("recover")
    recover.add_argument("--archive-prefix", required=True)
    recover.add_argument("--output-directory", required=True)
    args = parser.parse_args()
    if args.command == "inventory":
        bucket, prefix = parse_s3_uri(args.source_prefix, "source_prefix")
        result = Boto3Backend().list_current(bucket, prefix)
        write_json(args.output, result)
        summary = {"status": "INVENTORIED", "object_count": len(result), "output": args.output}
    elif args.command == "plan":
        result = build_plan(
            args.task_id,
            args.task_name,
            args.owner,
            args.source_prefix,
            args.archive_prefix,
            args.reason,
            load_json(args.inventory),
        )
        write_json(args.output, result)
        summary = {"status": "PLANNED", "plan_digest": result["plan_digest"], "output": args.output}
    elif args.command == "authorize":
        result = build_authorization(
            load_json(args.plan),
            args.actor,
            args.decision,
        )
        write_json(args.output, result)
        summary = {"status": "AUTHORIZED", "authorization_digest": result["authorization_digest"], "output": args.output}
    elif args.command == "execute":
        if not args.apply:
            raise RepairError("execute requires --apply")
        result = execute_repair(
            load_json(args.plan),
            load_json(args.authorization),
            Boto3Backend(),
            apply=True,
        )
        write_json(args.output, result)
        summary = {"status": "ARCHIVED_AND_READY_FOR_FULL", "audit_digest": result["audit_digest"], "output": args.output}
    else:
        recovered = recover_records(Boto3Backend(), args.archive_prefix)
        output_directory = Path(args.output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        write_json(output_directory / "repair-plan.json", recovered["plan"])
        write_json(
            output_directory / "repair-authorization.json",
            recovered["authorization"],
        )
        if recovered["audit"] is not None:
            write_json(output_directory / "repair-audit.json", recovered["audit"])
        summary = {
            "status": "RECOVERED",
            "plan_digest": recovered["plan"]["plan_digest"],
            "audit_present": recovered["audit"] is not None,
            "output_directory": str(output_directory),
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RepairError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error

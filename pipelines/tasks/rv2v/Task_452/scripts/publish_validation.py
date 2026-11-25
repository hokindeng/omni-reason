#!/usr/bin/env python3
"""Register and create-only publish Task 452 formal Gate B Validation."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

TASK_ID = "Task_452"
TASK_NAME = "reference_guided_analogical_chess_puzzle_solving"
TASK = f"{TASK_ID}_{TASK_NAME}"
TASK_ROOT = f"pipelines/not_ready/{TASK}_data-pipeline"
BUCKET = "__OMNI_RV2V_BUCKET__"
REGION = "us-east-2"
OWNER = "task-owner"
RAW_MANIFEST_SHA256 = "1b3e9f0a400d8b02ab88cec7fe0be89801b8db8fe3a59cbcb1ef88f9a8e44f34"
EXPECTED_FILES = {
    "input_video.mp4", "metadata.json", "prompt.txt", "target_video.mp4",
    "reference/reference_video.mp4",
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> tuple[bytes, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.digest(), size


def write_create_only(path: Path, value: dict[str, Any]) -> str:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing overwrite: {path}")
        return "verified-existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix="task452-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        return "created"
    finally:
        temporary.unlink(missing_ok=True)


def task_tree_digest(repository: Path, commit: str) -> str:
    output = subprocess.run(
        ["git", "-C", str(repository), "ls-tree", "-r", "--full-tree", "-z", commit, "--", TASK_ROOT],
        check=True, capture_output=True,
    ).stdout
    if not output:
        raise ValueError("Task tree is empty")
    return hashlib.sha256(output).hexdigest()


def build_registration(repository: Path, commit: str, selection_path: Path) -> dict[str, Any]:
    if len(commit) != 40:
        raise ValueError("commit must be full SHA")
    selection_payload = selection_path.read_bytes()
    selection = json.loads(selection_payload.decode("utf-8"))
    config = {
        "selection_file_sha256": hashlib.sha256(selection_payload).hexdigest(),
        "selection_sha256": selection["selection_sha256"],
        "formal_validation_ordinals": [item["ordinal"] for item in selection["formal_validation"]],
        "raw_manifest_sha256": RAW_MANIFEST_SHA256,
        "resolution": [512, 512], "fps": 12, "frames": 48,
        "resume_policy": "verify-complete-skip-divergent-reject",
        "destination_policy": "canonical-gate-b-prefix-from-generation-run-id",
    }
    arguments = [
        "--output-root", "<local-validation-root>", "--commit", commit,
        "--selection", f"{TASK_ROOT}/design/gate_b_selection.json",
    ]
    identity = {
        "code_commit": commit,
        "task_tree_sha256": task_tree_digest(repository, commit),
        "dependency_lock_sha256": sha256_file(repository / TASK_ROOT / "requirements.lock.txt")[0].hex(),
        "container_image_digest": None,
        "source_inventory_sha256": RAW_MANIFEST_SHA256,
        "entrypoint": f"{TASK_ROOT}/scripts/generate.py",
        "arguments": arguments,
        "config_sha256": digest_json(config),
        "seed": None,
        "order": "frozen-gate-b-selection-in-record-order",
    }
    run_id = digest_json(identity)
    prefix = f"s3://{BUCKET}/validation/{TASK}/runs/{run_id}/gate-b/"
    value = {
        "schema_version": "task452-gate-b-generation-registration/1",
        "task": {"id": TASK_ID, "name": TASK_NAME, "work_type": "pipeline"},
        "generation_run_id": run_id,
        "s3_prefix": prefix,
        "identity": identity,
        "invocation_config": config,
        "registration_sha256": "",
    }
    value["registration_sha256"] = digest_json({k: v for k, v in value.items() if k != "registration_sha256"})
    return value


def load_registration(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("generation_run_id") != digest_json(value["identity"]):
        raise ValueError("generation run identity mismatch")
    expected = digest_json({k: v for k, v in value.items() if k != "registration_sha256"})
    if value.get("registration_sha256") != expected:
        raise ValueError("registration digest mismatch")
    return value


def load_audit(path: Path, registration: dict[str, Any]) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != "task452-gate-b-validation-audit/1":
        raise ValueError("audit schema mismatch")
    if value.get("pipeline_commit") != registration["identity"]["code_commit"]:
        raise ValueError("audit commit mismatch")
    if value.get("sample_count") != 8 or value.get("payload_object_count") != 40:
        raise ValueError("audit scale mismatch")
    if any(item != "PASS" for item in value.get("checks", {}).values()):
        raise ValueError("audit contains failure")
    unsigned = {k: v for k, v in value.items() if k != "audit_sha256"}
    if value.get("audit_sha256") != digest_json(unsigned):
        raise ValueError("audit digest mismatch")
    return value


def local_inventory(root: Path, audit: dict[str, Any], run_id: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    expected_ids = sorted(item["sample_id"] for item in audit["samples"])
    observed_ids = sorted(path.name for path in root.iterdir() if path.is_dir())
    if observed_ids != expected_ids:
        raise ValueError("Validation sample directories mismatch")
    for sample in audit["samples"]:
        directory = root / sample["sample_id"]
        declared = {item["path"]: item for item in sample["objects"]}
        observed = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
        if set(declared) != EXPECTED_FILES or observed != EXPECTED_FILES:
            raise ValueError(f"five-part inventory mismatch: {directory.name}")
        for relative in sorted(EXPECTED_FILES):
            path = directory / relative
            digest, size = sha256_file(path)
            if declared[relative] != {"path": relative, "bytes": size, "sha256": digest.hex()}:
                raise ValueError(f"audit bytes mismatch: {directory.name}/{relative}")
            content_type = "video/mp4" if relative.endswith(".mp4") else ("application/json" if relative.endswith(".json") else "text/plain; charset=utf-8")
            records.append({
                "path": path, "relative": f"{directory.name}/{relative}", "bytes": size,
                "sha256_bytes": digest, "sha256": digest.hex(), "content_type": content_type,
                "metadata": {
                    "artifact-role": "reference" if relative.startswith("reference/") else "core",
                    "producing-commit": audit["pipeline_commit"], "run-id": run_id,
                    "sample-id": directory.name, "selection-sha256": audit["selection_sha256"],
                    "sha256": digest.hex(), "task-id": TASK_ID,
                },
            })
    if len(records) != 40 or sum(item["bytes"] for item in records) != audit["payload_bytes"]:
        raise ValueError("aggregate payload mismatch")
    return records


def version_history(client: Any, prefix: str) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for page in client.get_paginator("list_object_versions").paginate(Bucket=BUCKET, Prefix=prefix):
        for item in page.get("Versions", []):
            result.setdefault(item["Key"], []).append({"version_id": item["VersionId"], "latest": item["IsLatest"], "deleted": False})
        for item in page.get("DeleteMarkers", []):
            result.setdefault(item["Key"], []).append({"version_id": item["VersionId"], "latest": item["IsLatest"], "deleted": True})
    return result


def exact_readback(client: Any, key: str, version_id: str, record: dict[str, Any]) -> dict[str, Any]:
    response = client.get_object(Bucket=BUCKET, Key=key, VersionId=version_id, ChecksumMode="ENABLED")
    digest = hashlib.sha256(); size = 0
    try:
        for block in iter(lambda: response["Body"].read(1024 * 1024), b""):
            digest.update(block); size += len(block)
    finally:
        response["Body"].close()
    if size != record["bytes"] or digest.digest() != record["sha256_bytes"]:
        raise ValueError(f"exact VersionId readback mismatch: {record['relative']}")
    if response.get("ServerSideEncryption") != "AES256" or response.get("Metadata") != record["metadata"]:
        raise ValueError(f"storage contract mismatch: {record['relative']}")
    tags = {item["Key"]: item["Value"] for item in client.get_object_tagging(Bucket=BUCKET, Key=key, VersionId=version_id)["TagSet"]}
    if tags != {"Owner": OWNER, "Task": TASK_ID}:
        raise ValueError(f"tag mismatch: {record['relative']}")
    return {
        "relative": record["relative"], "key": key, "version_id": version_id,
        "bytes": size, "sha256": record["sha256"], "etag": response["ETag"].strip('"'),
        "checksum_sha256": response.get("ChecksumSHA256"), "content_type": record["content_type"],
        "server_side_encryption": "AES256", "metadata": record["metadata"], "tags": tags,
    }


def publish(client: Any, records: list[dict[str, Any]], prefix: str, apply: bool) -> tuple[list[dict[str, Any]], int, int]:
    history = version_history(client, prefix)
    expected = {prefix + record["relative"] for record in records}
    if set(history) - expected:
        raise ValueError("remote Validation prefix contains unexpected key")
    for key, versions in history.items():
        if len(versions) != 1 or versions[0]["deleted"] or not versions[0]["latest"]:
            raise ValueError(f"remote key has collision/history: {key}")
    verified = []; created = resumed = 0
    for record in records:
        key = prefix + record["relative"]
        versions = history.get(key)
        if versions:
            version_id = versions[0]["version_id"]; resumed += 1
        else:
            if not apply:
                raise ValueError(f"missing object in verify-only mode: {key}")
            with record["path"].open("rb") as body:
                response = client.put_object(
                    Bucket=BUCKET, Key=key, Body=body, ContentLength=record["bytes"],
                    ContentType=record["content_type"], Metadata=record["metadata"],
                    ChecksumSHA256=base64.b64encode(record["sha256_bytes"]).decode("ascii"),
                    ServerSideEncryption="AES256", Tagging=urlencode({"Owner": OWNER, "Task": TASK_ID}),
                    IfNoneMatch="*",
                )
            version_id = response["VersionId"]; created += 1
        verified.append(exact_readback(client, key, version_id, record))
    final = version_history(client, prefix)
    if set(final) != expected or any(len(values) != 1 for values in final.values()):
        raise ValueError("terminal Validation version audit mismatch")
    return verified, created, resumed


def command_register(args: argparse.Namespace) -> int:
    value = build_registration(args.repository.resolve(), args.commit, args.selection)
    status = write_create_only(args.output, value)
    print(json.dumps({"status": status, "generation_run_id": value["generation_run_id"], "s3_prefix": value["s3_prefix"]}))
    return 0


def command_publish(args: argparse.Namespace) -> int:
    registration = load_registration(args.registration)
    audit = load_audit(args.audit, registration)
    records = local_inventory(args.source_root, audit, registration["generation_run_id"])
    import boto3
    client = boto3.client("s3", region_name=REGION)
    if client.get_bucket_versioning(Bucket=BUCKET).get("Status") != "Enabled":
        raise ValueError("bucket versioning is not enabled")
    prefix = urlparse(registration["s3_prefix"]).path.lstrip("/")
    objects, created, resumed = publish(client, records, prefix, args.apply)
    audit_digest, audit_bytes = sha256_file(args.audit)
    receipt = {
        "schema_version": "task452-gate-b-s3-readback/1", "task": registration["task"],
        "generation_run_id": registration["generation_run_id"], "s3_prefix": registration["s3_prefix"],
        "registration_sha256": registration["registration_sha256"],
        "producing_commit": registration["identity"]["code_commit"],
        "task_tree_sha256": registration["identity"]["task_tree_sha256"],
        "machine_audit": {"bytes": audit_bytes, "file_sha256": audit_digest.hex(), "audit_sha256": audit["audit_sha256"]},
        "verification": "complete-create-only-exact-version-readback",
        "data": {key: audit[key] for key in ("sample_count", "core_object_count", "reference_object_count", "payload_object_count", "payload_bytes")},
        "created_count": created, "resumed_count": resumed, "objects": objects, "receipt_sha256": "",
    }
    receipt["receipt_sha256"] = digest_json({k: v for k, v in receipt.items() if k != "receipt_sha256"})
    status = write_create_only(args.receipt, receipt)
    print(json.dumps({"status": "PASS", "created": created, "resumed": resumed, "receipt": status, "receipt_sha256": receipt["receipt_sha256"]}))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(); commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("register")
    register.add_argument("--repository", type=Path, required=True); register.add_argument("--commit", required=True)
    register.add_argument("--selection", type=Path, required=True); register.add_argument("--output", type=Path, required=True)
    register.set_defaults(function=command_register)
    publish_parser = commands.add_parser("publish")
    publish_parser.add_argument("--registration", type=Path, required=True); publish_parser.add_argument("--audit", type=Path, required=True)
    publish_parser.add_argument("--source-root", type=Path, required=True); publish_parser.add_argument("--receipt", type=Path, required=True)
    publish_parser.add_argument("--apply", action="store_true"); publish_parser.set_defaults(function=command_publish)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(args.function(args))

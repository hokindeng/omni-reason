#!/usr/bin/env python3
"""Conditionally publish an immutable content-addressed Task 309 review set."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_ROOT_RELATIVE = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata  # noqa: E402
from src.pipeline.config import EXPECTED_SAMPLE_FILES, PROMPT  # noqa: E402


BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
PREFIX_ROOT = "validation/Task_309_video_object_relation_annotation/runs"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
ENTRYPOINT = f"{TASK_ROOT_RELATIVE}/scripts/generate.py"
DEPENDENCY_LOCK = f"{TASK_ROOT_RELATIVE}/requirements.txt"
WORKFLOW = "engineering-workflow/3.5.0"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def git_bytes(*arguments: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), *arguments],
        check=True,
        capture_output=True,
    ).stdout


def version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def task_tree_sha256(commit: str) -> str:
    records: list[dict[str, str]] = []
    for raw in git_bytes(
        "ls-tree",
        "-r",
        "--full-tree",
        "-z",
        commit,
        "--",
        TASK_ROOT_RELATIVE,
    ).split(b"\0"):
        if not raw:
            continue
        header, path = raw.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split()
        records.append(
            {
                "mode": mode,
                "type": object_type,
                "object": object_id,
                "path": path.decode("utf-8"),
            }
        )
    if not records:
        raise ValueError("Task 309 tree is empty at the producing commit")
    return hashlib.sha256(canonical_bytes(records)).hexdigest()


def build_generation_identity(
    *,
    producing_commit: str,
    task_tree_digest: str,
    source_inventory_sha256: str,
    candidate_inventory_sha256: str,
    source_audit_sha256: str,
    output_audit_sha256: str,
    reproduction_audit_sha256: str,
    selected_ordinals: list[int],
    selected_sample_ids: list[str],
    video_archive_names: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the exact Workflow 3.5 identity whose digest names Validation."""
    generation_config = {
        "formal": True,
        "selection_mode": "explicit frozen risk-stratified candidate ordinals",
        "selected_candidate_ordinals": selected_ordinals,
        "selected_sample_ids": selected_sample_ids,
        "video_archive_names": video_archive_names,
        "raw_source_receipt_sha256": source_inventory_sha256,
        "candidate_inventory_sha256": candidate_inventory_sha256,
        "source_audit_sha256": source_audit_sha256,
        "output_audit_sha256": output_audit_sha256,
        "reproduction_audit_sha256": reproduction_audit_sha256,
        "output": {
            "source_geometry": True,
            "source_fps": True,
            "source_frame_mapping": "output fid equals source and GT fid",
            "codec": "lossless H.264 yuv444p BT.709",
            "audio": False,
        },
        "resume_validation": True,
        "no_overwrite": True,
    }
    arguments = [
        "--dataset-root=${VIDOR_ROOT}",
        *(
            f"--video-archive-name={archive_name}"
            for archive_name in video_archive_names
        ),
        "--raw-source-receipt=${RAW_SOURCE_RECEIPT}",
        "--output-root=${TV2V_VALIDATION_OUTPUT}",
        "--sample-indices=" + ",".join(str(item) for item in selected_ordinals),
        "--formal",
        "--report=${GENERATION_REPORT}",
    ]
    identity = {
        "code_commit": producing_commit,
        "task_tree_sha256": task_tree_digest,
        "dependency_lock_sha256": hashlib.sha256(
            git_bytes("show", f"{producing_commit}:{DEPENDENCY_LOCK}")
        ).hexdigest(),
        "container_image_digest": None,
        "source_inventory_sha256": source_inventory_sha256,
        "entrypoint": ENTRYPOINT,
        "arguments": arguments,
        "config_sha256": hashlib.sha256(canonical_bytes(generation_config)).hexdigest(),
        "seed": None,
        "order": (
            "VidOR training then validation; bytewise ascending official video_path; "
            "maximum-16 relation admission; explicit ascending retained ordinals"
        ),
    }
    return identity, generation_config


def verify_embedded_digest(document: dict[str, Any], field: str) -> str:
    claimed = document.get(field)
    payload = dict(document)
    payload.pop(field, None)
    observed = hashlib.sha256(canonical_bytes(payload)).hexdigest()
    if not isinstance(claimed, str) or claimed != observed:
        raise ValueError(f"Evidence {field} differs from its document")
    return claimed


def hash_file(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {
        "bytes": size,
        "sha256": digest.hexdigest(),
        "sha256_base64": base64.b64encode(digest.digest()).decode("ascii"),
    }


def stream_hash(body: Any) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    try:
        for block in iter(lambda: body.read(8 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    finally:
        body.close()
    return {"bytes": size, "sha256": digest.hexdigest()}


def write_exact(path: Path, document: dict[str, Any]) -> None:
    payload = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    if path.exists() and path.read_bytes() != payload:
        raise FileExistsError(f"Refusing to overwrite different receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())


def record_digest(document: dict[str, Any], field: str) -> str:
    payload = dict(document)
    payload.pop(field, None)
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


def versioned_uri(item: dict[str, Any]) -> str:
    return (
        f"s3://{BUCKET}/{item['key']}?versionId={item['version_id']}"
    )


def auxiliary_by_name(
    receipts: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    return {item["key"].rsplit("/", 1)[-1]: item for item in receipts}


def list_all_versions(s3: Any, prefix: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    versions: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    key_marker = version_marker = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": BUCKET, "Prefix": prefix}
        if key_marker is not None:
            kwargs["KeyMarker"] = key_marker
        if version_marker is not None:
            kwargs["VersionIdMarker"] = version_marker
        response = s3.list_object_versions(**kwargs)
        versions.extend(response.get("Versions", []))
        markers.extend(response.get("DeleteMarkers", []))
        if not response.get("IsTruncated"):
            return versions, markers
        key_marker = response.get("NextKeyMarker")
        version_marker = response.get("NextVersionIdMarker")


def current_exact_version(s3: Any, key: str) -> dict[str, Any] | None:
    versions, markers = list_all_versions(s3, key)
    exact_versions = [item for item in versions if item["Key"] == key]
    exact_markers = [item for item in markers if item["Key"] == key]
    if exact_markers or len(exact_versions) > 1:
        raise ValueError(f"Validation key has overwrite/delete history: {key}")
    if not exact_versions:
        return None
    if not exact_versions[0].get("IsLatest"):
        raise ValueError(f"Validation key version is not current: {key}")
    return exact_versions[0]


def put_or_verify(
    s3: Any,
    *,
    key: str,
    path: Path,
    apply: bool,
    stage: str,
) -> dict[str, Any]:
    local = hash_file(path)
    existing = current_exact_version(s3, key)
    status = "SKIPPED_EXACT"
    if existing is None:
        if not apply:
            return {"key": key, **local, "status": "PENDING_CREATE"}
        tags = f"Owner=task-owner&Task=Task_309&Stage=Validation&Gate={stage}"
        try:
            with path.open("rb") as stream:
                response = s3.put_object(
                    Bucket=BUCKET,
                    Key=key,
                    Body=stream,
                    ContentLength=local["bytes"],
                    ChecksumSHA256=local["sha256_base64"],
                    ServerSideEncryption="AES256",
                    Tagging=tags,
                    Metadata={"sha256": local["sha256"]},
                    IfNoneMatch="*",
                )
        except ClientError as error:
            if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 412:
                raise ValueError(f"Validation create-once race: {key}") from error
            raise
        version_id = response.get("VersionId")
        if not version_id:
            raise ValueError(f"Validation upload returned no VersionId: {key}")
        existing = current_exact_version(s3, key)
        if existing is None or existing["VersionId"] != version_id:
            raise ValueError(f"Validation current VersionId drifted: {key}")
        status = "CREATED"
    version_id = existing["VersionId"]
    head = s3.head_object(Bucket=BUCKET, Key=key, VersionId=version_id)
    tags = s3.get_object_tagging(Bucket=BUCKET, Key=key, VersionId=version_id)
    observed_tags = {item["Key"]: item["Value"] for item in tags["TagSet"]}
    expected_tags = {
        "Owner": "task-owner",
        "Task": "Task_309",
        "Stage": "Validation",
        "Gate": stage,
    }
    if (
        head["ContentLength"] != local["bytes"]
        or head.get("Metadata", {}).get("sha256") != local["sha256"]
        or head.get("ServerSideEncryption") != "AES256"
        or observed_tags != expected_tags
    ):
        raise ValueError(f"Validation head/tags differ: {key}")
    remote = s3.get_object(Bucket=BUCKET, Key=key, VersionId=version_id)
    readback = stream_hash(remote["Body"])
    if readback != {"bytes": local["bytes"], "sha256": local["sha256"]}:
        raise ValueError(f"Validation full readback differs: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "bytes": local["bytes"],
        "sha256": local["sha256"],
        "etag": head["ETag"].strip('"'),
        "server_side_encryption": "AES256",
        "full_stream_readback_status": "PASS",
        "tags": observed_tags,
        "status": status,
    }


def sample_ids(value: str) -> tuple[str, ...]:
    parsed = tuple(item.strip() for item in value.split(",") if item.strip())
    expected = re.compile(r"^Task_309_video_object_relation_annotation_[0-9]{9}$")
    if not parsed or len(parsed) != len(set(parsed)) or not all(expected.fullmatch(item) for item in parsed):
        raise argparse.ArgumentTypeError("must be unique canonical Task 309 sample IDs")
    return tuple(sorted(parsed))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--sample-ids", type=sample_ids, required=True)
    parser.add_argument("--producing-commit", required=True)
    parser.add_argument("--task-tree-sha256", required=True)
    parser.add_argument("--raw-source-receipt", type=Path, required=True)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--output-audit", type=Path, required=True)
    parser.add_argument("--reproduction-audit", type=Path, required=True)
    parser.add_argument("--stage", choices=("gate-b",), required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    manifest = parser.add_mutually_exclusive_group()
    manifest.add_argument("--run-manifest-draft", type=Path)
    manifest.add_argument("--generation-run-manifest", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not args.apply and (
        args.run_manifest_draft is not None
        or args.generation_run_manifest is not None
    ):
        parser.error("run manifest arguments are valid only with --apply")
    if args.apply and args.generation_run_manifest is None and args.run_manifest_draft is None:
        parser.error(
            "initial --apply requires --run-manifest-draft; a sealed resume may "
            "instead use --generation-run-manifest"
        )
    return args


def main() -> int:
    args = parse_args()
    if not FULL_COMMIT.fullmatch(args.producing_commit):
        raise ValueError("producing-commit must be a full lowercase Git SHA")
    if not SHA256.fullmatch(args.task_tree_sha256):
        raise ValueError("task-tree-sha256 must be a lowercase SHA-256")
    head = git_bytes("rev-parse", "HEAD").decode("ascii").strip()
    if head != args.producing_commit:
        raise ValueError("Validation publication must run at the producing commit")
    if git_bytes("status", "--porcelain=v1", "--untracked-files=all"):
        raise ValueError("Validation publication requires a clean worktree")
    observed_task_tree = task_tree_sha256(args.producing_commit)
    if observed_task_tree != args.task_tree_sha256:
        raise ValueError("Provided Task tree SHA-256 differs from Git")
    sample_root = args.sample_root.resolve()
    local_payloads: list[dict[str, Any]] = []
    fingerprints: set[str] = set()
    sources: set[str] = set()
    for sample_id in args.sample_ids:
        sample = sample_root / sample_id
        if not sample.is_dir() or {path.name for path in sample.iterdir()} != EXPECTED_SAMPLE_FILES:
            raise ValueError(f"Sample package is not canonical: {sample_id}")
        if (sample / "prompt.txt").read_bytes() != PROMPT.encode("utf-8"):
            raise ValueError(f"Prompt differs: {sample_id}")
        metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=sample_id,
            expected_commit=args.producing_commit,
            require_1_2=True,
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints or source_id in sources:
            raise ValueError("Duplicate Validation fingerprint or source ID")
        fingerprints.add(fingerprint)
        sources.add(source_id)
        for name in sorted(EXPECTED_SAMPLE_FILES):
            path = sample / name
            facts = hash_file(path)
            local_payloads.append(
                {
                    "sample_id": sample_id,
                    "name": name,
                    "path": path,
                    "bytes": facts["bytes"],
                    "sha256": facts["sha256"],
                }
            )
    raw_document = json.loads(args.raw_source_receipt.read_text(encoding="utf-8"))
    source_document = json.loads(args.source_audit.read_text(encoding="utf-8"))
    output_document = json.loads(args.output_audit.read_text(encoding="utf-8"))
    reproduction_document = json.loads(
        args.reproduction_audit.read_text(encoding="utf-8")
    )
    if (
        raw_document.get("status") != "PASS"
        or raw_document.get("scope_complete") is not True
        or raw_document.get("object_count") != 11
        or source_document.get("status") != "PASS"
        or output_document.get("status") != "PASS"
        or reproduction_document.get("status") != "PASS"
    ):
        raise ValueError("Raw/source/output/reproduction evidence is not PASS")
    raw_source_receipt_sha256 = verify_embedded_digest(
        raw_document, "receipt_sha256"
    )
    source_audit_sha256 = verify_embedded_digest(source_document, "audit_sha256")
    output_audit_sha256 = verify_embedded_digest(output_document, "audit_sha256")
    reproduction_audit_sha256 = verify_embedded_digest(
        reproduction_document, "audit_sha256"
    )
    selected_sample_ids = list(args.sample_ids)
    if (
        output_document.get("generation_commit") != args.producing_commit
        or output_document.get("sample_ids") != selected_sample_ids
        or output_document.get("sample_count") != len(selected_sample_ids)
        or any(item.get("status") != "PASS" for item in output_document.get("results", []))
    ):
        raise ValueError("Output audit identity differs from the publication payload")
    candidate_inventory_sha256 = source_document.get("candidate_inventory_sha256")
    if (
        not isinstance(candidate_inventory_sha256, str)
        or output_document.get("candidate_inventory_sha256")
        != candidate_inventory_sha256
    ):
        raise ValueError("Source/output candidate inventory digests differ")
    video_scope = source_document.get("video_scope")
    audited_source_ids = {
        item.get("sample_id") for item in (video_scope or {}).get("videos", [])
    }
    if audited_source_ids != set(selected_sample_ids):
        raise ValueError("Source media audit must cover exactly the published samples")
    if (
        output_document.get("raw_source_receipt_sha256")
        != raw_source_receipt_sha256
        or reproduction_document.get("generation_commit")
        != args.producing_commit
        or reproduction_document.get("sample_ids") != selected_sample_ids
        or reproduction_document.get("compared_payload_object_count")
        != len(local_payloads)
        or reproduction_document.get("equivalence") != "byte-identical"
    ):
        raise ValueError("Raw receipt or reproduction identity differs")
    selected_ordinals = output_document.get("candidate_ordinals")
    video_archive_names = output_document.get("video_archive_names")
    if (
        not isinstance(selected_ordinals, list)
        or not selected_ordinals
        or selected_ordinals != sorted(set(selected_ordinals))
        or not isinstance(video_archive_names, list)
        or not video_archive_names
        or video_archive_names != sorted(set(video_archive_names))
    ):
        raise ValueError("Output audit selection or archive identity is invalid")
    identity, generation_config = build_generation_identity(
        producing_commit=args.producing_commit,
        task_tree_digest=args.task_tree_sha256,
        source_inventory_sha256=raw_source_receipt_sha256,
        candidate_inventory_sha256=candidate_inventory_sha256,
        source_audit_sha256=source_audit_sha256,
        output_audit_sha256=output_audit_sha256,
        reproduction_audit_sha256=reproduction_audit_sha256,
        selected_ordinals=selected_ordinals,
        selected_sample_ids=selected_sample_ids,
        video_archive_names=video_archive_names,
    )
    run_id = hashlib.sha256(canonical_bytes(identity)).hexdigest()
    prefix = f"{PREFIX_ROOT}/{run_id}/{args.stage}/"
    sealed_manifest = None
    if args.generation_run_manifest is not None:
        sealed_manifest = json.loads(
            args.generation_run_manifest.read_text(encoding="utf-8")
        )
        if (
            sealed_manifest.get("schema_version")
            != "tv2v-generation-run-manifest/1"
            or sealed_manifest.get("workflow") != WORKFLOW
            or sealed_manifest.get("identity") != identity
            or sealed_manifest.get("generation_run_id") != run_id
            or sealed_manifest.get("manifest_digest")
            != record_digest(sealed_manifest, "manifest_digest")
        ):
            raise ValueError("Sealed Generation Run Manifest identity differs")
    session = boto3.Session(region_name=REGION)
    s3 = session.client(
        "s3",
        config=Config(
            connect_timeout=30,
            read_timeout=900,
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )
    if s3.get_bucket_versioning(Bucket=BUCKET).get("Status") != "Enabled":
        raise ValueError("Validation bucket versioning is not enabled")
    versions, markers = list_all_versions(s3, prefix)
    uploads = s3.list_multipart_uploads(Bucket=BUCKET, Prefix=prefix).get("Uploads", [])
    if markers or uploads:
        raise ValueError("Validation run has delete markers or incomplete multipart uploads")
    expected_payload_keys = {
        f"{prefix}{item['sample_id']}/{item['name']}" for item in local_payloads
    }
    allowed_auxiliary = {
        f"{prefix}_evidence/raw-source-inventory.json",
        f"{prefix}_evidence/source-audit.json",
        f"{prefix}_evidence/output-audit.json",
        f"{prefix}_evidence/reproduction-audit.json",
        f"{prefix}_evidence/generation-identity.json",
        f"{prefix}_evidence/s3-object-inventory.json",
        f"{prefix}_evidence/generation-run-manifest.json",
    }
    unknown = sorted({item["Key"] for item in versions} - expected_payload_keys - allowed_auxiliary)
    if unknown:
        raise ValueError(f"Validation run prefix has unexpected keys: {unknown[:8]}")
    if not args.apply and versions:
        raise ValueError("Dry-run requires an empty content-addressed Validation prefix")
    if not args.apply:
        receipt = {
            "schema": "task309-validation-publication/1",
            "status": "READY_TO_PUBLISH",
            "apply": False,
            "generation_run_id": run_id,
            "s3_prefix": f"s3://{BUCKET}/{prefix}",
            "sample_count": len(args.sample_ids),
            "payload_object_count": len(local_payloads),
            "payload_bytes": sum(item["bytes"] for item in local_payloads),
            "generation_identity": identity,
            "generation_config": generation_config,
            "preflight_object_version_count": 0,
            "preflight_delete_marker_count": 0,
            "preflight_multipart_upload_count": 0,
        }
        write_exact(args.receipt.resolve(), receipt)
        print(json.dumps(receipt, sort_keys=True))
        return 0

    payload_receipts = []
    for item in local_payloads:
        key = f"{prefix}{item['sample_id']}/{item['name']}"
        payload_receipts.append(
            put_or_verify(
                s3,
                key=key,
                path=item["path"],
                apply=True,
                stage=args.stage,
            )
        )
        print(f"{payload_receipts[-1]['status']}\t{key}", flush=True)
    inventory = {
        "schema": "task309-validation-s3-inventory/1",
        "generation_run_id": run_id,
        "s3_prefix": f"s3://{BUCKET}/{prefix}",
        "sample_count": len(args.sample_ids),
        "payload_object_count": len(payload_receipts),
        "payload_bytes": sum(item["bytes"] for item in payload_receipts),
        "objects": [
            {key: value for key, value in item.items() if key != "status"}
            for item in payload_receipts
        ],
    }
    inventory["inventory_sha256"] = hashlib.sha256(canonical_bytes(inventory)).hexdigest()
    auxiliary_dir = args.receipt.resolve().parent / f".{run_id}.evidence"
    auxiliary_dir.mkdir(parents=True, exist_ok=True)
    auxiliary_documents = {
        "raw-source-inventory.json": raw_document,
        "source-audit.json": source_document,
        "output-audit.json": output_document,
        "reproduction-audit.json": reproduction_document,
        "generation-identity.json": {
            "schema": "task309-workflow-generation-identity/1",
            "generation_run_id": run_id,
            "identity": identity,
            "invocation_config": generation_config,
        },
        "s3-object-inventory.json": inventory,
    }
    auxiliary_receipts = []
    for name, document in auxiliary_documents.items():
        path = auxiliary_dir / name
        payload = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(f"Auxiliary evidence path differs: {path}")
        if not path.exists():
            path.write_bytes(payload)
        auxiliary_receipts.append(
            put_or_verify(
                s3,
                key=f"{prefix}_evidence/{name}",
                path=path,
                apply=True,
                stage=args.stage,
            )
        )
    evidence_receipts = auxiliary_by_name(auxiliary_receipts)
    draft_manifest = {
        "schema_version": "tv2v-generation-run-manifest/1",
        "workflow": WORKFLOW,
        "run_scope": "validation",
        "work_type": "pipeline",
        "task": {
            "id": "Task_309",
            "name": "video_object_relation_annotation",
            "root": TASK_ROOT_RELATIVE,
        },
        "identity": identity,
        "environment": {
            "python": (
                f"{platform.python_implementation()} {platform.python_version()}"
            ),
            "ffmpeg": subprocess.run(
                ["ffmpeg", "-version"],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.splitlines()[0],
            "tools": {
                "boto3": version("boto3"),
                "numpy": version("numpy"),
                "opencv-python-headless": version("opencv-python-headless"),
                "metadata-contract": "1.2 exact reference core",
                "x264": "libx264 through ffmpeg, CRF 0, yuv444p, one thread",
            },
        },
        "sources": {
            "inventory_uri": versioned_uri(
                evidence_receipts["raw-source-inventory.json"]
            ),
            "inventory_sha256": raw_source_receipt_sha256,
            "object_count": raw_document["object_count"],
            "total_bytes": raw_document["total_bytes"],
            "versioned": True,
        },
        "invocation": {
            "command": f"python3 {ENTRYPOINT} " + " ".join(identity["arguments"]),
            "config": generation_config,
            "credentials_mode": "environment",
        },
        "outputs": {
            "s3_prefix": f"s3://{BUCKET}/{prefix}",
            "sample_count": len(args.sample_ids),
            "payload_object_count": len(payload_receipts),
            "payload_bytes": sum(item["bytes"] for item in payload_receipts),
            "inventory_uri": versioned_uri(
                evidence_receipts["s3-object-inventory.json"]
            ),
            "inventory_sha256": inventory["inventory_sha256"],
        },
        "reproducibility": {
            "resume_verified": True,
            "no_overwrite_verified": True,
            "clean_checkout_verified": True,
            "equivalence": "byte-identical",
            "audit_uri": versioned_uri(
                evidence_receipts["reproduction-audit.json"]
            ),
            "audit_sha256": reproduction_audit_sha256,
        },
        "created_at_utc": (
            sealed_manifest["created_at_utc"]
            if sealed_manifest is not None
            else datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        ),
        "generation_run_id": run_id,
        "manifest_digest": "",
    }
    if sealed_manifest is None:
        write_exact(args.run_manifest_draft.resolve(), draft_manifest)
    else:
        for key in (
            "schema_version",
            "workflow",
            "run_scope",
            "work_type",
            "task",
            "identity",
            "environment",
            "sources",
            "invocation",
            "outputs",
            "reproducibility",
            "created_at_utc",
            "generation_run_id",
        ):
            if sealed_manifest.get(key) != draft_manifest[key]:
                raise ValueError(
                    f"Sealed Generation Run Manifest differs at {key}"
                )
        manifest_receipt = put_or_verify(
            s3,
            key=f"{prefix}_evidence/generation-run-manifest.json",
            path=args.generation_run_manifest.resolve(),
            apply=True,
            stage=args.stage,
        )
        auxiliary_receipts.append(manifest_receipt)
    receipt = {
        "schema": "task309-validation-publication/1",
        "status": "PASS",
        "apply": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "generation_run_id": run_id,
        "s3_prefix": f"s3://{BUCKET}/{prefix}",
        "producing_commit": args.producing_commit,
        "task_tree_sha256": args.task_tree_sha256,
        "sample_ids": list(args.sample_ids),
        "sample_count": len(args.sample_ids),
        "payload_object_count": len(payload_receipts),
        "payload_bytes": sum(item["bytes"] for item in payload_receipts),
        "payload_inventory_sha256": inventory["inventory_sha256"],
        "generation_identity": identity,
        "generation_config": generation_config,
        "run_manifest_draft": (
            str(args.run_manifest_draft.resolve())
            if sealed_manifest is None
            else None
        ),
        "generation_run_manifest": (
            versioned_uri(auxiliary_receipts[-1])
            if sealed_manifest is not None
            else None
        ),
        "payload_objects": payload_receipts,
        "auxiliary_object_count": len(auxiliary_receipts),
        "auxiliary_objects": auxiliary_receipts,
        "resume_verified": all(
            item["status"] == "SKIPPED_EXACT"
            for item in payload_receipts + auxiliary_receipts
        ),
        "no_overwrite_verified": True,
        "full_readback_verified": True,
    }
    receipt["receipt_sha256"] = hashlib.sha256(canonical_bytes(receipt)).hexdigest()
    write_exact(args.receipt.resolve(), receipt)
    print(json.dumps({
        "status": "PASS",
        "generation_run_id": run_id,
        "s3_prefix": receipt["s3_prefix"],
        "sample_count": receipt["sample_count"],
        "payload_object_count": receipt["payload_object_count"],
        "payload_bytes": receipt["payload_bytes"],
        "receipt_sha256": receipt["receipt_sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ClientError,
        FileExistsError,
        OSError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

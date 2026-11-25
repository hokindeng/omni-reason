#!/usr/bin/env python3
"""Create-only publish and exact readback for Task 303 Gate B Validation."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import mimetypes
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_REPOSITORY_PATH = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT)]

from core import validate_sample_directory  # noqa: E402
from src.pipeline.generation import sha256_file  # noqa: E402
from src.pipeline.start_plan import PIPELINE_VERSION, TASK_ID, TASK_NAME  # noqa: E402
OUTPUT_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference/reference_video.mp4",
)


def load_trusted_stage(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"trusted Stage tool is unavailable: {path}")
    spec = importlib.util.spec_from_file_location("rv2v_trusted_stage", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load trusted Stage tool: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.WORKFLOW_RELEASE != "engineering-workflow/3.5.1":
        raise ValueError("trusted Stage tool is not Workflow 3.5.1")
    return module


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def content_type(relative: str) -> str:
    if relative == "metadata.json":
        return "application/json"
    if relative == "prompt.txt":
        return "text/plain; charset=utf-8"
    return mimetypes.guess_type(relative)[0] or "application/octet-stream"


def checksum_sha256(digest: str) -> str:
    return base64.b64encode(bytes.fromhex(digest)).decode("ascii")


def parse_s3_uri(value: str) -> tuple[str, str]:
    if not value.startswith("s3://") or not value.endswith("/"):
        raise ValueError("S3 prefix must be slash-terminated")
    bucket, _, key = value[5:].partition("/")
    if not bucket or not key:
        raise ValueError("S3 prefix must contain bucket and key")
    return bucket, key.rstrip("/")


class AwsCli:
    def __init__(self, *, profile: str, region: str, credentials_file: Path | None) -> None:
        self.profile = profile
        self.region = region
        self.environment = os.environ.copy()
        if credentials_file is not None:
            self.environment["AWS_SHARED_CREDENTIALS_FILE"] = str(credentials_file)

    def run(self, arguments: list[str], *, output_file: Path | None = None) -> dict[str, Any]:
        command = ["aws", *arguments]
        if output_file is not None:
            command.append(str(output_file))
        command.extend([
            "--profile", self.profile,
            "--region", self.region,
            "--output", "json",
            "--no-cli-pager",
        ])
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            env=self.environment,
        )
        return json.loads(completed.stdout or "{}")

    def head(self, *, bucket: str, key: str) -> dict[str, Any] | None:
        try:
            return self.run([
                "s3api", "head-object", "--bucket", bucket, "--key", key,
                "--checksum-mode", "ENABLED",
            ])
        except subprocess.CalledProcessError as error:
            detail = error.stderr or ""
            if "(404)" in detail or "Not Found" in detail or "NoSuchKey" in detail:
                return None
            raise


def verify_head(head: dict[str, Any], *, path: Path, digest: str, relative: str) -> None:
    if (
        head.get("ContentLength") != path.stat().st_size
        or head.get("Metadata", {}).get("sha256") != digest
        or head.get("ChecksumSHA256") != checksum_sha256(digest)
        or not head.get("VersionId")
        or head.get("ServerSideEncryption") != "AES256"
    ):
        raise RuntimeError(f"S3 object identity differs: {relative}")


def readback(
    client: AwsCli, *, bucket: str, key: str, path: Path,
    head: dict[str, Any], relative: str,
) -> None:
    with tempfile.TemporaryDirectory(prefix="task303-readback-") as temporary:
        destination = Path(temporary) / "object"
        response = client.run([
            "s3api", "get-object", "--bucket", bucket, "--key", key,
            "--version-id", head["VersionId"], "--checksum-mode", "ENABLED",
        ], output_file=destination)
        if (
            response.get("VersionId") != head["VersionId"]
            or response.get("ChecksumSHA256") != head["ChecksumSHA256"]
            or destination.stat().st_size != path.stat().st_size
            or sha256_file(destination) != sha256_file(path)
        ):
            raise RuntimeError(f"S3 readback differs: {relative}")


def publish_file(
    client: AwsCli, *, bucket: str, key: str, path: Path, relative: str,
) -> tuple[dict[str, Any], bool]:
    digest = sha256_file(path)
    head = client.head(bucket=bucket, key=key)
    created = head is None
    if created:
        client.run([
            "s3api", "put-object", "--bucket", bucket, "--key", key,
            "--body", str(path), "--content-type", content_type(relative),
            "--metadata", f"sha256={digest}", "--checksum-algorithm", "SHA256",
            "--if-none-match", "*",
        ])
        head = client.head(bucket=bucket, key=key)
        if head is None:
            raise RuntimeError(f"uploaded object cannot be read: {relative}")
    verify_head(head, path=path, digest=digest, relative=relative)
    readback(client, bucket=bucket, key=key, path=path, head=head, relative=relative)
    return {
        "relative": relative,
        "bytes": path.stat().st_size,
        "sha256": digest,
        "etag": head["ETag"],
        "checksum_sha256": head["ChecksumSHA256"],
        "version_id": head["VersionId"],
    }, created


def clean_commit() -> str:
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPOSITORY_ROOT,
        check=True, capture_output=True, text=True,
    ).stdout
    if status:
        raise RuntimeError("publication requires a clean Git worktree")
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT,
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def tool_version(command: list[str]) -> str:
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return (completed.stdout or completed.stderr).splitlines()[0].strip()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--local-audit", type=Path, required=True)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--aws-profile", required=True)
    parser.add_argument("--credentials-file", type=Path)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--trusted-stage-tool", type=Path, required=True)
    args = parser.parse_args()
    stage = load_trusted_stage(args.trusted_stage_tool)
    if args.output_root.exists():
        raise FileExistsError(f"refusing to overwrite output root: {args.output_root}")
    commit = clean_commit()
    local_audit = json.loads(args.local_audit.read_text(encoding="utf-8"))
    if (
        local_audit.get("pass") is not True
        or local_audit.get("expected_commit") != commit
        or local_audit.get("formal_validation_unit_count") != 8
        or local_audit.get("machine_failed_unit_count") != 0
    ):
        raise ValueError("local exact-commit Validation audit is not PASS")
    if local_audit.get("schema_version") != "task-303-local-validation-audit/2":
        raise ValueError("browser-compatible quality audit v2 is required")
    quality_audit_sha256 = sha256_file(args.local_audit)
    sample_roots = sorted(path for path in args.validation_root.iterdir() if path.is_dir())
    if len(sample_roots) != 8:
        raise ValueError("formal Validation requires exactly eight sample directories")
    for sample_root in sample_roots:
        validate_sample_directory(sample_root, expected_commit=commit)

    raw_manifest = json.loads(args.raw_manifest.read_text(encoding="utf-8"))
    source_inventory_sha256 = sha256_file(args.raw_manifest)
    selection_sha256 = sha256_file(TASK_ROOT / "design" / "gate_b_selection.json")
    config = {
        "source_inventory_sha256": source_inventory_sha256,
        "selection_manifest": f"{TASK_REPOSITORY_PATH}/design/gate_b_selection.json",
        "selection_manifest_sha256": selection_sha256,
        "formal_validation_sample_count": 8,
        "machine_candidate_count": 24,
        "destination_policy": "canonical-gate-b-prefix-from-generation-run-id",
        "gap_frames": [68, 92],
        "quality_audit_sha256": quality_audit_sha256,
        "browser_delivery": "avc1-h264-high-yuv420p-faststart",
        "outside_gap_quality": "minimum-per-frame-psnr-45db",
        "region": args.region,
        "resume_policy": "verify-complete-skip-partial-reject",
        "resume_verification": "same-invocation-second-readback",
    }
    identity = {
        "code_commit": commit,
        "task_tree_sha256": stage.git_tree_digest(REPOSITORY_ROOT, commit, TASK_REPOSITORY_PATH),
        "dependency_lock_sha256": sha256_file(TASK_ROOT / "requirements.lock"),
        "container_image_digest": None,
        "source_inventory_sha256": source_inventory_sha256,
        "entrypoint": f"{TASK_REPOSITORY_PATH}/scripts/generate.py",
        "arguments": [
            "--generate-validation", "--manifest", f"{TASK_REPOSITORY_PATH}/design/start_raw_manifest.json",
            "--selection", f"{TASK_REPOSITORY_PATH}/design/gate_b_selection.json",
            "--output-root", "<ephemeral-validation-root>",
        ],
        "config_sha256": stage.digest_json(config),
        "seed": None,
        "order": "sealed-formal-selection-order",
    }
    run_id = stage.generation_run_id({"identity": identity})
    task_slug = f"{TASK_ID}_{TASK_NAME}"
    validation_prefix = f"s3://__OMNI_RV2V_BUCKET__/validation/{task_slug}/runs/{run_id}/gate-b/"
    evidence_prefix = f"s3://__OMNI_RV2V_BUCKET__/evidence/{task_slug}/runs/{run_id}/gate-b/"
    bucket, validation_key_prefix = parse_s3_uri(validation_prefix)
    evidence_bucket, evidence_key_prefix = parse_s3_uri(evidence_prefix)
    client = AwsCli(
        profile=args.aws_profile, region=args.region,
        credentials_file=args.credentials_file,
    )
    quality_record, _ = publish_file(
        client,
        bucket=evidence_bucket,
        key=f"{evidence_key_prefix}/quality-audit.json",
        path=args.local_audit,
        relative="quality-audit.json",
    )
    quality_record_second, quality_created_second = publish_file(
        client,
        bucket=evidence_bucket,
        key=f"{evidence_key_prefix}/quality-audit.json",
        path=args.local_audit,
        relative="quality-audit.json",
    )
    if quality_record != quality_record_second or quality_created_second:
        raise RuntimeError("quality audit publication is not stable")

    first_records: list[dict[str, Any]] = []
    created_count = 0
    for sample_root in sample_roots:
        for relative in OUTPUT_FILES:
            record, created = publish_file(
                client,
                bucket=bucket,
                key=f"{validation_key_prefix}/{sample_root.name}/{relative}",
                path=sample_root / relative,
                relative=f"{sample_root.name}/{relative}",
            )
            first_records.append(record)
            created_count += int(created)
    second_records: list[dict[str, Any]] = []
    second_created = 0
    for sample_root in sample_roots:
        for relative in OUTPUT_FILES:
            record, created = publish_file(
                client,
                bucket=bucket,
                key=f"{validation_key_prefix}/{sample_root.name}/{relative}",
                path=sample_root / relative,
                relative=f"{sample_root.name}/{relative}",
            )
            second_records.append(record)
            second_created += int(created)
    if first_records != second_records or second_created != 0:
        raise RuntimeError("second publication invocation changed versioned object identity")

    payload_bytes = sum(item["bytes"] for item in first_records)
    s3_audit = {
        "schema_version": "task-303-gate-b-s3-audit/1",
        "pass": True,
        "validation_prefix": validation_prefix,
        "producing_commit": commit,
        "source_inventory_sha256": source_inventory_sha256,
        "source_or_full_unit_count": 24,
        "machine_audited_unit_count": 8,
        "machine_passed_unit_count": 8,
        "machine_failed_unit_count": 0,
        "formal_validation_unit_count": 8,
        "core_object_count": 32,
        "reference_object_count": 8,
        "payload_object_count": 40,
        "payload_bytes": payload_bytes,
        "created_object_count": created_count,
        "resumed_object_count": 40 - created_count,
        "second_invocation_created_object_count": second_created,
        "version_inventory": {
            "versioned_object_count": sum(bool(item["version_id"]) for item in first_records),
            "checksum_verified_object_count": len(first_records),
            "readback_verified_object_count": len(first_records),
            "no_overwrite_verified": True,
        },
        "coverage_limitation": "all units come from synchronized ENIGMA-360 pair 43",
        "objects": first_records,
        "recorded_at_utc": utc_now(),
    }
    audit_path = args.output_root / "readback-and-resume.json"
    write_json(audit_path, s3_audit)
    audit_sha256 = sha256_file(audit_path)
    audit_uri = f"{evidence_prefix}readback-and-resume.json"
    publish_file(
        client, bucket=evidence_bucket,
        key=f"{evidence_key_prefix}/readback-and-resume.json",
        path=audit_path, relative="readback-and-resume.json",
    )

    source_records = {item["role"]: item for item in raw_manifest["raw_files"]}
    source_total_bytes = (
        source_records["target_video_source"]["bytes"]
        + source_records["reference_video_source"]["bytes"]
        + args.annotation.stat().st_size
    )
    generation_run = stage.seal_generation_run_manifest({
        "schema_version": "rv2v-generation-run-manifest/2",
        "workflow": "engineering-workflow/3.5.0",
        "run_scope": "validation",
        "work_type": "pipeline",
        "task": {"id": TASK_ID, "name": TASK_NAME, "root": TASK_REPOSITORY_PATH},
        "identity": identity,
        "environment": {
            "python": platform.python_version(),
            "ffmpeg": tool_version(["ffmpeg", "-version"]),
            "tools": {
                "aws-cli": tool_version(["aws", "--version"]),
                "rv2v-stage": "2",
                "task303-pipeline": PIPELINE_VERSION,
            },
        },
        "sources": {
            "inventory_uri": (
                "https://raw.githubusercontent.com/example-org/rv2v-reasoning/"
                f"{commit}/{TASK_REPOSITORY_PATH}/design/start_raw_manifest.json"
            ),
            "inventory_sha256": source_inventory_sha256,
            "object_count": 3,
            "total_bytes": source_total_bytes,
            "versioned": True,
        },
        "invocation": {
            "command": (
                f"python3 {TASK_REPOSITORY_PATH}/scripts/generate.py "
                "--generate-validation --manifest <pinned-raw-manifest> "
                "--selection <sealed-selection> --output-root <ephemeral-validation-root>"
            ),
            "config": config,
            "credentials_mode": "environment",
        },
        "outputs": {
            "s3_prefix": validation_prefix,
            "sample_count": 8,
            "core_object_count": 32,
            "reference_object_count": 8,
            "payload_object_count": 40,
            "payload_bytes": payload_bytes,
            "inventory_uri": audit_uri,
            "inventory_sha256": audit_sha256,
        },
        "reproducibility": {
            "resume_verified": True,
            "no_overwrite_verified": True,
            "clean_checkout_verified": True,
            "equivalence": "byte-identical",
            "audit_uri": audit_uri,
            "audit_sha256": audit_sha256,
        },
        "created_at_utc": utc_now(),
        "generation_run_id": "0" * 64,
        "manifest_digest": "0" * 64,
    })
    run_path = args.output_root / "generation-run.json"
    write_json(run_path, generation_run)
    publish_file(
        client, bucket=evidence_bucket,
        key=f"{evidence_key_prefix}/generation-run.json",
        path=run_path, relative="generation-run.json",
    )
    print(json.dumps({
        "schema_version": "task-303-gate-b-publication/1",
        "official": True,
        "generation_run_id": run_id,
        "validation_prefix": validation_prefix,
        "evidence_prefix": evidence_prefix,
        "payload_object_count": len(first_records),
        "payload_bytes": payload_bytes,
        "created_object_count": created_count,
        "resumed_object_count": 40 - created_count,
        "audit_sha256": audit_sha256,
        "manifest_digest": generation_run["manifest_digest"],
        "quality_audit_sha256": quality_audit_sha256,
        "quality_audit_version_id": quality_record["version_id"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

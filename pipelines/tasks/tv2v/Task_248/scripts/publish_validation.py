#!/usr/bin/env python3
"""Conditionally publish validated four-file Task 248 samples to Gate B S3."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PipelineConfig, TAOSource, Task248Pipeline  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    OUTPUT_FPS,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    RAW_S3_PREFIX,
)
from src.pipeline.source import canonical_bytes  # noqa: E402


TASK_NAME = "Task_248_category_conditioned_multi_object_tracking"
SAMPLE = re.compile(r"^Task_248_category_conditioned_multi_object_tracking_[0-9]{9}$")
RUN_ID = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
TASK_ROOT = PIPELINE_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
GENERATOR_ENTRYPOINT = f"{TASK_ROOT}/scripts/generate.py"
DEPENDENCY_LOCK = f"{TASK_ROOT}/requirements.txt"


def _git_bytes(*arguments: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), *arguments],
        check=True,
        capture_output=True,
    ).stdout


def _task_tree_digest(commit: str) -> str:
    records: list[dict[str, str]] = []
    for raw in _git_bytes(
        "ls-tree", "-r", "--full-tree", "-z", commit, "--", TASK_ROOT
    ).split(b"\0"):
        if not raw:
            continue
        header, path_bytes = raw.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split()
        records.append(
            {
                "mode": mode,
                "type": object_type,
                "object": object_id,
                "path": path_bytes.decode("utf-8"),
            }
        )
    if not records:
        raise ValueError(f"Task tree is empty at {commit}: {TASK_ROOT}")
    return hashlib.sha256(canonical_bytes(records)).hexdigest()


def build_generation_identity(
    *,
    commit: str,
    source_inventory_digest: str,
    candidate_indices: list[int],
    payload_plan_digest: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the Workflow 3.5 identity whose digest is the Validation run ID."""
    config = {
        "pipeline_version": PIPELINE_VERSION,
        "raw_s3_prefix": f"{RAW_S3_PREFIX}/",
        "source_inventory_sha256": source_inventory_digest,
        "candidate_indices": candidate_indices,
        "payload_plan_sha256": payload_plan_digest,
        "output_fps": OUTPUT_FPS,
        "prompt_template": PROMPT_TEMPLATE,
        "video_codec": "libx264",
        "video_pixel_format": "yuv444p",
        "video_crf": 0,
        "video_threads": 1,
    }
    arguments = [
        "--raw-root",
        "$RAW_ROOT",
        "--source-inventory",
        "$SOURCE_INVENTORY",
        "--output-root",
        "$RUN_OUTPUT",
        "--sample-indices",
        ",".join(str(index) for index in candidate_indices),
        "--report",
        "$RUN_EVIDENCE/generation-audit.json",
        "--formal",
    ]
    identity = {
        "code_commit": commit,
        "task_tree_sha256": _task_tree_digest(commit),
        "dependency_lock_sha256": hashlib.sha256(
            _git_bytes("show", f"{commit}:{DEPENDENCY_LOCK}")
        ).hexdigest(),
        "container_image_digest": None,
        "source_inventory_sha256": source_inventory_digest,
        "entrypoint": GENERATOR_ENTRYPOINT,
        "arguments": arguments,
        "config_sha256": hashlib.sha256(canonical_bytes(config)).hexdigest(),
        "seed": None,
        "order": (
            "TAO train then validation; numeric video ID then canonical category ID; "
            "explicit sorted candidate indices retain complete-census sample IDs"
        ),
    }
    return identity, config


def write_same_or_fail(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        return
    path.write_bytes(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, required=True)
    raw = parser.add_mutually_exclusive_group(required=True)
    raw.add_argument("--raw-root", type=Path)
    raw.add_argument("--raw-s3-prefix")
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument(
        "--generation-run-id",
        help="Optional assertion; the script always derives this SHA-256 itself",
    )
    parser.add_argument("--aws-profile")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.generation_run_id is not None and not RUN_ID.fullmatch(
        args.generation_run_id
    ):
        parser.error("--generation-run-id must be a lowercase SHA-256")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    sample_root = args.sample_root.resolve()
    if not sample_root.is_dir():
        parser.error("--sample-root must be an existing directory")
    source_inventory = args.source_inventory.resolve()
    config = PipelineConfig(
        raw_root=args.raw_root.resolve() if args.raw_root is not None else None,
        raw_s3_prefix=args.raw_s3_prefix,
        aws_profile=args.aws_profile,
        source_inventory=source_inventory,
        output_root=sample_root,
        repository_root=REPOSITORY_ROOT,
        formal=True,
        require_official_counts=True,
    )
    source = TAOSource(
        raw_root=config.raw_root,
        raw_s3_prefix=config.raw_s3_prefix,
        aws_profile=config.aws_profile,
        source_inventory=config.source_inventory,
        require_official_counts=True,
    )
    pipeline = Task248Pipeline(config, source)
    candidates = {candidate.sample_id: candidate for candidate in pipeline.candidates()}
    root_entries = list(sample_root.iterdir())
    if any(not path.is_dir() or path.is_symlink() for path in root_entries):
        raise ValueError("Sample root may contain only real sample directories")
    sample_dirs = sorted(root_entries, key=lambda path: path.name)
    if not sample_dirs:
        parser.error("sample root contains no directories")
    local: list[dict[str, Any]] = []
    validated_sample_ids: list[str] = []
    for directory in sample_dirs:
        if not SAMPLE.fullmatch(directory.name):
            raise ValueError(f"Unexpected sample directory: {directory.name}")
        candidate = candidates.get(directory.name)
        if candidate is None:
            raise ValueError(
                f"Sample ID is outside the frozen candidate inventory: {directory}"
            )
        pipeline.validate_sample(candidate, directory)
        validated_sample_ids.append(directory.name)
        entries = list(directory.iterdir())
        files = {path.name for path in entries}
        if files != EXPECTED_FILES or any(
            not path.is_file() or path.is_symlink() for path in entries
        ):
            raise ValueError(f"Sample does not contain exactly four files: {directory}")
        for name in sorted(files):
            path = directory / name
            payload = path.read_bytes()
            local.append(
                {
                    "relative_key": f"{directory.name}/{name}",
                    "path": path,
                    "size_bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
    payload_identity = [
        {key: item[key] for key in ("relative_key", "size_bytes", "sha256")}
        for item in local
    ]
    payload_plan_digest = hashlib.sha256(canonical_bytes(payload_identity)).hexdigest()
    candidate_indices = [candidates[directory.name].index for directory in sample_dirs]
    identity, generation_config = build_generation_identity(
        commit=pipeline.generation_commit,
        source_inventory_digest=source.inventory.inventory_digest,
        candidate_indices=candidate_indices,
        payload_plan_digest=payload_plan_digest,
    )
    generation_run_id = hashlib.sha256(canonical_bytes(identity)).hexdigest()
    if (
        args.generation_run_id is not None
        and args.generation_run_id != generation_run_id
    ):
        raise ValueError(
            "--generation-run-id does not match the exact validated payload identity"
        )
    s3_prefix = f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK_NAME}/runs/{generation_run_id}/gate-b"
    report: dict[str, Any] = {
        "schema_version": "task-248-validation-publication/1",
        "generation_run_id": generation_run_id,
        "generation_commit": pipeline.generation_commit,
        "source_inventory_digest_sha256": source.inventory.inventory_digest,
        "generation_identity": identity,
        "generation_config": generation_config,
        "payload_plan_digest_sha256": payload_plan_digest,
        "s3_prefix": s3_prefix,
        "apply": args.apply,
        "sample_count": len(sample_dirs),
        "object_count": len(local),
        "payload_bytes": sum(item["size_bytes"] for item in local),
        "validated_sample_ids": validated_sample_ids,
        "objects": [],
    }
    if not args.apply:
        report["plan_digest_sha256"] = payload_plan_digest
        payload = json.dumps(report, indent=2).encode("utf-8") + b"\n"
        write_same_or_fail(args.report.resolve(), payload)
        print(json.dumps(report, sort_keys=True))
        return 0

    session = (
        boto3.Session(profile_name=args.aws_profile)
        if args.aws_profile
        else boto3.Session()
    )
    client = session.client("s3", region_name="us-east-2")
    key_prefix = f"validation/{TASK_NAME}/runs/{generation_run_id}/gate-b"

    def publish(item: dict[str, Any]) -> dict[str, Any]:
        key = f"{key_prefix}/{item['relative_key']}"
        payload = item["path"].read_bytes()
        content_type = (
            "video/mp4"
            if key.endswith(".mp4")
            else "application/json"
            if key.endswith(".json")
            else "text/plain; charset=utf-8"
        )
        status = "uploaded"
        try:
            response = client.put_object(
                Bucket="__OMNI_TV2V_BUCKET__",
                Key=key,
                Body=payload,
                IfNoneMatch="*",
                ChecksumSHA256=base64.b64encode(
                    hashlib.sha256(payload).digest()
                ).decode("ascii"),
                ServerSideEncryption="AES256",
                Metadata={"sha256": item["sha256"]},
                ContentType=content_type,
            )
            version_id = response.get("VersionId")
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            status_code = error.response.get("ResponseMetadata", {}).get(
                "HTTPStatusCode"
            )
            if code not in {
                "PreconditionFailed",
                "ConditionalRequestConflict",
            } and status_code not in {409, 412}:
                raise
            existing = client.get_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key)
            existing_payload = existing["Body"].read()
            if existing_payload != payload:
                raise FileExistsError(
                    f"Refusing to overwrite different S3 object: {key}"
                )
            version_id = existing.get("VersionId")
            status = "verified-existing"
        if not version_id:
            version_id = client.head_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key).get(
                "VersionId"
            )
        if not version_id:
            raise ValueError(f"S3 VersionId is missing: {key}")
        observed = client.get_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key, VersionId=version_id)
        observed_payload = observed["Body"].read()
        if observed_payload != payload:
            raise ValueError(f"Exact-VersionId readback mismatch: {key}")
        return {
            "key": key,
            "size_bytes": item["size_bytes"],
            "sha256": item["sha256"],
            "version_id": version_id,
            "status": status,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        objects = list(pool.map(publish, local))
    objects.sort(key=lambda item: item["key"])
    report["objects"] = objects
    report["uploaded"] = sum(item["status"] == "uploaded" for item in objects)
    report["verified_existing"] = sum(
        item["status"] == "verified-existing" for item in objects
    )
    report["result"] = "PASS"
    payload = json.dumps(report, indent=2).encode("utf-8") + b"\n"
    write_same_or_fail(args.report.resolve(), payload)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

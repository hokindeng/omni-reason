"""Create-only, exact-readback Task 398 Validation publication."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .annotations import canonical_sha256, sha256_file
from .pipeline import CANONICAL_FILES, audit_sample


PREFIX_PATTERN = re.compile(
    r"^validation/Task_398_perceptual_video_quality_score_visualization/"
    r"runs/(?P<run_id>[0-9a-f]{64})/gate-b/$"
)
CONTENT_TYPES = {
    "input_video.mp4": "video/mp4",
    "target_video.mp4": "video/mp4",
    "prompt.txt": "text/plain; charset=utf-8",
    "metadata.json": "application/json",
}
REQUIRED_TAGS = {"Owner": "task-owner", "Task": "Task_398", "Stage": "gate-b"}


def _aws(arguments: list[str], *, allow_failure: bool = False) -> tuple[int, str, str]:
    result = subprocess.run(
        ["aws", *arguments, "--output", "json", "--no-cli-pager"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode and not allow_failure:
        raise RuntimeError(result.stderr.strip())
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def _aws_json(arguments: list[str]) -> Any:
    _, output, _ = _aws(arguments)
    return json.loads(output)


def parse_prefix(uri: str) -> tuple[str, str, str]:
    parsed = urlparse(uri)
    key_prefix = parsed.path.lstrip("/")
    match = PREFIX_PATTERN.fullmatch(key_prefix)
    if parsed.scheme != "s3" or parsed.netloc != "__OMNI_TV2V_BUCKET__" or match is None:
        raise ValueError("Validation prefix is outside canonical Task 398 Gate B")
    return parsed.netloc, key_prefix, match.group("run_id")


def _head(bucket: str, key: str) -> dict[str, Any] | None:
    code, output, error = _aws(
        ["s3api", "head-object", "--bucket", bucket, "--key", key],
        allow_failure=True,
    )
    if code == 0:
        return json.loads(output)
    if "404" in error or "Not Found" in error:
        return None
    raise RuntimeError(error)


def _tags(bucket: str, key: str, version_id: str) -> dict[str, str]:
    payload = _aws_json(
        [
            "s3api",
            "get-object-tagging",
            "--bucket",
            bucket,
            "--key",
            key,
            "--version-id",
            version_id,
        ]
    )
    return {item["Key"]: item["Value"] for item in payload["TagSet"]}


def _verify(
    *,
    bucket: str,
    key: str,
    version_id: str,
    expected_sha256: str,
    expected_size: int,
) -> dict[str, Any]:
    head = _aws_json(
        [
            "s3api",
            "head-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--version-id",
            version_id,
        ]
    )
    if (
        int(head.get("ContentLength", -1)) != expected_size
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != expected_sha256
        or _tags(bucket, key, version_id) != REQUIRED_TAGS
    ):
        raise ValueError(f"Validation identity differs: s3://{bucket}/{key}")
    with tempfile.TemporaryDirectory(prefix="task398-readback-") as temporary:
        readback = Path(temporary) / "object"
        _aws_json(
            [
                "s3api",
                "get-object",
                "--bucket",
                bucket,
                "--key",
                key,
                "--version-id",
                version_id,
                str(readback),
            ]
        )
        if readback.stat().st_size != expected_size or sha256_file(readback) != expected_sha256:
            raise ValueError(f"exact-VersionId readback differs: s3://{bucket}/{key}")
    return {
        "key": key,
        "version_id": version_id,
        "etag": str(head.get("ETag") or "").strip('"'),
        "sha256": expected_sha256,
        "size_bytes": expected_size,
        "server_side_encryption": "AES256",
        "exact_version_readback": "PASS",
    }


def publish_validation(
    *,
    output_root: str | Path,
    s3_prefix: str,
    expected_commit: str,
) -> dict[str, Any]:
    bucket, key_prefix, run_id = parse_prefix(s3_prefix)
    root = Path(output_root)
    sample_roots = sorted(
        item
        for item in root.iterdir()
        if item.is_dir()
        and not item.is_symlink()
        and item.name.startswith(
            "Task_398_perceptual_video_quality_score_visualization_"
        )
    )
    if not sample_roots:
        raise ValueError("no Task 398 sample directories found")
    records = []
    created_count = 0
    existing_count = 0
    for sample_root in sample_roots:
        audit_sample(sample_root, expected_commit=expected_commit)
        for name in CANONICAL_FILES:
            local = sample_root / name
            digest = sha256_file(local)
            size = local.stat().st_size
            key = f"{key_prefix}{sample_root.name}/{name}"
            head = _head(bucket, key)
            if head is None:
                response = _aws_json(
                    [
                        "s3api",
                        "put-object",
                        "--bucket",
                        bucket,
                        "--key",
                        key,
                        "--body",
                        str(local),
                        "--if-none-match",
                        "*",
                        "--content-type",
                        CONTENT_TYPES[name],
                        "--server-side-encryption",
                        "AES256",
                        "--metadata",
                        f"sha256={digest},generation-run-id={run_id}",
                        "--tagging",
                        "Owner=task-owner&Task=Task_398&Stage=gate-b",
                    ]
                )
                version_id = str(response.get("VersionId") or "")
                if not version_id:
                    raise ValueError(f"created object has no VersionId: {key}")
                status = "created"
                created_count += 1
            else:
                version_id = str(head.get("VersionId") or "")
                if not version_id:
                    raise ValueError(f"existing object has no VersionId: {key}")
                status = "verified-existing"
                existing_count += 1
            records.append(
                {
                    **_verify(
                        bucket=bucket,
                        key=key,
                        version_id=version_id,
                        expected_sha256=digest,
                        expected_size=size,
                    ),
                    "status": status,
                }
            )
    report: dict[str, Any] = {
        "schema_version": "task-398-validation-publication/1",
        "task": {
            "id": "Task_398",
            "name": "perceptual_video_quality_score_visualization",
        },
        "generation_run_id": run_id,
        "s3_prefix": s3_prefix,
        "expected_commit": expected_commit,
        "sample_count": len(sample_roots),
        "payload_object_count": len(records),
        "payload_bytes": sum(item["size_bytes"] for item in records),
        "created_count": created_count,
        "verified_existing_count": existing_count,
        "objects": records,
    }
    report["inventory_sha256"] = canonical_sha256(report)
    return report

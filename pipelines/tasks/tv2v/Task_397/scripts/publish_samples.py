#!/usr/bin/env python3
"""Publish Task 397 four-file samples to Validation or Final, create-only."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import subprocess
import urllib.parse
from pathlib import Path
from typing import Any

FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
OWNER = "task-owner"
TASK = "Task_397"
VALIDATION_PREFIX_START = "validation/Task_397_facepulse_trace/runs/"
FINAL_PREFIX = "final/taxonomy/Task_397_facepulse_trace"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aws_json(args: list[str], *, check: bool = True) -> dict[str, Any]:
    result = subprocess.run(
        ["aws", *args],
        check=check,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        return {"_error": result.stderr}
    return json.loads(result.stdout or "{}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", required=True, type=Path)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--stage", required=True, choices=("Validation", "Final"))
    parser.add_argument("--inventory-output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def validate_prefix(prefix: str, stage: str) -> str:
    normalized = prefix.strip("/")
    if stage == "Validation":
        pieces = normalized.split("/")
        if (
            not normalized.startswith(VALIDATION_PREFIX_START)
            or len(pieces) != 5
            or pieces[4] != "gate-b"
            or len(pieces[3]) != 64
            or any(char not in "0123456789abcdef" for char in pieces[3])
        ):
            raise ValueError(
                "Validation prefix must bind one generation run and gate-b"
            )
    elif normalized != FINAL_PREFIX:
        raise ValueError(f"Final prefix must equal {FINAL_PREFIX}")
    return normalized


def discover(samples_dir: Path) -> list[tuple[str, str, Path]]:
    records: list[tuple[str, str, Path]] = []
    for sample in sorted(path for path in samples_dir.iterdir() if path.is_dir()):
        names = {path.name for path in sample.iterdir() if path.is_file()}
        if names != set(FILES):
            raise ValueError(f"four-file contract differs: {sample.name}")
        metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("sample_id") != sample.name:
            raise ValueError(f"sample identity differs: {sample.name}")
        for filename in FILES:
            path = sample / filename
            if path.stat().st_size <= 0:
                raise ValueError(f"empty payload: {sample.name}/{filename}")
            records.append((sample.name, filename, path))
    if not records:
        raise ValueError("no sample directories found")
    return records


def head_or_none(bucket: str, key: str) -> dict[str, Any] | None:
    result = aws_json(
        [
            "s3api",
            "head-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--checksum-mode",
            "ENABLED",
        ],
        check=False,
    )
    error = result.get("_error")
    if error is None:
        return result
    if "404" in error or "Not Found" in error:
        return None
    raise RuntimeError(error.strip())


def verify_tags(bucket: str, key: str, version_id: str, stage: str) -> None:
    tagging = aws_json(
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
    observed = {item["Key"]: item["Value"] for item in tagging.get("TagSet", [])}
    expected = {"Owner": OWNER, "Task": TASK, "Stage": stage}
    if observed != expected:
        raise ValueError(f"existing object tags differ: s3://{bucket}/{key}")


def publish_one(
    bucket: str,
    prefix: str,
    stage: str,
    sample_id: str,
    filename: str,
    path: Path,
) -> dict[str, Any]:
    digest = file_sha256(path)
    checksum = base64.b64encode(bytes.fromhex(digest)).decode("ascii")
    key = f"{prefix}/{sample_id}/{filename}"
    head = head_or_none(bucket, key)
    if head is None:
        response = aws_json(
            [
                "s3api",
                "put-object",
                "--bucket",
                bucket,
                "--key",
                key,
                "--body",
                str(path),
                "--if-none-match",
                "*",
                "--checksum-algorithm",
                "SHA256",
                "--checksum-sha256",
                checksum,
                "--metadata",
                f"owner={OWNER},task={TASK},stage={stage},sha256={digest}",
                "--tagging",
                urllib.parse.urlencode({"Owner": OWNER, "Task": TASK, "Stage": stage}),
            ]
        )
        if response.get("ChecksumSHA256") != checksum:
            raise ValueError(f"returned checksum differs: {sample_id}/{filename}")
        version_id = response.get("VersionId")
        if not version_id:
            raise ValueError(f"VersionId missing: {sample_id}/{filename}")
        head = aws_json(
            [
                "s3api",
                "head-object",
                "--bucket",
                bucket,
                "--key",
                key,
                "--version-id",
                version_id,
                "--checksum-mode",
                "ENABLED",
            ]
        )
    else:
        metadata = head.get("Metadata", {})
        if (
            int(head["ContentLength"]) != path.stat().st_size
            or head.get("ChecksumSHA256") != checksum
            or metadata.get("owner") != OWNER
            or metadata.get("task") != TASK
            or metadata.get("stage") != stage
            or metadata.get("sha256") != digest
        ):
            raise ValueError(
                f"existing S3 collision requires a bound plan: {sample_id}/{filename}"
            )
        version_id = head.get("VersionId")
        if not version_id:
            raise ValueError(f"existing VersionId missing: {sample_id}/{filename}")
    if (
        int(head["ContentLength"]) != path.stat().st_size
        or head.get("ChecksumSHA256") != checksum
    ):
        raise ValueError(f"published object differs: {sample_id}/{filename}")
    verify_tags(bucket, key, version_id, stage)
    return {
        "sample_id": sample_id,
        "file": filename,
        "bytes": path.stat().st_size,
        "sha256": digest,
        "s3_uri": f"s3://{bucket}/{key}",
        "version_id": version_id,
        "checksum_sha256_base64": checksum,
    }


def main() -> int:
    args = parse_args()
    prefix = validate_prefix(args.prefix, args.stage)
    if args.inventory_output.exists():
        raise ValueError("output inventory collision")
    payloads = discover(args.samples_dir.resolve())
    records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                publish_one,
                args.bucket,
                prefix,
                args.stage,
                sample_id,
                filename,
                path,
            )
            for sample_id, filename, path in payloads
        ]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            record = future.result()
            records.append(record)
            print(
                f"{index}/{len(payloads)} {record['sample_id']}/{record['file']}",
                flush=True,
            )
    records.sort(key=lambda item: (item["sample_id"], FILES.index(item["file"])))
    samples = sorted({item["sample_id"] for item in records})
    inventory = {
        "schema_version": "task397-stage-output-inventory/1",
        "task_id": TASK,
        "task_name": "facepulse_trace",
        "stage": args.stage,
        "s3_prefix": f"s3://{args.bucket}/{prefix}/",
        "sample_count": len(samples),
        "payload_object_count": len(records),
        "payload_bytes": sum(int(item["bytes"]) for item in records),
        "samples": samples,
        "objects": records,
    }
    args.inventory_output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.inventory_output.with_name(f".{args.inventory_output.name}.tmp")
    if temporary.exists():
        raise ValueError("temporary inventory collision")
    temporary.write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.rename(temporary, args.inventory_output)
    print(
        json.dumps(
            {key: value for key, value in inventory.items() if key != "objects"},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Acquire frozen minimized MCD-rPPG files and publish canonical Raw create-only."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

TASK = "Task_397"
OWNER = "task-owner"
PREFIX = "raw/taxonomy/Task_397_facepulse_trace_data-pipeline"
REPOSITORY = "Bgeorge/mcd_rppg"
REVISION = "929fb19c5ff2b5c8ed64a7c3a123744346674e88"
ROSTER_SHA256 = "6c34e8c6520ba11bdaf82d3a316f22cce0efa4cf867d20036a000b696c5ef4ac"
EXPECTED_FILES = 7200
EXPECTED_BYTES = 130_062_300_518


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aws_json(args: list[str]) -> dict[str, Any]:
    result = subprocess.run(["aws", *args], check=True, capture_output=True, text=True)
    return json.loads(result.stdout or "{}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-roster", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--inventory-output", required=True, type=Path)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ordinals", type=int, nargs="+")
    parser.add_argument("--download-only", action="store_true")
    return parser.parse_args()


def load_roster(path: Path) -> list[dict[str, Any]]:
    if sha256(path) != ROSTER_SHA256:
        raise ValueError("frozen source roster SHA-256 differs")
    payload = json.loads(path.read_text(encoding="utf-8"))
    source = payload.get("source", {})
    if source.get("repository") != REPOSITORY or source.get("revision") != REVISION:
        raise ValueError("source identity differs")
    files = payload.get("files")
    if not isinstance(files, list) or len(files) != EXPECTED_FILES:
        raise ValueError("source file count differs")
    if sum(int(item["bytes"]) for item in files) != EXPECTED_BYTES:
        raise ValueError("source byte count differs")
    return files


def select_files(
    files: list[dict[str, Any]], ordinals: list[int] | None
) -> list[dict[str, Any]]:
    if ordinals is None:
        return files
    stems: list[str] = []
    for item in files:
        if str(item["path"]).startswith("video/"):
            stems.append(Path(str(item["path"])).stem)

    def sort_key(stem: str) -> tuple[int, int, int]:
        subject, camera, state = stem.split("_", 2)
        return (
            int(subject),
            ("before", "after").index(state),
            ("FullHDwebcam", "IriunWebcam", "USBVideo").index(camera),
        )

    ordered = sorted(stems, key=sort_key)
    if len(ordered) != 3600:
        raise ValueError("candidate count differs")
    selected_stems = {ordered[value] for value in ordinals}
    if len(selected_stems) != len(ordinals):
        raise ValueError("invalid or duplicate ordinals")
    return [item for item in files if Path(str(item["path"])).stem in selected_stems]


def download(item: dict[str, Any], raw_root: Path) -> tuple[Path, str]:
    relative = str(item["path"])
    expected_bytes = int(item["bytes"])
    destination = raw_root / relative
    if destination.exists():
        if not destination.is_file() or destination.stat().st_size != expected_bytes:
            raise ValueError(f"local collision: {relative}")
        digest = sha256(destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        url_path = urllib.parse.quote(relative, safe="/")
        url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{url_path}?download=true"
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", dir=destination.parent
        )
        try:
            digest_builder = hashlib.sha256()
            total = 0
            with os.fdopen(fd, "wb") as output:
                request = urllib.request.Request(
                    url, headers={"User-Agent": "Task397/1.0"}
                )
                with urllib.request.urlopen(request, timeout=180) as response:
                    while True:
                        chunk = response.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                        digest_builder.update(chunk)
                        total += len(chunk)
                output.flush()
                os.fsync(output.fileno())
            if total != expected_bytes:
                raise ValueError(f"downloaded byte count differs: {relative}")
            digest = digest_builder.hexdigest()
            publisher = item.get("source_sha256")
            if publisher and digest != publisher:
                raise ValueError(f"publisher LFS SHA-256 differs: {relative}")
            os.rename(temporary_name, destination)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
    publisher = item.get("source_sha256")
    if publisher and digest != publisher:
        raise ValueError(f"local publisher LFS SHA-256 differs: {relative}")
    source_blob_id = item.get("source_blob_id")
    if (
        not publisher
        and source_blob_id
        and git_blob_sha1(destination) != source_blob_id
    ):
        raise ValueError(f"local publisher Git blob differs: {relative}")
    return destination, digest


def existing_object(bucket: str, key: str) -> dict[str, Any] | None:
    result = subprocess.run(
        [
            "aws",
            "s3api",
            "head-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--checksum-mode",
            "ENABLED",
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode == 0:
        return json.loads(result.stdout)
    if "404" in result.stderr or "Not Found" in result.stderr:
        return None
    raise RuntimeError(result.stderr.strip() or "S3 head-object failed")


def put_create_only(
    bucket: str, item: dict[str, Any], path: Path, digest: str
) -> dict[str, Any]:
    relative = str(item["path"])
    key = f"{PREFIX}/{relative}"
    checksum = base64.b64encode(bytes.fromhex(digest)).decode("ascii")
    head = existing_object(bucket, key)
    if head is not None:
        metadata = head.get("Metadata", {})
        if (
            int(head["ContentLength"]) != int(item["bytes"])
            or head.get("ChecksumSHA256") != checksum
            or metadata.get("owner") != OWNER
            or metadata.get("task") != TASK
            or metadata.get("stage") != "Raw"
            or metadata.get("sha256") != digest
            or metadata.get("source-revision") != REVISION
        ):
            raise ValueError(f"existing S3 collision requires a bound plan: {relative}")
        version_id = head.get("VersionId")
        if not version_id:
            raise ValueError(f"existing S3 object has no VersionId: {relative}")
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
        observed_tags = {tag["Key"]: tag["Value"] for tag in tagging.get("TagSet", [])}
        if observed_tags != {"Owner": OWNER, "Task": TASK, "Stage": "Raw"}:
            raise ValueError(f"existing S3 tags differ: {relative}")
    else:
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
                f"owner={OWNER},task={TASK},stage=Raw,sha256={digest},source-revision={REVISION}",
                "--tagging",
                urllib.parse.urlencode({"Owner": OWNER, "Task": TASK, "Stage": "Raw"}),
            ]
        )
        if response.get("ChecksumSHA256") != checksum:
            raise ValueError(f"S3 returned checksum differs: {relative}")
        version_id = response.get("VersionId")
        if not version_id:
            raise ValueError(f"S3 did not return a VersionId: {relative}")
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
    if int(head["ContentLength"]) != int(item["bytes"]):
        raise ValueError(f"S3 ContentLength differs: {relative}")
    if head.get("ChecksumSHA256") != checksum:
        raise ValueError(f"S3 head checksum differs: {relative}")
    return {
        "path": relative,
        "bytes": int(item["bytes"]),
        "sha256": digest,
        "s3_uri": f"s3://{bucket}/{key}",
        "version_id": version_id,
        "checksum_sha256_base64": checksum,
        "source_blob_id": item.get("source_blob_id"),
        "publisher_lfs_sha256": item.get("source_sha256"),
    }


def main() -> int:
    args = parse_args()
    files = select_files(load_roster(args.source_roster.resolve()), args.ordinals)
    args.raw_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    def process(item: dict[str, Any]) -> dict[str, Any]:
        path, digest = download(item, args.raw_root)
        if args.download_only:
            return {
                "path": str(item["path"]),
                "bytes": int(item["bytes"]),
                "sha256": digest,
            }
        return put_create_only(args.bucket, item, path, digest)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_by_path = {
            pool.submit(process, item): str(item["path"]) for item in files
        }
        for completed, future in enumerate(
            concurrent.futures.as_completed(future_by_path), 1
        ):
            record = future.result()
            results.append(record)
            print(f"{completed}/{len(files)} {record['path']}", flush=True)

    results.sort(key=lambda item: item["path"])
    payload = {
        "schema_version": "task397-raw-inventory/1",
        "task_id": TASK,
        "task_name": "facepulse_trace",
        "source_repository": REPOSITORY,
        "source_revision": REVISION,
        "source_roster_sha256": ROSTER_SHA256,
        "file_count": len(results),
        "total_bytes": sum(int(item["bytes"]) for item in results),
        "complete_frozen_scope": len(results) == EXPECTED_FILES,
        "files": results,
    }
    if args.inventory_output.exists():
        raise ValueError("inventory output collision")
    args.inventory_output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.inventory_output.with_name(f".{args.inventory_output.name}.tmp")
    if temporary.exists():
        raise ValueError("temporary inventory collision")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.rename(temporary, args.inventory_output)
    print(
        json.dumps({key: payload[key] for key in payload if key != "files"}, indent=2)
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        if error.stderr:
            print(error.stderr, file=sys.stderr)
        raise

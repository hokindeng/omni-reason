#!/usr/bin/env python3
"""Create and fully verify the immutable Task 398 LSVQ mirror Raw objects."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import urllib.parse
from pathlib import Path
from typing import Any


DEFAULT_REVISION = "7cebd238a801a95d380303a0895e34e863c890bf"
DEFAULT_PREFIX = (
    "raw/taxonomy/"
    "Task_398_perceptual_video_quality_score_visualization_data-pipeline"
)


def run(command: list[str], *, capture: bool = True) -> str:
    result = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout.strip() if capture else ""


def aws_json(arguments: list[str]) -> Any:
    return json.loads(run(["aws", *arguments, "--output", "json", "--no-cli-pager"]))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(value: str) -> str:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or len(path.parts) != 1:
        raise ValueError(f"unsafe mirror path: {value!r}")
    return value


def head(bucket: str, key: str) -> dict[str, Any] | None:
    result = subprocess.run(
        [
            "aws",
            "s3api",
            "head-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--output",
            "json",
            "--no-cli-pager",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode == 0:
        return json.loads(result.stdout)
    if "Not Found" in result.stderr or "404" in result.stderr:
        return None
    raise RuntimeError(result.stderr.strip())


def tags(bucket: str, key: str, version_id: str) -> dict[str, str]:
    payload = aws_json(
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


def verify_remote(
    *,
    bucket: str,
    key: str,
    expected_size: int,
    expected_sha256: str,
    owner: str,
    readback_path: Path,
) -> dict[str, Any]:
    payload = head(bucket, key)
    if payload is None:
        raise ValueError(f"missing just-created object: s3://{bucket}/{key}")
    version_id = str(payload.get("VersionId") or "")
    if not version_id or version_id == "null":
        raise ValueError("Raw bucket object is not bound to a VersionId")
    if (
        int(payload["ContentLength"]) != expected_size
        or payload.get("ServerSideEncryption") != "AES256"
        or payload.get("Metadata", {}).get("sha256") != expected_sha256
    ):
        raise ValueError(f"remote identity mismatch: s3://{bucket}/{key}")
    if tags(bucket, key, version_id) != {
        "Owner": owner,
        "Stage": "Raw",
        "Task": "Task_398",
    }:
        raise ValueError(f"remote tag mismatch: s3://{bucket}/{key}")
    run(
        [
            "aws",
            "s3api",
            "get-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--version-id",
            version_id,
            str(readback_path),
        ]
    )
    if sha256_file(readback_path) != expected_sha256:
        raise ValueError(f"exact-VersionId readback mismatch: s3://{bucket}/{key}")
    readback_path.unlink()
    return {
        "key": key,
        "size_bytes": expected_size,
        "sha256": expected_sha256,
        "version_id": version_id,
        "etag": str(payload["ETag"]).strip('"'),
        "server_side_encryption": "AES256",
        "owner_tag": owner,
        "exact_version_readback": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--owner", default="task-owner")
    parser.add_argument("--include-name", action="append", default=[])
    args = parser.parse_args()
    if args.owner != "task-owner" or args.revision != DEFAULT_REVISION:
        raise ValueError("Owner and source revision are frozen for Task 398 Raw")
    if args.prefix != DEFAULT_PREFIX or args.prefix.startswith("/"):
        raise ValueError("Raw prefix is not canonical")
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    if not isinstance(inventory, list) or len(inventory) != 53:
        raise ValueError("mirror inventory must contain exactly 53 files")
    selected_inventory = sorted(inventory, key=lambda value: value["path"])
    if args.include_name:
        include_names = set(args.include_name)
        known_names = {str(item["path"]) for item in inventory}
        if len(include_names) != len(args.include_name) or not include_names <= known_names:
            raise ValueError("include names must be unique members of the pinned inventory")
        selected_inventory = [
            item for item in selected_inventory if str(item["path"]) in include_names
        ]
    args.work_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for item in selected_inventory:
        name = safe_name(str(item["path"]))
        expected_size = int(item["size"])
        expected_lfs_sha = str((item.get("lfs") or {}).get("oid") or "")
        if expected_size <= 0:
            raise ValueError(f"invalid upstream size for {name}")
        key = f"{args.prefix}/mirror/{args.revision}/{name}"
        local = args.work_root / f"{name}.partial"
        readback = args.work_root / f"{name}.readback"
        existing = head(args.bucket, key)
        if existing is None:
            url = (
                "https://huggingface.co/datasets/teowu/LSVQ-videos/resolve/"
                f"{args.revision}/{urllib.parse.quote(name)}?download=true"
            )
            run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "8",
                    "--retry-all-errors",
                    "--continue-at",
                    "-",
                    "--output",
                    str(local),
                    url,
                ],
                capture=False,
            )
            actual_size = local.stat().st_size
            actual_sha = sha256_file(local)
            if actual_size != expected_size:
                raise ValueError(f"download size mismatch for {name}")
            if expected_lfs_sha and actual_sha != expected_lfs_sha:
                raise ValueError(f"upstream LFS SHA-256 mismatch for {name}")
            put = aws_json(
                [
                    "s3api",
                    "put-object",
                    "--bucket",
                    args.bucket,
                    "--key",
                    key,
                    "--body",
                    str(local),
                    "--if-none-match",
                    "*",
                    "--server-side-encryption",
                    "AES256",
                    "--metadata",
                    f"sha256={actual_sha},source_revision={args.revision}",
                    "--tagging",
                    "Owner=task-owner&Task=Task_398&Stage=Raw",
                ]
            )
            if not put.get("VersionId"):
                raise ValueError(f"put-object returned no VersionId for {name}")
            local.unlink()
        else:
            actual_sha = str(existing.get("Metadata", {}).get("sha256") or "")
            if expected_lfs_sha and actual_sha != expected_lfs_sha:
                raise ValueError(f"existing object differs from upstream for {name}")
        records.append(
            verify_remote(
                bucket=args.bucket,
                key=key,
                expected_size=expected_size,
                expected_sha256=actual_sha,
                owner=args.owner,
                readback_path=readback,
            )
        )
        print(json.dumps({"verified": name, "count": len(records)}), flush=True)
    if args.include_name:
        print(
            json.dumps(
                {
                    "status": "SHARD_PASS",
                    "object_count": len(records),
                    "total_size_bytes": sum(item["size_bytes"] for item in records),
                    "objects": [item["key"] for item in records],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    manifest: dict[str, Any] = {
        "schema_version": "task-398-lsvq-raw-manifest/1",
        "task": {
            "id": "Task_398",
            "name": "perceptual_video_quality_score_visualization",
        },
        "source": {
            "official_dataset": "LIVE Large-Scale Social Video Quality (LSVQ)",
            "transport_mirror": "teowu/LSVQ-videos",
            "revision": args.revision,
        },
        "object_count": len(records),
        "total_size_bytes": sum(item["size_bytes"] for item in records),
        "objects": records,
    }
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    digest = hashlib.sha256(encoded).hexdigest()
    manifest_path = args.work_root / f"raw-manifest-{digest}.json"
    manifest_path.write_bytes(encoded)
    manifest_key = f"{args.prefix}/manifests/{digest}.json"
    if head(args.bucket, manifest_key) is None:
        aws_json(
            [
                "s3api",
                "put-object",
                "--bucket",
                args.bucket,
                "--key",
                manifest_key,
                "--body",
                str(manifest_path),
                "--if-none-match",
                "*",
                "--server-side-encryption",
                "AES256",
                "--metadata",
                f"sha256={digest},source_revision={args.revision}",
                "--tagging",
                "Owner=task-owner&Task=Task_398&Stage=Raw",
            ]
        )
    summary = {
        "status": "PASS",
        "manifest_sha256": digest,
        "manifest_uri": f"s3://{args.bucket}/{manifest_key}",
        "object_count": len(records),
        "total_size_bytes": manifest["total_size_bytes"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

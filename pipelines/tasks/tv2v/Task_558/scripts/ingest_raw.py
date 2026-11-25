#!/usr/bin/env python3
"""Ingest and verify all 50 official MIDV-500 archives, one at a time."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path


DEFAULT_PREFIX = (
    "raw/taxonomy/Task_558_mobile_document_video_perspective_rectification_data-pipeline/"
    "source_datasets/MIDV-500"
)
KNOWN_43_SHA256 = "4e0d4793e86c8cf5353a9051c8e69419fa44276713cddd6e803939219f4eaf6e"


def run(*args: str) -> str:
    result = subprocess.run(args, check=True, text=True, capture_output=True)
    return result.stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def head(bucket: str, key: str) -> dict | None:
    result = subprocess.run(
        ["aws", "s3api", "head-object", "--bucket", bucket, "--key", key, "--output", "json"],
        text=True, capture_output=True,
    )
    if result.returncode == 0:
        return json.loads(result.stdout)
    if "404" in result.stderr or "Not Found" in result.stderr:
        return None
    raise RuntimeError(f"S3 head failed for {key}: {result.stderr.strip()}")


def verify_archive(path: Path, document: str, conditions: list[str], frames: int) -> None:
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"ZIP CRC failure: {path}")
        names = set(archive.namelist())
        for condition in conditions:
            image_prefix = f"{document}/images/{condition}/"
            gt_prefix = f"{document}/ground_truth/{condition}/"
            images = sorted(name for name in names if name.startswith(image_prefix) and name.endswith(".tif"))
            expected_gt = {gt_prefix + Path(name).stem + ".json" for name in images}
            if len(images) != frames or not expected_gt.issubset(names):
                raise ValueError(f"incomplete image/quad pairing in {document}/{condition}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path(__file__).resolve().parents[1] / "source_archives.json")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    args = parser.parse_args()

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    if len(catalog["archives"]) != 50:
        raise ValueError("catalog must contain all 50 MIDV-500 archives")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for item in catalog["archives"]:
        name = item["archive_name"]
        key = f"{args.prefix.rstrip('/')}/{name}"
        local = args.work_dir / name
        remote = head(args.bucket, key)
        if remote is None:
            if local.exists():
                local.unlink()
            print(f"DOWNLOAD {name}", flush=True)
            run("curl", "-L", "--fail", "--retry", "8", "--retry-delay", "10", "--connect-timeout", "60", item["source_url"], "-o", str(local))
            verify_archive(local, name[:-4], catalog["conditions"], catalog["frames_per_condition"])
            digest = sha256(local)
            size = local.stat().st_size
            print(f"UPLOAD {name} {size} {digest}", flush=True)
            run(
                "aws", "s3api", "put-object", "--bucket", args.bucket, "--key", key,
                "--body", str(local), "--if-none-match", "*", "--metadata", f"sha256={digest}",
                "--output", "json",
            )
            remote = head(args.bucket, key)
            local.unlink()
        else:
            digest = remote.get("Metadata", {}).get("sha256")
            size = remote["ContentLength"]
            if name == "43_tur_id.zip" and digest is None:
                digest = KNOWN_43_SHA256
                if size != 625011919:
                    raise ValueError("existing 43_tur_id.zip size changed")
            if not digest or len(digest) != 64:
                raise ValueError(f"existing Raw object lacks verified SHA-256: {key}")
            print(f"REUSE {name} {size} {digest}", flush=True)
        version = remote.get("VersionId")
        if not version:
            raise ValueError(f"Raw object lacks immutable S3 VersionId: {key}")
        entries.append({
            "document_index": item["document_index"],
            "archive_name": name,
            "source_url": item["source_url"],
            "s3_uri": f"s3://{args.bucket}/{key}",
            "version_id": version,
            "bytes": size,
            "sha256": digest,
        })
    inventory = {
        "schema_version": "task558-midv500-source-inventory/1",
        "dataset": "MIDV-500",
        "scope": "all 50 official document archives; 10 clips per document; 30 frames per clip",
        "raw_prefix": f"s3://{args.bucket}/{args.prefix.rstrip('/')}/",
        "conditions": catalog["conditions"],
        "frames_per_condition": catalog["frames_per_condition"],
        "expected_sample_count": 500,
        "archives": entries,
    }
    output = args.work_dir / "source_inventory_full_v1.json"
    output.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    inventory_key = f"{args.prefix.rstrip('/')}/source_inventory_full_v1.json"
    if head(args.bucket, inventory_key) is not None:
        raise ValueError(f"refusing to overwrite existing inventory: {inventory_key}")
    run("aws", "s3api", "put-object", "--bucket", args.bucket, "--key", inventory_key,
        "--body", str(output), "--if-none-match", "*", "--content-type", "application/json", "--output", "json")
    print(f"COMPLETE 50 archives 500 clips inventory=s3://{args.bucket}/{inventory_key}", flush=True)


if __name__ == "__main__":
    main()

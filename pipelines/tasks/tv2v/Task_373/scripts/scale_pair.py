#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import urlencode

import boto3
import requests
from boto3.s3.transfer import S3Transfer, TransferConfig
from botocore.exceptions import ClientError
from huggingface_hub import hf_hub_url

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    FINAL_PREFIX,
    RAW_PREFIX,
    TASK_ID,
    UPSTREAM_REPOSITORY,
    UPSTREAM_REVISION,
)
from src.pipeline.inventory import load_inventory, sha256_file  # noqa: E402
from src.pipeline.pipeline import generate  # noqa: E402


def _split_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"not an S3 URI: {uri}")
    bucket, _, prefix = uri[5:].partition("/")
    return bucket, prefix.rstrip("/")


def _head_or_none(client: object, bucket: str, key: str) -> dict | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _download(archive: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if destination.stat().st_size == archive["size"] and sha256_file(destination) == archive["sha256"]:
            return
        raise ValueError(f"existing source archive drift: {destination}")
    partial = destination.with_suffix(destination.suffix + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > archive["size"]:
        raise ValueError(f"oversized partial download: {partial}")
    url = hf_hub_url(
        UPSTREAM_REPOSITORY,
        archive["path"],
        repo_type="dataset",
        revision=UPSTREAM_REVISION,
    )
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(url, headers=headers, stream=True, timeout=(30, 300)) as response:
        response.raise_for_status()
        if offset and response.status_code != 206:
            raise ValueError("server did not honor resumed archive download")
        mode = "ab" if offset else "wb"
        with partial.open(mode) as handle:
            for block in response.iter_content(8 * 1024 * 1024):
                if block:
                    handle.write(block)
    if partial.stat().st_size != archive["size"] or sha256_file(partial) != archive["sha256"]:
        raise ValueError(f"downloaded archive identity mismatch: {archive['path']}")
    os.replace(partial, destination)


def _tags() -> str:
    return urlencode({"Owner": "task-owner", "Task": TASK_ID})


def _upload_raw(client: object, bucket: str, prefix: str, archive: dict, path: Path) -> dict:
    key = f"{prefix}/archives/{archive['path']}"
    existing = _head_or_none(client, bucket, key)
    if existing is not None:
        if (
            existing["ContentLength"] != archive["size"]
            or existing.get("Metadata", {}).get("sha256") != archive["sha256"]
        ):
            raise ValueError(f"Raw collision at s3://{bucket}/{key}")
        return {"key": f"archives/{archive['path']}", "version_id": existing["VersionId"]}
    S3Transfer(
        client,
        config=TransferConfig(
            multipart_threshold=64 * 1024 * 1024,
            multipart_chunksize=64 * 1024 * 1024,
            max_concurrency=8,
        ),
    ).upload_file(
        str(path),
        bucket,
        key,
        extra_args={
            "Metadata": {
                "sha256": archive["sha256"],
                "upstream-revision": UPSTREAM_REVISION,
            },
            "ServerSideEncryption": "AES256",
            "Tagging": _tags(),
        },
    )
    observed = client.head_object(Bucket=bucket, Key=key)
    if (
        observed["ContentLength"] != archive["size"]
        or observed.get("Metadata", {}).get("sha256") != archive["sha256"]
    ):
        raise ValueError(f"Raw post-upload verification failed: s3://{bucket}/{key}")
    return {"key": f"archives/{archive['path']}", "version_id": observed["VersionId"]}


def _upload_final_file(client: object, bucket: str, key: str, path: Path) -> dict:
    digest = sha256_file(path)
    size = path.stat().st_size
    existing = _head_or_none(client, bucket, key)
    if existing is not None:
        if existing["ContentLength"] != size or existing.get("Metadata", {}).get("sha256") != digest:
            raise ValueError(f"Final collision at s3://{bucket}/{key}")
        return {"key": key, "version_id": existing["VersionId"], "sha256": digest, "size": size}
    with path.open("rb") as handle:
        response = client.put_object(
            Bucket=bucket,
            Key=key,
            Body=handle,
            ContentLength=size,
            Metadata={"sha256": digest},
            ServerSideEncryption="AES256",
            Tagging=_tags(),
            IfNoneMatch="*",
        )
    observed = client.head_object(
        Bucket=bucket, Key=key, VersionId=response["VersionId"]
    )
    if observed["ContentLength"] != size or observed.get("Metadata", {}).get("sha256") != digest:
        raise ValueError(f"Final post-upload verification failed: s3://{bucket}/{key}")
    return {"key": key, "version_id": response["VersionId"], "sha256": digest, "size": size}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream one full-census pair into immutable Raw/Final S3.")
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--pair-index", type=int, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        parser.error("--pipeline-commit must be a full lowercase Git commit")
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive")

    inventory = load_inventory(args.inventory, args.inventory_sha256)
    if inventory["schema"] != "task373-source-inventory/2":
        raise ValueError("scale_pair requires the full source inventory")
    if args.pipeline_commit != os.environ.get("TASK373_COMMIT", args.pipeline_commit):
        raise ValueError("pipeline commit environment binding mismatch")
    pair = inventory["archive_pairs"][args.pair_index]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    archive_root = args.work_dir / "source"
    for camera in ("front", "fish"):
        _download(pair[camera], archive_root / pair[camera]["path"])

    client = boto3.client("s3", region_name=args.region)
    raw_bucket, raw_prefix = _split_s3_uri(RAW_PREFIX)
    final_bucket, final_prefix = _split_s3_uri(FINAL_PREFIX)
    bindings = {
        camera: _upload_raw(
            client,
            raw_bucket,
            raw_prefix,
            pair[camera],
            archive_root / pair[camera]["path"],
        )
        for camera in ("front", "fish")
    }
    bindings_path = args.work_dir / f"raw-bindings-{args.pair_index:05d}.json"
    bindings_path.write_text(
        json.dumps(
            {
                "schema": "task373-raw-bindings/1",
                "objects": {
                    pair[camera]["path"]: bindings[camera]
                    for camera in ("front", "fish")
                },
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    start = pair["ordinal_start"]
    pair_count = sum(row["sample_count"] for row in pair["trajectories"])
    selected_count = min(pair_count, args.max_samples or pair_count)
    ordinals = list(range(start, start + selected_count))
    output_root = args.work_dir / "output"
    state_path = args.work_dir / f"pair-{args.pair_index:05d}-objects.jsonl"

    def upload_sample(sample_dir: Path) -> None:
        rows = []
        for path in sorted(sample_dir.iterdir()):
            key = f"{final_prefix}/{sample_dir.name}/{path.name}"
            rows.append(_upload_final_file(client, final_bucket, key, path))
        with state_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps({"sample_id": sample_dir.name, "objects": rows}, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        shutil.rmtree(sample_dir)

    result = generate(
        args.inventory,
        args.inventory_sha256,
        archive_root,
        output_root,
        args.pipeline_commit,
        ordinals=ordinals,
        raw_bindings_path=bindings_path,
        sample_callback=upload_sample,
    )
    result.update(
        {
            "schema": "task373-scale-pair-result/1",
            "pair_index": args.pair_index,
            "environment": pair["environment"],
            "difficulty": pair["difficulty"],
            "state_sha256": sha256_file(state_path),
        }
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Materialize exact version-bound Task 37 source frames for generation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import RAW_PREFIX  # noqa: E402
from src.pipeline.pipeline import _load_inventory  # noqa: E402


BUCKET = "__OMNI_TV2V_BUCKET__"
KEY_PREFIX = RAW_PREFIX.removeprefix(f"s3://{BUCKET}/")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _error_code(error: Exception) -> str:
    response = getattr(error, "response", {})
    if not isinstance(response, dict):
        return ""
    details = response.get("Error", {})
    if not isinstance(details, dict):
        return ""
    return str(details.get("Code", ""))


def _parse_indices(value: str) -> list[int]:
    try:
        indices = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("indices must be comma-separated integers") from error
    if not indices or indices != sorted(set(indices)) or indices[0] < 0:
        raise argparse.ArgumentTypeError(
            "indices must be non-empty, non-negative, strictly increasing, and unique"
        )
    return indices


def _selected_records(
    inventory: dict[str, Any], *, num_samples: int | None, indices: list[int] | None
) -> tuple[list[int], dict[str, dict[str, Any]]]:
    sources = inventory["sources"]
    if (num_samples is None) == (indices is None):
        raise ValueError("select exactly one of --num-samples or --indices")
    if num_samples is not None:
        if not 1 <= num_samples <= len(sources):
            raise ValueError("--num-samples is outside the frozen cohort")
        selected_indices = list(range(num_samples))
    else:
        assert indices is not None
        if indices[-1] >= len(sources):
            raise ValueError("--indices includes an out-of-range full-cohort index")
        selected_indices = indices

    records: dict[str, dict[str, Any]] = {}
    for index in selected_indices:
        source = sources[index]
        if source["index"] != index:
            raise ValueError("frozen inventory index-to-source mapping drifted")
        for frame in source["input_frames"] + source["target_frames"]:
            relative_key = frame["relative_key"]
            prior = records.setdefault(relative_key, frame)
            if prior["bytes"] != frame["bytes"] or prior["sha256"] != frame["sha256"]:
                raise ValueError(f"conflicting frame identity for {relative_key}")
    return selected_indices, records


def _get_exact_object(client: Any, *, key: str, version_id: str) -> Any:
    try:
        response = client.get_object(Bucket=BUCKET, Key=key, VersionId=version_id)
    except Exception as error:
        if _error_code(error) not in {"AccessDenied", "403"}:
            raise
        response = client.get_object(Bucket=BUCKET, Key=key)
    if response.get("VersionId") != version_id:
        response["Body"].close()
        raise ValueError(
            f"current S3 version differs for s3://{BUCKET}/{key}: "
            f"expected {version_id}, got {response.get('VersionId')}"
        )
    return response


def _materialize_one(
    client: Any,
    *,
    raw_root: Path,
    record: dict[str, Any],
    resume: bool,
) -> tuple[str, int]:
    relative_key = record["relative_key"]
    destination = raw_root / relative_key
    if destination.exists():
        if not destination.is_file():
            raise ValueError(f"Raw destination is not a file: {destination}")
        if not resume:
            raise FileExistsError(f"refusing to overwrite {destination}")
        if (
            destination.stat().st_size != record["bytes"]
            or _sha256(destination) != record["sha256"]
        ):
            raise ValueError(f"existing Raw frame identity mismatch: {relative_key}")
        return "skipped", record["bytes"]

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.tmp-{os.getpid()}-{threading.get_ident()}"
    )
    if temporary.exists():
        raise FileExistsError(f"temporary Raw collision: {temporary}")
    key = KEY_PREFIX + relative_key
    response = _get_exact_object(client, key=key, version_id=record["version_id"])
    digest = hashlib.sha256()
    size = 0
    body = response["Body"]
    try:
        with temporary.open("xb") as stream:
            for block in iter(lambda: body.read(8 * 1024 * 1024), b""):
                stream.write(block)
                digest.update(block)
                size += len(block)
        if size != record["bytes"] or digest.hexdigest() != record["sha256"]:
            raise ValueError(f"downloaded Raw frame identity mismatch: {relative_key}")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        body.close()
    return "downloaded", size


def main() -> int:
    import boto3

    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--indices", type=_parse_indices)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")

    inventory = _load_inventory(args.inventory)
    indices, records = _selected_records(
        inventory,
        num_samples=args.num_samples,
        indices=args.indices,
    )
    client = boto3.client("s3")

    def materialize(relative_key: str) -> tuple[str, int]:
        return _materialize_one(
            client,
            raw_root=args.raw_root,
            record=records[relative_key],
            resume=args.resume,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(materialize, sorted(records)))
    downloaded = sum(status == "downloaded" for status, _ in results)
    skipped = sum(status == "skipped" for status, _ in results)
    print(
        json.dumps(
            {
                "schema": "task37-raw-materialization/1",
                "status": "PASS",
                "indices": indices,
                "objects": len(records),
                "bytes": sum(size for _, size in results),
                "downloaded": downloaded,
                "skipped": skipped,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

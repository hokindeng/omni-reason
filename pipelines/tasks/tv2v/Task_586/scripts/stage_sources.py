#!/usr/bin/env python3
"""Stage exact version-bound selected continuous videos from Raw."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import boto3


def canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(payload: dict[str, Any]) -> None:
    if payload.get("schema_version") != "task586-selected-source-manifest/1":
        raise ValueError("unsupported selected-source manifest")
    claimed = str(payload.get("manifest_content_sha256", ""))
    unsigned = dict(payload)
    unsigned.pop("manifest_content_sha256", None)
    if hashlib.sha256(canonical_json(unsigned)).hexdigest() != claimed:
        raise ValueError("selected-source manifest content digest mismatch")


def stage_source(s3, row: dict[str, Any], staging_root: Path) -> Path:
    output = staging_root / "sources" / str(row["split"]) / f"{row['video_id']}.mp4"
    digest = str(row["sha256"])
    if output.is_file():
        if output.stat().st_size != int(row["size"]) or sha256_file(output) != digest:
            raise RuntimeError(f"staged source conflict: {output}")
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        s3.download_file(
            "__OMNI_TV2V_BUCKET__",
            str(row["s3_key"]),
            str(temporary),
            ExtraArgs={"VersionId": str(row["version_id"])},
        )
        if temporary.stat().st_size != int(row["size"]) or sha256_file(temporary) != digest:
            raise RuntimeError("downloaded Raw source failed size/SHA-256 validation")
        os.rename(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--selected-source-manifest", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory_bytes = args.candidate_inventory.read_bytes()
    selection_bytes = args.selection_manifest.read_bytes()
    inventory = json.loads(inventory_bytes)
    selection = json.loads(selection_bytes)
    manifest = json.loads(args.selected_source_manifest.read_bytes())
    verify_manifest(manifest)
    inventory_sha = hashlib.sha256(inventory_bytes).hexdigest()
    selection_sha = hashlib.sha256(selection_bytes).hexdigest()
    if selection["candidate_inventory_sha256"] != inventory_sha:
        raise ValueError("selection does not bind candidate inventory")
    if (
        manifest["candidate_inventory_sha256"] != inventory_sha
        or manifest["selection_manifest_sha256"] != selection_sha
    ):
        raise ValueError("selected-source manifest binding mismatch")
    selected_indexes = [int(row["index"]) for row in selection["selections"]]
    candidates = {int(row["index"]): row for row in inventory["candidates"]}
    raw_sources = {
        (str(row["split"]), str(row["video_id"])): row for row in manifest["sources"]
    }
    s3 = boto3.client("s3", region_name="us-east-2")
    records = []
    for index in selected_indexes:
        candidate = candidates[index]
        key = (str(candidate["split"]), str(candidate["video_id"]))
        row = raw_sources.get(key)
        if row is None or int(row["index"]) != index:
            raise ValueError(f"Raw selected source missing or mismatched: {key}")
        source = stage_source(s3, row, args.staging_root)
        records.append({**row, "local_path": str(source.resolve())})
    payload = {
        "schema_version": "task586-source-inventory/1",
        "task_id": "Task_586",
        "candidate_inventory_sha256": inventory_sha,
        "selection_manifest_sha256": selection_sha,
        "selected_source_manifest_sha256": hashlib.sha256(
            args.selected_source_manifest.read_bytes()
        ).hexdigest(),
        "source_count": len(records),
        "sources": records,
    }
    payload["source_inventory_content_sha256"] = hashlib.sha256(
        canonical_json(payload)
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_json(payload))
    print(json.dumps({"status": "PASS", "source_count": len(records)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

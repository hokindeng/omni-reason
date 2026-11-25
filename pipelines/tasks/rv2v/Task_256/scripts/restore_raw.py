#!/usr/bin/env python3
"""Restore selected Task 256 assets from exact versioned Raw identities."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.catalog import load_inventory  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.storage import S3Identity, S3Store, sha256_file  # noqa: E402

S3_CLIENT_CONFIG = Config(
    connect_timeout=10,
    read_timeout=60,
    retries={"max_attempts": 20, "mode": "adaptive"},
    tcp_keepalive=True,
)


def identity(value: dict[str, Any]) -> S3Identity:
    digest = str(value["sha256"])
    return S3Identity(
        uri=str(value["uri"]),
        version_id=str(value["version_id"]),
        bytes=int(value["bytes"]),
        sha256=digest,
        etag=str(value.get("etag") or ""),
        checksum_sha256_base64=str(
            value.get("checksum_sha256_base64")
            or base64.b64encode(bytes.fromhex(digest)).decode("ascii")
        ),
    )


def restore(store: S3Store, value: dict[str, Any], destination: Path) -> None:
    expected = identity(value)
    if (
        destination.is_file()
        and destination.stat().st_size == expected.bytes
        and sha256_file(destination) == expected.sha256
    ):
        return
    store.download_version(identity=expected, destination=destination)


def selected_rows(
    inventory: dict[str, Any], candidate_indices: set[int]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    remaining = set(candidate_indices)
    for row in inventory["scenes"]:
        start = int(row["candidate_start_index"])
        scene_indices = set(range(start, start + int(row["candidate_count"])))
        if remaining & scene_indices:
            rows.append(row)
            remaining -= scene_indices
    if remaining:
        raise ValueError(f"candidate indices outside inventory: {sorted(remaining)}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--candidate-index", action="append", type=int, required=True)
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--av2-root", type=Path, required=True)
    parser.add_argument("--archive-cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inventory = load_inventory(args.inventory, require_complete=True)
    rows = selected_rows(inventory, set(args.candidate_index))
    if any("raw_identity" not in row for row in rows):
        raise ValueError("selected scene lacks versioned Raw identity")
    store = S3Store(
        boto3.client("s3", region_name="us-east-2", config=S3_CLIENT_CONFIG)
    )

    archive_record = rows[0]["raw_identity"]["annotation_archive"]
    if any(
        row["raw_identity"]["annotation_archive"] != archive_record for row in rows
    ):
        raise ValueError("selected scenes disagree on annotation archive identity")
    restore(store, archive_record, args.archive_cache)
    args.annotation_root.mkdir(parents=True, exist_ok=True)
    members = [f"{row['split']}/{row['segment_id']}/info" for row in rows]
    subprocess.run(
        ["tar", "-xf", str(args.archive_cache), "-C", str(args.annotation_root), *members],
        check=True,
    )

    restored_objects = 1
    restored_bytes = int(archive_record["bytes"])
    scene_reports = []
    for row in rows:
        raw = row["raw_identity"]
        manifest_record = raw["camera_manifest"]
        log_root = args.av2_root / row["split"] / row["av2_log_id"]
        manifest_path = log_root / "task256_scene_manifest.json"
        restore(store, manifest_record, manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("split") != row["split"]
            or manifest.get("openlane_segment_id") != row["segment_id"]
            or manifest.get("av2_log_id") != row["av2_log_id"]
        ):
            raise ValueError("scene manifest identity drift")
        records = [item["raw"] for item in manifest["camera"]]
        records.extend(item["raw"] for item in manifest["auxiliary"].values())
        for record in records:
            marker = (
                f"Argoverse2/sensor/{row['split']}/{row['av2_log_id']}/"
            )
            uri = str(record["uri"])
            if marker not in uri:
                raise ValueError("scene Raw URI is outside its frozen log root")
            relative = uri.split(marker, 1)[1]
            restore(store, record, log_root / relative)
        restored_objects += 1 + len(records)
        restored_bytes += int(manifest_record["bytes"]) + sum(
            int(record["bytes"]) for record in records
        )
        scene_reports.append(
            {
                "split": row["split"],
                "segment_id": row["segment_id"],
                "av2_log_id": row["av2_log_id"],
                "camera_count": len(manifest["camera"]),
                "auxiliary_count": len(manifest["auxiliary"]),
                "manifest_version_id": manifest_record["version_id"],
            }
        )
    report = {
        "schema": "rv2v-task256-raw-restore/1",
        "raw_prefix": DEFAULT_CONFIG.raw_s3_prefix,
        "candidate_indices": sorted(set(args.candidate_index)),
        "scene_count": len(rows),
        "restored_object_count_including_shared_archive": restored_objects,
        "restored_bytes_including_shared_archive": restored_bytes,
        "scenes": scene_reports,
        "all_version_locked_and_sha256_verified": True,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

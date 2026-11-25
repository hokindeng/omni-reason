#!/usr/bin/env python3
"""Stage selected official AV2 assets into Task 256 versioned Raw without overwrite."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from botocore import UNSIGNED
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.catalog import (  # noqa: E402
    annotation_paths,
    timestamp_from_annotation_path,
)
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.storage import S3Store  # noqa: E402

PUBLIC_BUCKET = "argoverse"
PUBLIC_PREFIX = "datasets/av2/sensor"


def _download_public(
    client: object,
    *,
    key: str,
    destination: Path,
    expected_bytes: int,
) -> tuple[str, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == expected_bytes:
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        return digest, expected_bytes
    temporary = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    count = 0
    response = client.get_object(Bucket=PUBLIC_BUCKET, Key=key)  # type: ignore[attr-defined]
    with temporary.open("wb") as handle:
        while chunk := response["Body"].read(1024 * 1024):
            handle.write(chunk)
            digest.update(chunk)
            count += len(chunk)
    if count != expected_bytes:
        raise ValueError(f"public AV2 byte count mismatch for {key}")
    os.replace(temporary, destination)
    return digest.hexdigest(), count


def _public_objects(client: object, prefix: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    continuation: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": PUBLIC_BUCKET, "Prefix": prefix}
        if continuation:
            kwargs["ContinuationToken"] = continuation
        response = client.list_objects_v2(**kwargs)  # type: ignore[attr-defined]
        result.extend(response.get("Contents", []))
        if not response.get("IsTruncated"):
            return result
        continuation = response["NextContinuationToken"]


def stage_scene(
    *,
    annotation_root: Path,
    local_av2_root: Path,
    split: str,
    segment_id: str,
    public_client: object,
    raw_store: S3Store,
) -> dict[str, Any]:
    config = DEFAULT_CONFIG
    paths = annotation_paths(annotation_root, split, segment_id)
    first = json.loads(paths[0].read_text(encoding="utf-8"))
    log_id = str(first["meta_data"]["source_id"])
    first_ts = timestamp_from_annotation_path(paths[0])
    last_ts = timestamp_from_annotation_path(paths[-1])
    upstream_root = f"{PUBLIC_PREFIX}/{split}/{log_id}/"
    local_log_root = local_av2_root / split / log_id
    raw_root = f"{config.raw_s3_prefix}Argoverse2/sensor/{split}/{log_id}/"
    camera_prefix = f"{upstream_root}sensors/cameras/{config.camera_name}/"
    camera_objects = sorted(
        (
            item
            for item in _public_objects(public_client, camera_prefix)
            if item["Key"].endswith(".jpg") and first_ts <= int(Path(item["Key"]).stem) <= last_ts
        ),
        key=lambda item: int(Path(item["Key"]).stem),
    )
    selected = camera_objects[
        config.frame_decimation_phase :: config.frame_decimation_step
    ]
    if len(selected) < 2:
        raise ValueError(f"no bounded 10 FPS camera sequence for {split}/{segment_id}")
    def stage_camera(item: dict[str, Any]) -> dict[str, Any]:
        relative = str(item["Key"])[len(upstream_root) :]
        local_path = local_log_root / relative
        digest, count = _download_public(
            public_client,
            key=str(item["Key"]),
            destination=local_path,
            expected_bytes=int(item["Size"]),
        )
        identity = raw_store.put_file_no_overwrite(
            local_path,
            uri=raw_root + relative,
            content_type="image/jpeg",
            extra_metadata={"upstream-bucket": PUBLIC_BUCKET, "upstream-key": str(item["Key"])},
        )
        return {
            "timestamp_ns": int(local_path.stem),
            "upstream": {
                "bucket": PUBLIC_BUCKET,
                "key": str(item["Key"]),
                "etag": str(item.get("ETag", "")).strip('"'),
                "bytes": count,
                "sha256": digest,
            },
            "raw": identity.manifest_dict(),
        }

    staged_camera: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(stage_camera, item) for item in selected]
        for completed, future in enumerate(as_completed(futures), start=1):
            staged_camera.append(future.result())
            if completed % 20 == 0 or completed == len(futures):
                print(
                    f"{split}:{segment_id} camera {completed}/{len(futures)}",
                    flush=True,
                )
    staged_camera.sort(key=lambda row: int(row["timestamp_ns"]))
    auxiliary: dict[str, dict[str, object]] = {}
    for relative in (
        "city_SE3_egovehicle.feather",
        "calibration/egovehicle_SE3_sensor.feather",
        "calibration/intrinsics.feather",
    ):
        key = upstream_root + relative
        head = public_client.head_object(Bucket=PUBLIC_BUCKET, Key=key)  # type: ignore[attr-defined]
        local_path = local_log_root / relative
        digest, count = _download_public(
            public_client,
            key=key,
            destination=local_path,
            expected_bytes=int(head["ContentLength"]),
        )
        identity = raw_store.put_file_no_overwrite(
            local_path,
            uri=raw_root + relative,
            content_type="application/vnd.apache.arrow.file",
            extra_metadata={"upstream-bucket": PUBLIC_BUCKET, "upstream-key": key},
        )
        auxiliary[relative] = {
            "upstream": {
                "bucket": PUBLIC_BUCKET,
                "key": key,
                "etag": str(head.get("ETag", "")).strip('"'),
                "bytes": count,
                "sha256": digest,
            },
            "raw": identity.manifest_dict(),
        }
    manifest = {
        "schema": "task256-av2-scene-raw-manifest/1",
        "split": split,
        "openlane_segment_id": segment_id,
        "av2_log_id": log_id,
        "frame_selection": {
            "source_camera_fps": config.source_camera_fps,
            "output_fps": config.output_fps,
            "first_annotation_timestamp_ns": first_ts,
            "last_annotation_timestamp_ns": last_ts,
            "bounded_source_frame_count": len(camera_objects),
            "decimation_step": config.frame_decimation_step,
            "decimation_phase": config.frame_decimation_phase,
            "selected_frame_count": len(selected),
        },
        "camera": staged_camera,
        "auxiliary": auxiliary,
    }
    payload = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    manifest_identity = raw_store.put_bytes_no_overwrite(
        payload,
        uri=raw_root + "task256_scene_manifest.json",
        content_type="application/json",
        temporary_directory=local_av2_root,
        extra_metadata={"openlane-segment-id": segment_id, "av2-log-id": log_id},
    )
    return {
        "split": split,
        "segment_id": segment_id,
        "av2_log_id": log_id,
        "annotation_archive": {
            "uri": (
                f"{config.raw_s3_prefix}OpenLane-V2/subset_A/v2.0/"
                f"{config.annotation_archive_name}"
            ),
            "version_id": config.annotation_archive_raw_version_id,
            "bytes": config.annotation_archive_bytes,
            "sha256": config.annotation_archive_sha256,
            "etag": config.annotation_archive_raw_etag,
        },
        "scene_manifest": manifest_identity.manifest_dict(),
        "pose": auxiliary["city_SE3_egovehicle.feather"]["raw"],
        "calibration": {
            "manifest_identity": manifest_identity.manifest_dict(),
            "assets": {
                key: value["raw"] for key, value in auxiliary.items() if key.startswith("calibration/")
            },
        },
        "camera_manifest": manifest_identity.manifest_dict(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--local-av2-root", type=Path, required=True)
    parser.add_argument("--scene", action="append", required=True, help="split:segment_id")
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    public = boto3.client(
        "s3",
        config=Config(
            signature_version=UNSIGNED,
            max_pool_connections=16,
            connect_timeout=20,
            read_timeout=60,
            retries={"max_attempts": 6, "mode": "adaptive"},
        ),
    )
    raw = S3Store(boto3.client("s3", region_name="us-east-2"))
    rows = []
    for value in args.scene:
        split, separator, segment_id = value.partition(":")
        if not separator or split not in {"train", "val"}:
            raise ValueError(f"scene must be train:ID or val:ID: {value}")
        rows.append(
            stage_scene(
                annotation_root=args.annotation_root,
                local_av2_root=args.local_av2_root,
                split=split,
                segment_id=segment_id,
                public_client=public,
                raw_store=raw,
            )
        )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps({"schema": "task256-stage-raw-report/1", "scenes": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"report": str(args.report), "scene_count": len(rows)}))


if __name__ == "__main__":
    main()

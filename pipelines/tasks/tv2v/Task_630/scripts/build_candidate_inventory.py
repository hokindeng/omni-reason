#!/usr/bin/env python3
"""Read-only enumeration of AV2 50-frame windows with real LiDAR sweeps."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import io
import json
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config
import pyarrow.feather as feather

BUCKET = "argoverse"
PREFIX = "datasets/av2/sensor/"
WINDOW_FRAMES = 50


def public_client(max_connections: int):
    return boto3.client(
        "s3",
        config=Config(
            signature_version=UNSIGNED,
            max_pool_connections=max_connections,
            retries={"max_attempts": 10, "mode": "adaptive"},
        ),
    )


def list_logs(client, split: str) -> list[str]:
    prefix = PREFIX + split + "/"
    result = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix, Delimiter="/"):
        result.extend(item["Prefix"][len(prefix):].strip("/") for item in page.get("CommonPrefixes", []))
    return sorted(result)


def read_timestamps(client, key: str) -> list[int]:
    body = client.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    table = feather.read_table(io.BytesIO(body), columns=["timestamp_ns"])
    return sorted(set(int(value) for value in table.column("timestamp_ns").to_pylist()))


def listed_timestamps(client, prefix: str, suffix: str) -> list[int]:
    timestamps = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        for item in page.get("Contents", []):
            name = item["Key"].rsplit("/", 1)[-1]
            if name.endswith(suffix):
                timestamps.append(int(name[: -len(suffix)]))
    return sorted(set(timestamps))


def nearest(values: list[int], target: int) -> int:
    index = bisect_left(values, target)
    return min(values[max(0, index - 1):index + 1], key=lambda value: (abs(value - target), value))


def audit_log(client, split: str, log: str, cache: Path) -> dict:
    path = cache / f"{split}-{log}.json"
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("schema") == "task630-av2-lidar-log-audit/1":
            return result
    prefix = f"{PREFIX}{split}/{log}/"
    image_timestamps: defaultdict[str, list[int]] = defaultdict(list)
    image_count = 0
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix + "sensors/cameras/"):
        for item in page.get("Contents", []):
            relative = item["Key"][len(prefix):].split("/")
            if (
                len(relative) == 4
                and relative[:2] == ["sensors", "cameras"]
                and relative[2].startswith("ring_")
                and relative[3].endswith(".jpg")
            ):
                image_timestamps[relative[2]].append(int(relative[3][:-4]))
                image_count += 1
    lidar_timestamps = listed_timestamps(client, prefix + "sensors/lidar/", ".feather")
    poses = set(read_timestamps(client, prefix + "city_SE3_egovehicle.feather"))
    windows = []
    paired_count = 0
    missing_pose = 0
    for camera, timestamps in sorted(image_timestamps.items()):
        matched = {}
        for image_timestamp in sorted(timestamps):
            lidar_timestamp = nearest(lidar_timestamps, image_timestamp)
            if abs(image_timestamp - lidar_timestamp) > 50_000_000:
                continue
            if image_timestamp not in poses or lidar_timestamp not in poses:
                missing_pose += 1
                continue
            if (
                lidar_timestamp not in matched
                or abs(image_timestamp - lidar_timestamp) < abs(matched[lidar_timestamp] - lidar_timestamp)
            ):
                matched[lidar_timestamp] = image_timestamp
        ordered = sorted(matched)
        paired_count += len(ordered)
        runs: list[list[int]] = []
        current: list[int] = []
        for timestamp in ordered:
            if current and timestamp - current[-1] > 150_000_000:
                runs.append(current)
                current = []
            current.append(timestamp)
        if current:
            runs.append(current)
        for run in runs:
            for start in range(0, len(run) - WINDOW_FRAMES + 1, WINDOW_FRAMES):
                selected = run[start:start + WINDOW_FRAMES]
                windows.append(
                    {
                        "camera": camera,
                        "frames": [[matched[timestamp], timestamp] for timestamp in selected],
                    }
                )
    result = {
        "schema": "task630-av2-lidar-log-audit/1",
        "split": split,
        "log": log,
        "window_frames": WINDOW_FRAMES,
        "image_count": image_count,
        "lidar_count": len(lidar_timestamps),
        "paired_timestamp_count": paired_count,
        "missing_pose_image_count": missing_pose,
        "candidate_count": len(windows),
        "windows": windows,
    }
    path.write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "logs"
    cache.mkdir(exist_ok=True)
    client = public_client(args.workers)
    selected = [(split, log) for split in ("train", "val") for log in list_logs(client, split)]
    print(json.dumps({"stage": "listed", "log_count": len(selected)}), flush=True)
    completed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(audit_log, client, split, log, cache): (split, log) for split, log in selected}
        for future in as_completed(futures):
            completed.append(future.result())
            if len(completed) % 50 == 0:
                print(json.dumps({"stage": "progress", "logs": len(completed), "candidates": sum(item["candidate_count"] for item in completed)}), flush=True)
    completed.sort(key=lambda item: (item["split"] != "train", item["log"]))
    inventory = {
        "schema": "task630-av2-lidar-5s-candidate-inventory/1",
        "source_prefix": f"s3://{BUCKET}/{PREFIX}",
        "window_frames": WINDOW_FRAMES,
        "fps": 10,
        "candidate_count": sum(item["candidate_count"] for item in completed),
        "logs": [{"split": item["split"], "log": item["log"], "windows": item["windows"]} for item in completed],
    }
    inventory_path = args.output / "task630_candidate_inventory.json.gz"
    with inventory_path.open("wb") as destination:
        with gzip.GzipFile(filename="", mode="wb", fileobj=destination, compresslevel=9, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8") as stream:
                json.dump(inventory, stream, separators=(",", ":"))
    summary = {
        "schema": "task630-av2-lidar-5s-candidate-audit/1",
        "source_prefix": inventory["source_prefix"],
        "window_frames": WINDOW_FRAMES,
        "log_count": len(completed),
        "candidate_count": inventory["candidate_count"],
        "image_count": sum(item["image_count"] for item in completed),
        "lidar_count": sum(item["lidar_count"] for item in completed),
        "missing_pose_image_count": sum(item["missing_pose_image_count"] for item in completed),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "inventory": str(inventory_path)}), flush=True)


if __name__ == "__main__":
    main()

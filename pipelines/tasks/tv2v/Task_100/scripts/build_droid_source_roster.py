#!/usr/bin/env python3
"""Build the frozen, read-only DROID source roster used by Task 100."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import boto3
import h5py
import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

import sys

sys.path.insert(0, str(ROOT))

from src.pipeline import config
from src.pipeline.generate import discover_droid_candidates


class IneligibleEpisode(ValueError):
    """An exact episode does not satisfy the frozen Task 100 source contract."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def object_head(client, key: str) -> dict:
    value = client.head_object(
        Bucket="__OMNI_TV2V_BUCKET__",
        Key=key,
        ChecksumMode="ENABLED",
    )
    return {
        "bucket": "__OMNI_TV2V_BUCKET__",
        "key": key,
        "version_id": value["VersionId"],
        "bytes": value["ContentLength"],
        "etag": value["ETag"].strip('"'),
        "checksum_crc64nvme": value["ChecksumCRC64NVME"],
    }


def download_exact(client, value: dict, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            dir=destination.parent,
            delete=False,
        ) as handle:
            staged = Path(handle.name)
        try:
            client.download_file(
                value["bucket"],
                value["key"],
                str(staged),
                ExtraArgs={"VersionId": value["version_id"]},
            )
            if staged.stat().st_size != value["bytes"]:
                raise ValueError(f"short S3 read for {value['key']}")
            staged.replace(destination)
        finally:
            staged.unlink(missing_ok=True)
    if destination.stat().st_size != value["bytes"]:
        raise ValueError(f"cached byte count differs for {value['key']}")
    result = dict(value)
    result["sha256"] = file_sha256(destination)
    return result


def source_spec(item: dict) -> config.DroidSourceSpec:
    def convert(value: dict) -> config.S3ObjectSpec:
        return config.S3ObjectSpec(**value)

    return config.DroidSourceSpec(
        source_id=item["source_id"],
        lab=item["lab"],
        manifest_index=item["manifest_index"],
        episode=item["episode"],
        camera_serial=item["camera_serial"],
        video_frame_count=item["video_frame_count"],
        video_width=item["video_width"],
        video_height=item["video_height"],
        h5=convert(item["h5"]),
        video=convert(item["video"]),
    )


def inspect_video(path: Path) -> tuple[int, np.ndarray]:
    """Read stable media facts, retrying transient local ffmpeg startup only."""
    last_error = None
    for _ in range(3):
        reader = None
        try:
            reader = imageio.get_reader(path)
            return int(reader.count_frames()), np.asarray(reader.get_data(0))
        except (OSError, RuntimeError, ValueError) as error:
            last_error = error
        finally:
            if reader is not None:
                reader.close()
    raise RuntimeError(f"stable media inspection failed for {path}") from last_error


def inspect_episode(client, manifest_index: int, entry: dict, cache_root: Path) -> dict:
    marker = "robotics/droid_raw/1.0.1/"
    episode = entry["episode"]
    if not episode.startswith(marker) or not episode.endswith("/"):
        raise ValueError(f"unexpected DROID episode path: {episode}")
    relative = episode.removeprefix(marker)
    lab = relative.split("/", 1)[0]
    prefix = config.DROID_RAW_PREFIX + relative
    response = client.list_objects_v2(Bucket="__OMNI_TV2V_BUCKET__", Prefix=prefix)
    keys = sorted(item["Key"] for item in response.get("Contents", []))
    h5_keys = [key for key in keys if key.endswith("/trajectory.h5")]
    if len(h5_keys) != 1:
        raise IneligibleEpisode(f"{episode} must contain exactly one trajectory.h5")
    cache_dir = cache_root / lab / f"{manifest_index:05d}"
    h5_value = download_exact(
        client,
        object_head(client, h5_keys[0]),
        cache_dir / "trajectory.h5",
    )
    with h5py.File(cache_dir / "trajectory.h5", "r") as archive:
        camera_types = archive["observation/camera_type"]
        serials = [
            serial
            for serial in sorted(camera_types.keys())
            if np.asarray(camera_types[serial][:]).size
            and np.all(np.asarray(camera_types[serial][:]) == 0)
        ]
    if len(serials) != 1:
        raise IneligibleEpisode(f"{episode} must contain exactly one hand camera")
    serial = serials[0]
    video_key = prefix + f"recordings/MP4/{serial}.mp4"
    if video_key not in keys:
        raise IneligibleEpisode(f"{episode} does not contain the hand-camera MP4")
    video_value = download_exact(
        client,
        object_head(client, video_key),
        cache_dir / f"{serial}.mp4",
    )
    video_frame_count, first_frame = inspect_video(cache_dir / f"{serial}.mp4")
    if first_frame.ndim != 3 or first_frame.shape[2] != 3:
        raise IneligibleEpisode(f"{episode} hand-camera MP4 is not RGB video")
    video_height, video_width = (int(value) for value in first_frame.shape[:2])
    item = {
        "source_id": f"droid_{lab.lower()}_{manifest_index:05d}",
        "lab": lab,
        "manifest_index": manifest_index,
        "episode": episode,
        "camera_serial": serial,
        "video_frame_count": video_frame_count,
        "video_width": video_width,
        "video_height": video_height,
        "h5": h5_value,
        "video": video_value,
    }
    try:
        candidates, audit = discover_droid_candidates(
            cache_dir / "trajectory.h5",
            source_spec(item),
        )
    except ValueError as error:
        raise IneligibleEpisode(str(error)) from error
    if len(candidates) != 1:
        raise IneligibleEpisode(f"{episode} has no eligible fixed-scale motion window")
    item["candidate_audit"] = audit
    item["current_task"] = None
    with h5py.File(cache_dir / "trajectory.h5", "r") as archive:
        current_task = archive.attrs.get("current_task")
        if isinstance(current_task, bytes):
            current_task = current_task.decode("utf-8")
        if current_task is not None:
            item["current_task"] = str(current_task)
    return item


def anchor_positions(length: int, count: int) -> list[int]:
    if count < 2:
        return [0]
    return [int(index * (length - 1) / (count - 1)) for index in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    client = boto3.client("s3", region_name="us-east-2")
    manifest_head = object_head(client, config.DROID_MANIFEST_KEY)
    manifest_path = args.cache_root / "_subset_manifest.json"
    manifest_object = download_exact(client, manifest_head, manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries_by_lab = defaultdict(list)
    for index, entry in enumerate(manifest["manifest"]):
        lab = entry["episode"].split("/")[3]
        entries_by_lab[lab].append((index, entry))

    selected = []
    rejected = []
    used_indices = set()
    for lab in config.DROID_LABS:
        entries = entries_by_lab[lab]
        for anchor in anchor_positions(len(entries), config.DROID_SOURCES_PER_LAB):
            accepted = None
            for delta in range(len(entries)):
                position = (anchor + delta) % len(entries)
                manifest_index, entry = entries[position]
                if manifest_index in used_indices:
                    continue
                try:
                    accepted = inspect_episode(
                        client,
                        manifest_index,
                        entry,
                        args.cache_root,
                    )
                except IneligibleEpisode as error:
                    rejected.append(
                        {
                            "lab": lab,
                            "anchor": anchor,
                            "manifest_index": manifest_index,
                            "episode": entry["episode"],
                            "reason": str(error),
                        }
                    )
                    continue
                used_indices.add(manifest_index)
                selected.append(accepted)
                break
            if accepted is None:
                raise ValueError(f"could not find an eligible DROID source for {lab}")

    selected.sort(key=lambda item: item["manifest_index"])
    objects = [manifest_object]
    for item in selected:
        objects.extend((item["h5"], item["video"]))
    inventory_projection = [
        {
            "uri": f"s3://{item['bucket']}/{item['key']}",
            "version_id": item["version_id"],
            "bytes": item["bytes"],
            "sha256": item["sha256"],
        }
        for item in objects
    ]
    inventory_digest = hashlib.sha256(
        json.dumps(
            inventory_projection,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    record = {
        "schema_version": "tv2v-task100-droid-source-roster/3",
        "dataset": "DROID",
        "release": "1.0.1",
        "selection": {
            "method": "ten deterministic quantile anchors per lab; scan forward to the first eligible metric wrist-camera window",
            "labs": list(config.DROID_LABS),
            "sources_per_lab": config.DROID_SOURCES_PER_LAB,
            "episode_manifest_count": len(manifest["manifest"]),
            "manifest_declared_episode_count": manifest["episodes"],
        },
        "manifest_object": manifest_object,
        "source_count": len(selected),
        "paired_object_count": len(selected) * 2,
        "source_inventory_object_count": len(objects),
        "source_inventory_bytes": sum(item["bytes"] for item in objects),
        "source_inventory_sha256": inventory_digest,
        "rejected_anchor_candidates": rejected,
        "sources": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({
        "status": "PASS",
        "output": str(args.output),
        "source_count": len(selected),
        "labs": len(config.DROID_LABS),
        "rejected_anchor_candidates": len(rejected),
        "source_inventory_sha256": inventory_digest,
    }, indent=2))


if __name__ == "__main__":
    main()

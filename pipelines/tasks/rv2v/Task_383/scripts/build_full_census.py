#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import bisect
import concurrent.futures
import hashlib
import json
import os
import sys
import tempfile
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOSITORY))

from src.pipeline.config import CAMERA_KEY, FULL_CURRENT_TASK_TO_FAMILY  # noqa: E402
from src.pipeline.full_design import (  # noqa: E402
    FULL_CENSUS_SCHEMA,
    build_full_samples,
    canonical_json_sha256,
    choose_reference_annotation_index,
    scene_split,
    validate_full_census,
    validate_full_source_lock,
)


RAW_METADATA_ROOT = "robotics/droid_raw/1.0.1/"
GCS_OBJECT_API = "https://storage.googleapis.com/storage/v1/b/gresearch/o/"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_download(url: str, destination: Path, expected_sha256: str) -> None:
    if destination.is_file() and sha256_file(destination) == expected_sha256:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as output:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            output.write(chunk)
    if sha256_file(temporary) != expected_sha256:
        raise ValueError(f"downloaded official file digest mismatch: {destination.name}")
    os.replace(temporary, destination)


def official_files(source_lock: dict[str, Any], cache_root: Path) -> tuple[Path, Path]:
    files = {item["path"]: item for item in source_lock["official_annotation_repository"]["files"]}
    for name, item in files.items():
        atomic_download(item["url"], cache_root / "official" / name, item["sha256"])
    return (
        cache_root / "official" / "droid_language_annotations.json",
        cache_root / "official" / "episode_id_to_path.json",
    )


def metadata_object_name(episode_id: str, relative_path: str) -> str:
    return f"{RAW_METADATA_ROOT}{relative_path}/metadata_{episode_id}.json"


def fetch_metadata_record(episode_id: str, relative_path: str, destination: Path) -> dict[str, Any]:
    if destination.is_file():
        value = json.loads(destination.read_text(encoding="utf-8"))
        if value.get("episode_id") == episode_id and value.get("relative_path") == relative_path:
            return value
    object_name = metadata_object_name(episode_id, relative_path)
    url = GCS_OBJECT_API + urllib.parse.quote(object_name, safe="") + "?alt=media"
    request = urllib.request.Request(url, headers={"User-Agent": "rv2v-task383-full-census/1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
        metadata = json.loads(payload)
        hashes = response.headers.get("x-goog-hash", "")
        generation = response.headers.get("x-goog-generation", "")
    md5_base64 = ""
    for item in hashes.split(","):
        item = item.strip()
        if item.startswith("md5="):
            md5_base64 = item[4:]
    if metadata.get("uuid") != episode_id or metadata.get("success") is not True:
        raise ValueError(f"raw metadata identity/success drift: {episode_id}")
    if not metadata.get("current_task") or not isinstance(metadata.get("scene_id"), int):
        raise ValueError(f"raw metadata lacks task family or scene: {episode_id}")
    value = {
        "episode_id": episode_id,
        "relative_path": relative_path,
        "source_object": {
            "name": object_name,
            "generation": generation,
            "bytes": len(payload),
            "md5_hex": base64.b64decode(md5_base64).hex() if md5_base64 else hashlib.md5(payload).hexdigest(),
        },
        "metadata": {
            "success": True,
            "current_task": metadata["current_task"],
            "scene_id": metadata["scene_id"],
            "trajectory_length": metadata["trajectory_length"],
            "left_mp4_path": metadata.get("left_mp4_path"),
            "ext2_mp4_path": metadata.get("ext2_mp4_path"),
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
    fd, temporary_name = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return value


def mapped_success_ids(annotations: dict[str, Any], paths: dict[str, str]) -> list[str]:
    return sorted(
        episode_id
        for episode_id in set(annotations).intersection(paths)
        if "/success/" in f"/{paths[episode_id]}/"
        and all(isinstance(annotations[episode_id].get(f"language_instruction{number}"), str) for number in (1, 2, 3))
    )


def fetch_all_metadata(source_lock: dict[str, Any], cache_root: Path, workers: int) -> dict[str, int]:
    annotation_path, mapping_path = official_files(source_lock, cache_root)
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    paths = json.loads(mapping_path.read_text(encoding="utf-8"))
    episode_ids = mapped_success_ids(annotations, paths)

    def task(episode_id: str) -> None:
        digest = hashlib.sha256(episode_id.encode()).hexdigest()
        destination = cache_root / "raw-metadata" / digest[:2] / f"{digest}.json"
        fetch_metadata_record(episode_id, paths[episode_id], destination)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(task, episode_id): episode_id for episode_id in episode_ids}
        complete = 0
        for future in concurrent.futures.as_completed(futures):
            future.result()
            complete += 1
            if complete % 1000 == 0:
                print(json.dumps({"metadata_complete": complete, "metadata_total": len(episode_ids)}), flush=True)
    return {
        "official_annotation_count": len(annotations),
        "official_path_count": len(paths),
        "mapped_success_language_count": len(episode_ids),
    }


def cached_metadata(episode_id: str, cache_root: Path) -> dict[str, Any]:
    digest = hashlib.sha256(episode_id.encode()).hexdigest()
    path = cache_root / "raw-metadata" / digest[:2] / f"{digest}.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if value["episode_id"] != episode_id:
        raise ValueError("cached raw metadata identity drift")
    return value


def normalized_rlds_path(value: str) -> str:
    marker = "/r2d2-data-full/"
    if marker not in value or not value.endswith("/trajectory.h5"):
        raise ValueError(f"unexpected RLDS source path: {value}")
    return value.split(marker, 1)[1][: -len("/trajectory.h5")]


def decode_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict")
    return str(value)


def verify_local_source_sizes(raw_root: Path, source_lock: dict[str, Any]) -> None:
    for item in source_lock["gcs_objects"]:
        path = raw_root / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"missing or size-drifted Full source object: {item['path']}")


def validate_source_verification(value: dict[str, Any], source_lock: dict[str, Any]) -> None:
    expected_records = [
        {
            "path": item["path"],
            "bytes": item["bytes"],
            "generation": item["generation"],
            "md5_hex": item["md5_hex"],
        }
        for item in source_lock["gcs_objects"]
    ]
    if value != {
        "schema_version": "rv2v-task383-full-local-source-verification/1",
        "source_lock_digest": source_lock["source_lock_digest"],
        "status": "PASS",
        "object_count": source_lock["gcs_object_count"],
        "total_bytes": source_lock["gcs_total_bytes"],
        "objects": expected_records,
    }:
        raise ValueError("local source verification does not exactly match the sealed Full source lock")


def scan_rlds(source_lock: dict[str, Any], raw_root: Path, cache_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    verify_local_source_sizes(raw_root, source_lock)
    annotation_path, mapping_path = official_files(source_lock, cache_root)
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    paths = json.loads(mapping_path.read_text(encoding="utf-8"))
    episode_ids = mapped_success_ids(annotations, paths)
    path_to_id = {paths[episode_id]: episode_id for episode_id in episode_ids}
    raw_metadata = {episode_id: cached_metadata(episode_id, cache_root) for episode_id in episode_ids}

    dataset_info = json.loads((raw_root / "dataset_info.json").read_text(encoding="utf-8"))
    lengths = [int(value) for value in dataset_info["splits"][0]["shardLengths"]]
    cumulative = []
    total = 0
    for length in lengths:
        total += length
        cumulative.append(total)
    if total != 92233 or len(lengths) != 2048:
        raise ValueError("DROID Full dataset_info census drift")

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TFDS_DISABLE_GCS", "1")
    import tensorflow_datasets as tfds

    builder = tfds.builder_from_directory(str(raw_root))
    skip = tfds.decode.SkipDecoding()
    decoders = {
        "steps": {
            "observation": {
                "exterior_image_1_left": skip,
                "exterior_image_2_left": skip,
                "wrist_image_left": skip,
            }
        }
    }
    read_config = tfds.ReadConfig(interleave_cycle_length=1, interleave_block_length=1)
    dataset = builder.as_dataset(split="train", shuffle_files=False, decoders=decoders, read_config=read_config)
    records = []
    matched_ids: set[str] = set()
    rejections = Counter()
    next_progress = 1000
    for global_index, episode in enumerate(tfds.as_numpy(dataset)):
        try:
            relative = normalized_rlds_path(decode_text(episode["episode_metadata"]["file_path"]))
        except ValueError:
            rejections["unexpected_rlds_path"] += 1
            continue
        episode_id = path_to_id.get(relative)
        if episode_id is None:
            rejections["not_in_official_success_language_intersection"] += 1
            continue
        steps = list(episode["steps"])
        if len(steps) < 120:
            rejections["shorter_than_120_frames"] += 1
            matched_ids.add(episode_id)
            continue
        if not steps or CAMERA_KEY not in steps[0]["observation"]:
            rejections["missing_exterior_image_2_left"] += 1
            matched_ids.add(episode_id)
            continue
        raw = raw_metadata[episode_id]
        if raw["relative_path"] != relative:
            raise ValueError(f"raw/RLDS path mismatch: {episode_id}")
        meta = raw["metadata"]
        task_family = FULL_CURRENT_TASK_TO_FAMILY.get(meta["current_task"])
        if task_family is None:
            rejections["unsupported_or_ambiguous_current_task"] += 1
            matched_ids.add(episode_id)
            continue
        shard_index = bisect.bisect_right(cumulative, global_index)
        shard_start = 0 if shard_index == 0 else cumulative[shard_index - 1]
        language = annotations[episode_id]
        official_annotations = [str(language[f"language_instruction{number}"]).strip() for number in (1, 2, 3)]
        reference_index = choose_reference_annotation_index(official_annotations)
        if reference_index is None:
            rejections["no_displayable_unambiguous_reference"] += 1
            matched_ids.add(episode_id)
            continue
        records.append(
            {
                "episode_id": episode_id,
                "rlds_episode_index": global_index,
                "source_file_path": decode_text(episode["episode_metadata"]["file_path"]),
                "source_shard": f"r2d2_faceblur-train.tfrecord-{shard_index:05d}-of-02048",
                "source_shard_index": shard_index,
                "source_shard_local_index": global_index - shard_start,
                "episode_length": len(steps),
                "window_start": (len(steps) - 120) // 2,
                "annotations": official_annotations,
                "reference_annotation_index": reference_index,
                "official_current_task": meta["current_task"],
                "task_family": task_family,
                "scene_id": meta["scene_id"],
                "split": scene_split(meta["scene_id"]),
            }
        )
        matched_ids.add(episode_id)
        if len(matched_ids) >= next_progress:
            print(json.dumps({"rlds_episodes_scanned": global_index + 1, "official_ids_matched": len(matched_ids), "eligible": len(records)}), flush=True)
            next_progress = ((len(matched_ids) // 1000) + 1) * 1000
    missing = sorted(set(episode_ids) - matched_ids)
    rejections["official_id_absent_from_rlds"] = len(missing)
    audit = {
        "rlds_episode_count": total,
        "official_annotation_count": len(annotations),
        "official_path_count": len(paths),
        "mapped_success_language_count": len(episode_ids),
        "matched_official_ids": len(matched_ids),
        "eligible_episode_count": len(records),
        "rejections": dict(sorted(rejections.items())),
        "missing_official_episode_ids": missing,
    }
    return records, audit


def build_census(
    source_lock: dict[str, Any],
    source_verification: dict[str, Any],
    raw_root: Path,
    cache_root: Path,
) -> dict[str, Any]:
    validate_source_verification(source_verification, source_lock)
    episodes, audit = scan_rlds(source_lock, raw_root, cache_root)
    samples = build_full_samples(episodes)
    split_counts = Counter(item["split"] for item in episodes)
    family_counts = Counter(item["task_family"] for item in episodes)
    value = {
        "schema_version": FULL_CENSUS_SCHEMA,
        "source_lock_digest": source_lock["source_lock_digest"],
        "episode_count": len(episodes),
        "sample_count": len(samples),
        "split_counts": dict(sorted(split_counts.items())),
        "task_family_count": len(family_counts),
        "task_family_counts": dict(sorted(family_counts.items())),
        "audit": audit,
        "episodes": episodes,
        "samples": samples,
        "census_digest": "",
    }
    unsigned = dict(value)
    unsigned.pop("census_digest")
    value["census_digest"] = canonical_json_sha256(unsigned)
    validate_full_census(value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-lock", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--fetch-metadata", action="store_true")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--source-verification", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source_lock = json.loads(args.source_lock.read_text(encoding="utf-8"))
    validate_full_source_lock(source_lock)
    if args.fetch_metadata:
        print(json.dumps(fetch_all_metadata(source_lock, args.cache_root, args.workers), indent=2))
        return 0
    if args.raw_root is None or args.source_verification is None or args.output is None:
        parser.error("--raw-root, --source-verification, and --output are required unless --fetch-metadata is used")
    if args.output.exists():
        raise FileExistsError(args.output)
    source_verification = json.loads(args.source_verification.read_text(encoding="utf-8"))
    value = build_census(source_lock, source_verification, args.raw_root, args.cache_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value[key] for key in ("episode_count", "sample_count", "split_counts", "task_family_count", "census_digest")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Version-bound RH20T source inventory and materialization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import boto3

from core.base import sha256_file


REQUIRED_SOURCE_FILES = ("color.mp4", "metadata.json", "timestamps.npy")
FULL_FACE_MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
FULL_PRIVACY_METHOD = (
    "all-frame-yunet-face-plus-dense-2.5fps-qr-and-audio-stream-reject-v3"
)


def _record_digest(record: dict, digest_key: str) -> str:
    payload = {key: value for key, value in record.items() if key != digest_key}
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_inventory(path: Path) -> dict:
    inventory = json.loads(path.read_text(encoding="utf-8"))
    schema_version = inventory.get("schema_version")
    if schema_version not in {
        "task337-source-inventory/1",
        "task337-source-inventory/2",
    }:
        raise ValueError("invalid Task 337 source inventory schema")
    if schema_version == "task337-source-inventory/2":
        if inventory.get("scope") != "full":
            raise ValueError("Task 337 inventory v2 must declare Full scope")
        if inventory.get("license_partition") != "RH20T-C":
            raise ValueError("Task 337 Full inventory must be RH20T-C only")
        if inventory.get("inventory_sha256") != _record_digest(
            inventory, "inventory_sha256"
        ):
            raise ValueError("Task 337 Full inventory digest differs")
    candidates = inventory.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("source inventory candidates must be non-empty")
    ids = [item.get("episode_id") for item in candidates]
    if ids != sorted(ids) or len(ids) != len(set(ids)):
        raise ValueError("candidate episode IDs must be unique and sorted")
    for item in candidates:
        if not str(item.get("raw_prefix", "")).startswith("s3://"):
            raise ValueError(f"invalid Raw prefix: {item.get('episode_id')}")
        if set(item.get("files", {})) != set(REQUIRED_SOURCE_FILES):
            raise ValueError(f"incomplete source file set: {item.get('episode_id')}")
        if not isinstance(item.get("rating"), int) or not 0 <= item["rating"] <= 9:
            raise ValueError(f"invalid source rating: {item.get('episode_id')}")
        for name in REQUIRED_SOURCE_FILES:
            record = item["files"][name]
            if set(record) != {"uri", "version_id", "bytes", "sha256"}:
                raise ValueError(f"invalid source record: {item['episode_id']}/{name}")
            if not str(record["uri"]).startswith("s3://") or not record["version_id"]:
                raise ValueError("formal source records require S3 URI and VersionId")
            if int(record["bytes"]) <= 0 or len(str(record["sha256"])) != 64:
                raise ValueError("invalid source bytes or SHA-256")
            if record["uri"] != f"{item['raw_prefix']}{name}":
                raise ValueError(f"source URI differs from Raw prefix: {item['episode_id']}/{name}")
        if schema_version == "task337-source-inventory/2":
            if item.get("license_partition") != "RH20T-C" or item.get("license") != "CC BY-SA 4.0":
                raise ValueError(f"invalid Full license binding: {item['episode_id']}")
            if item.get("split") not in {"train", "validation", "test"} or not item.get("split_group"):
                raise ValueError(f"invalid Full split binding: {item['episode_id']}")
            privacy = item.get("privacy_audit")
            if not isinstance(privacy, dict):
                raise ValueError(f"missing privacy audit: {item['episode_id']}")
            if (
                privacy.get("schema_version") != "task337-privacy-screening/1"
                or privacy.get("decision") != "pass"
                or privacy.get("method") != FULL_PRIVACY_METHOD
                or privacy.get("face_model_sha256") != FULL_FACE_MODEL_SHA256
                or privacy.get("screened_all_decoded_frames") is not True
                or privacy.get("face_hit_frame_count") != 0
                or not isinstance(privacy.get("qr_screened_frame_count"), int)
                or privacy.get("qr_screened_frame_count", 0) <= 0
                or privacy.get("qr_hit_frame_count") != 0
                or privacy.get("audio_stream_present") is not False
                or privacy.get("source_video_sha256") != item["files"]["color.mp4"]["sha256"]
                or privacy.get("audit_id") != _record_digest(privacy, "audit_id")
            ):
                raise ValueError(f"invalid privacy audit: {item['episode_id']}")
            source_qc = item.get("source_qc")
            if not isinstance(source_qc, dict):
                raise ValueError(f"missing source QC audit: {item['episode_id']}")
            if (
                source_qc.get("schema_version") != "task337-source-qc/1"
                or source_qc.get("decision") != "pass"
                or source_qc.get("rejection_reasons") != []
                or source_qc.get("decoded_frame_count") != privacy.get("decoded_frame_count")
                or source_qc.get("timestamp_count") != source_qc.get("decoded_frame_count")
                or source_qc.get("source_video_sha256") != item["files"]["color.mp4"]["sha256"]
                or source_qc.get("source_timestamps_sha256") != item["files"]["timestamps.npy"]["sha256"]
                or source_qc.get("source_metadata_sha256") != item["files"]["metadata.json"]["sha256"]
                or source_qc.get("audit_id") != _record_digest(source_qc, "audit_id")
            ):
                raise ValueError(f"invalid source QC audit: {item['episode_id']}")
    if schema_version == "task337-source-inventory/2":
        group_splits: dict[str, str] = {}
        for item in candidates:
            prior = group_splits.setdefault(item["split_group"], item["split"])
            if prior != item["split"]:
                raise ValueError(f"split group leakage: {item['split_group']}")
        observed_counts = {
            split: sum(item["split"] == split for item in candidates)
            for split in ("train", "validation", "test")
        }
        if inventory.get("split_counts") != observed_counts:
            raise ValueError("Task 337 Full split counts differ")
    return inventory


def _download(record: dict, destination: Path) -> None:
    parsed = urlparse(record["uri"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    boto3.client("s3", region_name="us-east-2").download_file(
        parsed.netloc,
        parsed.path.lstrip("/"),
        str(destination),
        ExtraArgs={"VersionId": record["version_id"]},
    )
    if destination.stat().st_size != int(record["bytes"]):
        destination.unlink(missing_ok=True)
        raise ValueError(f"source byte mismatch: {record['uri']}")
    if sha256_file(destination) != record["sha256"]:
        destination.unlink(missing_ok=True)
        raise ValueError(f"source SHA-256 mismatch: {record['uri']}")


def materialize_candidate(candidate: dict, source_root: Path, download_raw: bool) -> Path:
    episode_root = source_root / candidate["episode_id"]
    for name in REQUIRED_SOURCE_FILES:
        path = episode_root / name
        record = candidate["files"][name]
        if not path.exists():
            if not download_raw:
                raise FileNotFoundError(f"missing Raw source: {path}; pass --download-raw")
            _download(record, path)
        if path.stat().st_size != int(record["bytes"]) or sha256_file(path) != record["sha256"]:
            raise ValueError(f"local source identity mismatch: {path}")
    return episode_root


def inventory_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

"""Frozen VISOR source inventory and deterministic candidate handling."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import boto3

from .config import ALLOWED_SPLITS, CORRECTION_EXCLUDED_VIDEO_IDS

SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class SourceAsset:
    uri: str
    bytes: int
    sha256: str | None
    etag: str
    version_id: str | None


@dataclass(frozen=True)
class SourceRecord:
    split: str
    video_id: str
    video: SourceAsset
    sparse_annotations: SourceAsset
    dense_annotations: SourceAsset
    sparse_rgb: SourceAsset


@dataclass(frozen=True)
class Candidate:
    index: int
    candidate_id: str
    split: str
    video_id: str
    interpolation_id: str
    subsequence_id: str
    start_frame: int
    end_frame: int
    frame_count: int
    left_state_kind: str
    right_state_kind: str
    left_contact_name: str | None
    right_contact_name: str | None
    has_on_hand_glove: bool
    min_object_component_count: int
    max_object_component_count: int
    object_component_count_changed: bool

    @property
    def sample_id_suffix(self) -> str:
        return f"{self.index:09d}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _asset(value: Any, field: str) -> SourceAsset:
    if not isinstance(value, dict) or set(value) != {
        "uri",
        "bytes",
        "sha256",
        "etag",
        "version_id",
    }:
        raise ValueError(f"invalid source asset: {field}")
    if not str(value["uri"]).startswith("s3://"):
        raise ValueError(f"formal source asset must use S3: {field}")
    if not isinstance(value["bytes"], int) or value["bytes"] <= 0:
        raise ValueError(f"invalid source bytes: {field}")
    if value["sha256"] is not None and (
        not isinstance(value["sha256"], str) or not SHA256.fullmatch(value["sha256"])
    ):
        raise ValueError(f"invalid source SHA-256: {field}")
    if not isinstance(value["etag"], str) or not value["etag"]:
        raise ValueError(f"invalid source ETag: {field}")
    version = value["version_id"]
    if version is not None and (not isinstance(version, str) or not version):
        raise ValueError(f"invalid source VersionId: {field}")
    return SourceAsset(
        value["uri"], value["bytes"], value["sha256"], value["etag"], version
    )


def load_source_inventory(path: Path) -> list[SourceRecord]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "task157-visor-source-inventory/1":
        raise ValueError("invalid Task 157 source inventory schema")
    records: list[SourceRecord] = []
    for index, item in enumerate(data.get("records", [])):
        split = str(item.get("split"))
        video_id = str(item.get("video_id"))
        if split not in ALLOWED_SPLITS or not re.fullmatch(r"P\d{2}_\d{2,3}", video_id):
            raise ValueError(f"invalid source record {index}: {split}/{video_id}")
        records.append(
            SourceRecord(
                split,
                video_id,
                _asset(item.get("video"), f"{video_id}.video"),
                _asset(item.get("sparse_annotations"), f"{video_id}.sparse_annotations"),
                _asset(item.get("dense_annotations"), f"{video_id}.dense_annotations"),
                _asset(item.get("sparse_rgb"), f"{video_id}.sparse_rgb"),
            )
        )
    ordered = sorted(records, key=lambda item: (ALLOWED_SPLITS.index(item.split), item.video_id))
    if records != ordered or len({item.video_id for item in records}) != len(records):
        raise ValueError("source inventory must be sorted and have unique video IDs")
    if any(item.video_id in CORRECTION_EXCLUDED_VIDEO_IDS for item in records):
        raise ValueError("uncorrected P02_01/P03_14 must not enter the source inventory")
    if not records:
        raise ValueError("source inventory is empty")
    return records


def load_candidate_manifest(path: Path) -> list[Candidate]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "task157-candidate-manifest/1":
        raise ValueError("invalid Task 157 candidate manifest schema")
    candidates = [Candidate(**item) for item in data.get("candidates", [])]
    for item in candidates:
        if (
            item.split not in ALLOWED_SPLITS
            or not re.fullmatch(r"P\d{2}_\d{2,3}", item.video_id)
            or not item.candidate_id
            or not item.interpolation_id
            or not item.subsequence_id
            or item.start_frame <= 0
            or item.end_frame < item.start_frame
            or item.frame_count != item.end_frame - item.start_frame + 1
            or item.left_state_kind not in {"absent", "not-contact", "contact"}
            or item.right_state_kind not in {"absent", "not-contact", "contact"}
            or (item.left_state_kind == "contact") != bool(item.left_contact_name)
            or (item.right_state_kind == "contact") != bool(item.right_contact_name)
            or not isinstance(item.has_on_hand_glove, bool)
            or item.min_object_component_count < 0
            or item.max_object_component_count < item.min_object_component_count
            or not isinstance(item.object_component_count_changed, bool)
            or item.object_component_count_changed
            != (item.min_object_component_count != item.max_object_component_count)
        ):
            raise ValueError(f"invalid candidate: {item}")
    if [item.index for item in candidates] != list(range(len(candidates))):
        raise ValueError("candidate indices must be continuous from zero")
    if len({item.candidate_id for item in candidates}) != len(candidates):
        raise ValueError("duplicate candidate IDs")
    order = sorted(
        candidates,
        key=lambda item: (
            ALLOWED_SPLITS.index(item.split),
            item.video_id,
            item.start_frame,
            item.interpolation_id,
        ),
    )
    if candidates != order:
        raise ValueError("candidate manifest is not in canonical order")
    return candidates


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    match = re.fullmatch(r"s3://([^/]+)/(.+)", uri)
    if not match:
        raise ValueError(f"invalid S3 URI: {uri}")
    return match.group(1), match.group(2)


def obtain_asset(
    asset: SourceAsset,
    destination: Path,
    *,
    download_raw: bool,
    profile: str | None = None,
) -> Path:
    if destination.exists():
        if destination.stat().st_size != asset.bytes or (
            asset.sha256 is not None and sha256_file(destination) != asset.sha256
        ):
            raise ValueError(f"cached source identity mismatch: {destination}")
        return destination
    if not download_raw:
        raise FileNotFoundError(f"source missing: {destination}; pass --download-raw")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.partial")
    if temporary.exists():
        raise FileExistsError(f"stale partial source download: {temporary}")
    bucket, key = _parse_s3_uri(asset.uri)
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    client = session.client("s3")
    extra_args = {"VersionId": asset.version_id} if asset.version_id else None
    try:
        with temporary.open("wb") as stream:
            client.download_fileobj(
                Bucket=bucket,
                Key=key,
                Fileobj=stream,
                ExtraArgs=extra_args,
            )
        if temporary.stat().st_size != asset.bytes or (
            asset.sha256 is not None and sha256_file(temporary) != asset.sha256
        ):
            raise ValueError(f"downloaded source identity mismatch: {asset.uri}")
        temporary.rename(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def cache_paths(root: Path, record: SourceRecord) -> dict[str, Path]:
    directory = root / record.video_id
    return {
        "video": directory / f"{record.video_id}.MP4",
        "sparse_annotations": directory / f"{record.video_id}.json",
        "dense_annotations": directory / f"{record.video_id}_interpolations.zip",
        "sparse_rgb": directory / f"{record.video_id}_sparse_rgb.zip",
    }

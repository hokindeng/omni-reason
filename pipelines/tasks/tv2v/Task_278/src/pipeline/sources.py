"""Canonical Raw resolution and deterministic 81-frame candidate census."""

from __future__ import annotations

import base64
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import boto3

from . import config
from .annotations import (
    ActionEpisode,
    action_category,
    action_rle,
    dominant_keys,
    load_action_episode,
)
from .media import VideoScan, scan_video, sha256_file


_CENSUS_PROCESS_CLIENT = None


@dataclass(frozen=True)
class SourceDescriptor:
    ordinal: int
    episode_id: str
    video_uri: str
    annotations_uri: str
    video_sha256: str
    annotations_sha256: str
    video_version_id: str
    annotations_version_id: str
    video_bytes: int
    annotations_bytes: int


@dataclass(frozen=True)
class SourceEpisode(SourceDescriptor):
    video_path: Path
    annotations_path: Path


@dataclass(frozen=True)
class Candidate:
    index: int
    source: SourceEpisode
    action: ActionEpisode
    window_start: int
    structural_window_index: int
    freeze_start: int
    freeze_length: int
    action_category: str
    dominant_keys: tuple[str, ...]
    interval_mean_mad: float
    interval_min_mad: float

    @property
    def sample_id(self) -> str:
        return f"{config.TASK_ID}_{config.TASK_NAME}_{self.index:09d}"

    @property
    def window_end(self) -> int:
        return self.window_start + config.WINDOW_FRAMES

    @property
    def freeze_end(self) -> int:
        return self.freeze_start + self.freeze_length

    @property
    def freeze_start_in_window(self) -> int:
        return self.freeze_start - self.window_start

    @property
    def freeze_end_in_window(self) -> int:
        return self.freeze_end - self.window_start

    @property
    def window_masks(self) -> tuple[tuple[str, ...], ...]:
        return self.action.masks[self.window_start : self.window_end]

    def selection_record(self, reason: str) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "candidate_index": self.index,
            "episode_id": self.source.episode_id,
            "structural_window_index": self.structural_window_index,
            "window_start_frame": self.window_start,
            "freeze_length": self.freeze_length,
            "action_category": self.action_category,
            "interval_mean_mad": round(self.interval_mean_mad, 9),
            "selection_reason": reason,
        }


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def create_s3_client(profile: str | None = None):
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    return session.client("s3", region_name="us-east-2")


def _download_or_verify(
    client,
    *,
    bucket: str,
    key: str,
    destination: Path,
    expected_bytes: int,
    expected_sha256: str,
    version_id: str,
) -> Path:
    if destination.exists():
        if (
            destination.stat().st_size != expected_bytes
            or sha256_file(destination) != expected_sha256
        ):
            raise ValueError(f"cached source identity mismatch: {destination.name}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}.partial")
    if partial.exists():
        raise FileExistsError(f"stale partial source cache: {partial}")
    response = client.get_object(Bucket=bucket, Key=key, VersionId=version_id)
    try:
        with partial.open("xb") as handle:
            while True:
                block = response["Body"].read(1024 * 1024)
                if not block:
                    break
                handle.write(block)
        if (
            partial.stat().st_size != expected_bytes
            or sha256_file(partial) != expected_sha256
        ):
            raise ValueError(f"downloaded source identity mismatch: {key}")
        partial.replace(destination)
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise
    return destination


def _head_identity(
    client, *, bucket: str, key: str, entry: dict[str, Any]
) -> tuple[str, str]:
    requested_version = entry.get("version_id")
    arguments: dict[str, Any] = {
        "Bucket": bucket,
        "Key": key,
        "ChecksumMode": "ENABLED",
    }
    if requested_version:
        arguments["VersionId"] = str(requested_version)
    response = client.head_object(**arguments)
    expected_checksum = base64.b64encode(bytes.fromhex(entry["sha256"])).decode("ascii")
    if int(response["ContentLength"]) != int(entry["size_bytes"]):
        raise ValueError(f"Raw size mismatch: {key}")
    if response.get("ChecksumSHA256") != expected_checksum:
        raise ValueError(f"Raw checksum mismatch: {key}")
    version_id = response.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"Raw object has no immutable VersionId: {key}")
    if requested_version and version_id != requested_version:
        raise ValueError(f"Raw VersionId mismatch: {key}")
    return version_id, str(response.get("ETag", ""))


def _get_bound_json(
    client,
    *,
    uri: str,
    expected_sha256: str | None = None,
    version_id: str | None = None,
) -> tuple[dict[str, Any], bytes, str]:
    bucket, key = _parse_s3_uri(uri)
    arguments: dict[str, Any] = {"Bucket": bucket, "Key": key}
    if version_id:
        arguments["VersionId"] = version_id
    response = client.get_object(**arguments)
    body = response["Body"].read()
    observed_sha256 = _sha256_bytes(body)
    if expected_sha256 and observed_sha256 != expected_sha256:
        raise ValueError(f"Raw manifest SHA-256 mismatch: {uri}")
    observed_version = response.get("VersionId")
    if not isinstance(observed_version, str) or not observed_version:
        raise ValueError(f"Raw manifest has no VersionId: {uri}")
    if version_id and observed_version != version_id:
        raise ValueError(f"Raw manifest VersionId mismatch: {uri}")
    return json.loads(body.decode("utf-8")), body, observed_version


def load_source_catalog(*, client) -> tuple[list[SourceDescriptor], str]:
    bundle_bucket, _bundle_key = _parse_s3_uri(config.RAW_BUNDLE_KEY)
    if (
        len(config.RAW_BUNDLE_SHA256) != 64
        or not config.RAW_BUNDLE_VERSION_ID
    ):
        raise ValueError("complete Raw bundle immutable identity is not frozen")
    bundle, bundle_body, _bundle_version = _get_bound_json(
        client,
        uri=config.RAW_BUNDLE_KEY,
        expected_sha256=config.RAW_BUNDLE_SHA256,
        version_id=config.RAW_BUNDLE_VERSION_ID,
    )
    if bundle.get("schema_version") != "task278-source-bundle/2":
        raise ValueError("unexpected Raw source bundle schema")
    if (
        bundle.get("task_id") != config.TASK_ID
        or bundle.get("dataset") != config.DATASET_NAME
        or bundle.get("revision") != config.DATASET_REVISION
        or bundle.get("episode_count") != config.EXPECTED_SOURCE_EPISODES
        or bundle.get("official_object_count")
        != config.EXPECTED_SOURCE_OFFICIAL_OBJECTS
        or bundle.get("official_bytes") != config.EXPECTED_SOURCE_OFFICIAL_BYTES
    ):
        raise ValueError("Raw source bundle identity or complete scope mismatch")
    components = bundle.get("components")
    if not isinstance(components, list) or len(components) != 2:
        raise ValueError("Raw source bundle must bind exactly two components")

    all_entries: list[dict[str, Any]] = []
    component_objects = 0
    component_bytes = 0
    seen_relative_paths: set[str] = set()
    seen_uris: set[str] = set()
    for component in components:
        inventory, _body, _version = _get_bound_json(
            client,
            uri=str(component["inventory_uri"]),
            expected_sha256=str(component["inventory_sha256"]),
            version_id=str(component["inventory_version_id"]),
        )
        kind = component.get("kind")
        if kind == "reused-existing-first-five":
            if (
                inventory.get("schema_version")
                != "task278-reused-source-inventory/1"
            ):
                raise ValueError("unexpected reused Raw inventory schema")
        elif kind == "missing-only-full-remainder":
            if inventory.get("schema_version") != "task278-missing-source-inventory/1":
                raise ValueError("unexpected missing-only Raw inventory schema")
        else:
            raise ValueError(f"unexpected Raw bundle component kind: {kind}")
        if (
            inventory.get("task_id") != config.TASK_ID
            or inventory.get("dataset") != config.DATASET_NAME
            or inventory.get("revision") != config.DATASET_REVISION
        ):
            raise ValueError("Raw component inventory identity mismatch")
        entries = inventory.get("objects")
        if not isinstance(entries, list):
            raise ValueError("Raw component inventory objects are not an array")
        expected_count = int(component["official_object_count"])
        expected_bytes = int(component["official_bytes"])
        if len(entries) != expected_count or sum(
            int(row["size_bytes"]) for row in entries
        ) != expected_bytes:
            raise ValueError("Raw component inventory count/byte drift")
        for row in entries:
            relative_path = str(row.get("relative_path", ""))
            uri = str(row.get("s3_uri", ""))
            sha256 = str(row.get("sha256", ""))
            version_id = str(row.get("version_id", ""))
            object_bucket, _object_key = _parse_s3_uri(uri)
            if (
                not relative_path
                or object_bucket != bundle_bucket
                or len(sha256) != 64
                or any(character not in "0123456789abcdef" for character in sha256)
                or not version_id
                or int(row["size_bytes"]) < 0
            ):
                raise ValueError("Raw component object identity is incomplete")
            if relative_path in seen_relative_paths or uri in seen_uris:
                raise ValueError("Raw component inventories duplicate an official object")
            seen_relative_paths.add(relative_path)
            seen_uris.add(uri)
            role = row.get("role")
            if role in {"video", "annotation_package"}:
                episode_id = str(row.get("episode_id", ""))
                filename = "video.mp4" if role == "video" else "annotations.tar"
                if (
                    len(episode_id) != 32
                    or any(
                        character not in "0123456789abcdef"
                        for character in episode_id
                    )
                    or not relative_path.endswith(f"/{episode_id}/{filename}")
                ):
                    raise ValueError("Raw payload path/episode identity mismatch")
            elif role != "upstream_document":
                raise ValueError(f"unexpected Raw object role: {role}")
        component_objects += expected_count
        component_bytes += expected_bytes
        all_entries.extend(entries)
    if (
        component_objects != config.EXPECTED_SOURCE_OFFICIAL_OBJECTS
        or component_bytes != config.EXPECTED_SOURCE_OFFICIAL_BYTES
    ):
        raise ValueError("Raw component totals do not equal the complete bundle")

    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for entry in all_entries:
        role = entry.get("role")
        if role not in {"video", "annotation_package"}:
            continue
        episode_id = str(entry["episode_id"])
        name = "video.mp4" if role == "video" else "annotations.tar"
        if name in grouped.setdefault(episode_id, {}):
            raise ValueError(f"duplicate Raw role for episode: {episode_id}/{name}")
        grouped[episode_id][name] = entry
    if len(grouped) != config.EXPECTED_SOURCE_EPISODES or any(
        set(files) != {"video.mp4", "annotations.tar"} for files in grouped.values()
    ):
        raise ValueError("Raw bundle does not contain every complete episode pair")

    descriptors: list[SourceDescriptor] = []
    for ordinal, episode_id in enumerate(sorted(grouped)):
        video = grouped[episode_id]["video.mp4"]
        annotations = grouped[episode_id]["annotations.tar"]
        descriptors.append(
            SourceDescriptor(
                ordinal=ordinal,
                episode_id=episode_id,
                video_uri=str(video["s3_uri"]),
                annotations_uri=str(annotations["s3_uri"]),
                video_sha256=str(video["sha256"]),
                annotations_sha256=str(annotations["sha256"]),
                video_version_id=str(video.get("version_id", "")),
                annotations_version_id=str(annotations.get("version_id", "")),
                video_bytes=int(video["size_bytes"]),
                annotations_bytes=int(annotations["size_bytes"]),
            )
        )
    return descriptors, _sha256_bytes(bundle_body)


def resolve_sources(
    descriptors: Iterable[SourceDescriptor],
    *,
    client,
    cache_root: Path,
    raw_local_root: Path | None = None,
) -> list[SourceEpisode]:
    sources: list[SourceEpisode] = []
    bundle_bucket, _bundle_key = _parse_s3_uri(config.RAW_BUNDLE_KEY)
    for descriptor in sorted(descriptors, key=lambda item: item.ordinal):
        resolved: dict[str, tuple[Path, str]] = {}
        for name, uri, expected_bytes, expected_sha256, bound_version in (
            (
                "video.mp4",
                descriptor.video_uri,
                descriptor.video_bytes,
                descriptor.video_sha256,
                descriptor.video_version_id,
            ),
            (
                "annotations.tar",
                descriptor.annotations_uri,
                descriptor.annotations_bytes,
                descriptor.annotations_sha256,
                descriptor.annotations_version_id,
            ),
        ):
            object_bucket, object_key = _parse_s3_uri(uri)
            if object_bucket != bundle_bucket:
                raise ValueError("Raw source bundle crosses buckets")
            entry = {
                "size_bytes": expected_bytes,
                "sha256": expected_sha256,
            }
            if bound_version:
                entry["version_id"] = bound_version
            version_id, _etag = _head_identity(
                client, bucket=object_bucket, key=object_key, entry=entry
            )
            destination = (
                raw_local_root / descriptor.episode_id / name
                if raw_local_root is not None
                else cache_root / descriptor.episode_id / name
            )
            path = _download_or_verify(
                client,
                bucket=object_bucket,
                key=object_key,
                destination=destination,
                expected_bytes=expected_bytes,
                expected_sha256=expected_sha256,
                version_id=version_id,
            )
            resolved[name] = (path, version_id)
        values = dict(descriptor.__dict__)
        values["video_version_id"] = resolved["video.mp4"][1]
        values["annotations_version_id"] = resolved["annotations.tar"][1]
        sources.append(
            SourceEpisode(
                **values,
                video_path=resolved["video.mp4"][0],
                annotations_path=resolved["annotations.tar"][0],
            )
        )
    return sources


def load_sources(
    *,
    client,
    cache_root: Path,
    raw_local_root: Path | None = None,
    episode_ids: Iterable[str] | None = None,
    source_ordinals: Iterable[int] | None = None,
) -> tuple[list[SourceEpisode], str]:
    if episode_ids is not None and source_ordinals is not None:
        raise ValueError("filter sources by episode IDs or source ordinals, not both")
    catalog, bundle_sha256 = load_source_catalog(client=client)
    if episode_ids is not None:
        requested = set(episode_ids)
        by_id = {row.episode_id: row for row in catalog}
        unknown = requested - set(by_id)
        if unknown:
            raise ValueError(f"unknown source episode IDs: {sorted(unknown)}")
        catalog = [by_id[episode_id] for episode_id in sorted(requested)]
    elif source_ordinals is not None:
        requested_ordinals = set(source_ordinals)
        if any(
            not isinstance(ordinal, int) or ordinal < 0
            for ordinal in requested_ordinals
        ):
            raise ValueError("source ordinals must be non-negative integers")
        by_ordinal = {row.ordinal: row for row in catalog}
        unknown_ordinals = requested_ordinals - set(by_ordinal)
        if unknown_ordinals:
            raise ValueError(
                f"unknown source ordinals: {sorted(unknown_ordinals)}"
            )
        catalog = [by_ordinal[ordinal] for ordinal in sorted(requested_ordinals)]
    return (
        resolve_sources(
            catalog,
            client=client,
            cache_root=cache_root,
            raw_local_root=raw_local_root,
        ),
        bundle_sha256,
    )


def candidate_source_ordinals(candidate_indices: Iterable[int]) -> tuple[int, ...]:
    indices = tuple(candidate_indices)
    if not indices:
        raise ValueError("candidate indices must not be empty")
    if any(not isinstance(index, int) or index < 0 for index in indices):
        raise ValueError("candidate indices must be non-negative integers")
    ordinals = {
        index // config.SAMPLE_INDEX_EPISODE_FACTOR for index in indices
    }
    if any(ordinal >= config.EXPECTED_SOURCE_EPISODES for ordinal in ordinals):
        raise ValueError("candidate index is outside the complete Raw catalog")
    return tuple(sorted(ordinals))


def _candidate_for_window(
    source: SourceEpisode,
    action: ActionEpisode,
    scan: VideoScan,
    *,
    window_start: int,
    structural_index: int,
) -> tuple[
    tuple[int, int, str, tuple[str, ...], float, float] | None,
    str,
]:
    rotation = structural_index % len(config.FREEZE_LENGTHS)
    length_order = config.FREEZE_LENGTHS[rotation:] + config.FREEZE_LENGTHS[:rotation]
    saw_aligned_interval = False
    saw_action_active_interval = False
    saw_complete_motion_interval = False
    saw_above_threshold_interval = False
    saw_supported_category = False
    for freeze_length in length_order:
        options: list[tuple[float, int, float, str, tuple[str, ...]]] = []
        first = window_start + config.MIN_EDGE_CONTEXT
        last = (
            window_start
            + config.WINDOW_FRAMES
            - config.MIN_EDGE_CONTEXT
            - freeze_length
        )
        for freeze_start in range(first, last + 1):
            if (
                action.start_frame_index + freeze_start
            ) % config.FREEZE_START_ALIGNMENT:
                continue
            saw_aligned_interval = True
            masks = action.masks[freeze_start : freeze_start + freeze_length]
            if len(masks) != freeze_length or not all(masks):
                continue
            saw_action_active_interval = True
            interval_motion = [
                value
                for value in scan.sampled_mad[
                    freeze_start : freeze_start + freeze_length
                ]
                if value is not None
            ]
            if len(interval_motion) != freeze_length:
                continue
            saw_complete_motion_interval = True
            mean_motion = sum(interval_motion) / freeze_length
            minimum_motion = min(interval_motion)
            if mean_motion < config.MIN_INTERVAL_MEAN_MAD:
                continue
            saw_above_threshold_interval = True
            category = action_category(masks)
            if category == "other":
                continue
            saw_supported_category = True
            options.append(
                (
                    mean_motion,
                    freeze_start,
                    minimum_motion,
                    category,
                    dominant_keys(masks),
                )
            )
        if options:
            mean_motion, freeze_start, minimum_motion, category, keys = min(
                options, key=lambda item: (-item[0], item[1])
            )
            return (
                (
                    freeze_start,
                    freeze_length,
                    category,
                    keys,
                    mean_motion,
                    minimum_motion,
                ),
                "eligible",
            )
    if not saw_aligned_interval:
        reason = "no-aligned-interior-interval"
    elif not saw_action_active_interval:
        reason = "no-fully-action-active-interval"
    elif not saw_complete_motion_interval:
        reason = "incomplete-motion-scan"
    elif not saw_above_threshold_interval:
        reason = "below-motion-threshold"
    elif not saw_supported_category:
        reason = "unsupported-action-category"
    else:
        reason = "no-eligible-freeze-interval"
    return None, reason


def audit_source_windows(
    source: SourceEpisode,
) -> tuple[list[Candidate], dict[str, Any], list[dict[str, Any]]]:
    """Audit every structural window for one exact source episode."""

    action = load_action_episode(source.annotations_path)
    scan = scan_video(source.video_path)
    if scan.info.frames != action.total_frames:
        raise ValueError(f"video/action frame count mismatch: {source.episode_id}")
    candidates: list[Candidate] = []
    window_rows: list[dict[str, Any]] = []
    prompt_incompatible = 0
    rejection_counts: dict[str, int] = {}
    structural = 0
    for window_start in range(
        0,
        action.total_frames - config.WINDOW_FRAMES + 1,
        config.WINDOW_STRIDE,
    ):
        structural_index = structural
        structural += 1
        if structural > config.SAMPLE_INDEX_EPISODE_FACTOR:
            raise ValueError(
                f"episode exceeds stable sample-index slot capacity: {source.episode_id}"
            )
        candidate_index = (
            source.ordinal * config.SAMPLE_INDEX_EPISODE_FACTOR
            + structural_index
        )
        base_row: dict[str, Any] = {
            "candidate_index": candidate_index,
            "episode_id": source.episode_id,
            "source_ordinal": source.ordinal,
            "structural_window_index": structural_index,
            "window_start_frame": window_start,
            "window_end_frame_exclusive": window_start + config.WINDOW_FRAMES,
        }
        window_hashes = scan.frame_hashes[
            window_start : window_start + config.WINDOW_FRAMES
        ]
        if len(window_hashes) != config.WINDOW_FRAMES:
            raise ValueError(f"video scan has an incomplete window: {source.episode_id}")
        if any(
            left == right for left, right in zip(window_hashes, window_hashes[1:])
        ):
            reason = "source-window-adjacent-duplicate-frame"
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
            window_rows.append(
                {
                    **base_row,
                    "usable": False,
                    "rejection_reason": reason,
                    "unsupported_controls": [],
                }
            )
            continue
        window_masks = action.masks[
            window_start : window_start + config.WINDOW_FRAMES
        ]
        unsupported = sorted(
            set().union(*(set(mask) for mask in window_masks))
            - set(config.CONTROL_DESCRIPTIONS)
        )
        if unsupported:
            prompt_incompatible += 1
            reason = "unsupported-prompt-control"
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
            window_rows.append(
                {
                    **base_row,
                    "usable": False,
                    "rejection_reason": reason,
                    "unsupported_controls": unsupported,
                }
            )
            continue
        selected, reason = _candidate_for_window(
            source,
            action,
            scan,
            window_start=window_start,
            structural_index=structural_index,
        )
        if selected is None:
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
            window_rows.append(
                {
                    **base_row,
                    "usable": False,
                    "rejection_reason": reason,
                    "unsupported_controls": [],
                }
            )
            continue
        candidate = Candidate(
            index=candidate_index,
            source=source,
            action=action,
            window_start=window_start,
            structural_window_index=structural_index,
            freeze_start=selected[0],
            freeze_length=selected[1],
            action_category=selected[2],
            dominant_keys=selected[3],
            interval_mean_mad=selected[4],
            interval_min_mad=selected[5],
        )
        candidates.append(candidate)
        window_rows.append(
            {
                **base_row,
                "usable": True,
                "rejection_reason": None,
                "sample_id": candidate.sample_id,
                "freeze_start_frame": candidate.freeze_start,
                "freeze_end_frame_exclusive": candidate.freeze_end,
                "freeze_length": candidate.freeze_length,
                "action_category": candidate.action_category,
                "dominant_keys": list(candidate.dominant_keys),
                "interval_mean_mad": round(candidate.interval_mean_mad, 9),
                "interval_min_mad": round(candidate.interval_min_mad, 9),
            }
        )
    episode_report = {
        "episode_id": source.episode_id,
        "source_ordinal": source.ordinal,
        "frames": action.total_frames,
        "structural_windows": structural,
        "eligible_windows": len(candidates),
        "blocked_windows": structural - len(candidates),
        "prompt_incompatible_windows": prompt_incompatible,
        "rejections_by_reason": dict(sorted(rejection_counts.items())),
    }
    return candidates, episode_report, window_rows


def build_candidates(
    sources: Iterable[SourceEpisode],
) -> tuple[list[Candidate], dict[str, Any]]:
    candidates: list[Candidate] = []
    episode_reports: list[dict[str, Any]] = []
    rejection_counts: dict[str, int] = {}
    for source in sorted(sources, key=lambda item: item.ordinal):
        source_candidates, episode_report, _window_rows = audit_source_windows(source)
        candidates.extend(source_candidates)
        episode_reports.append(episode_report)
        for reason, count in episode_report["rejections_by_reason"].items():
            rejection_counts[reason] = rejection_counts.get(reason, 0) + int(count)
    fingerprints = {
        (
            item.source.episode_id,
            item.window_start,
            item.freeze_start,
            item.freeze_length,
        )
        for item in candidates
    }
    if len(fingerprints) != len(candidates):
        raise ValueError("candidate census contains duplicate logical identities")
    counts: dict[str, int] = {}
    for item in candidates:
        key = f"{item.freeze_length}:{item.action_category}"
        counts[key] = counts.get(key, 0) + 1
    census = {
        "schema": "task278-candidate-census/1",
        "raw_episode_count": len(episode_reports),
        "candidate_count": len(candidates),
        "structural_window_count": sum(
            int(row["structural_windows"]) for row in episode_reports
        ),
        "blocked_window_count": sum(
            int(row["blocked_windows"]) for row in episode_reports
        ),
        "prompt_incompatible_window_count": sum(
            int(row["prompt_incompatible_windows"]) for row in episode_reports
        ),
        "counts_by_rejection_reason": dict(sorted(rejection_counts.items())),
        "window_frames": config.WINDOW_FRAMES,
        "window_stride": config.WINDOW_STRIDE,
        "counts_by_freeze_length_and_action_category": dict(sorted(counts.items())),
        "episodes": episode_reports,
    }
    return candidates, census


def _canonical_jsonl_row(row: dict[str, Any]) -> bytes:
    return (
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _artifact_identity(path: Path, *, rows: int) -> dict[str, Any]:
    return {
        "path": str(path),
        "rows": rows,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _audit_descriptor_bounded(
    descriptor: SourceDescriptor,
    *,
    client,
    cache_root: Path,
    raw_local_root: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    if raw_local_root is not None:
        source = resolve_sources(
            [descriptor],
            client=client,
            cache_root=cache_root,
            raw_local_root=raw_local_root,
        )[0]
        candidates, episode_report, window_rows = audit_source_windows(source)
        return candidate_ledger(candidates), episode_report, window_rows
    with tempfile.TemporaryDirectory(
        prefix=f"task278-census-{descriptor.ordinal:05d}-",
        dir=cache_root,
    ) as temporary:
        source = resolve_sources(
            [descriptor],
            client=client,
            cache_root=Path(temporary),
        )[0]
        candidates, episode_report, window_rows = audit_source_windows(source)
        return candidate_ledger(candidates), episode_report, window_rows


def _initialize_census_process(aws_profile: str | None) -> None:
    global _CENSUS_PROCESS_CLIENT
    _CENSUS_PROCESS_CLIENT = create_s3_client(aws_profile)


def _audit_descriptor_process(
    descriptor: SourceDescriptor,
    *,
    cache_root: Path,
    raw_local_root: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    if _CENSUS_PROCESS_CLIENT is None:
        raise RuntimeError("full-census process has no initialized S3 client")
    return _audit_descriptor_bounded(
        descriptor,
        client=_CENSUS_PROCESS_CLIENT,
        cache_root=cache_root,
        raw_local_root=raw_local_root,
    )


def stream_full_candidate_census(
    descriptors: Iterable[SourceDescriptor],
    *,
    cache_root: Path,
    artifact_root: Path,
    raw_local_root: Path | None = None,
    workers: int = 1,
    aws_profile: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Audit the complete catalog with bounded local storage and exact JSONL ledgers."""

    if not 1 <= workers <= 64:
        raise ValueError("inventory workers must be between 1 and 64")
    ordered = sorted(descriptors, key=lambda item: item.ordinal)
    cache_root.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)
    candidate_path = artifact_root / "candidate-ledger.jsonl"
    window_path = artifact_root / "window-audit.jsonl"
    episode_path = artifact_root / "episode-audit.jsonl"
    if any(path.exists() for path in (candidate_path, window_path, episode_path)):
        raise FileExistsError("full-census artifacts already exist; use a fresh output root")

    candidate_rows = 0
    window_rows_count = 0
    episode_rows = 0
    counts: dict[str, int] = {}
    rejection_counts: dict[str, int] = {}
    structural_windows = 0
    blocked_windows = 0
    prompt_incompatible = 0

    def submit_one(
        executor: ProcessPoolExecutor, descriptor: SourceDescriptor
    ) -> Future[tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]]:
        return executor.submit(
            _audit_descriptor_process,
            descriptor,
            cache_root=cache_root,
            raw_local_root=raw_local_root,
        )

    with (
        candidate_path.open("xb") as candidate_file,
        window_path.open("xb") as window_file,
        episode_path.open("xb") as episode_file,
        ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_census_process,
            initargs=(aws_profile,),
        ) as executor,
    ):
        pending: deque[
            Future[
                tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]
            ]
        ] = deque()
        iterator = iter(ordered)
        for _ in range(min(len(ordered), workers * 2)):
            pending.append(submit_one(executor, next(iterator)))
        while pending:
            candidate_ledger_rows, episode_report, window_rows = pending.popleft().result()
            try:
                pending.append(submit_one(executor, next(iterator)))
            except StopIteration:
                pass
            for row in candidate_ledger_rows:
                candidate_file.write(_canonical_jsonl_row(row))
                candidate_rows += 1
                key = f"{row['freeze_length']}:{row['action_category']}"
                counts[key] = counts.get(key, 0) + 1
            for row in window_rows:
                window_file.write(_canonical_jsonl_row(row))
                window_rows_count += 1
            episode_file.write(_canonical_jsonl_row(episode_report))
            episode_rows += 1
            structural_windows += int(episode_report["structural_windows"])
            blocked_windows += int(episode_report["blocked_windows"])
            prompt_incompatible += int(
                episode_report["prompt_incompatible_windows"]
            )
            for reason, count in episode_report["rejections_by_reason"].items():
                rejection_counts[reason] = (
                    rejection_counts.get(reason, 0) + int(count)
                )

    if episode_rows != len(ordered):
        raise ValueError("full census did not audit every source episode")
    if candidate_rows + blocked_windows != structural_windows:
        raise ValueError("candidate/blocked structural census does not balance")
    if window_rows_count != structural_windows:
        raise ValueError("window audit ledger is incomplete")
    census = {
        "schema": "task278-candidate-census/2",
        "raw_episode_count": episode_rows,
        "candidate_count": candidate_rows,
        "structural_window_count": structural_windows,
        "blocked_window_count": blocked_windows,
        "unknown_window_count": 0,
        "prompt_incompatible_window_count": prompt_incompatible,
        "window_frames": config.WINDOW_FRAMES,
        "window_stride": config.WINDOW_STRIDE,
        "counts_by_freeze_length_and_action_category": dict(sorted(counts.items())),
        "counts_by_rejection_reason": dict(sorted(rejection_counts.items())),
    }
    artifacts = {
        "candidate_ledger": _artifact_identity(candidate_path, rows=candidate_rows),
        "window_audit": _artifact_identity(window_path, rows=window_rows_count),
        "episode_audit": _artifact_identity(episode_path, rows=episode_rows),
    }
    return census, artifacts


def load_selection(
    path: Path, candidates: list[Candidate]
) -> list[tuple[Candidate, str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != "task278-gate-b-selection/2":
        raise ValueError("unexpected Gate B selection schema")
    if value.get("sample_count") != 8 or len(value.get("samples", [])) != 8:
        raise ValueError("Gate B selection must contain exactly eight samples")
    by_id = {candidate.sample_id: candidate for candidate in candidates}
    selected: list[tuple[Candidate, str]] = []
    for row in value["samples"]:
        sample_id = str(row["sample_id"])
        if sample_id not in by_id:
            raise ValueError(f"selection references unknown sample: {sample_id}")
        candidate = by_id[sample_id]
        frozen = candidate.selection_record(str(row["selection_reason"]))
        if row != frozen:
            raise ValueError(f"selection row drift: {sample_id}")
        selected.append((candidate, str(row["selection_reason"])))
    if len({candidate.sample_id for candidate, _ in selected}) != 8:
        raise ValueError("Gate B selection contains duplicate samples")
    return selected


def selection_episode_ids(path: Path) -> tuple[str, ...]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != "task278-gate-b-selection/2":
        raise ValueError("unexpected Gate B selection schema")
    rows = value.get("samples")
    if value.get("sample_count") != 8 or not isinstance(rows, list) or len(rows) != 8:
        raise ValueError("Gate B selection must contain exactly eight samples")
    episode_ids = tuple(str(row["episode_id"]) for row in rows)
    if len(set(episode_ids)) != 8:
        raise ValueError("Gate B selection must cover eight distinct source episodes")
    return episode_ids


def candidate_ledger(candidates: Iterable[Candidate]) -> list[dict[str, Any]]:
    rows = []
    for item in candidates:
        rows.append(
            {
                "sample_id": item.sample_id,
                "candidate_index": item.index,
                "episode_id": item.source.episode_id,
                "source_ordinal": item.source.ordinal,
                "structural_window_index": item.structural_window_index,
                "window_start_frame": item.window_start,
                "window_end_frame_exclusive": item.window_end,
                "freeze_start_frame": item.freeze_start,
                "freeze_end_frame_exclusive": item.freeze_end,
                "freeze_length": item.freeze_length,
                "action_category": item.action_category,
                "dominant_keys": list(item.dominant_keys),
                "interval_mean_mad": round(item.interval_mean_mad, 9),
                "interval_min_mad": round(item.interval_min_mad, 9),
                "action_rle_segments": len(action_rle(item.window_masks)),
            }
        )
    return rows

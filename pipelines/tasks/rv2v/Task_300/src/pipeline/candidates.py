"""Deterministic Task 300 source validation and candidate-manifest construction."""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from numbers import Number
from pathlib import Path
from typing import Any

import boto3
import ijson

from .config import (
    ALLOWED_SPLITS,
    CANDIDATE_MANIFEST_SCHEMA,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    SOURCE_INVENTORY_SCHEMA,
    SOURCE_INVENTORY_SHA256,
)

FRAME_NAME = re.compile(r"^(P\d{2}_\d{2,3})_frame_(\d{10})\.(?:png|jpg)$")
VIDEO_ID = re.compile(r"^P\d{2}_\d{2,3}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class SourceAsset:
    uri: str
    bytes: int
    sha256: str | None
    etag: str
    version_id: str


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
    start_frame: int
    end_frame: int
    frame_count: int
    min_entities_per_frame: int
    max_entities_per_frame: int
    unique_class_count: int
    max_components_per_annotation: int
    max_label_characters: int
    has_duplicate_name_frame: bool
    has_hand_or_glove: bool
    has_generated_frame: bool
    has_filtered_ground_truth_frame: bool
    crosses_subsequence_boundary: bool
    has_degenerate_segment: bool
    has_out_of_bounds_vertex: bool


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_asset(value: Any, field: str) -> SourceAsset:
    expected = {"uri", "bytes", "sha256", "etag", "version_id"}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"invalid source asset fields: {field}")
    if not isinstance(value["uri"], str) or not value["uri"].startswith("s3://"):
        raise ValueError(f"invalid source URI: {field}")
    if not isinstance(value["bytes"], int) or value["bytes"] <= 0:
        raise ValueError(f"invalid source size: {field}")
    if value["sha256"] is not None and (
        not isinstance(value["sha256"], str) or not SHA256.fullmatch(value["sha256"])
    ):
        raise ValueError(f"invalid source SHA-256: {field}")
    if not isinstance(value["etag"], str) or not value["etag"]:
        raise ValueError(f"invalid source ETag: {field}")
    if not isinstance(value["version_id"], str) or not value["version_id"]:
        raise ValueError(f"missing source VersionId: {field}")
    return SourceAsset(**value)


def load_source_inventory(path: Path) -> list[SourceRecord]:
    if sha256_file(path) != SOURCE_INVENTORY_SHA256:
        raise ValueError("source inventory SHA-256 mismatch")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != SOURCE_INVENTORY_SCHEMA:
        raise ValueError("source inventory schema mismatch")
    records: list[SourceRecord] = []
    for number, item in enumerate(data.get("records", [])):
        split = item.get("split")
        video_id = item.get("video_id")
        if (
            split not in ALLOWED_SPLITS
            or not isinstance(video_id, str)
            or not VIDEO_ID.fullmatch(video_id)
        ):
            raise ValueError(f"invalid source record {number}")
        records.append(
            SourceRecord(
                split=split,
                video_id=video_id,
                video=_load_asset(item.get("video"), f"{video_id}.video"),
                sparse_annotations=_load_asset(
                    item.get("sparse_annotations"), f"{video_id}.sparse_annotations"
                ),
                dense_annotations=_load_asset(
                    item.get("dense_annotations"), f"{video_id}.dense_annotations"
                ),
                sparse_rgb=_load_asset(item.get("sparse_rgb"), f"{video_id}.sparse_rgb"),
            )
        )
    expected_order = sorted(
        records, key=lambda record: (ALLOWED_SPLITS.index(record.split), record.video_id)
    )
    if records != expected_order or len({record.video_id for record in records}) != len(records):
        raise ValueError("source records must be uniquely and canonically ordered")
    if len(records) != 156:
        raise ValueError(f"expected 156 source records, found {len(records)}")
    return records


def frame_number(name: Any, expected_video_id: str) -> int:
    if not isinstance(name, str):
        raise ValueError("dense frame name is not a string")
    match = FRAME_NAME.fullmatch(name)
    if not match or match.group(1) != expected_video_id:
        raise ValueError(f"invalid dense frame name: {name!r}")
    return int(match.group(2))


def load_anchor_subsequences(path: Path, expected_video_id: str) -> dict[int, str]:
    sparse_data = json.loads(path.read_text(encoding="utf-8"))
    anchor_subsequences: dict[int, str] = {}
    for sparse_frame in sparse_data.get("video_annotations", []):
        image = sparse_frame.get("image")
        if not isinstance(image, dict):
            raise ValueError(f"invalid sparse image record: {expected_video_id}")
        number = frame_number(image.get("name"), expected_video_id)
        subsequence = image.get("subsequence")
        if not isinstance(subsequence, str) or not subsequence:
            raise ValueError(f"missing sparse subsequence: {expected_video_id}/{number}")
        if number in anchor_subsequences:
            raise ValueError(f"duplicate sparse frame: {expected_video_id}/{number}")
        anchor_subsequences[number] = subsequence
    return anchor_subsequences


def iter_dense_interpolations(path: Path) -> Iterator[list[dict[str, Any]]]:
    """Yield each contiguous interpolation group without loading the full JSON."""

    with zipfile.ZipFile(path) as archive:
        members = [item for item in archive.infolist() if item.filename.endswith(".json")]
        if len(members) != 1:
            raise ValueError(f"expected one dense JSON member in {path}")
        with archive.open(members[0]) as stream:
            current_id: str | None = None
            current: list[dict[str, Any]] = []
            seen: set[str] = set()
            for frame in ijson.items(stream, "video_annotations.item"):
                image = frame.get("image")
                interpolation = image.get("interpolation") if isinstance(image, dict) else None
                if not isinstance(interpolation, str) or not interpolation:
                    raise ValueError(f"missing interpolation ID in {path}")
                if current_id is None:
                    current_id = interpolation
                elif interpolation != current_id:
                    if interpolation in seen:
                        raise ValueError(
                            f"interpolation is not contiguous in {path}: {interpolation}"
                        )
                    seen.add(current_id)
                    yield current
                    current_id = interpolation
                    current = []
                current.append(frame)
            if current:
                yield current


def _valid_polygon(segment: Any) -> tuple[bool, bool]:
    if not isinstance(segment, list) or len(segment) < 3:
        return False, False
    out_of_bounds = False
    for vertex in segment:
        if not isinstance(vertex, list) or len(vertex) != 2:
            return False, False
        x, y = vertex
        if not isinstance(x, Number) or not isinstance(y, Number):
            return False, False
        if not math.isfinite(float(x)) or not math.isfinite(float(y)):
            return False, False
        out_of_bounds |= not (0 <= float(x) < FRAME_WIDTH and 0 <= float(y) < FRAME_HEIGHT)
    return True, out_of_bounds


def _assess_group(
    frames: list[dict[str, Any]],
    split: str,
    video_id: str,
    anchor_subsequences: dict[int, str] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    reasons: set[str] = set()
    interpolation_id = ""
    numbers: list[int] = []
    entity_counts: list[int] = []
    class_ids: set[int] = set()
    max_components = 0
    max_label_characters = 0
    duplicate_name = False
    has_hand_or_glove = False
    observed_types: set[int] = set()
    has_degenerate_segment = False
    out_of_bounds = False

    for frame in frames:
        image = frame.get("image")
        if not isinstance(image, dict):
            reasons.add("invalid_image_record")
            continue
        if image.get("video") != video_id:
            reasons.add("video_id_mismatch")
        observed_interpolation = image.get("interpolation")
        if not isinstance(observed_interpolation, str) or not observed_interpolation:
            reasons.add("invalid_interpolation_id")
        elif not interpolation_id:
            interpolation_id = observed_interpolation
        elif observed_interpolation != interpolation_id:
            reasons.add("mixed_interpolation_id")
        try:
            numbers.append(frame_number(image.get("name"), video_id))
        except ValueError:
            reasons.add("invalid_frame_name")

        annotations = frame.get("annotations")
        if not isinstance(annotations, list) or not annotations:
            reasons.add("empty_annotation_frame")
            entity_counts.append(0)
            continue
        entity_counts.append(len(annotations))
        names: list[str] = []
        for annotation in annotations:
            if not isinstance(annotation, dict):
                reasons.add("invalid_annotation_record")
                continue
            name = annotation.get("name")
            class_id = annotation.get("class_id")
            segments = annotation.get("segments")
            annotation_type = annotation.get("type")
            if not isinstance(name, str) or not name or name != " ".join(name.split()):
                reasons.add("invalid_entity_name")
            else:
                names.append(name)
                max_label_characters = max(max_label_characters, len(name))
                lower = name.lower()
                has_hand_or_glove |= "hand" in lower or "glove" in lower
            if not isinstance(class_id, int) or class_id < 0:
                reasons.add("invalid_class_id")
            else:
                class_ids.add(class_id)
            if annotation_type not in {0, 1}:
                reasons.add("invalid_annotation_type")
            else:
                observed_types.add(annotation_type)
            if not isinstance(segments, list) or not segments:
                reasons.add("empty_annotation_geometry")
                continue
            valid_components = 0
            for segment in segments:
                if isinstance(segment, list) and len(segment) < 3:
                    has_degenerate_segment = True
                    continue
                valid, outside = _valid_polygon(segment)
                if not valid:
                    reasons.add("invalid_polygon")
                else:
                    valid_components += 1
                    out_of_bounds |= outside
            if valid_components == 0:
                reasons.add("empty_annotation_geometry")
            max_components = max(max_components, valid_components)
        duplicate_name |= len(names) != len(set(names))

    if not numbers:
        reasons.add("no_valid_frame_numbers")
    elif numbers != list(range(numbers[0], numbers[-1] + 1)):
        reasons.add("dense_frame_sequence_not_contiguous")
    crosses_subsequence_boundary = False
    if numbers and anchor_subsequences is not None:
        start_subsequence = anchor_subsequences.get(numbers[0])
        end_subsequence = anchor_subsequences.get(numbers[-1])
        if not start_subsequence or not end_subsequence:
            reasons.add("missing_sparse_anchor_subsequence")
        else:
            crosses_subsequence_boundary = start_subsequence != end_subsequence

    if reasons:
        return None, sorted(reasons)
    candidate_id = f"{split}/{video_id}/{interpolation_id}/{numbers[0]}-{numbers[-1]}"
    return {
        "candidate_id": candidate_id,
        "split": split,
        "video_id": video_id,
        "interpolation_id": interpolation_id,
        "start_frame": numbers[0],
        "end_frame": numbers[-1],
        "frame_count": len(numbers),
        "min_entities_per_frame": min(entity_counts),
        "max_entities_per_frame": max(entity_counts),
        "unique_class_count": len(class_ids),
        "max_components_per_annotation": max_components,
        "max_label_characters": max_label_characters,
        "has_duplicate_name_frame": duplicate_name,
        "has_hand_or_glove": has_hand_or_glove,
        "has_generated_frame": 0 in observed_types,
        "has_filtered_ground_truth_frame": 1 in observed_types,
        "crosses_subsequence_boundary": crosses_subsequence_boundary,
        "has_degenerate_segment": has_degenerate_segment,
        "has_out_of_bounds_vertex": out_of_bounds,
    }, []


def _assess_source(
    arguments: tuple[SourceRecord, str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
    """Assess one source independently for deterministic bounded concurrency."""

    record, dense_cache_name, sparse_cache_name = arguments
    dense_cache = Path(dense_cache_name)
    sparse_cache = Path(sparse_cache_name)
    archive = dense_cache / f"{record.video_id}_interpolations.zip"
    sparse_path = sparse_cache / f"{record.video_id}.json"
    if not archive.is_file():
        raise FileNotFoundError(f"missing dense archive: {archive}")
    if not sparse_path.is_file():
        raise FileNotFoundError(f"missing sparse annotation: {sparse_path}")
    if archive.stat().st_size != record.dense_annotations.bytes:
        raise ValueError(f"dense archive size mismatch: {archive}")
    if record.dense_annotations.sha256 is None:
        raise ValueError(f"dense archive lacks SHA-256: {record.video_id}")
    if sha256_file(archive) != record.dense_annotations.sha256:
        raise ValueError(f"dense archive SHA-256 mismatch: {archive}")
    if sparse_path.stat().st_size != record.sparse_annotations.bytes:
        raise ValueError(f"sparse annotation size mismatch: {sparse_path}")
    if record.sparse_annotations.sha256 is None:
        raise ValueError(f"sparse annotation lacks SHA-256: {record.video_id}")
    if sha256_file(sparse_path) != record.sparse_annotations.sha256:
        raise ValueError(f"sparse annotation SHA-256 mismatch: {sparse_path}")
    anchor_subsequences = load_anchor_subsequences(sparse_path, record.video_id)

    assessed = 0
    eligible: list[dict[str, Any]] = []
    rejection_counts: dict[str, int] = {}
    for frames in iter_dense_interpolations(archive):
        assessed += 1
        candidate, reasons = _assess_group(
            frames,
            record.split,
            record.video_id,
            anchor_subsequences,
        )
        if candidate is None:
            for reason in reasons:
                rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        else:
            eligible.append(candidate)
    summary = {
        "split": record.split,
        "video_id": record.video_id,
        "assessed_intervals": assessed,
        "eligible_intervals": len(eligible),
    }
    return summary, eligible, rejection_counts


def build_candidate_manifest(
    source_inventory: Path,
    dense_cache: Path,
    sparse_cache: Path,
    *,
    concurrency: int = 1,
) -> dict[str, Any]:
    if not 1 <= concurrency <= 8:
        raise ValueError("concurrency must be in [1, 8]")
    records = load_source_inventory(source_inventory)
    work = [(record, str(dense_cache), str(sparse_cache)) for record in records]
    executor: ProcessPoolExecutor | None = None
    if concurrency == 1:
        results = map(_assess_source, work)
    else:
        executor = ProcessPoolExecutor(max_workers=concurrency)
        results = executor.map(_assess_source, work)

    candidates: list[dict[str, Any]] = []
    rejection_counts: dict[str, int] = {}
    source_summaries: list[dict[str, Any]] = []
    assessed_total = 0
    try:
        for summary, eligible, source_rejections in results:
            source_summaries.append(summary)
            assessed_total += int(summary["assessed_intervals"])
            candidates.extend(eligible)
            for reason, count in source_rejections.items():
                rejection_counts[reason] = rejection_counts.get(reason, 0) + count
    finally:
        if executor is not None:
            executor.shutdown()

    candidates.sort(
        key=lambda item: (
            ALLOWED_SPLITS.index(item["split"]),
            item["video_id"],
            item["start_frame"],
            item["interpolation_id"],
        )
    )
    frozen = [Candidate(index=index, **item) for index, item in enumerate(candidates)]
    return {
        "schema_version": CANDIDATE_MANIFEST_SCHEMA,
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "order": "split train then val, video_id lexical, start_frame, interpolation_id",
        "summary": {
            "source_videos": len(records),
            "assessed_intervals": assessed_total,
            "eligible_intervals": len(frozen),
            "eligible_frames_including_anchors": sum(item.frame_count for item in frozen),
            "rejection_counts": dict(sorted(rejection_counts.items())),
        },
        "sources": source_summaries,
        "candidates": [asdict(item) for item in frozen],
    }


def load_candidate_manifest(path: Path) -> list[Candidate]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != CANDIDATE_MANIFEST_SCHEMA:
        raise ValueError("candidate manifest schema mismatch")
    if data.get("source_inventory_sha256") != SOURCE_INVENTORY_SHA256:
        raise ValueError("candidate manifest source identity mismatch")
    candidates = [Candidate(**item) for item in data.get("candidates", [])]
    if [item.index for item in candidates] != list(range(len(candidates))):
        raise ValueError("candidate indices must be continuous from zero")
    if len({item.candidate_id for item in candidates}) != len(candidates):
        raise ValueError("candidate IDs are not unique")
    expected = sorted(
        candidates,
        key=lambda item: (
            ALLOWED_SPLITS.index(item.split),
            item.video_id,
            item.start_frame,
            item.interpolation_id,
        ),
    )
    if candidates != expected:
        raise ValueError("candidate manifest order mismatch")
    return candidates


def load_dense_interpolation(path: Path, interpolation_id: str) -> list[dict[str, Any]]:
    for frames in iter_dense_interpolations(path):
        observed = str(frames[0]["image"]["interpolation"])
        if observed == interpolation_id:
            return frames
    raise ValueError(f"dense interpolation not found: {interpolation_id}")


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
    try:
        with temporary.open("wb") as stream:
            client.download_fileobj(
                Bucket=bucket,
                Key=key,
                Fileobj=stream,
                ExtraArgs={"VersionId": asset.version_id},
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


def write_canonical_json(data: Any, destination: Path) -> str:
    text = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload = (text + "\n").encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.partial")
    if temporary.exists() or destination.exists():
        raise FileExistsError(f"refusing to overwrite manifest: {destination}")
    temporary.write_bytes(payload)
    temporary.rename(destination)
    return hashlib.sha256(payload).hexdigest()

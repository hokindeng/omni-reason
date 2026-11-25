"""Pinned MOSEv2 Raw preparation and deterministic candidate inventory."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from .config import (
    BOUNDARY_SEARCH_RADIUS_FRAMES,
    EXPECTED_CANDIDATE_INVENTORY_SHA256,
    EXPECTED_ELIGIBLE_CANDIDATES,
    EXPECTED_ELIGIBLE_SOURCE_FRAMES,
    EXPECTED_ELIGIBLE_TRACKS,
    EXPECTED_SOURCE_OBJECT_TRACKS,
    EXPECTED_STRUCTURAL_CANDIDATES,
    EXPECTED_TRAIN_VIDEOS,
    MAX_SPLIT_WINDOW_FRAMES,
    META_TRAIN,
    MIN_SPLIT_WINDOW_FRAMES,
    SOURCE_REVISION,
    TARGET_WINDOW_FRAMES,
    TRAIN_ARCHIVE_PARTS,
)


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    source_object_ordinal: int
    video_id: str
    object_id: int
    track_segment_index: int
    track_segment_count: int
    frame_names: tuple[str, ...]
    source_frame_count: int
    source_frame_names_sha256: str
    window_start: int
    nominal_window_start: int
    boundary_displacement: int
    window_visible_frames: int
    marker_pixels: int
    native_width: int
    native_height: int
    rgb_dir: Path
    mask_dir: Path

    @property
    def frame_names_sha256(self) -> str:
        return _frame_names_digest(self.frame_names)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _frame_names_digest(frame_names: tuple[str, ...]) -> str:
    payload = "\n".join(frame_names).encode("utf-8") + b"\n"
    return hashlib.sha256(payload).hexdigest()


def _structural_partition(frame_count: int) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    count = max(1, math.floor(frame_count / TARGET_WINDOW_FRAMES + 0.5))
    quotient, remainder = divmod(frame_count, count)
    lengths = tuple(
        quotient + (1 if index < remainder else 0) for index in range(count)
    )
    cuts: list[int] = []
    position = 0
    for length in lengths[:-1]:
        position += length
        cuts.append(position)
    return count, lengths, tuple(cuts)


def _complete_visible_partition(
    frame_count: int, areas: list[int]
) -> tuple[tuple[int, ...], int] | None:
    """Return all visible starts nearest the uniform cuts, or reject the track."""
    structural_count, _, nominal_cuts = _structural_partition(frame_count)
    if structural_count == 1:
        return (), 0

    # State maps the latest cut to (total displacement, complete cut tuple).
    # Every nominal boundary must be retained. Ties choose lexicographically
    # earlier cuts, matching the frozen census.
    states: dict[int, tuple[int, tuple[int, ...]]] = {0: (0, ())}
    for nominal in nominal_cuts:
        start = max(1, nominal - BOUNDARY_SEARCH_RADIUS_FRAMES)
        end = min(frame_count - 1, nominal + BOUNDARY_SEARCH_RADIUS_FRAMES)
        positions = [
            position for position in range(start, end + 1) if areas[position] > 0
        ]
        next_states: dict[int, tuple[int, tuple[int, ...]]] = {}
        for position in positions:
            best: tuple[int, tuple[int, ...]] | None = None
            for previous_position, state in states.items():
                segment_length = position - previous_position
                if not (
                    MIN_SPLIT_WINDOW_FRAMES
                    <= segment_length
                    <= MAX_SPLIT_WINDOW_FRAMES
                ):
                    continue
                proposed = (
                    state[0] + abs(position - nominal),
                    state[1] + (position,),
                )
                if best is None or proposed < best:
                    best = proposed
            if best is not None:
                next_states[position] = best
        states = next_states
        if not states:
            return None

    complete = [
        state
        for position, state in states.items()
        if MIN_SPLIT_WINDOW_FRAMES
        <= frame_count - position
        <= MAX_SPLIT_WINDOW_FRAMES
    ]
    if not complete:
        return None
    displacement, cuts = min(complete)
    return cuts, displacement


def _parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def _download_exact(
    descriptor: dict[str, Any], destination: Path, profile: str | None
) -> None:
    if destination.is_file():
        if destination.stat().st_size != int(descriptor["bytes"]):
            raise ValueError(f"cached Raw byte mismatch: {destination}")
        if sha256_file(destination) != descriptor["sha256"]:
            raise ValueError(f"cached Raw SHA-256 mismatch: {destination}")
        return

    import boto3

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        raise ValueError(f"preserved partial download requires inspection: {partial}")
    bucket, key = _parse_s3(str(descriptor["uri"]))
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    session.client("s3").download_file(
        bucket,
        key,
        str(partial),
        ExtraArgs={"VersionId": str(descriptor["version_id"])},
    )
    if partial.stat().st_size != int(descriptor["bytes"]):
        raise ValueError(f"downloaded Raw byte mismatch: {destination}")
    if sha256_file(partial) != descriptor["sha256"]:
        raise ValueError(f"downloaded Raw SHA-256 mismatch: {destination}")
    partial.replace(destination)


def prepare_raw_cache(
    cache_dir: Path, raw_root: Path, profile: str | None = None
) -> dict[str, Any]:
    """Download exact Raw versions and stream-extract train into a new root."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_dir / str(META_TRAIN["filename"])
    _download_exact(META_TRAIN, metadata_path, profile)
    part_paths: list[Path] = []
    for descriptor in TRAIN_ARCHIVE_PARTS:
        path = cache_dir / str(descriptor["filename"])
        _download_exact(descriptor, path, profile)
        part_paths.append(path)

    marker = raw_root / ".TASK182_RAW_PREPARED.json"
    if marker.is_file():
        record = json.loads(marker.read_text(encoding="utf-8"))
        if (
            record.get("source_revision") == SOURCE_REVISION
            and (raw_root / "meta_train.json").is_file()
            and (raw_root / "train/JPEGImages").is_dir()
            and (raw_root / "train/Annotations").is_dir()
        ):
            return record
        raise ValueError(f"existing Raw root has an invalid preparation marker: {raw_root}")
    if raw_root.exists():
        raise ValueError(f"Raw root exists without a valid preparation marker: {raw_root}")

    partial_root = raw_root.with_name(f".{raw_root.name}.partial-{os.getpid()}")
    if partial_root.exists():
        raise ValueError(f"preserved partial extraction requires inspection: {partial_root}")
    partial_root.mkdir(parents=True)
    process = subprocess.Popen(
        ["tar", "-xzf", "-", "-C", str(partial_root)], stdin=subprocess.PIPE
    )
    assert process.stdin is not None
    try:
        for path in part_paths:
            with path.open("rb") as handle:
                shutil.copyfileobj(handle, process.stdin, length=8 * 1024 * 1024)
        process.stdin.close()
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f"MOSEv2 train archive extraction failed: {return_code}")
        shutil.copyfile(metadata_path, partial_root / "meta_train.json")
        record = {
            "schema": "task182-raw-preparation/1",
            "source_revision": SOURCE_REVISION,
            "meta_train_sha256": META_TRAIN["sha256"],
            "archive_parts": [
                {
                    "filename": item["filename"],
                    "bytes": item["bytes"],
                    "sha256": item["sha256"],
                    "version_id": item["version_id"],
                }
                for item in TRAIN_ARCHIVE_PARTS
            ],
        }
        (partial_root / ".TASK182_RAW_PREPARED.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        partial_root.rename(raw_root)
        return record
    except Exception:
        if process.poll() is None:
            process.kill()
        shutil.rmtree(partial_root, ignore_errors=True)
        raise


def _resolve_layout(raw_root: Path) -> tuple[Path, Path]:
    candidates = (
        (raw_root / "meta_train.json", raw_root / "train"),
        (raw_root / "meta_train.json", raw_root),
    )
    for metadata_path, split_root in candidates:
        if (
            metadata_path.is_file()
            and (split_root / "JPEGImages").is_dir()
            and (split_root / "Annotations").is_dir()
        ):
            return metadata_path, split_root
    raise FileNotFoundError(
        "Raw root must contain meta_train.json and train/JPEGImages + train/Annotations"
    )


def load_candidates(
    raw_root: Path,
    *,
    require_full_source: bool = True,
    require_frozen_eligible_count: bool = True,
) -> tuple[list[Candidate], dict[str, Any]]:
    metadata_path, split_root = _resolve_layout(raw_root)
    if require_full_source and sha256_file(metadata_path) != META_TRAIN["sha256"]:
        raise ValueError("meta_train.json does not match the pinned source revision")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    videos = metadata.get("videos")
    if not isinstance(videos, dict) or not videos:
        raise ValueError("meta_train.json has no videos object")

    discovered: list[dict[str, Any]] = []
    included_videos = 0
    scanned_source_tracks = 0
    declared_source_tracks = 0
    structural_candidate_count = 0
    eligible_track_count = 0
    eligible_source_frames = 0
    exclusions = {
        "exact_one_frame_track": 0,
        "no_complete_visible_boundary_partition": 0,
    }
    excluded_tracks: list[dict[str, Any]] = []
    for video_id in sorted(videos, key=lambda value: value.encode("utf-8")):
        record = videos[video_id]
        frame_names = tuple(str(value) for value in record.get("frames", []))
        object_ids = record.get("objects", [])
        normalized_ids = sorted({int(value) for value in object_ids})
        if len(normalized_ids) != len(object_ids) or any(value <= 0 for value in normalized_ids):
            raise ValueError(f"invalid or duplicate object IDs: {video_id}")
        source_ordinals = {
            object_id: declared_source_tracks + index
            for index, object_id in enumerate(normalized_ids)
        }
        declared_source_tracks += len(normalized_ids)
        rgb_dir = split_root / "JPEGImages" / video_id
        mask_dir = split_root / "Annotations" / video_id
        if not rgb_dir.is_dir() or not mask_dir.is_dir():
            if require_full_source:
                raise FileNotFoundError(f"missing source video directory: {video_id}")
            continue
        included_videos += 1
        if not frame_names or len(frame_names) != int(record.get("length", -1)):
            raise ValueError(f"metadata frame count mismatch: {video_id}")
        width = int(record.get("width", 0))
        height = int(record.get("height", 0))
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid source geometry: {video_id}")
        areas = {object_id: [] for object_id in normalized_ids}
        for frame_name in frame_names:
            rgb_path = rgb_dir / frame_name
            mask_path = mask_dir / Path(frame_name).with_suffix(".png").name
            if not rgb_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(
                    f"missing aligned source frame: {rgb_path} / {mask_path}"
                )
            mask = np.asarray(Image.open(mask_path))
            if mask.shape != (height, width):
                raise ValueError(f"mask geometry mismatch: {video_id}/{frame_name}")
            labels, counts = np.unique(mask, return_counts=True)
            observed = {
                int(label): int(count)
                for label, count in zip(labels, counts, strict=True)
                if int(label) != 0
            }
            unexpected = sorted(set(observed) - set(normalized_ids))
            if unexpected:
                raise ValueError(
                    f"mask contains undeclared object IDs: {video_id}: {unexpected}"
                )
            for object_id in normalized_ids:
                areas[object_id].append(observed.get(object_id, 0))

        present = {object_id for object_id in normalized_ids if areas[object_id][0] > 0}
        missing = [value for value in normalized_ids if value not in present]
        if missing:
            raise ValueError(f"objects absent from first-frame marker mask: {video_id}: {missing}")
        scanned_source_tracks += len(normalized_ids)
        source_frame_names_sha256 = _frame_names_digest(frame_names)
        for object_id in normalized_ids:
            source_object_ordinal = source_ordinals[object_id]
            frame_count = len(frame_names)
            if frame_count == 1:
                exclusions["exact_one_frame_track"] += 1
                excluded_tracks.append(
                    {
                        "source_object_ordinal": source_object_ordinal,
                        "video_id": video_id,
                        "object_id": object_id,
                        "source_frame_count": frame_count,
                        "reason": "exact_one_frame_track",
                    }
                )
                continue
            object_areas = areas[object_id]
            structural_count, _, nominal_cuts = _structural_partition(frame_count)
            structural_candidate_count += structural_count
            partition = _complete_visible_partition(frame_count, object_areas)
            if partition is None:
                exclusions["no_complete_visible_boundary_partition"] += 1
                excluded_tracks.append(
                    {
                        "source_object_ordinal": source_object_ordinal,
                        "video_id": video_id,
                        "object_id": object_id,
                        "source_frame_count": frame_count,
                        "structural_count": structural_count,
                        "nominal_cuts": list(nominal_cuts),
                        "reason": "no_complete_visible_boundary_partition",
                    }
                )
                continue
            actual_cuts, total_displacement = partition
            actual_boundaries = (0,) + actual_cuts + (frame_count,)
            nominal_boundaries = (0,) + nominal_cuts + (frame_count,)
            eligible_track_count += 1
            eligible_source_frames += frame_count
            for segment_index, (window_start, window_end) in enumerate(
                pairwise(actual_boundaries)
            ):
                nominal_window_start = nominal_boundaries[segment_index]
                window_names = frame_names[window_start:window_end]
                marker_pixels = object_areas[window_start]
                if marker_pixels <= 0:
                    raise ValueError("eligible segment starts without a selected-object mask")
                discovered.append(
                    {
                        "source_object_ordinal": source_object_ordinal,
                        "video_id": video_id,
                        "object_id": object_id,
                        "track_segment_index": segment_index,
                        "track_segment_count": structural_count,
                        "frame_names": window_names,
                        "source_frame_count": frame_count,
                        "source_frame_names_sha256": source_frame_names_sha256,
                        "window_start": window_start,
                        "nominal_window_start": nominal_window_start,
                        "boundary_displacement": window_start - nominal_window_start,
                        "window_visible_frames": sum(
                            pixels > 0 for pixels in object_areas[window_start:window_end]
                        ),
                        "marker_pixels": marker_pixels,
                        "native_width": width,
                        "native_height": height,
                        "rgb_dir": rgb_dir,
                        "mask_dir": mask_dir,
                    }
                )
            observed_displacement = sum(
                abs(cut - nominal)
                for cut, nominal in zip(actual_cuts, nominal_cuts)
            )
            if observed_displacement != total_displacement:
                raise ValueError("partition displacement accounting mismatch")

    candidates = [
        Candidate(ordinal=index, **values) for index, values in enumerate(discovered)
    ]
    expected_ordinals = list(range(len(candidates)))
    if [candidate.ordinal for candidate in candidates] != expected_ordinals:
        raise ValueError("eligible candidate ordinals are not continuous")
    order_keys = [
        (
            candidate.video_id.encode("utf-8"),
            candidate.object_id,
            candidate.track_segment_index,
        )
        for candidate in candidates
    ]
    if order_keys != sorted(order_keys):
        raise ValueError("eligible candidate order is not canonical")
    if require_full_source and (
        included_videos != EXPECTED_TRAIN_VIDEOS
        or declared_source_tracks != EXPECTED_SOURCE_OBJECT_TRACKS
        or scanned_source_tracks != EXPECTED_SOURCE_OBJECT_TRACKS
    ):
        raise ValueError(
            "full source census mismatch: "
            f"videos={included_videos}, declared_tracks={declared_source_tracks}, "
            f"scanned_tracks={scanned_source_tracks}"
        )
    if require_full_source and require_frozen_eligible_count:
        observed = (
            structural_candidate_count,
            eligible_track_count,
            eligible_source_frames,
            len(candidates),
        )
        expected = (
            EXPECTED_STRUCTURAL_CANDIDATES,
            EXPECTED_ELIGIBLE_TRACKS,
            EXPECTED_ELIGIBLE_SOURCE_FRAMES,
            EXPECTED_ELIGIBLE_CANDIDATES,
        )
        if observed != expected:
            raise ValueError(
                "eligible candidate census mismatch: "
                f"expected={expected}, observed={observed}"
            )
    if not candidates:
        raise ValueError("candidate inventory is empty")

    logical = [
        {
            "ordinal": item.ordinal,
            "source_object_ordinal": item.source_object_ordinal,
            "video_id": item.video_id,
            "object_id": item.object_id,
            "track_segment_index": item.track_segment_index,
            "track_segment_count": item.track_segment_count,
            "source_frame_count": item.source_frame_count,
            "source_frame_names_sha256": item.source_frame_names_sha256,
            "window_start": item.window_start,
            "window_end_exclusive": item.window_start + len(item.frame_names),
            "nominal_window_start": item.nominal_window_start,
            "boundary_displacement": item.boundary_displacement,
            "window_frame_count": len(item.frame_names),
            "window_frame_names_sha256": item.frame_names_sha256,
            "window_visible_frames": item.window_visible_frames,
            "marker_pixels": item.marker_pixels,
            "native_width": item.native_width,
            "native_height": item.native_height,
        }
        for item in candidates
    ]
    inventory = {
        "schema": "task182-source-inventory/2",
        "source_revision": SOURCE_REVISION,
        "require_full_source": require_full_source,
        "video_count": included_videos,
        "declared_source_object_tracks": declared_source_tracks,
        "scanned_source_object_tracks": scanned_source_tracks,
        "eligibility": {
            "target_window_frames": TARGET_WINDOW_FRAMES,
            "chunk_count": "max(1, floor(source_frame_count / 81 + 0.5))",
            "nominal_partition": (
                "contiguous uniform; earlier chunks receive remainder frames"
            ),
            "boundary_search_radius_frames": BOUNDARY_SEARCH_RADIUS_FRAMES,
            "boundary_start_requirement": (
                "selected object has at least one mask pixel"
            ),
            "boundary_tie_break": (
                "minimum total displacement, then lexicographically earlier cuts"
            ),
            "split_window_frame_bounds": [
                MIN_SPLIT_WINDOW_FRAMES,
                MAX_SPLIT_WINDOW_FRAMES,
            ],
            "track_failure_rule": "exclude the complete track; never merge chunks",
            "minimum_visible_frames": None,
            "minimum_visible_fraction": None,
            "minimum_marker_area": None,
            "candidate_order": [
                "train video_id UTF-8 byte order",
                "positive object_id numeric order",
                "track segment index numeric order",
                "continuous zero-based eligible ordinal assigned after all exclusions",
            ],
        },
        "exclusions": exclusions,
        "excluded_tracks": excluded_tracks,
        "structural_candidate_count": structural_candidate_count,
        "eligible_track_count": eligible_track_count,
        "eligible_source_frames": eligible_source_frames,
        "candidate_count": len(candidates),
        "candidate_count_frozen": True,
        "candidate_inventory_sha256": _canonical_digest(logical),
        "candidates": logical,
    }
    return candidates, inventory


def load_candidates_from_inventory(
    raw_root: Path,
    inventory_path: Path,
) -> tuple[list[Candidate], dict[str, Any]]:
    """Rehydrate the exact frozen full-source census without rescanning all masks."""
    metadata_path, split_root = _resolve_layout(raw_root)
    if sha256_file(metadata_path) != META_TRAIN["sha256"]:
        raise ValueError("meta_train.json does not match the pinned source revision")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    videos = metadata.get("videos")
    if not isinstance(videos, dict) or not videos:
        raise ValueError("meta_train.json has no videos object")

    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    expected_header = {
        "schema": "task182-source-inventory/2",
        "source_revision": SOURCE_REVISION,
        "require_full_source": True,
        "video_count": EXPECTED_TRAIN_VIDEOS,
        "declared_source_object_tracks": EXPECTED_SOURCE_OBJECT_TRACKS,
        "scanned_source_object_tracks": EXPECTED_SOURCE_OBJECT_TRACKS,
        "structural_candidate_count": EXPECTED_STRUCTURAL_CANDIDATES,
        "eligible_track_count": EXPECTED_ELIGIBLE_TRACKS,
        "eligible_source_frames": EXPECTED_ELIGIBLE_SOURCE_FRAMES,
        "candidate_count": EXPECTED_ELIGIBLE_CANDIDATES,
        "candidate_count_frozen": True,
        "candidate_inventory_sha256": EXPECTED_CANDIDATE_INVENTORY_SHA256,
    }
    for key, expected in expected_header.items():
        if inventory.get(key) != expected:
            raise ValueError(
                f"source inventory {key} mismatch: expected={expected!r}, "
                f"observed={inventory.get(key)!r}"
            )
    logical = inventory.get("candidates")
    if not isinstance(logical, list) or len(logical) != EXPECTED_ELIGIBLE_CANDIDATES:
        raise ValueError("source inventory candidates are incomplete")
    if _canonical_digest(logical) != EXPECTED_CANDIDATE_INVENTORY_SHA256:
        raise ValueError("source inventory canonical candidate digest mismatch")

    candidates: list[Candidate] = []
    for ordinal, item in enumerate(logical):
        if item.get("ordinal") != ordinal:
            raise ValueError("source inventory ordinals are not continuous")
        video_id = str(item["video_id"])
        record = videos.get(video_id)
        if not isinstance(record, dict):
            raise ValueError(f"source inventory contains unknown video: {video_id}")
        frame_names = tuple(str(value) for value in record.get("frames", []))
        source_frame_count = int(item["source_frame_count"])
        if len(frame_names) != source_frame_count:
            raise ValueError(f"source frame count mismatch: {video_id}")
        source_digest = _frame_names_digest(frame_names)
        if source_digest != item.get("source_frame_names_sha256"):
            raise ValueError(f"source frame-name digest mismatch: {video_id}")
        window_start = int(item["window_start"])
        window_end = int(item["window_end_exclusive"])
        if not 0 <= window_start < window_end <= source_frame_count:
            raise ValueError(
                f"source inventory window bounds are invalid: ordinal {ordinal}"
            )
        window_names = frame_names[window_start:window_end]
        if len(window_names) != int(item["window_frame_count"]):
            raise ValueError(f"window frame count mismatch: ordinal {ordinal}")
        if _frame_names_digest(window_names) != item.get(
            "window_frame_names_sha256"
        ):
            raise ValueError(f"window frame-name digest mismatch: ordinal {ordinal}")
        object_id = int(item["object_id"])
        object_ids = {int(value) for value in record.get("objects", [])}
        if object_id not in object_ids:
            raise ValueError(f"source inventory object is undeclared: {video_id}:{object_id}")
        rgb_dir = split_root / "JPEGImages" / video_id
        mask_dir = split_root / "Annotations" / video_id
        if not rgb_dir.is_dir() or not mask_dir.is_dir():
            raise FileNotFoundError(f"missing source video directory: {video_id}")
        candidates.append(
            Candidate(
                ordinal=ordinal,
                source_object_ordinal=int(item["source_object_ordinal"]),
                video_id=video_id,
                object_id=object_id,
                track_segment_index=int(item["track_segment_index"]),
                track_segment_count=int(item["track_segment_count"]),
                frame_names=window_names,
                source_frame_count=source_frame_count,
                source_frame_names_sha256=source_digest,
                window_start=window_start,
                nominal_window_start=int(item["nominal_window_start"]),
                boundary_displacement=int(item["boundary_displacement"]),
                window_visible_frames=int(item["window_visible_frames"]),
                marker_pixels=int(item["marker_pixels"]),
                native_width=int(item["native_width"]),
                native_height=int(item["native_height"]),
                rgb_dir=rgb_dir,
                mask_dir=mask_dir,
            )
        )
    order_keys = [
        (
            candidate.video_id.encode("utf-8"),
            candidate.object_id,
            candidate.track_segment_index,
        )
        for candidate in candidates
    ]
    if order_keys != sorted(order_keys):
        raise ValueError("source inventory candidate order is not canonical")
    return candidates, inventory


def candidate_as_dict(candidate: Candidate) -> dict[str, Any]:
    value = asdict(candidate)
    value["frame_names"] = list(candidate.frame_names)
    value["rgb_dir"] = str(candidate.rgb_dir)
    value["mask_dir"] = str(candidate.mask_dir)
    return value

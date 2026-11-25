"""Deterministic continuous-video SLAM loop-closure pipeline."""

from __future__ import annotations

import bisect
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import tarfile
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.base import (
    compute_sample_fingerprint,
    probe_video,
    resolve_clean_commit,
    validate_sample_directory,
)
from src.pipeline.config import (
    APPEARANCE_HISTOGRAM_WEIGHT,
    APPEARANCE_HOG_WEIGHT,
    APPEARANCE_LAYOUT_WEIGHT,
    APPEARANCE_MAX_PAIR_SCORE,
    APPEARANCE_METHOD,
    APPEARANCE_MIN_RUN3_SCORE,
    APPEARANCE_PAIRED_MAX_SCORE,
    APPEARANCE_PAIRED_MIN_RUN5_SCORE,
    EVENT_OUTPUT_FRAMES,
    EVENT_OUTPUT_INDEX,
    FPS,
    HEIGHT,
    MAXIMUM_POSITIVE_DISTANCE_METERS,
    MAXIMUM_POSITIVE_ORIENTATION_DEGREES,
    MAX_POSITIVES_PER_CURRENT,
    MINIMUM_CLEAR_NEGATIVE_DISTANCE_METERS,
    MINIMUM_GAP_SECONDS,
    NEGATIVE_COUNT,
    NEGATIVE_INTERVAL_LENGTHS,
    OUTPUT_FRAMES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    POSITIVE_COUNT,
    PROMPT,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
    TUM_ARCHIVES,
    WIDTH,
)


GREEN = (36, 214, 130)
RED = (255, 78, 96)
WHITE = (244, 248, 255)
BLACK = (5, 12, 22)


@dataclass(frozen=True)
class FrameRecord:
    source_index: int
    source_id: str
    source_time_seconds: float
    member: str
    pose: tuple[float, ...]


@dataclass(frozen=True)
class SourceSequence:
    sequence: str
    archive_name: str
    archive_root: str
    frames: tuple[FrameRecord, ...]

    @property
    def key(self) -> str:
        return f"tum:{self.sequence}"


@dataclass(frozen=True)
class Candidate:
    label: str
    source_key: str
    start_index: int
    end_index: int
    earlier_index: int | None
    current_index: int | None
    gap_seconds: float | None
    distance_meters: float | None
    orientation_degrees: float | None
    eligible_history_frames: int | None
    eligible_history_pairs: int | None
    nearest_history_index: int | None
    nearest_query_index: int | None
    nearest_history_gap_seconds: float | None
    nearest_history_distance_meters: float | None
    nearest_history_orientation_degrees: float | None
    appearance_max_pair_score: float | None
    appearance_max_pair_query_output_index: int | None
    appearance_max_pair_history_output_index: int | None
    appearance_run3_score: float | None
    appearance_run3_history_output_index: int | None
    appearance_run3_direction: int | None
    appearance_run5_score: float | None
    appearance_run5_history_output_index: int | None
    appearance_run5_direction: int | None

    @property
    def key(self) -> str:
        return (
            f"{self.label}:{self.source_key}:{self.start_index}:{self.end_index}:"
            f"{self.earlier_index}:{self.current_index}"
        )


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_rank(candidate: Candidate, salt: str) -> str:
    return hashlib.sha256(f"{salt}|{candidate.key}".encode("utf-8")).hexdigest()


def quaternion_angle(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = abs(sum(x * y for x, y in zip(a, b)))
    return 2 * math.degrees(math.acos(min(1.0, max(-1.0, dot))))


def _read_tum_text_members(path: Path) -> tuple[str, str, str]:
    texts: dict[str, str] = {}
    archive_root = ""
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            leaf = member.name.rsplit("/", 1)[-1]
            if leaf not in {"rgb.txt", "groundtruth.txt"}:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"unable to read {member.name}")
            texts[leaf] = source.read().decode("utf-8")
            archive_root = member.name.rsplit("/", 1)[0]
            if len(texts) == 2:
                break
    if set(texts) != {"rgb.txt", "groundtruth.txt"}:
        raise RuntimeError(f"missing rgb.txt or groundtruth.txt in {path}")
    return texts["rgb.txt"], texts["groundtruth.txt"], archive_root


def load_tum_sequence(raw_root: Path, archive_name: str) -> SourceSequence:
    rgb_text, pose_text, archive_root = _read_tum_text_members(raw_root / archive_name)
    rgb_rows: list[tuple[float, str]] = []
    for line in rgb_text.splitlines():
        if line and not line.startswith("#"):
            timestamp, member = line.split()[:2]
            rgb_rows.append((float(timestamp), member))
    poses: list[tuple[float, ...]] = []
    for line in pose_text.splitlines():
        if line and not line.startswith("#"):
            values = line.split()
            poses.append((float(values[0]), *map(float, values[1:8])))
    if not rgb_rows or not poses:
        raise RuntimeError(f"empty RGB/pose index in {archive_name}")
    pose_times = [pose[0] for pose in poses]
    frames: list[FrameRecord] = []
    last_selected_time = -1e99
    for timestamp, member in rgb_rows:
        if timestamp - last_selected_time < 0.095:
            continue
        insertion = bisect.bisect_left(pose_times, timestamp)
        choices = (max(0, insertion - 1), min(len(poses) - 1, insertion))
        pose_index = min(choices, key=lambda index: abs(pose_times[index] - timestamp))
        if abs(pose_times[pose_index] - timestamp) > 0.03:
            continue
        frames.append(
            FrameRecord(
                source_index=len(frames),
                source_id=f"{timestamp:.6f}",
                source_time_seconds=timestamp,
                member=member,
                pose=tuple(poses[pose_index][1:]),
            )
        )
        last_selected_time = timestamp
    sequence = archive_name.removeprefix("rgbd_dataset_").removesuffix(".tgz")
    return SourceSequence(
        sequence=sequence,
        archive_name=archive_name,
        archive_root=archive_root,
        frames=tuple(frames),
    )


def _strict_positive(
    earlier: FrameRecord,
    current: FrameRecord,
) -> tuple[bool, float, float, float]:
    gap = current.source_time_seconds - earlier.source_time_seconds
    distance = math.dist(current.pose[:3], earlier.pose[:3])
    orientation = quaternion_angle(current.pose[3:7], earlier.pose[3:7])
    return (
        gap >= MINIMUM_GAP_SECONDS
        and distance <= MAXIMUM_POSITIVE_DISTANCE_METERS
        and orientation <= MAXIMUM_POSITIVE_ORIENTATION_DEGREES,
        gap,
        distance,
        orientation,
    )


def enumerate_source_candidates(
    source: SourceSequence,
) -> tuple[list[Candidate], list[Candidate]]:
    positives: list[Candidate] = []
    negatives: list[Candidate] = []
    for current_index, current in enumerate(source.frames):
        if current_index + EVENT_OUTPUT_FRAMES - 1 >= len(source.frames):
            continue
        for earlier_index, earlier in enumerate(source.frames[:current_index]):
            if current_index - earlier_index < EVENT_OUTPUT_INDEX:
                continue
            passed, gap, distance, orientation = _strict_positive(earlier, current)
            if not passed:
                continue
            positives.append(
                Candidate(
                    label="loop_closure",
                    source_key=source.key,
                    start_index=earlier_index,
                    end_index=current_index + EVENT_OUTPUT_FRAMES - 1,
                    earlier_index=earlier_index,
                    current_index=current_index,
                    gap_seconds=gap,
                    distance_meters=distance,
                    orientation_degrees=orientation,
                    eligible_history_frames=None,
                    eligible_history_pairs=None,
                    nearest_history_index=None,
                    nearest_query_index=None,
                    nearest_history_gap_seconds=None,
                    nearest_history_distance_meters=None,
                    nearest_history_orientation_degrees=None,
                    appearance_max_pair_score=None,
                    appearance_max_pair_query_output_index=None,
                    appearance_max_pair_history_output_index=None,
                    appearance_run3_score=None,
                    appearance_run3_history_output_index=None,
                    appearance_run3_direction=None,
                    appearance_run5_score=None,
                    appearance_run5_history_output_index=None,
                    appearance_run5_direction=None,
                )
            )

    for interval_length in NEGATIVE_INTERVAL_LENGTHS:
        for end_index in range(interval_length, len(source.frames)):
            start_index = end_index - interval_length
            selected_indices = evenly_spaced_indices(
                start_index,
                end_index,
                OUTPUT_FRAMES,
            )
            history_indices = selected_indices[:EVENT_OUTPUT_INDEX]
            query_indices = selected_indices[EVENT_OUTPUT_INDEX:]
            eligible: list[tuple[float, float, int, int, float]] = []
            eligible_history_indices: set[int] = set()
            has_positive = False
            for query_index in query_indices:
                query = source.frames[query_index]
                for history_index in history_indices:
                    history = source.frames[history_index]
                    passed, gap, distance, orientation = _strict_positive(history, query)
                    if gap < MINIMUM_GAP_SECONDS:
                        continue
                    eligible_history_indices.add(history_index)
                    eligible.append(
                        (distance, orientation, history_index, query_index, gap)
                    )
                    if passed:
                        has_positive = True
                        break
                if has_positive:
                    break
            if has_positive or not eligible:
                continue
            nearest = min(eligible)
            if nearest[0] <= MINIMUM_CLEAR_NEGATIVE_DISTANCE_METERS:
                continue
            negatives.append(
                Candidate(
                    label="no_loop",
                    source_key=source.key,
                    start_index=start_index,
                    end_index=end_index,
                    earlier_index=None,
                    current_index=query_indices[0],
                    gap_seconds=None,
                    distance_meters=None,
                    orientation_degrees=None,
                    eligible_history_frames=len(eligible_history_indices),
                    eligible_history_pairs=len(eligible),
                    nearest_history_index=nearest[2],
                    nearest_query_index=nearest[3],
                    nearest_history_gap_seconds=nearest[4],
                    nearest_history_distance_meters=nearest[0],
                    nearest_history_orientation_degrees=nearest[1],
                    appearance_max_pair_score=None,
                    appearance_max_pair_query_output_index=None,
                    appearance_max_pair_history_output_index=None,
                    appearance_run3_score=None,
                    appearance_run3_history_output_index=None,
                    appearance_run3_direction=None,
                    appearance_run5_score=None,
                    appearance_run5_history_output_index=None,
                    appearance_run5_direction=None,
                )
            )
    return positives, negatives


def _spread(candidates: list[Candidate], limit: int) -> list[Candidate]:
    ordered = sorted(candidates, key=lambda item: item.start_index)
    if len(ordered) <= limit:
        return ordered
    positions = {
        round(rank * (len(ordered) - 1) / (limit - 1))
        for rank in range(limit)
    }
    selected = [ordered[index] for index in sorted(positions)]
    if len(selected) != limit:
        raise RuntimeError("unable to cap positive history matches deterministically")
    return selected


def _cap_positives_per_current(candidates: Iterable[Candidate]) -> list[Candidate]:
    grouped: dict[tuple[str, int], list[Candidate]] = {}
    for candidate in candidates:
        assert candidate.current_index is not None
        grouped.setdefault((candidate.source_key, candidate.current_index), []).append(candidate)
    selected: list[Candidate] = []
    for key in sorted(grouped):
        selected.extend(_spread(grouped[key], MAX_POSITIVES_PER_CURRENT))
    return selected


def _select_with_source_coverage(
    candidates: list[Candidate],
    count: int,
    salt: str,
) -> list[Candidate]:
    grouped: dict[str, list[Candidate]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate.source_key, []).append(candidate)
    selected: list[Candidate] = []
    selected_keys: set[str] = set()
    for source_key in sorted(grouped):
        representative = min(grouped[source_key], key=lambda item: _stable_rank(item, salt))
        selected.append(representative)
        selected_keys.add(representative.key)
    for candidate in sorted(candidates, key=lambda item: _stable_rank(item, salt)):
        if len(selected) >= count:
            break
        if candidate.key in selected_keys:
            continue
        selected.append(candidate)
        selected_keys.add(candidate.key)
    if len(selected) != count:
        raise RuntimeError(f"candidate capacity {len(selected)} is below required {count}")
    return selected


def evenly_spaced_indices(start: int, end: int, count: int) -> list[int]:
    if not (start < end and count >= 2):
        raise ValueError((start, end, count))
    values = [round(start + rank * (end - start) / (count - 1)) for rank in range(count)]
    if values != sorted(values) or len(values) != len(set(values)):
        raise RuntimeError(f"cannot produce {count} distinct indices from {start}..{end}")
    return values


def candidate_source_indices(candidate: Candidate) -> list[int]:
    if candidate.label == "loop_closure":
        assert candidate.earlier_index is not None
        assert candidate.current_index is not None
        values = evenly_spaced_indices(
            candidate.earlier_index,
            candidate.current_index,
            EVENT_OUTPUT_INDEX + 1,
        )
        values.extend(
            evenly_spaced_indices(
                candidate.current_index,
                candidate.end_index,
                EVENT_OUTPUT_FRAMES,
            )[1:]
        )
    else:
        values = evenly_spaced_indices(
            candidate.start_index,
            candidate.end_index,
            OUTPUT_FRAMES,
        )
    if len(values) != OUTPUT_FRAMES or values != sorted(values):
        raise RuntimeError("source index construction is invalid")
    if len(values) != len(set(values)):
        raise RuntimeError("source index construction repeats frames")
    return values


def _appearance_descriptor(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with Image.open(path) as source_image:
        image = source_image.convert("RGB").resize(
            (160, 120),
            Image.Resampling.LANCZOS,
        )
    values = np.asarray(image, dtype=np.float32) / 255.0
    total = values.sum(axis=2) + 1e-4
    channels = (
        values[:, :, 0] / total,
        values[:, :, 1] / total,
        values.mean(axis=2),
    )
    histogram_parts: list[np.ndarray] = []
    for channel in channels:
        histogram = np.histogram(channel, bins=16, range=(0.0, 1.0))[0].astype(
            np.float32
        )
        histogram /= histogram.sum() + 1e-8
        histogram_parts.append(np.sqrt(histogram))
    histogram_descriptor = np.concatenate(histogram_parts)
    histogram_descriptor /= np.linalg.norm(histogram_descriptor) + 1e-8

    grayscale = (
        0.299 * values[:, :, 0]
        + 0.587 * values[:, :, 1]
        + 0.114 * values[:, :, 2]
    )
    gradient_y, gradient_x = np.gradient(grayscale)
    magnitude = np.hypot(gradient_x, gradient_y)
    orientation = (np.arctan2(gradient_y, gradient_x) + np.pi) * (8 / (2 * np.pi))
    hog_parts: list[np.ndarray] = []
    for y in range(0, 120, 20):
        for x in range(0, 160, 20):
            bins = (
                np.floor(orientation[y : y + 20, x : x + 20]).astype(np.int32) % 8
            )
            histogram = np.bincount(
                bins.ravel(),
                weights=magnitude[y : y + 20, x : x + 20].ravel(),
                minlength=8,
            ).astype(np.float32)
            histogram /= np.linalg.norm(histogram) + 1e-8
            hog_parts.append(histogram)
    hog_descriptor = np.concatenate(hog_parts)
    hog_descriptor /= np.linalg.norm(hog_descriptor) + 1e-8

    layout_descriptor = values.reshape(6, 20, 8, 20, 3).mean(axis=(1, 3))
    layout_descriptor = (
        layout_descriptor - layout_descriptor.mean(axis=(0, 1), keepdims=True)
    ) / (layout_descriptor.std(axis=(0, 1), keepdims=True) + 1e-4)
    layout_descriptor = layout_descriptor.ravel()
    layout_descriptor /= np.linalg.norm(layout_descriptor) + 1e-8
    return histogram_descriptor, hog_descriptor, layout_descriptor


def _appearance_score(
    first: tuple[np.ndarray, np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> float:
    histogram = float(first[0] @ second[0])
    hog = float(first[1] @ second[1])
    layout = float(first[2] @ second[2])
    return (
        APPEARANCE_HISTOGRAM_WEIGHT * histogram
        + APPEARANCE_HOG_WEIGHT * hog
        + APPEARANCE_LAYOUT_WEIGHT * max(0.0, layout)
    )


def _best_temporal_run(matrix: np.ndarray, length: int) -> tuple[float, int, int]:
    best = (-1.0, -1, 0)
    for direction in (1, -1):
        for history_output_index in range(EVENT_OUTPUT_INDEX):
            history = [history_output_index + direction * offset for offset in range(length)]
            if min(history) < 0 or max(history) >= EVENT_OUTPUT_INDEX:
                continue
            values = [matrix[offset, index] for offset, index in enumerate(history)]
            if any(not np.isfinite(value) for value in values):
                continue
            score = float(np.mean(values))
            if score > best[0]:
                best = (score, history_output_index, direction)
    if best[0] < 0:
        raise RuntimeError("negative appearance audit has no eligible temporal run")
    return best


def appearance_overlap(max_pair_score: float, run3_score: float, run5_score: float) -> bool:
    return (
        max_pair_score >= APPEARANCE_MAX_PAIR_SCORE
        or run3_score >= APPEARANCE_MIN_RUN3_SCORE
        or (
            max_pair_score >= APPEARANCE_PAIRED_MAX_SCORE
            and run5_score >= APPEARANCE_PAIRED_MIN_RUN5_SCORE
        )
    )


def _audit_negative_appearance(
    candidate: Candidate,
    source: SourceSequence,
    frame_paths: dict[tuple[str, int], Path],
    descriptor_cache: dict[
        tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
) -> tuple[Candidate, bool]:
    indices = candidate_source_indices(candidate)

    def descriptor(source_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (source.key, source_index)
        if key not in descriptor_cache:
            descriptor_cache[key] = _appearance_descriptor(frame_paths[key])
        return descriptor_cache[key]

    matrix = np.full((EVENT_OUTPUT_FRAMES, EVENT_OUTPUT_INDEX), np.nan, dtype=np.float32)
    for query_offset, query_output_index in enumerate(
        range(EVENT_OUTPUT_INDEX, OUTPUT_FRAMES)
    ):
        query_index = indices[query_output_index]
        query = source.frames[query_index]
        for history_output_index in range(EVENT_OUTPUT_INDEX):
            history_index = indices[history_output_index]
            history = source.frames[history_index]
            if query.source_time_seconds - history.source_time_seconds < MINIMUM_GAP_SECONDS:
                continue
            matrix[query_offset, history_output_index] = _appearance_score(
                descriptor(query_index),
                descriptor(history_index),
            )
    if not np.isfinite(matrix).any():
        raise RuntimeError(f"negative appearance audit has no eligible pair: {candidate.key}")
    flat_index = int(np.nanargmax(matrix))
    query_offset, history_output_index = np.unravel_index(flat_index, matrix.shape)
    max_pair_score = float(matrix[query_offset, history_output_index])
    run3_score, run3_history, run3_direction = _best_temporal_run(matrix, 3)
    run5_score, run5_history, run5_direction = _best_temporal_run(matrix, 5)
    audited = replace(
        candidate,
        appearance_max_pair_score=max_pair_score,
        appearance_max_pair_query_output_index=EVENT_OUTPUT_INDEX + int(query_offset),
        appearance_max_pair_history_output_index=int(history_output_index),
        appearance_run3_score=run3_score,
        appearance_run3_history_output_index=run3_history,
        appearance_run3_direction=run3_direction,
        appearance_run5_score=run5_score,
        appearance_run5_history_output_index=run5_history,
        appearance_run5_direction=run5_direction,
    )
    overlap = appearance_overlap(max_pair_score, run3_score, run5_score)
    return audited, overlap


def _filter_negative_appearance(
    candidates: list[Candidate],
    sources: dict[str, SourceSequence],
    frame_paths: dict[tuple[str, int], Path],
) -> tuple[list[Candidate], dict[str, Any]]:
    descriptor_cache: dict[
        tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    accepted: list[Candidate] = []
    rejected_by_source: dict[str, int] = {}
    for candidate in candidates:
        audited, overlap = _audit_negative_appearance(
            candidate,
            sources[candidate.source_key],
            frame_paths,
            descriptor_cache,
        )
        if overlap:
            rejected_by_source[candidate.source_key] = (
                rejected_by_source.get(candidate.source_key, 0) + 1
            )
        else:
            accepted.append(audited)
    return accepted, {
        "method": APPEARANCE_METHOD,
        "pose_clear_candidates": len(candidates),
        "appearance_overlap_rejected": len(candidates) - len(accepted),
        "appearance_clear_candidates": len(accepted),
        "descriptor_source_frames": len(descriptor_cache),
        "rejected_by_source": rejected_by_source,
        "thresholds": {
            "histogram_weight": APPEARANCE_HISTOGRAM_WEIGHT,
            "hog_weight": APPEARANCE_HOG_WEIGHT,
            "layout_weight": APPEARANCE_LAYOUT_WEIGHT,
            "max_pair_score": APPEARANCE_MAX_PAIR_SCORE,
            "minimum_run3_score": APPEARANCE_MIN_RUN3_SCORE,
            "paired_max_score": APPEARANCE_PAIRED_MAX_SCORE,
            "paired_minimum_run5_score": APPEARANCE_PAIRED_MIN_RUN5_SCORE,
        },
    }


def build_plan(
    raw_root: Path,
    frame_cache_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sources = {
        source.key: source
        for source in (load_tum_sequence(raw_root, name) for name in TUM_ARCHIVES)
    }
    all_positive: list[Candidate] = []
    all_negative: list[Candidate] = []
    per_source: dict[str, dict[str, int]] = {}
    for source_key in sorted(sources):
        positive, negative = enumerate_source_candidates(sources[source_key])
        all_positive.extend(positive)
        all_negative.extend(negative)
        per_source[source_key] = {
            "frames": len(sources[source_key].frames),
            "positive_windows": len(positive),
            "pose_clear_negative_windows": len(negative),
        }
    negative_audit_plan = [
        {
            "candidate": asdict(candidate),
            "source_indices": candidate_source_indices(candidate),
        }
        for candidate in all_negative
    ]
    negative_frame_paths = _extract_required_frames(
        negative_audit_plan,
        sources,
        raw_root,
        frame_cache_root,
    )
    appearance_clear_negative, appearance_summary = _filter_negative_appearance(
        all_negative,
        sources,
        negative_frame_paths,
    )
    for source_key in sorted(per_source):
        per_source[source_key]["appearance_clear_negative_windows"] = sum(
            item.source_key == source_key for item in appearance_clear_negative
        )
    capped_positive = _cap_positives_per_current(all_positive)
    selected_positive = _select_with_source_coverage(
        capped_positive,
        POSITIVE_COUNT,
        "task184-v1-continuous-positive",
    )
    selected_negative = _select_with_source_coverage(
        appearance_clear_negative,
        NEGATIVE_COUNT,
        "task184-v1.1-continuous-clear-negative",
    )
    plan: list[dict[str, Any]] = []
    for pair_index in range(POSITIVE_COUNT):
        for candidate in (selected_positive[pair_index], selected_negative[pair_index]):
            sample_index = len(plan)
            plan.append(
                {
                    "sample_id": (
                        f"{TASK_ID}_{TASK_NAME}_{sample_index:09d}"
                    ),
                    "candidate": asdict(candidate),
                    "source_indices": candidate_source_indices(candidate),
                }
            )
    summary = {
        "schema_version": "task184-generation-plan/2",
        "pipeline_version": PIPELINE_VERSION,
        "total_samples": len(plan),
        "positive_samples": POSITIVE_COUNT,
        "clear_negative_samples": NEGATIVE_COUNT,
        "raw_positive_windows": len(all_positive),
        "raw_pose_clear_negative_windows": len(all_negative),
        "raw_clear_negative_windows": len(appearance_clear_negative),
        "appearance_audit": appearance_summary,
        "positive_after_max_five_per_current": len(capped_positive),
        "positive_current_frames": len(
            {(item.source_key, item.current_index) for item in all_positive}
        ),
        "per_source": per_source,
    }
    summary["plan_sha256"] = hashlib.sha256(_canonical_json(plan)).hexdigest()
    return plan, summary


def _source_manifest_path() -> Path:
    return Path(__file__).with_name("source_manifest.json")


def verify_raw_archives(raw_root: Path, *, verify_sha256: bool) -> dict[str, Any]:
    manifest = json.loads(_source_manifest_path().read_text(encoding="utf-8"))
    results = []
    for item in manifest["objects"]:
        if not item["materialized_by_pipeline_1_1_0"]:
            continue
        path = raw_root / item["filename"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != item["bytes"]:
            raise RuntimeError(f"Raw byte count differs: {path}")
        observed_sha256 = _sha256_file(path) if verify_sha256 else None
        if observed_sha256 is not None and observed_sha256 != item["sha256"]:
            raise RuntimeError(f"Raw SHA-256 differs: {path}")
        results.append(
            {
                "filename": item["filename"],
                "bytes": item["bytes"],
                "sha256": item["sha256"],
                "sha256_verified": verify_sha256,
            }
        )
    return {
        "materialized_archive_count": len(results),
        "materialized_archive_bytes": sum(item["bytes"] for item in results),
        "sha256_verified": verify_sha256,
        "archives": results,
    }


def _extract_required_frames(
    selected_plan: list[dict[str, Any]],
    sources: dict[str, SourceSequence],
    raw_root: Path,
    cache_root: Path,
) -> dict[tuple[str, int], Path]:
    required: dict[str, set[int]] = {}
    for item in selected_plan:
        candidate = item["candidate"]
        required.setdefault(candidate["source_key"], set()).update(item["source_indices"])
    result: dict[tuple[str, int], Path] = {}
    for source_key in sorted(required):
        source = sources[source_key]
        sequence_root = cache_root / source.sequence
        sequence_root.mkdir(parents=True, exist_ok=True)
        wanted: dict[str, tuple[int, Path]] = {}
        for index in sorted(required[source_key]):
            destination = sequence_root / f"{index:06d}.png"
            result[(source_key, index)] = destination
            if destination.is_file() and destination.stat().st_size > 0:
                continue
            member = f"{source.archive_root}/{source.frames[index].member}"
            wanted[member] = (index, destination)
        if wanted:
            with tarfile.open(raw_root / source.archive_name, "r|gz") as archive:
                for member in archive:
                    match = wanted.get(member.name)
                    if match is None:
                        continue
                    _, destination = match
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise RuntimeError(f"unable to extract {member.name}")
                    temporary = destination.with_suffix(".png.part")
                    with temporary.open("wb") as output:
                        shutil.copyfileobj(stream, output, 8 * 1024 * 1024)
                    os.replace(temporary, destination)
        missing = [
            str(result[(source_key, index)])
            for index in required[source_key]
            if not result[(source_key, index)].is_file()
        ]
        if missing:
            raise RuntimeError(f"missing extracted source frames: {missing[:3]}")
    return result


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


FONT_28 = _font(28, True)
FONT_18 = _font(18, True)
FONT_15 = _font(15)


def _normalized_rgb(path: Path) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if image.size != (WIDTH, HEIGHT):
        image = image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    return image


def _translucent_panel(
    image: Image.Image,
    box: tuple[int, int, int, int],
    opacity: int = 218,
) -> None:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle(box, radius=10, fill=(*BLACK, opacity))
    image.paste(overlay.convert("RGB"), (0, 0), overlay.getchannel("A"))


def _render_positive(image: Image.Image, reference: Image.Image) -> Image.Image:
    target = image.copy()
    draw = ImageDraw.Draw(target)
    draw.rectangle((3, 3, WIDTH - 4, HEIGHT - 4), outline=GREEN, width=7)
    _translucent_panel(target, (18, 18, 334, 72))
    draw = ImageDraw.Draw(target)
    draw.text((35, 29), "LOOP CLOSURE", fill=GREEN, font=FONT_28)
    thumbnail = reference.copy()
    thumbnail.thumbnail((192, 144), Image.Resampling.LANCZOS)
    x0, y0 = WIDTH - thumbnail.width - 21, 25
    target.paste(thumbnail, (x0, y0))
    draw = ImageDraw.Draw(target)
    draw.rectangle(
        (x0 - 4, y0 - 4, x0 + thumbnail.width + 3, y0 + thumbnail.height + 3),
        outline=GREEN,
        width=4,
    )
    _translucent_panel(
        target,
        (x0 - 4, y0 + thumbnail.height + 9, WIDTH - 18, y0 + thumbnail.height + 43),
    )
    draw = ImageDraw.Draw(target)
    draw.text(
        (x0 + 5, y0 + thumbnail.height + 16),
        "MATCHED EARLIER VIEW",
        fill=WHITE,
        font=FONT_15,
    )
    return target


def _render_negative(image: Image.Image) -> Image.Image:
    target = image.copy()
    draw = ImageDraw.Draw(target)
    draw.rectangle((3, 3, WIDTH - 4, HEIGHT - 4), outline=RED, width=7)
    _translucent_panel(target, (18, 18, 292, 72))
    draw = ImageDraw.Draw(target)
    draw.text((35, 29), "NO LOOP", fill=RED, font=FONT_28)
    _translucent_panel(target, (18, HEIGHT - 58, 355, HEIGHT - 18))
    draw = ImageDraw.Draw(target)
    draw.text((32, HEIGHT - 48), "No earlier place matched", fill=WHITE, font=FONT_18)
    return target


def _open_writer(path: Path):
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=None,
        output_params=[
            "-crf",
            "20",
            "-preset",
            "fast",
            "-threads",
            "1",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    return writer


def _metadata_for(
    item: dict[str, Any],
    source: SourceSequence,
    *,
    commit: str,
    input_media: dict[str, Any],
    target_media: dict[str, Any],
) -> dict[str, Any]:
    candidate = Candidate(**item["candidate"])
    indices = item["source_indices"]
    start = source.frames[indices[0]]
    end = source.frames[indices[-1]]
    source_duration = end.source_time_seconds - start.source_time_seconds
    optional: dict[str, Any] = {
        "label": candidate.label,
        "sequence": source.sequence,
        "source_archive": source.archive_name,
        "source_start_index": indices[0],
        "source_end_index": indices[-1],
        "source_start_id": start.source_id,
        "source_end_id": end.source_id,
        "source_indices": indices,
        "source_duration_seconds": round(source_duration, 9),
        "source_to_output_speedup_factor": round(
            source_duration / (OUTPUT_FRAMES / FPS),
            9,
        ),
        "event_output_index": EVENT_OUTPUT_INDEX,
    }
    if candidate.label == "loop_closure":
        assert candidate.earlier_index is not None
        assert candidate.current_index is not None
        optional["loop_event"] = {
            "earlier_source_index": candidate.earlier_index,
            "earlier_source_id": source.frames[candidate.earlier_index].source_id,
            "earlier_output_index": indices.index(candidate.earlier_index),
            "current_source_index": candidate.current_index,
            "current_source_id": source.frames[candidate.current_index].source_id,
            "current_output_index": indices.index(candidate.current_index),
            "gap_seconds": round(float(candidate.gap_seconds), 9),
            "distance_meters": round(float(candidate.distance_meters), 9),
            "orientation_difference_degrees": round(
                float(candidate.orientation_degrees), 9
            ),
        }
    else:
        assert candidate.current_index is not None
        assert candidate.nearest_history_index is not None
        assert candidate.nearest_query_index is not None
        assert candidate.appearance_max_pair_query_output_index is not None
        assert candidate.appearance_max_pair_history_output_index is not None
        optional["no_loop_audit"] = {
            "eligible_history_frames": candidate.eligible_history_frames,
            "eligible_history_pairs": candidate.eligible_history_pairs,
            "positive_matches": 0,
            "decision_source_index": candidate.current_index,
            "decision_source_id": source.frames[candidate.current_index].source_id,
            "decision_output_index": indices.index(candidate.current_index),
            "decision_output_indices": list(range(EVENT_OUTPUT_INDEX, OUTPUT_FRAMES)),
            "nearest_history_source_index": candidate.nearest_history_index,
            "nearest_history_source_id": source.frames[
                int(candidate.nearest_history_index)
            ].source_id,
            "nearest_history_output_index": indices.index(
                int(candidate.nearest_history_index)
            ),
            "nearest_query_source_index": candidate.nearest_query_index,
            "nearest_query_source_id": source.frames[
                int(candidate.nearest_query_index)
            ].source_id,
            "nearest_query_output_index": indices.index(int(candidate.nearest_query_index)),
            "nearest_history_gap_seconds": round(
                float(candidate.nearest_history_gap_seconds), 9
            ),
            "nearest_history_distance_meters": round(
                float(candidate.nearest_history_distance_meters), 9
            ),
            "nearest_history_orientation_degrees": round(
                float(candidate.nearest_history_orientation_degrees), 9
            ),
            "appearance_audit": {
                "method": APPEARANCE_METHOD,
                "overlap_matches": 0,
                "thresholds": {
                    "histogram_weight": APPEARANCE_HISTOGRAM_WEIGHT,
                    "hog_weight": APPEARANCE_HOG_WEIGHT,
                    "layout_weight": APPEARANCE_LAYOUT_WEIGHT,
                    "max_pair_score": APPEARANCE_MAX_PAIR_SCORE,
                    "minimum_run3_score": APPEARANCE_MIN_RUN3_SCORE,
                    "paired_max_score": APPEARANCE_PAIRED_MAX_SCORE,
                    "paired_minimum_run5_score": (
                        APPEARANCE_PAIRED_MIN_RUN5_SCORE
                    ),
                },
                "max_pair_score": round(
                    float(candidate.appearance_max_pair_score), 9
                ),
                "max_pair_query_output_index": (
                    candidate.appearance_max_pair_query_output_index
                ),
                "max_pair_history_output_index": (
                    candidate.appearance_max_pair_history_output_index
                ),
                "run3_score": round(float(candidate.appearance_run3_score), 9),
                "run3_history_output_index": (
                    candidate.appearance_run3_history_output_index
                ),
                "run3_direction": candidate.appearance_run3_direction,
                "run5_score": round(float(candidate.appearance_run5_score), 9),
                "run5_history_output_index": (
                    candidate.appearance_run5_history_output_index
                ),
                "run5_direction": candidate.appearance_run5_direction,
            },
        }
    source_identity = (
        f"{source.sequence}:{indices[0]}:{indices[-1]}:{candidate.label}:"
        f"{candidate.earlier_index}:{candidate.current_index}"
    )
    media_keys = ("file", "width", "height", "fps", "num_frames")
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": item["sample_id"],
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "TUM RGB-D SLAM Benchmark",
            "split": "official-public-loop-sequences",
            "sample_id": source_identity,
            "uri": f"{RAW_PREFIX}archives/{source.archive_name}",
        },
        "media": {
            "input": {key: input_media[key] for key in media_keys},
            "target": {key: target_media[key] for key in media_keys},
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _write_or_skip_sample(
    item: dict[str, Any],
    source: SourceSequence,
    frame_paths: dict[tuple[str, int], Path],
    output_root: Path,
    *,
    commit: str,
) -> dict[str, Any]:
    destination = output_root / item["sample_id"]
    if destination.exists():
        validated = validate_sample_directory(
            destination,
            expected_commit=commit,
            expected_prompt=PROMPT,
            full_decode=True,
        )
        if validated["metadata"]["optional"]["source_indices"] != item["source_indices"]:
            raise ValueError(f"existing sample mapping collision: {destination}")
        return {
            "sample_id": item["sample_id"],
            "status": "skipped",
            "label": item["candidate"]["label"],
            "fingerprint": validated["metadata"]["identity"]["sample_fingerprint"],
        }

    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{item['sample_id']}.", dir=output_root))
    input_path = temporary / "input_video.mp4"
    target_path = temporary / "target_video.mp4"
    input_writer = _open_writer(input_path)
    target_writer = _open_writer(target_path)
    candidate = Candidate(**item["candidate"])
    reference = _normalized_rgb(frame_paths[(source.key, item["source_indices"][0])])
    try:
        for output_index, source_index in enumerate(item["source_indices"]):
            image = _normalized_rgb(frame_paths[(source.key, source_index)])
            input_writer.send(np.asarray(image, dtype=np.uint8).tobytes())
            if output_index >= EVENT_OUTPUT_INDEX:
                target = (
                    _render_positive(image, reference)
                    if candidate.label == "loop_closure"
                    else _render_negative(image)
                )
            else:
                target = image
            target_writer.send(np.asarray(target, dtype=np.uint8).tobytes())
    finally:
        input_writer.close()
        target_writer.close()
    try:
        (temporary / "prompt.txt").write_text(PROMPT.rstrip() + "\n", encoding="ascii")
        input_media = probe_video(input_path, full_decode=True)
        target_media = probe_video(target_path, full_decode=True)
        if input_media["codec"] != "h264" or target_media["codec"] != "h264":
            raise ValueError("output codec must be H.264")
        if (
            input_media["pixel_format"] != "yuv420p"
            or target_media["pixel_format"] != "yuv420p"
        ):
            raise ValueError("output pixel format must be yuv420p")
        if input_media["num_frames"] != OUTPUT_FRAMES or target_media["num_frames"] != OUTPUT_FRAMES:
            raise ValueError("output frame count differs from frozen contract")
        metadata = _metadata_for(
            item,
            source,
            commit=commit,
            input_media=input_media,
            target_media=target_media,
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample_directory(
            temporary,
            expected_commit=commit,
            expected_prompt=PROMPT,
            expected_sample_id=item["sample_id"],
            full_decode=True,
        )
        os.rename(temporary, destination)
        return {
            "sample_id": item["sample_id"],
            "status": "written",
            "label": candidate.label,
            "fingerprint": metadata["identity"]["sample_fingerprint"],
        }
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _ensure_external_path(path: Path, repository_root: Path, field: str) -> None:
    try:
        path.resolve().relative_to(repository_root.resolve())
    except ValueError:
        return
    raise ValueError(f"{field} must be outside the Git repository")


def generate(
    *,
    raw_root: Path,
    output_root: Path,
    work_root: Path,
    repository_root: Path,
    num_samples: int | None,
    workers: int,
    verify_raw_sha256: bool,
) -> dict[str, Any]:
    if num_samples is not None and not 1 <= num_samples <= POSITIVE_COUNT + NEGATIVE_COUNT:
        raise ValueError("num_samples must be between 1 and 1000")
    if workers < 1:
        raise ValueError("workers must be positive")
    _ensure_external_path(output_root, repository_root, "output_root")
    _ensure_external_path(work_root, repository_root, "work_root")
    commit = resolve_clean_commit(repository_root)
    raw_audit = verify_raw_archives(raw_root, verify_sha256=verify_raw_sha256)
    plan, plan_summary = build_plan(raw_root, work_root / "source-frame-cache")
    selected_plan = plan[:num_samples] if num_samples is not None else plan
    sources = {
        source.key: source
        for source in (load_tum_sequence(raw_root, name) for name in TUM_ARCHIVES)
    }
    frame_paths = _extract_required_frames(
        selected_plan,
        sources,
        raw_root,
        work_root / "source-frame-cache",
    )

    def materialize(item: dict[str, Any]) -> dict[str, Any]:
        source = sources[item["candidate"]["source_key"]]
        return _write_or_skip_sample(
            item,
            source,
            frame_paths,
            output_root,
            commit=commit,
        )

    if workers == 1:
        results = [materialize(item) for item in selected_plan]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(materialize, selected_plan))
    fingerprints = [result["fingerprint"] for result in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise RuntimeError("selected output contains duplicate fingerprints")
    return {
        "schema_version": "task184-generation-result/2",
        "status": "PASS",
        "producing_commit": commit,
        "pipeline_version": PIPELINE_VERSION,
        "plan": plan_summary,
        "raw": raw_audit,
        "requested_sample_count": len(selected_plan),
        "written": sum(result["status"] == "written" for result in results),
        "skipped": sum(result["status"] == "skipped" for result in results),
        "failed": 0,
        "positive_samples": sum(result["label"] == "loop_closure" for result in results),
        "clear_negative_samples": sum(result["label"] == "no_loop" for result in results),
        "first_sample_id": results[0]["sample_id"],
        "last_sample_id": results[-1]["sample_id"],
        "results": results,
    }

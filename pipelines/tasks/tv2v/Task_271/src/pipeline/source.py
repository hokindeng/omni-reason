"""Pinned MOSEv2 source audit and deterministic one-target-per-video inventory."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import (
    EXPECTED_CANDIDATES,
    EXPECTED_PRE_FILTER_CANDIDATES,
    EXPECTED_SOURCE_FRAMES,
    EXPECTED_SOURCE_OBJECT_TRACKS,
    EXPECTED_TEMPORAL_ELIGIBLE_CANDIDATES,
    EXPECTED_TEMPORAL_LENGTH_EXCLUSIONS,
    EXPECTED_TRAIN_VIDEOS,
    EXPECTED_VISUAL_SIGNAL_EXCLUSIONS,
    INVENTORY_WORKERS,
    META_TRAIN,
    MINIMUM_SEQUENCE_FRAMES,
    SOURCE_REVISION,
    VISUAL_SIGNAL_EXCLUSION_DENOMINATOR,
    VISUAL_SIGNAL_EXCLUSION_NUMERATOR,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def frame_names_digest(frame_names: tuple[str, ...]) -> str:
    return hashlib.sha256(("\n".join(frame_names) + "\n").encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Candidate:
    index: int
    source_order_index: int
    visual_signal_rank: int
    video_id: str
    object_id: int
    frame_names: tuple[str, ...]
    frame_names_sha256: str
    width: int
    height: int
    declared_object_count: int
    first_frame_visible_object_count: int
    absent_frame_tied_object_ids: tuple[int, ...]
    first_frame_pixels: int
    total_mask_pixels: int
    pixel_time_denominator: int
    maximum_visible_mask_pixels: int
    visible_frames: int
    absent_frames: int
    longest_absent_run: int
    reappearance_count: int
    first_absent_frame: int | None
    first_reappearance_frame: int | None
    prompt_x: int
    prompt_y: int
    max_inscribed_radius_pixels: float
    rgb_dir: Path
    mask_dir: Path

    @property
    def sample_id(self) -> str:
        return f"Task_271_visual_prompt_mask_propagation_{self.index:09d}"

    @property
    def stable_key(self) -> str:
        return f"train/{self.video_id}/object-{self.object_id}"

    @property
    def visibility_stratum(self) -> str:
        if self.absent_frames == 0:
            return "visible-every-frame"
        if self.reappearance_count > 0:
            return "disappears-and-reappears"
        return "disappears-without-reappearance"

    @property
    def visual_signal_fraction(self) -> Fraction:
        return Fraction(self.total_mask_pixels, self.pixel_time_denominator)


@dataclass(frozen=True)
class Exclusion:
    video_id: str
    reason: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def visual_signal_exclusion_count(candidate_count: int) -> int:
    """Round the frozen 8.5% exclusion target half up."""
    if candidate_count < 0:
        raise ValueError("candidate_count cannot be negative")
    scaled = candidate_count * VISUAL_SIGNAL_EXCLUSION_NUMERATOR
    return (scaled * 2 + VISUAL_SIGNAL_EXCLUSION_DENOMINATOR) // (
        2 * VISUAL_SIGNAL_EXCLUSION_DENOMINATOR
    )


def apply_temporal_length_filter(
    candidates: tuple[Candidate, ...],
) -> tuple[tuple[Candidate, ...], tuple[Exclusion, ...]]:
    """Exclude sequences too short to exercise temporal mask propagation."""
    exclusions = tuple(
        Exclusion(
            video_id=item.video_id,
            reason="insufficient-temporal-length",
            detail=json.dumps(
                {
                    "frame_count": len(item.frame_names),
                    "minimum_sequence_frames": MINIMUM_SEQUENCE_FRAMES,
                    "source_order_index": item.source_order_index,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
        for item in candidates
        if len(item.frame_names) < MINIMUM_SEQUENCE_FRAMES
    )
    retained = tuple(
        item
        for item in candidates
        if len(item.frame_names) >= MINIMUM_SEQUENCE_FRAMES
    )
    return retained, exclusions


def apply_visual_signal_filter(
    candidates: tuple[Candidate, ...],
) -> tuple[tuple[Candidate, ...], tuple[Exclusion, ...]]:
    """Exclude the lowest exact mask pixel-time signal and reindex survivors."""
    exclusion_count = visual_signal_exclusion_count(len(candidates))
    ranked = sorted(
        candidates,
        key=lambda item: (item.visual_signal_fraction, item.source_order_index),
    )
    rank_by_source_index = {
        item.source_order_index: rank for rank, item in enumerate(ranked)
    }
    excluded_source_indices = {
        item.source_order_index for item in ranked[:exclusion_count]
    }
    exclusions = tuple(
        Exclusion(
            video_id=item.video_id,
            reason="insufficient-input-target-visual-signal",
            detail=json.dumps(
                {
                    "object_id": item.object_id,
                    "source_order_index": item.source_order_index,
                    "visual_signal_rank": rank_by_source_index[item.source_order_index],
                    "total_mask_pixels": item.total_mask_pixels,
                    "pixel_time_denominator": item.pixel_time_denominator,
                    "pixel_time_fraction": round(
                        float(item.visual_signal_fraction), 12
                    ),
                    "policy": {
                        "exclude_lowest_fraction_numerator": VISUAL_SIGNAL_EXCLUSION_NUMERATOR,
                        "exclude_lowest_fraction_denominator": VISUAL_SIGNAL_EXCLUSION_DENOMINATOR,
                    },
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
        for item in candidates
        if item.source_order_index in excluded_source_indices
    )
    survivors = (
        item
        for item in candidates
        if item.source_order_index not in excluded_source_indices
    )
    retained = tuple(
        replace(
            item,
            index=index,
            visual_signal_rank=rank_by_source_index[item.source_order_index],
        )
        for index, item in enumerate(survivors)
    )
    return retained, exclusions


def _resolve_layout(raw_root: Path) -> tuple[Path, Path]:
    for metadata_path, split_root in (
        (raw_root / "meta_train.json", raw_root / "train"),
        (raw_root / "meta_train.json", raw_root),
    ):
        if (
            metadata_path.is_file()
            and (split_root / "JPEGImages").is_dir()
            and (split_root / "Annotations").is_dir()
        ):
            return metadata_path, split_root
    raise FileNotFoundError(
        "Raw root must contain meta_train.json plus train/JPEGImages and "
        "train/Annotations"
    )


def _mask_areas(indexed: np.ndarray, object_ids: tuple[int, ...]) -> dict[int, int]:
    if not np.issubdtype(indexed.dtype, np.unsignedinteger):
        raise ValueError(f"indexed mask has unsupported dtype: {indexed.dtype}")
    counts = np.bincount(indexed.reshape(-1))
    observed = {
        int(label): int(counts[label])
        for label in np.flatnonzero(counts)
        if int(label) != 0
    }
    unexpected = sorted(set(observed) - set(object_ids))
    if unexpected:
        raise ValueError(f"mask contains undeclared instance IDs: {unexpected}")
    return {object_id: observed.get(object_id, 0) for object_id in object_ids}


def _read_mask_facts(
    job: tuple[int, Path, int, int, tuple[int, ...]],
) -> tuple[int, np.ndarray | None, dict[int, int]]:
    frame_index, mask_path, height, width, object_ids = job
    with Image.open(mask_path) as image:
        indexed = np.array(image, copy=True)
    if indexed.shape != (height, width):
        raise ValueError(f"mask geometry mismatch: {mask_path}")
    first_indexed = indexed if frame_index == 0 else None
    return frame_index, first_indexed, _mask_areas(indexed, object_ids)


def select_target(
    object_ids: tuple[int, ...], areas_by_object: dict[int, list[int]]
) -> int | None:
    """Choose max absent frames among first-frame-visible tracks; tie by lowest ID."""
    eligible = [
        object_id
        for object_id in object_ids
        if areas_by_object[object_id] and areas_by_object[object_id][0] > 0
    ]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda object_id: (
            -sum(area == 0 for area in areas_by_object[object_id]),
            object_id,
        ),
    )


def selection_facts(
    object_ids: tuple[int, ...], areas_by_object: dict[int, list[int]]
) -> tuple[int | None, int, tuple[int, ...]]:
    """Return selected ID, eligible count, and all IDs tied on absent frames."""
    eligible = tuple(
        object_id
        for object_id in object_ids
        if areas_by_object[object_id] and areas_by_object[object_id][0] > 0
    )
    if not eligible:
        return None, 0, ()
    absent_counts = {
        object_id: sum(area == 0 for area in areas_by_object[object_id])
        for object_id in eligible
    }
    maximum = max(absent_counts.values())
    tied = tuple(
        object_id for object_id in eligible if absent_counts[object_id] == maximum
    )
    selected = select_target(object_ids, areas_by_object)
    if selected != min(tied):
        raise AssertionError("target selection and recorded tie facts disagree")
    return selected, len(eligible), tied


def visibility_facts(areas: list[int]) -> dict[str, int | None]:
    visible = [area > 0 for area in areas]
    longest_absent_run = 0
    current_absent_run = 0
    reappearance_count = 0
    first_absent_frame: int | None = None
    first_reappearance_frame: int | None = None
    has_been_absent = False
    previous = visible[0] if visible else False
    for index, is_visible in enumerate(visible):
        if not is_visible:
            if first_absent_frame is None:
                first_absent_frame = index
            has_been_absent = True
            current_absent_run += 1
            longest_absent_run = max(longest_absent_run, current_absent_run)
        else:
            current_absent_run = 0
            if index > 0 and not previous and has_been_absent:
                reappearance_count += 1
                if first_reappearance_frame is None:
                    first_reappearance_frame = index
        previous = is_visible
    return {
        "visible_frames": sum(visible),
        "absent_frames": len(visible) - sum(visible),
        "longest_absent_run": longest_absent_run,
        "reappearance_count": reappearance_count,
        "first_absent_frame": first_absent_frame,
        "first_reappearance_frame": first_reappearance_frame,
    }


def maximum_inscribed_point(mask: np.ndarray) -> tuple[int, int, float]:
    """Return row-major first maximum of the exact OpenCV L2 EDT on a padded mask."""
    if mask.ndim != 2 or mask.dtype != np.bool_ or not np.any(mask):
        raise ValueError("maximum-inscribed-circle input must be a non-empty bool mask")
    padded = np.pad(mask.astype(np.uint8), 1, constant_values=0)
    distances = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
        1:-1, 1:-1
    ]
    flat_index = int(np.argmax(distances))
    y, x = np.unravel_index(flat_index, distances.shape)
    if not mask[y, x]:
        raise ValueError("distance-transform maximum is outside the target mask")
    return int(x), int(y), float(distances[y, x])


def load_candidates(
    raw_root: Path, *, require_full_source: bool = True
) -> tuple[tuple[Candidate, ...], tuple[Exclusion, ...], dict[str, Any]]:
    metadata_path, split_root = _resolve_layout(raw_root)
    if require_full_source and sha256_file(metadata_path) != META_TRAIN["sha256"]:
        raise ValueError("meta_train.json does not match the pinned MOSEv2 revision")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    videos = metadata.get("videos")
    if not isinstance(videos, dict) or not videos:
        raise ValueError("meta_train.json has no videos object")

    candidates: list[Candidate] = []
    exclusions: list[Exclusion] = []
    declared_tracks = 0
    scanned_frames = 0
    included_videos = 0
    for video_id in sorted(videos, key=lambda value: value.encode("utf-8")):
        record = videos[video_id]
        frame_names = tuple(str(value) for value in record.get("frames", []))
        if not frame_names or len(frame_names) != int(record.get("length", -1)):
            raise ValueError(f"metadata frame count mismatch: {video_id}")
        object_values = record.get("objects", [])
        object_ids = tuple(sorted(int(value) for value in object_values))
        if (
            len(object_ids) != len(object_values)
            or len(set(object_ids)) != len(object_ids)
            or any(value <= 0 for value in object_ids)
        ):
            raise ValueError(f"invalid object IDs: {video_id}")
        width = int(record.get("width", 0))
        height = int(record.get("height", 0))
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid geometry: {video_id}")
        declared_tracks += len(object_ids)
        rgb_dir = split_root / "JPEGImages" / video_id
        mask_dir = split_root / "Annotations" / video_id
        if not rgb_dir.is_dir() or not mask_dir.is_dir():
            if require_full_source:
                raise FileNotFoundError(f"missing source directories: {video_id}")
            continue
        included_videos += 1
        areas_by_object = {object_id: [] for object_id in object_ids}
        first_indexed: np.ndarray | None = None
        mask_jobs: list[tuple[int, Path, int, int, tuple[int, ...]]] = []
        for frame_index, frame_name in enumerate(frame_names):
            rgb_path = rgb_dir / frame_name
            mask_path = mask_dir / Path(frame_name).with_suffix(".png").name
            if not rgb_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(
                    f"missing aligned RGB/mask frame: {rgb_path} / {mask_path}"
                )
            mask_jobs.append((frame_index, mask_path, height, width, object_ids))
        with ThreadPoolExecutor(max_workers=INVENTORY_WORKERS) as executor:
            mask_facts = executor.map(_read_mask_facts, mask_jobs)
            for frame_index, indexed, frame_areas in mask_facts:
                if frame_index == 0:
                    assert indexed is not None
                    first_indexed = indexed
                for object_id in object_ids:
                    areas_by_object[object_id].append(frame_areas[object_id])
                scanned_frames += 1

        selected, first_frame_visible_count, tied_object_ids = selection_facts(
            object_ids, areas_by_object
        )
        if selected is None:
            exclusions.append(
                Exclusion(
                    video_id=video_id,
                    reason="no-first-frame-visible-instance",
                    detail="No declared instance has positive GT pixels in frame 0.",
                )
            )
            continue
        assert first_indexed is not None
        point_x, point_y, inscribed_radius = maximum_inscribed_point(
            first_indexed == selected
        )
        facts = visibility_facts(areas_by_object[selected])
        candidates.append(
            Candidate(
                index=len(candidates),
                source_order_index=len(candidates),
                visual_signal_rank=-1,
                video_id=video_id,
                object_id=selected,
                frame_names=frame_names,
                frame_names_sha256=frame_names_digest(frame_names),
                width=width,
                height=height,
                declared_object_count=len(object_ids),
                first_frame_visible_object_count=first_frame_visible_count,
                absent_frame_tied_object_ids=tied_object_ids,
                first_frame_pixels=areas_by_object[selected][0],
                total_mask_pixels=sum(areas_by_object[selected]),
                pixel_time_denominator=width * height * len(frame_names),
                maximum_visible_mask_pixels=max(areas_by_object[selected]),
                visible_frames=int(facts["visible_frames"]),
                absent_frames=int(facts["absent_frames"]),
                longest_absent_run=int(facts["longest_absent_run"]),
                reappearance_count=int(facts["reappearance_count"]),
                first_absent_frame=facts["first_absent_frame"],
                first_reappearance_frame=facts["first_reappearance_frame"],
                prompt_x=point_x,
                prompt_y=point_y,
                max_inscribed_radius_pixels=inscribed_radius,
                rgb_dir=rgb_dir,
                mask_dir=mask_dir,
            )
        )

    source_exclusions = tuple(exclusions)
    pre_filter_candidate_count = len(candidates)
    if require_full_source and (
        included_videos != EXPECTED_TRAIN_VIDEOS
        or declared_tracks != EXPECTED_SOURCE_OBJECT_TRACKS
        or scanned_frames != EXPECTED_SOURCE_FRAMES
        or pre_filter_candidate_count != EXPECTED_PRE_FILTER_CANDIDATES
        or source_exclusions
    ):
        raise ValueError(
            "full source census mismatch: "
            f"videos={included_videos}, tracks={declared_tracks}, "
            f"frames={scanned_frames}, pre_filter_candidates={pre_filter_candidate_count}, "
            f"source_exclusions={len(source_exclusions)}"
        )
    if not candidates:
        raise ValueError("candidate inventory is empty")

    temporal_eligible, temporal_length_exclusions = apply_temporal_length_filter(
        tuple(candidates)
    )
    if require_full_source and (
        len(temporal_eligible) != EXPECTED_TEMPORAL_ELIGIBLE_CANDIDATES
        or len(temporal_length_exclusions) != EXPECTED_TEMPORAL_LENGTH_EXCLUSIONS
    ):
        raise ValueError(
            "full temporal-length filter mismatch: "
            f"eligible={len(temporal_eligible)}, "
            f"exclusions={len(temporal_length_exclusions)}"
        )
    retained, visual_signal_exclusions = apply_visual_signal_filter(temporal_eligible)
    exclusions = [
        *source_exclusions,
        *temporal_length_exclusions,
        *visual_signal_exclusions,
    ]
    candidates = list(retained)
    if require_full_source and (
        len(candidates) != EXPECTED_CANDIDATES
        or len(visual_signal_exclusions) != EXPECTED_VISUAL_SIGNAL_EXCLUSIONS
    ):
        raise ValueError(
            "full visual-signal filter mismatch: "
            f"candidates={len(candidates)}, "
            f"visual_signal_exclusions={len(visual_signal_exclusions)}"
        )
    if not candidates:
        raise ValueError("visual-signal filter excluded every candidate")

    logical = [
        {
            "index": item.index,
            "source_order_index": item.source_order_index,
            "visual_signal_rank": item.visual_signal_rank,
            "video_id": item.video_id,
            "object_id": item.object_id,
            "frame_count": len(item.frame_names),
            "frame_names_sha256": item.frame_names_sha256,
            "width": item.width,
            "height": item.height,
            "declared_object_count": item.declared_object_count,
            "first_frame_visible_object_count": item.first_frame_visible_object_count,
            "absent_frame_tied_object_ids": list(item.absent_frame_tied_object_ids),
            "selection_tie": len(item.absent_frame_tied_object_ids) > 1,
            "first_frame_pixels": item.first_frame_pixels,
            "total_mask_pixels": item.total_mask_pixels,
            "pixel_time_denominator": item.pixel_time_denominator,
            "pixel_time_fraction": round(float(item.visual_signal_fraction), 12),
            "maximum_visible_mask_pixels": item.maximum_visible_mask_pixels,
            "visible_frames": item.visible_frames,
            "absent_frames": item.absent_frames,
            "longest_absent_run": item.longest_absent_run,
            "reappearance_count": item.reappearance_count,
            "first_absent_frame": item.first_absent_frame,
            "first_reappearance_frame": item.first_reappearance_frame,
            "prompt_x": item.prompt_x,
            "prompt_y": item.prompt_y,
            "max_inscribed_radius_pixels": round(item.max_inscribed_radius_pixels, 6),
        }
        for item in candidates
    ]
    inventory = {
        "schema": "task271-source-inventory/3",
        "source_revision": SOURCE_REVISION,
        "require_full_source": require_full_source,
        "video_count": included_videos,
        "declared_object_tracks": declared_tracks,
        "scanned_frames": scanned_frames,
        "pre_filter_candidate_count": pre_filter_candidate_count,
        "candidate_count": len(candidates),
        "source_exclusion_count": len(source_exclusions),
        "temporal_eligible_candidate_count": len(temporal_eligible),
        "temporal_length_exclusion_count": len(temporal_length_exclusions),
        "visual_signal_exclusion_count": len(visual_signal_exclusions),
        "exclusion_count": len(exclusions),
        "selection_rule": [
            "first-frame GT pixels must be positive",
            "maximum absent-frame count",
            "minimum instance ID",
            f"complete sequence must contain at least {MINIMUM_SEQUENCE_FRAMES} frames",
            "exclude the lowest 8.5 percent by exact selected-mask pixel-time fraction",
            "preserve source video order and assign continuous IDs after exclusions",
        ],
        "temporal_length_filter": {
            "metric": "complete source frame count",
            "minimum_sequence_frames": MINIMUM_SEQUENCE_FRAMES,
            "application_order": "before visual-signal ranking and continuous ID assignment",
        },
        "visual_signal_filter": {
            "metric_numerator": "sum of selected GT mask pixels over all frames",
            "metric_denominator": "width * height * complete frame count",
            "excluded_fraction_numerator": VISUAL_SIGNAL_EXCLUSION_NUMERATOR,
            "excluded_fraction_denominator": VISUAL_SIGNAL_EXCLUSION_DENOMINATOR,
            "tie_break": "source_order_index ascending",
        },
        "candidate_inventory_sha256": canonical_digest(logical),
        "candidates": logical,
        "exclusions": [item.as_dict() for item in exclusions],
    }
    return tuple(candidates), tuple(exclusions), inventory

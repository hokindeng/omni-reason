"""SA-V manual-masklet source audit and deterministic candidate inventory."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import (
    ANNOTATION_STRIDE,
    EXPECTED_MANUAL_MASKLETS,
    EXPECTED_TRAIN_VIDEOS,
    NOISE_MODES,
    SOURCE_SPLIT,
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


def stable_integer(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


def exact_integer(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    parsed = int(value)
    if float(value) != float(parsed):
        raise ValueError(f"{field} must be an integer")
    return parsed


@dataclass(frozen=True)
class Candidate:
    index: int
    video_id: str
    target_position: int
    target_masklet_id: int
    target_selection_pool: tuple[int, ...]
    target_first_appeared_frame: int
    target_visibility_changes: int
    target_edited_frame_count: int
    target_size_rel: float
    masklet_ids: tuple[int, ...]
    width: int
    height: int
    source_frame_count: int
    annotated_frame_count: int
    environment: str
    preferred_noise_mode: str
    source_shard: str
    annotation_path: Path
    video_path: Path

    @property
    def sample_id(self) -> str:
        return f"Task_285_segmentation_mask_correction_{self.index:09d}"

    @property
    def stable_key(self) -> str:
        return f"train/{self.video_id}/masklet-{self.target_masklet_id}"


@dataclass(frozen=True)
class Exclusion:
    video_id: str
    reason: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def _require_array(record: dict[str, Any], key: str, length: int) -> list[Any]:
    value = record.get(key)
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{key} must contain exactly {length} values")
    return value


def _candidate_from_record(
    *, index: int, annotation_path: Path, record: dict[str, Any]
) -> Candidate:
    video_id = record.get("video_id")
    if not isinstance(video_id, str) or not video_id:
        raise ValueError(f"invalid video_id: {annotation_path}")
    if annotation_path.name != f"{video_id}_manual.json":
        raise ValueError(f"manual filename/video_id mismatch: {annotation_path}")
    if record.get("video_split") != SOURCE_SPLIT:
        raise ValueError(f"non-train manual annotation: {annotation_path}")

    width = exact_integer(record.get("video_width"), "video_width")
    height = exact_integer(record.get("video_height"), "video_height")
    source_frame_count = exact_integer(
        record.get("video_frame_count"), "video_frame_count"
    )
    masklet_num = exact_integer(record.get("masklet_num"), "masklet_num")
    if min(width, height, source_frame_count, masklet_num) <= 0:
        raise ValueError(f"non-positive source facts: {video_id}")
    annotated_frame_count = (source_frame_count + ANNOTATION_STRIDE - 1) // ANNOTATION_STRIDE

    masklet_ids = tuple(
        exact_integer(value, "masklet_id")
        for value in _require_array(record, "masklet_id", masklet_num)
    )
    if len(set(masklet_ids)) != masklet_num or any(value < 0 for value in masklet_ids):
        raise ValueError(f"invalid masklet IDs: {video_id}")
    masklet_types = _require_array(record, "masklet_type", masklet_num)
    if set(masklet_types) != {"manual"}:
        raise ValueError(f"non-manual target source in _manual.json: {video_id}")
    frame_counts = tuple(
        exact_integer(value, "masklet_frame_count")
        for value in _require_array(record, "masklet_frame_count", masklet_num)
    )
    if set(frame_counts) != {annotated_frame_count}:
        raise ValueError(f"masklet_frame_count mismatch: {video_id}")

    first_appeared = tuple(
        exact_integer(value, "masklet_first_appeared_frame")
        for value in _require_array(
            record, "masklet_first_appeared_frame", masklet_num
        )
    )
    visibility_changes = tuple(
        exact_integer(value, "masklet_visibility_changes")
        for value in _require_array(record, "masklet_visibility_changes", masklet_num)
    )
    edited_counts = tuple(
        exact_integer(value, "masklet_edited_frame_count")
        for value in _require_array(record, "masklet_edited_frame_count", masklet_num)
    )
    size_rel = tuple(
        float(value)
        for value in _require_array(record, "masklet_size_rel", masklet_num)
    )
    if any(value < 0 or value >= annotated_frame_count for value in first_appeared):
        raise ValueError(f"invalid first-appearance index: {video_id}")

    masklet = record.get("masklet")
    if not isinstance(masklet, list) or len(masklet) != annotated_frame_count:
        raise ValueError(f"annotation/source frame count mismatch: {video_id}")
    for frame_index, frame_rles in enumerate(masklet):
        if not isinstance(frame_rles, list) or len(frame_rles) != masklet_num:
            raise ValueError(f"masklet width mismatch: {video_id}/{frame_index}")
        for rle in frame_rles:
            if (
                not isinstance(rle, dict)
                or rle.get("size") != [height, width]
                or not isinstance(rle.get("counts"), str)
            ):
                raise ValueError(f"invalid manual RLE: {video_id}/{frame_index}")

    earliest = min(first_appeared)
    eligible_positions = tuple(
        position
        for position, appeared in enumerate(first_appeared)
        if appeared == earliest
    )
    ordered_positions = tuple(sorted(eligible_positions, key=lambda p: masklet_ids[p]))
    target_position = ordered_positions[
        stable_integer(f"{video_id}:target") % len(ordered_positions)
    ]
    target_selection_pool = tuple(masklet_ids[position] for position in ordered_positions)
    preferred_noise_mode = NOISE_MODES[
        stable_integer(f"{video_id}:noise") % len(NOISE_MODES)
    ]
    video_path = annotation_path.with_name(f"{video_id}.mp4")
    environment = record.get("video_environment")
    if not isinstance(environment, str) or not environment:
        raise ValueError(f"invalid video environment: {video_id}")

    return Candidate(
        index=index,
        video_id=video_id,
        target_position=target_position,
        target_masklet_id=masklet_ids[target_position],
        target_selection_pool=target_selection_pool,
        target_first_appeared_frame=first_appeared[target_position],
        target_visibility_changes=visibility_changes[target_position],
        target_edited_frame_count=edited_counts[target_position],
        target_size_rel=size_rel[target_position],
        masklet_ids=masklet_ids,
        width=width,
        height=height,
        source_frame_count=source_frame_count,
        annotated_frame_count=annotated_frame_count,
        environment=environment,
        preferred_noise_mode=preferred_noise_mode,
        source_shard=annotation_path.parent.name,
        annotation_path=annotation_path,
        video_path=video_path,
    )


def load_candidates(
    raw_root: Path,
    *,
    require_full_source: bool = True,
    index_offset: int = 0,
) -> tuple[tuple[Candidate, ...], tuple[Exclusion, ...], dict[str, Any]]:
    if index_offset < 0:
        raise ValueError("index_offset must be non-negative")
    annotation_paths = sorted(
        raw_root.rglob("*_manual.json"),
        key=lambda path: path.name.removesuffix("_manual.json").encode("utf-8"),
    )
    if not annotation_paths:
        raise FileNotFoundError(f"no *_manual.json files under {raw_root}")
    candidates: list[Candidate] = []
    video_ids: set[str] = set()
    for local_index, annotation_path in enumerate(annotation_paths):
        record = json.loads(annotation_path.read_text(encoding="utf-8"))
        candidate = _candidate_from_record(
            index=index_offset + local_index,
            annotation_path=annotation_path,
            record=record,
        )
        if candidate.video_id in video_ids:
            raise ValueError(f"duplicate video_id: {candidate.video_id}")
        video_ids.add(candidate.video_id)
        candidates.append(candidate)

    manual_masklet_count = sum(len(item.masklet_ids) for item in candidates)
    missing_video_count = sum(not item.video_path.is_file() for item in candidates)
    if require_full_source and (
        index_offset != 0
        or len(candidates) != EXPECTED_TRAIN_VIDEOS
        or manual_masklet_count != EXPECTED_MANUAL_MASKLETS
        or missing_video_count != 0
    ):
        raise ValueError(
            "full SA-V manual census mismatch: "
            f"videos={len(candidates)}, manual_masklets={manual_masklet_count}, "
            f"missing_videos={missing_video_count}, index_offset={index_offset}"
        )

    logical = [
        {
            "index": item.index,
            "video_id": item.video_id,
            "target_masklet_id": item.target_masklet_id,
            "target_selection_pool": list(item.target_selection_pool),
            "target_first_appeared_frame": item.target_first_appeared_frame,
            "target_visibility_changes": item.target_visibility_changes,
            "target_edited_frame_count": item.target_edited_frame_count,
            "target_size_rel": item.target_size_rel,
            "manual_masklet_count": len(item.masklet_ids),
            "width": item.width,
            "height": item.height,
            "source_frame_count": item.source_frame_count,
            "annotated_frame_count": item.annotated_frame_count,
            "environment": item.environment,
            "preferred_noise_mode": item.preferred_noise_mode,
            "source_shard": item.source_shard,
        }
        for item in candidates
    ]
    inventory = {
        "schema": "task285-source-inventory/1",
        "require_full_source": require_full_source,
        "index_offset": index_offset,
        "video_count": len(candidates),
        "manual_masklet_count": manual_masklet_count,
        "missing_video_count": missing_video_count,
        "auto_annotation_files_opened": 0,
        "candidate_count": len(candidates),
        "exclusion_count": 0,
        "candidate_inventory_sha256": canonical_digest(logical),
        "candidates": logical,
        "exclusions": [],
    }
    return tuple(candidates), (), inventory

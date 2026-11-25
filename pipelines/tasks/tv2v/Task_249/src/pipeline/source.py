"""Parse and validate released Ego4D STA train/validation annotations."""

from __future__ import annotations

from collections.abc import Sequence
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .config import (
    ALLOWED_SPLITS,
    BANNER_HEIGHT_RATIO,
    BANNER_MIN_HEIGHT,
    OBSERVATION_FRAMES,
    OUTPUT_HEIGHT,
    UNAVAILABLE_CLIP_UIDS,
    banner_lines,
)
from .frame_cache import scaled_width
from .models import Candidate, Exclusion, StaObject
from .video import fitted_text_scale


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _category_map(raw: Any, field: str) -> dict[int, str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{field} must be a non-empty list")
    result: dict[int, str] = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"{field} item must be an object")
        identifier = item.get("id")
        name = item.get("name")
        if (
            isinstance(identifier, bool)
            or not isinstance(identifier, int)
            or not isinstance(name, str)
            or not name
            or identifier in result
        ):
            raise ValueError(f"invalid or duplicate category in {field}")
        result[identifier] = name
    return result


def _video_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    info = payload.get("info")
    if isinstance(info, dict) and isinstance(info.get("video_metadata"), dict):
        return info["video_metadata"]
    videos = payload.get("videos")
    if isinstance(videos, dict):
        return videos
    raise ValueError("STA annotations lack info.video_metadata")


def _annotation_uid(annotation: Any, split: str, ordinal: int) -> str:
    if not isinstance(annotation, dict):
        return f"{split}-invalid-{ordinal:09d}"
    value = annotation.get("uid")
    return (
        value if isinstance(value, str) and value else f"{split}-missing-{ordinal:09d}"
    )


def _parse_annotation(
    annotation: Any,
    *,
    split: str,
    ordinal: int,
    nouns: dict[int, str],
    verbs: dict[int, str],
    videos: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(annotation, dict):
        return None, "annotation_not_object"
    uid = annotation.get("uid")
    if not isinstance(uid, str) or not uid:
        return None, "missing_annotation_uid"
    video_uid = annotation.get("video_uid", annotation.get("video_id"))
    clip_uid = annotation.get("clip_uid")
    annotation_frame = annotation.get("frame")
    clip_frame = annotation.get("clip_frame")
    if not isinstance(video_uid, str) or not video_uid:
        return None, "missing_video_uid"
    if not isinstance(clip_uid, str) or not clip_uid:
        return None, "missing_clip_uid"
    if (
        isinstance(annotation_frame, bool)
        or not isinstance(annotation_frame, int)
        or annotation_frame < 0
    ):
        return None, "invalid_annotation_frame"
    if (
        isinstance(clip_frame, bool)
        or not isinstance(clip_frame, int)
        or clip_frame < OBSERVATION_FRAMES - 1
    ):
        return None, "insufficient_observation_context"
    objects = annotation.get("objects")
    if not isinstance(objects, list):
        return None, "objects_not_list"
    if len(objects) == 0:
        return None, "zero_objects"
    if len(objects) != 1:
        return None, "multiple_objects"
    obj = objects[0]
    if not isinstance(obj, dict):
        return None, "object_not_object"

    video = videos.get(video_uid)
    if not isinstance(video, dict):
        return None, "missing_video_metadata"
    width = video.get("frame_width")
    height = video.get("frame_height")
    fps = video.get("fps")
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
        or isinstance(fps, bool)
        or not isinstance(fps, (int, float))
        or not math.isfinite(float(fps))
        or float(fps) <= 0
    ):
        return None, "invalid_video_metadata"

    box = obj.get("box")
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in box
        )
    ):
        return None, "invalid_box"
    x1, y1, x2, y2 = (float(value) for value in box)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None, "out_of_bounds_box"

    noun_id = obj.get("noun_category_id")
    verb_id = obj.get("verb_category_id")
    if (
        isinstance(noun_id, bool)
        or not isinstance(noun_id, int)
        or noun_id not in nouns
    ):
        return None, "invalid_noun_category"
    if (
        isinstance(verb_id, bool)
        or not isinstance(verb_id, int)
        or verb_id not in verbs
    ):
        return None, "invalid_verb_category"
    ttc = obj.get("time_to_contact")
    if (
        isinstance(ttc, bool)
        or not isinstance(ttc, (int, float))
        or not math.isfinite(float(ttc))
        or float(ttc) <= 0
    ):
        return None, "non_positive_time_to_contact"

    output_width = scaled_width(width, height)
    banner_height = max(
        BANNER_MIN_HEIGHT,
        int(round(OUTPUT_HEIGHT * BANNER_HEIGHT_RATIO)),
    )
    lines = banner_lines(nouns[noun_id], verbs[verb_id], float(ttc))
    try:
        fitted_text_scale(lines, output_width, banner_height)
    except ValueError:
        return None, "unrenderable_banner_text"
    if clip_uid in UNAVAILABLE_CLIP_UIDS:
        return None, "unavailable_source_clip"

    return (
        {
            "split": split,
            "annotation_uid": uid,
            "video_uid": video_uid,
            "clip_uid": clip_uid,
            "annotation_frame": annotation_frame,
            "clip_frame": clip_frame,
            "frame_width": width,
            "frame_height": height,
            "source_fps": float(fps),
            "obj": StaObject(
                box_xyxy=(x1, y1, x2, y2),
                noun_category_id=noun_id,
                noun_name=nouns[noun_id],
                verb_category_id=verb_id,
                verb_name=verbs[verb_id],
                time_to_contact=float(ttc),
            ),
        },
        None,
    )


def load_candidates(
    ego4d_root: str | Path,
    *,
    require_clips: bool = False,
) -> tuple[list[Candidate], dict[str, Any]]:
    """Return continuous eligible candidates and a complete exclusion audit."""
    root = Path(ego4d_root)
    annotation_root = root / "annotations"
    clip_root = root / "clips"
    eligible_raw: list[dict[str, Any]] = []
    exclusions: list[Exclusion] = []
    source_files: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    taxonomy: tuple[dict[int, str], dict[int, str]] | None = None
    source_annotation_count = 0

    for split in ALLOWED_SPLITS:
        path = annotation_root / f"fho_sta_{split}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing official STA annotation: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"annotation root must be an object: {path}")
        nouns = _category_map(payload.get("noun_categories"), "noun_categories")
        verbs = _category_map(payload.get("verb_categories"), "verb_categories")
        if taxonomy is None:
            taxonomy = (nouns, verbs)
        elif taxonomy != (nouns, verbs):
            raise ValueError("train and val category taxonomies differ")
        videos = _video_metadata(payload)
        annotations = payload.get("annotations")
        if not isinstance(annotations, list):
            raise ValueError(f"annotations must be a list: {path}")
        source_files.append(
            {
                "split": split,
                "path": f"annotations/fho_sta_{split}.json",
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "annotation_count": len(annotations),
            }
        )
        source_annotation_count += len(annotations)
        for ordinal, annotation in enumerate(annotations):
            uid = _annotation_uid(annotation, split, ordinal)
            if uid in seen_uids:
                raise ValueError(f"duplicate STA annotation uid: {uid}")
            seen_uids.add(uid)
            parsed, reason = _parse_annotation(
                annotation,
                split=split,
                ordinal=ordinal,
                nouns=nouns,
                verbs=verbs,
                videos=videos,
            )
            if reason is not None:
                exclusions.append(Exclusion(split, uid, reason))
            else:
                assert parsed is not None
                eligible_raw.append(parsed)

    endpoint_groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for item in eligible_raw:
        endpoint_groups[(item["clip_uid"], item["clip_frame"])].append(item)
    unique_raw: list[dict[str, Any]] = []
    for key in sorted(endpoint_groups):
        group = endpoint_groups[key]
        if len(group) == 1:
            unique_raw.append(group[0])
            continue
        for item in group:
            exclusions.append(
                Exclusion(
                    item["split"],
                    item["annotation_uid"],
                    "duplicate_observation_endpoint",
                )
            )

    split_rank = {name: index for index, name in enumerate(ALLOWED_SPLITS)}
    unique_raw.sort(
        key=lambda item: (
            split_rank[item["split"]],
            item["clip_uid"],
            item["clip_frame"],
            item["annotation_uid"],
        )
    )
    candidates = [
        Candidate(sample_index=index, **item) for index, item in enumerate(unique_raw)
    ]

    missing_clips: list[str] = []
    if require_clips:
        for clip_uid in sorted({candidate.clip_uid for candidate in candidates}):
            if not (clip_root / f"{clip_uid}.mp4").is_file():
                missing_clips.append(clip_uid)
        if missing_clips:
            preview = ", ".join(missing_clips[:5])
            raise FileNotFoundError(
                f"missing {len(missing_clips)} referenced canonical clips; first: {preview}"
            )

    exclusion_counts = Counter(item.reason for item in exclusions)
    split_counts = Counter(candidate.split for candidate in candidates)
    audit = {
        "schema": "task249-candidate-inventory/1",
        "source_annotation_files": source_files,
        "source_annotation_count": source_annotation_count,
        "eligible_candidate_count": len(candidates),
        "eligible_split_counts": dict(sorted(split_counts.items())),
        "excluded_annotation_count": len(exclusions),
        "exclusion_counts": dict(sorted(exclusion_counts.items())),
        "unique_clip_count": len({candidate.clip_uid for candidate in candidates}),
        "candidate_order": "train,val;clip_uid;clip_frame;annotation_uid",
        "first_sample_id": candidates[0].sample_id if candidates else None,
        "last_sample_id": candidates[-1].sample_id if candidates else None,
        "missing_clip_count": len(missing_clips),
    }
    return candidates, audit


def select_candidates(
    candidates: Sequence[Candidate],
    *,
    num_samples: int | None = None,
    candidate_indices: Sequence[int] | None = None,
) -> list[Candidate]:
    """Select either the canonical first N or explicit zero-based candidates."""
    if num_samples is not None and candidate_indices is not None:
        raise ValueError("--num-samples and --candidate-index are mutually exclusive")

    if candidate_indices is not None:
        indices = list(candidate_indices)
        if not indices:
            raise ValueError("--candidate-index requires at least one index")
        if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
            raise ValueError("--candidate-index values must be integers")
        if len(indices) != len(set(indices)):
            raise ValueError("--candidate-index values must be unique")
        indices.sort()
        if indices[0] < 0 or indices[-1] >= len(candidates):
            raise ValueError(
                f"--candidate-index must be between 0 and {len(candidates) - 1}"
            )
        selected = [candidates[index] for index in indices]
    elif num_samples is not None:
        if (
            isinstance(num_samples, bool)
            or not isinstance(num_samples, int)
            or num_samples <= 0
        ):
            raise ValueError("--num-samples must be a positive integer")
        selected = list(candidates[:num_samples])
    else:
        selected = list(candidates)

    if not selected:
        raise ValueError("no eligible Task 249 candidates selected")
    return selected

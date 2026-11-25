"""Gate A eligibility rules and deterministic full-corpus preflight."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    CONTEXT_AFTER,
    CONTEXT_BEFORE,
    CORRUPTION_END,
    CORRUPTION_START,
    DILATION_RADIUS,
    EXPECTED_SPLIT_COUNTS,
    EXPECTED_TOTAL_CANDIDATES,
    FRAME_COUNT,
    HEIGHT,
    MIN_VISIBILITY_PIXELS,
    MIN_VISIBLE_CORRUPTION_FRAMES,
    PIPELINE_VERSION,
    PROMPT,
    SOURCE_VISIBILITY_HEIGHT,
    SOURCE_VISIBILITY_WIDTH,
    SPLITS,
    WIDTH,
)
from .source import MoviAReader, SourceExample

PREFLIGHT_SCHEMA = "task64-movi-a-preflight/1.1"


@dataclass(frozen=True)
class CandidateDecision:
    split: str
    dataset_index: int
    video_name: str
    status: str
    reason: str
    selected_instance_index: int | None = None
    segmentation_id: int | None = None
    interval_visibility_pixels: int | None = None
    source_visibility_pixels_by_frame: tuple[int, ...] = ()
    output_mask_pixels_by_frame: tuple[int, ...] = ()
    image_positions_by_frame: tuple[tuple[float, float], ...] = ()
    object_collision_frames_zero_based: tuple[int, ...] = ()
    support_pixels_by_frame: tuple[int, ...] = ()
    minimum_background_observations: int | None = None
    output_index: int | None = None


def dilated_supports(
    segmentations: np.ndarray, segmentation_id: int
) -> list[np.ndarray]:
    supports: list[np.ndarray] = []
    for frame_index in range(CORRUPTION_START, CORRUPTION_END + 1):
        mask = segmentations[frame_index] == segmentation_id
        padded = np.pad(mask, DILATION_RADIUS, mode="constant", constant_values=False)
        support = np.zeros_like(mask, dtype=bool)
        for row_offset in range(2 * DILATION_RADIUS + 1):
            for column_offset in range(2 * DILATION_RADIUS + 1):
                support |= padded[
                    row_offset : row_offset + mask.shape[0],
                    column_offset : column_offset + mask.shape[1],
                ]
        supports.append(support)
    return supports


def _excluded(example: SourceExample, reason: str) -> CandidateDecision:
    return CandidateDecision(
        split=example.split,
        dataset_index=example.dataset_index,
        video_name=example.video_name,
        status="excluded",
        reason=reason,
    )


def evaluate_candidate(example: SourceExample) -> CandidateDecision:
    segmentations = np.asarray(example.segmentations)
    visibility = np.asarray(example.visibility)
    if segmentations.shape != (FRAME_COUNT, HEIGHT, WIDTH):
        return _excluded(example, "invalid_segmentation_shape")
    if visibility.ndim != 2 or visibility.shape[1] != FRAME_COUNT:
        return _excluded(example, "invalid_visibility_shape")
    if visibility.shape[0] == 0:
        return _excluded(example, "no_instances")
    segmentation_labels = np.unique(segmentations)
    if np.any(segmentation_labels > visibility.shape[0]):
        return _excluded(example, "invalid_segmentation_id")

    eligible: list[tuple[int, int]] = []
    for instance_index, row in enumerate(visibility):
        interval = row[CORRUPTION_START : CORRUPTION_END + 1]
        if (
            int(row[CONTEXT_BEFORE]) >= MIN_VISIBILITY_PIXELS
            and int(row[CONTEXT_AFTER]) >= MIN_VISIBILITY_PIXELS
            and int(np.count_nonzero(interval >= MIN_VISIBILITY_PIXELS))
            >= MIN_VISIBLE_CORRUPTION_FRAMES
        ):
            eligible.append((int(interval.sum()), instance_index))
    if not eligible:
        return _excluded(example, "no_eligible_object")

    _, selected_instance_index = min(
        eligible,
        key=lambda item: (-item[0], item[1]),
    )
    segmentation_id = selected_instance_index + 1
    selected_visibility = visibility[selected_instance_index].astype(np.int64)
    output_mask_pixels = np.count_nonzero(
        segmentations == segmentation_id,
        axis=(1, 2),
    )
    required_frames = [
        CONTEXT_BEFORE,
        CONTEXT_AFTER,
        *(
            frame_index
            for frame_index in range(CORRUPTION_START, CORRUPTION_END + 1)
            if selected_visibility[frame_index] >= MIN_VISIBILITY_PIXELS
        ),
    ]
    if any(output_mask_pixels[frame_index] == 0 for frame_index in required_frames):
        return _excluded(example, "eligible_source_visibility_missing_output_mask")
    if np.any((selected_visibility == 0) & (output_mask_pixels > 0)):
        return _excluded(example, "zero_source_visibility_has_output_mask")

    image_positions_by_frame: tuple[tuple[float, float], ...] = ()
    if example.image_positions is not None:
        image_positions = np.asarray(example.image_positions)
        if image_positions.shape != (visibility.shape[0], FRAME_COUNT, 2):
            return _excluded(example, "invalid_image_positions_shape")
        image_positions_by_frame = tuple(
            (float(position[0]), float(position[1]))
            for position in image_positions[selected_instance_index]
        )

    object_collision_frames_zero_based: tuple[int, ...] = ()
    if example.collision_frames is not None or example.collision_instances is not None:
        collision_frames = np.asarray(example.collision_frames)
        collision_instances = np.asarray(example.collision_instances)
        if collision_frames.ndim != 1 or collision_instances.shape != (
            len(collision_frames),
            2,
        ):
            return _excluded(example, "invalid_collision_shape")
        selected_collision_frames = {
            int(frame) - 1
            for frame, pair in zip(
                collision_frames,
                collision_instances,
            )
            if selected_instance_index in {int(pair[0]), int(pair[1])}
            and any(
                0 <= int(instance_index) < visibility.shape[0]
                and int(instance_index) != selected_instance_index
                for instance_index in pair
            )
            and 1 <= int(frame) <= FRAME_COUNT
        }
        object_collision_frames_zero_based = tuple(sorted(selected_collision_frames))

    for instance_index, row in enumerate(visibility):
        if instance_index == selected_instance_index:
            continue
        if (
            int(row[CONTEXT_BEFORE]) >= MIN_VISIBILITY_PIXELS
            and int(row[CONTEXT_AFTER]) >= MIN_VISIBILITY_PIXELS
            and np.all(row[CORRUPTION_START : CORRUPTION_END + 1] == 0)
        ):
            return _excluded(example, "ambiguous_natural_disappearance")

    supports = dilated_supports(segmentations, segmentation_id)
    for offset, support in enumerate(supports):
        frame_index = CORRUPTION_START + offset
        other_instance = (segmentations[frame_index] != 0) & (
            segmentations[frame_index] != segmentation_id
        )
        if np.any(support & other_instance):
            return _excluded(example, "dilated_support_overlaps_other_instance")

    support_union = np.logical_or.reduce(supports)
    background_observations = np.count_nonzero(segmentations == 0, axis=0)
    if np.any(support_union & (background_observations == 0)):
        return _excluded(example, "missing_background_observation")

    return CandidateDecision(
        split=example.split,
        dataset_index=example.dataset_index,
        video_name=example.video_name,
        status="eligible",
        reason="eligible",
        selected_instance_index=selected_instance_index,
        segmentation_id=segmentation_id,
        interval_visibility_pixels=int(
            selected_visibility[CORRUPTION_START : CORRUPTION_END + 1].sum()
        ),
        source_visibility_pixels_by_frame=tuple(
            int(value) for value in selected_visibility
        ),
        output_mask_pixels_by_frame=tuple(int(value) for value in output_mask_pixels),
        image_positions_by_frame=image_positions_by_frame,
        object_collision_frames_zero_based=object_collision_frames_zero_based,
        support_pixels_by_frame=tuple(int(mask.sum()) for mask in supports),
        minimum_background_observations=int(
            background_observations[support_union].min()
        ),
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_payload(
    dataset_root: Path, decisions: list[CandidateDecision]
) -> dict[str, Any]:
    ordered = sorted(
        decisions,
        key=lambda item: (SPLITS.index(item.split), item.video_name),
    )
    output_index = 0
    indexed: list[CandidateDecision] = []
    for decision in ordered:
        if decision.status == "eligible":
            indexed.append(
                CandidateDecision(**{**asdict(decision), "output_index": output_index})
            )
            output_index += 1
        else:
            indexed.append(decision)
    reasons = Counter(item.reason for item in indexed if item.status == "excluded")
    split_summary = {}
    for split in SPLITS:
        split_items = [item for item in indexed if item.split == split]
        split_summary[split] = {
            "candidates": len(split_items),
            "eligible": sum(item.status == "eligible" for item in split_items),
            "excluded": sum(item.status == "excluded" for item in split_items),
        }
    return {
        "schema_version": PREFLIGHT_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "prompt_sha256": hashlib.sha256((PROMPT + "\n").encode("utf-8")).hexdigest(),
        "source": {
            "dataset_info_sha256": _file_sha256(dataset_root / "dataset_info.json"),
            "features_sha256": _file_sha256(dataset_root / "features.json"),
            "native_width": WIDTH,
            "native_height": HEIGHT,
        },
        "parameters": {
            "split_order": list(SPLITS),
            "context_frames": [CONTEXT_BEFORE, CONTEXT_AFTER],
            "corruption_frames": [CORRUPTION_START, CORRUPTION_END],
            "minimum_visibility_pixels": MIN_VISIBILITY_PIXELS,
            "minimum_visible_corruption_frames": MIN_VISIBLE_CORRUPTION_FRAMES,
            "source_visibility_resolution": [
                SOURCE_VISIBILITY_WIDTH,
                SOURCE_VISIBILITY_HEIGHT,
            ],
            "output_mask_resolution": [WIDTH, HEIGHT],
            "dilation_radius": DILATION_RADIUS,
        },
        "summary": {
            "total_candidates": len(indexed),
            "eligible": output_index,
            "excluded": len(indexed) - output_index,
            "by_split": split_summary,
            "exclusions_by_reason": dict(sorted(reasons.items())),
        },
        "candidates": [asdict(item) for item in indexed],
    }


def run_preflight(dataset_root: Path, manifest_path: Path) -> dict[str, Any]:
    dataset_root = Path(dataset_root).expanduser().resolve()
    reader = MoviAReader(dataset_root)
    decisions: list[CandidateDecision] = []
    names: dict[str, set[str]] = {split: set() for split in SPLITS}
    for split in SPLITS:
        for example in reader.iter_examples(split, include_video=False):
            if example.video_name in names[split]:
                raise ValueError(
                    f"duplicate metadata.video_name in {split}: {example.video_name}"
                )
            names[split].add(example.video_name)
            decisions.append(evaluate_candidate(example))
            if len(decisions) % 100 == 0:
                print(
                    f"preflight processed {len(decisions)}/{EXPECTED_TOTAL_CANDIDATES}"
                )
    observed = Counter(item.split for item in decisions)
    if dict(observed) != EXPECTED_SPLIT_COUNTS:
        raise ValueError(
            f"preflight split counts differ: expected={EXPECTED_SPLIT_COUNTS}, "
            f"observed={dict(observed)}"
        )
    payload = _manifest_payload(dataset_root, decisions)
    if payload["summary"]["total_candidates"] != EXPECTED_TOTAL_CANDIDATES:
        raise ValueError("preflight candidate total differs from contract")
    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=manifest_path.parent,
        prefix=f".{manifest_path.name}-",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(manifest_path)
    print(json.dumps(payload["summary"], sort_keys=True))
    return payload


def load_manifest(dataset_root: Path, manifest_path: Path) -> dict[str, Any]:
    dataset_root = Path(dataset_root).expanduser().resolve()
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != PREFLIGHT_SCHEMA:
        raise ValueError("unsupported or missing preflight schema")
    if payload.get("pipeline_version") != PIPELINE_VERSION:
        raise ValueError(
            "preflight pipeline version differs from current implementation"
        )
    expected_prompt_hash = hashlib.sha256((PROMPT + "\n").encode("utf-8")).hexdigest()
    if payload.get("prompt_sha256") != expected_prompt_hash:
        raise ValueError("preflight Prompt hash differs from the approved exact Prompt")
    source = payload.get("source", {})
    if source.get("dataset_info_sha256") != _file_sha256(
        dataset_root / "dataset_info.json"
    ):
        raise ValueError("preflight dataset_info.json hash differs from source")
    if source.get("features_sha256") != _file_sha256(dataset_root / "features.json"):
        raise ValueError("preflight features.json hash differs from source")
    summary = payload.get("summary", {})
    if summary.get("total_candidates") != EXPECTED_TOTAL_CANDIDATES:
        raise ValueError("preflight candidate count differs from contract")
    eligible = [
        item
        for item in payload.get("candidates", [])
        if item.get("status") == "eligible"
    ]
    if [item.get("output_index") for item in eligible] != list(range(len(eligible))):
        raise ValueError(
            "preflight eligible output indices are not zero-based and continuous"
        )
    return payload

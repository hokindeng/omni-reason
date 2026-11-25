"""Deterministic four-file generation from publisher PhysInOne RGB/seg frames."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.base import TaskSample, validate_sample, write_sample

from . import config
from .render import identity_color, render_pair
from .segmentation import FrameSegment, plan_mode_b, validate_complete_coverage
from .sources import Candidate, load_candidates, select_gate_b


@dataclass(frozen=True)
class SegmentedCandidate:
    candidate: Candidate
    sample_id: str
    segment: FrameSegment


def prompt_for_scene(
    scene_id: str,
    *,
    dynamic_labels: tuple[int, ...] | None = None,
    caption: str | None = None,
) -> str:
    """Describe the visible objects and their exact mask colors in natural language."""

    objects = config.MASK_OBJECTS_BY_SCENE.get(scene_id)
    if objects is not None:
        descriptions = []
        for label, object_name in objects.items():
            red, green, blue = identity_color(label)
            color_name = config.MASK_COLOR_NAMES[label]
            descriptions.append(
                f"the {object_name} in translucent {color_name} "
                f"(RGB {red}, {green}, {blue})"
            )
        opening = (
            "Apply colored masks with crisp outlines to these visible objects in every frame: "
            + "; ".join(descriptions)
            + "."
        )
        continuity = " Keep each named object the same color throughout the video."
    else:
        if not dynamic_labels or not caption or not caption.strip():
            raise ValueError(f"missing Full prompt facts: {scene_id}")
        palette = "; ".join(
            f"RGB {red}, {green}, {blue}"
            for red, green, blue in (identity_color(label) for label in dynamic_labels)
        )
        opening = (
            "Apply colored masks with crisp outlines to the moving foreground objects in every "
            f"frame, using one stable color per object from this exact palette: {palette}. "
            f"The scene is described as follows: {caption.strip()}"
        )
        continuity = " Keep each masked object the same color throughout the video."
    return (
        opening
        + continuity
        + " Leave every other "
        "surface, object, shadow, and the background in its original RGB appearance. Return the "
        "same complete video segment with the original camera, resolution, frame order, frame "
        "rate, and duration, and add no text."
    )


def dynamic_labels_for_paths(seg_paths: list[Path]) -> tuple[int, ...]:
    labels: set[int] = set()
    for path in seg_paths:
        with np.load(path) as archive:
            values = archive["seg"]
        labels.update(
            int(value)
            for value in np.unique(values)
            if config.DYNAMIC_ID_MIN <= int(value) <= config.DYNAMIC_ID_MAX
        )
    return tuple(sorted(labels))


def segment_candidates(
    census: tuple[Candidate, ...],
    selected: tuple[Candidate, ...],
) -> tuple[SegmentedCandidate, ...]:
    """Expand selected source scenes using stable ordinals from the complete census."""

    segments_by_scene: dict[str, tuple[SegmentedCandidate, ...]] = {}
    output_ordinal = 0
    for candidate in census:
        planned = plan_mode_b(candidate.num_frames)
        validate_complete_coverage(candidate.num_frames, planned)
        expanded = []
        for segment in planned:
            expanded.append(
                SegmentedCandidate(
                    candidate=candidate,
                    sample_id=f"{config.TASK_ID}_{config.TASK_NAME}_{output_ordinal:09d}",
                    segment=segment,
                )
            )
            output_ordinal += 1
        segments_by_scene[candidate.scene_id] = tuple(expanded)
    return tuple(
        segment
        for candidate in selected
        for segment in segments_by_scene[candidate.scene_id]
    )


def source_time_bounds(candidate: Candidate, segment: FrameSegment) -> tuple[float, float]:
    """Read exact publisher camera timestamps for one half-open interval."""

    camera_path = candidate.scene_root.parents[1] / str(candidate.camera_record["path"])
    camera = json.loads(camera_path.read_text(encoding="utf-8"))
    frames = camera.get("frames")
    if not isinstance(frames, list) or len(frames) != candidate.num_frames:
        raise ValueError(f"camera timestamp count differs: {candidate.scene_id}")
    times = [float(frame["time_abs"]) for frame in frames]
    if any(times[index + 1] <= times[index] for index in range(len(times) - 1)):
        raise ValueError(f"camera timestamps are not strictly increasing: {candidate.scene_id}")
    start_time = times[segment.start]
    if segment.end < len(times):
        end_time = times[segment.end]
    else:
        end_time = times[-1] + 1.0 / candidate.fps
    return start_time, end_time


def select_candidates(
    census: tuple[Candidate, ...],
    *,
    gate_b: bool = False,
    num_samples: int | None = None,
    scene_ids: tuple[str, ...] | None = None,
    shard_index: int | None = None,
    shard_count: int | None = None,
) -> tuple[Candidate, ...]:
    selectors = sum(
        bool(value)
        for value in (num_samples is not None, gate_b, scene_ids, shard_count is not None)
    )
    if selectors > 1:
        raise ValueError("num_samples, gate_b, scene_ids, and sharding are mutually exclusive")
    candidates = select_gate_b(census) if gate_b else census
    if scene_ids is not None:
        by_scene = {candidate.scene_id: candidate for candidate in census}
        missing = set(scene_ids) - set(by_scene)
        if missing:
            raise ValueError(f"requested scenes are absent: {sorted(missing)}")
        candidates = tuple(by_scene[scene_id] for scene_id in scene_ids)
    if (shard_index is None) != (shard_count is None):
        raise ValueError("shard_index and shard_count must be supplied together")
    if shard_count is not None:
        if shard_count <= 0 or shard_index is None or not 0 <= shard_index < shard_count:
            raise ValueError("invalid deterministic shard")
        candidates = tuple(
            candidate
            for index, candidate in enumerate(candidates)
            if index % shard_count == shard_index
        )
    if num_samples is not None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        candidates = candidates[:num_samples]
    return candidates


def generate(
    *,
    raw_root: Path,
    output_root: Path,
    commit: str,
    gate_b: bool = False,
    num_samples: int | None = None,
    scene_ids: tuple[str, ...] | None = None,
    shard_index: int | None = None,
    shard_count: int | None = None,
) -> dict[str, object]:
    census = load_candidates(raw_root)
    candidates = select_candidates(
        census,
        gate_b=gate_b,
        num_samples=num_samples,
        scene_ids=scene_ids,
        shard_index=shard_index,
        shard_count=shard_count,
    )
    segmented = segment_candidates(census, candidates)
    result: dict[str, object] = {"written": 0, "skipped": 0, "failed": 0}
    for item in segmented:
        candidate = item.candidate
        segment = item.segment
        destination = output_root / item.sample_id
        rgb_paths = [
            raw_root / str(record["path"])
            for record in candidate.rgb_records[segment.start:segment.end]
        ]
        seg_paths = [
            raw_root / str(record["path"])
            for record in candidate.seg_records[segment.start:segment.end]
        ]
        expected_dynamic_labels = dynamic_labels_for_paths(seg_paths)
        caption_path = raw_root / str(candidate.caption_record["path"])
        prompt = prompt_for_scene(
            candidate.scene_id,
            dynamic_labels=expected_dynamic_labels,
            caption=caption_path.read_text(encoding="utf-8"),
        )
        source_uri = f"{config.RAW_S3_PREFIX}/source/scenes/{candidate.scene_id}/"
        source = {
            "dataset": config.SOURCE_DATASET,
            "split": "train-p01",
            "sample_id": (
                f"{candidate.scene_id}/{candidate.camera}"
                f"#frames={segment.start}:{segment.end}"
            ),
            "uri": source_uri,
        }
        if destination.exists():
            metadata = validate_sample(destination, commit, item.sample_id)
            if metadata["source"] != source:
                raise ValueError(f"existing sample source collision: {item.sample_id}")
            if (destination / "prompt.txt").read_text(encoding="utf-8") != prompt + "\n":
                raise ValueError(f"existing sample Prompt collision: {item.sample_id}")
            result["skipped"] = int(result["skipped"]) + 1
            continue
        with tempfile.TemporaryDirectory(prefix="task668-") as temporary:
            temp = Path(temporary)
            input_path = temp / "input_video.mp4"
            target_path = temp / "target_video.mp4"
            rendered = render_pair(rgb_paths, seg_paths, input_path, target_path, candidate.fps)
            if (
                rendered["width"] != candidate.width
                or rendered["height"] != candidate.height
                or rendered["num_frames"] != segment.frame_count
            ):
                raise ValueError(f"rendered media differs from camera metadata: {candidate.scene_id}")
            if not rendered["dynamic_labels_seen"]:
                raise ValueError(f"scene lacks publisher dynamic object IDs: {candidate.scene_id}")
            visible_labels = {int(label) for label in rendered["dynamic_labels_seen"]}
            if set(expected_dynamic_labels) != visible_labels:
                raise ValueError(f"Prompt mask palette differs: {candidate.scene_id}")
            described_objects = config.MASK_OBJECTS_BY_SCENE.get(candidate.scene_id)
            if described_objects is not None and set(described_objects) != visible_labels:
                raise ValueError(f"natural-language mask descriptions differ: {candidate.scene_id}")
            camera_digest = str(candidate.camera_record["sha256"])
            caption_digest = str(candidate.caption_record["sha256"])
            start_time, end_time = source_time_bounds(candidate, segment)
            optional = {
                "upstream_repository": config.SOURCE_SHARD_REPOSITORY,
                "upstream_revision": config.SOURCE_SHARD_REVISION,
                "upstream_archive_path": candidate.archive_path,
                "upstream_archive_size_bytes": candidate.archive_size_bytes,
                "scene_id": candidate.scene_id,
                "camera": candidate.camera,
                "camera_metadata_sha256": camera_digest,
                "caption_sha256": caption_digest,
                "source_inventory_digest": candidate.inventory_digest,
                "source_inventory_sha256": candidate.inventory_file_sha256,
                "source_scene_record_sha256": candidate.scene_record_sha256,
                "publisher_mask_encoding": {
                    "0": "background",
                    "1-127": "static foreground object IDs",
                    "128-255": "dynamic foreground object IDs",
                },
                "labels_seen": rendered["labels_seen"],
                "static_labels_seen": rendered["static_labels_seen"],
                "dynamic_labels_seen": rendered["dynamic_labels_seen"],
                "overlayed_id_range": [config.DYNAMIC_ID_MIN, config.DYNAMIC_ID_MAX],
                "identity_colors_rgb": rendered["identity_colors_rgb"],
                "mask_objects": [
                    {
                        "object": (
                            described_objects[label]
                            if described_objects is not None
                            else "moving foreground object described in the source caption"
                        ),
                        "color": config.MASK_COLOR_NAMES.get(label, "exact RGB color"),
                        "rgb": list(identity_color(label)),
                    }
                    for label in expected_dynamic_labels
                ],
                "overlay_alpha": config.MASK_ALPHA,
                "contour_width_pixels": config.CONTOUR_WIDTH,
                "selection_stratum": candidate.stratum,
                "frame_segmentation": {
                    "mode": "B",
                    "interval_convention": "zero_based_half_open",
                    "source_total_frames": candidate.num_frames,
                    "segment_index": segment.index,
                    "segment_count": segment.count,
                    "start_frame": segment.start,
                    "end_frame_exclusive": segment.end,
                    "frame_count": segment.frame_count,
                    "start_time_seconds": start_time,
                    "end_time_seconds_exclusive": end_time,
                    "tail_40_policy": "merge_previous_if_present",
                    "tail_merged": segment.tail_merged,
                },
                "complete_scene": segment.start == 0 and segment.end == candidate.num_frames,
            }
            sample = TaskSample(
                sample_id=item.sample_id,
                input_video=input_path,
                target_video=target_path,
                prompt=prompt,
                task={"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "v2v"},
                source=source,
                pipeline={"name": config.TASK_NAME, "version": config.PIPELINE_VERSION, "commit": commit},
                optional=optional,
            )
            status, _ = write_sample(sample, output_root)
            result[status] = int(result[status]) + 1
    result.update({
        "candidate_count": len(census),
        "excluded_fewer_than_10_frames": sum(candidate.num_frames < 10 for candidate in candidates),
        "requested_source_count": len(candidates),
        "requested_count": len(segmented),
        "segmentation_mode": "B",
        "gate_b": gate_b,
        "scene_ids": list(scene_ids) if scene_ids is not None else None,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "source_inventory_sha256": hashlib.sha256((raw_root / "source_inventory.json").read_bytes()).hexdigest(),
    })
    return result

"""Deterministic MOVi-E RGB-to-visible-instance-mask transformation."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import imageio_ffmpeg
import numpy as np

from core.base import TaskSample, validate_sample, write_sample
from .config import (
    FPS, FRAME_COUNT, FRAME_SIZE, MAX_INTERNAL_GAP_FOR_DUPLICATE_ASSET,
    MINIMUM_IDENTITY_PIXELS, PALETTE, PIPELINE_VERSION, PROMPT, RAW_PREFIX,
    TASK_ID, TASK_NAME, TRAIN_SOURCE_COUNT,
)
from .source import SourceRecord, decode_record, source_records


def longest_internal_gap(present: np.ndarray) -> int:
    indexes = np.flatnonzero(present)
    if indexes.size < 2:
        return 0
    longest = current = 0
    for value in present[indexes[0] : indexes[-1] + 1]:
        if value:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def visible_statistics(segmentations: np.ndarray, num_instances: int) -> list[dict[str, Any]]:
    result = []
    for source_label in range(1, num_instances + 1):
        counts = np.count_nonzero(segmentations == source_label, axis=(1, 2))
        present = counts > 0
        qualifying = counts >= MINIMUM_IDENTITY_PIXELS
        first_visible = int(np.flatnonzero(present)[0]) if np.any(present) else None
        first_qualifying = int(np.flatnonzero(qualifying)[0]) if np.any(qualifying) else None
        result.append(
            {
                "source_label": source_label,
                "visible_counts": counts.tolist(),
                "first_visible_frame": first_visible,
                "first_qualifying_frame": first_qualifying,
                "longest_internal_zero_gap": longest_internal_gap(present),
            }
        )
    return result


def eligibility(sample: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    video = sample["video"]
    masks = sample["segmentations"]
    num_instances = int(sample["num_instances"])
    labels = sorted(int(value) for value in np.unique(masks))
    expected_shape = (FRAME_COUNT, FRAME_SIZE, FRAME_SIZE)
    reasons = []
    if video.shape != (*expected_shape, 3) or video.dtype != np.uint8:
        reasons.append("rgb_shape_or_dtype")
    if masks.shape != expected_shape or masks.dtype != np.uint8:
        reasons.append("segmentation_shape_or_dtype")
    if sample["num_frames"] != FRAME_COUNT or sample["height"] != FRAME_SIZE or sample["width"] != FRAME_SIZE:
        reasons.append("metadata_geometry")
    if not 1 <= num_instances <= len(PALETTE):
        reasons.append("instance_count_out_of_palette_range")
    if len(sample["asset_ids"]) != num_instances:
        reasons.append("asset_count_mismatch")
    unknown = [value for value in labels if value < 0 or value > num_instances]
    if unknown:
        reasons.append("unknown_segmentation_label")
    missing = [value for value in range(1, num_instances + 1) if value not in labels]
    if missing:
        reasons.append("instance_never_visible")

    stats = visible_statistics(masks, num_instances)
    duplicate_assets = {
        asset for asset, count in Counter(sample["asset_ids"]).items() if count > 1
    }
    ambiguous = []
    for item in stats:
        asset = sample["asset_ids"][item["source_label"] - 1]
        if (
            asset in duplicate_assets
            and item["longest_internal_zero_gap"] > MAX_INTERNAL_GAP_FOR_DUPLICATE_ASSET
        ):
            ambiguous.append(item["source_label"])
    if ambiguous:
        reasons.append("duplicate_appearance_reidentification_ambiguity")
    diagnostics = {
        "eligible": not reasons,
        "exclusion_reasons": reasons,
        "labels_observed": labels,
        "duplicate_asset_ids": sorted(duplicate_assets),
        "ambiguous_source_labels": ambiguous,
        "instance_visibility": stats,
    }
    return not reasons, diagnostics


def _anchor(segmentations: np.ndarray, item: dict[str, Any]) -> tuple[int, int, float, float, int]:
    source_label = item["source_label"]
    first_qualifying = item["first_qualifying_frame"]
    tiny_only = first_qualifying is None
    frame = item["first_visible_frame"] if tiny_only else first_qualifying
    if frame is None:
        return (2, FRAME_COUNT + 1, float("inf"), float("inf"), source_label)
    ys, xs = np.nonzero(segmentations[frame] == source_label)
    return (int(tiny_only), int(frame), float(xs.mean()), float(ys.mean()), source_label)


def identity_order(segmentations: np.ndarray, diagnostics: dict[str, Any]) -> list[int]:
    return [
        value[-1]
        for value in sorted(
            _anchor(segmentations, item)
            for item in diagnostics["instance_visibility"]
        )
    ]


def colorize(segmentations: np.ndarray, order: list[int]) -> np.ndarray:
    result = np.zeros((*segmentations.shape, 3), dtype=np.uint8)
    for display_index, source_label in enumerate(order):
        result[segmentations == source_label] = PALETTE[display_index]
    return result


def encode_video(frames: np.ndarray, output: Path) -> None:
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
        f"{FRAME_SIZE}x{FRAME_SIZE}", "-framerate", str(FPS), "-i", "-",
        "-frames:v", str(FRAME_COUNT), "-an", "-c:v", "libx264", "-preset", "medium",
        "-crf", "8", "-pix_fmt", "yuv420p", "-threads", "1", "-g", str(FRAME_COUNT),
        "-keyint_min", str(FRAME_COUNT), "-sc_threshold", "0", "-movflags", "+faststart",
        "-video_track_timescale", "90000", "-map_metadata", "-1", str(output),
    ]
    subprocess.run(command, input=np.ascontiguousarray(frames).tobytes(), check=True)


def select_ordinals(ordinals: list[int] | None, num_samples: int | None) -> list[int]:
    if ordinals is not None:
        selected = ordinals
    elif num_samples is not None:
        selected = list(range(num_samples))
    else:
        selected = list(range(TRAIN_SOURCE_COUNT))
    if not selected:
        raise ValueError("at least one candidate is required")
    if len(selected) != len(set(selected)) or any(value < 0 for value in selected):
        raise ValueError("candidate ordinals must be unique non-negative integers")
    return selected


def eligible_records(raw_root: Path) -> Iterator[tuple[int, SourceRecord, dict[str, Any], dict[str, Any]]]:
    candidate_ordinal = 0
    for record in source_records(raw_root):
        sample = decode_record(record)
        accepted, diagnostics = eligibility(sample)
        if accepted:
            yield candidate_ordinal, record, sample, diagnostics
            candidate_ordinal += 1


def generate(
    raw_root: Path,
    output_root: Path,
    commit: str,
    *,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
) -> dict[str, Any]:
    selected = select_ordinals(ordinals, num_samples)
    wanted = set(selected)
    maximum = max(wanted)
    written = skipped = 0
    found: set[int] = set()
    scanned_candidates = 0
    for ordinal, record, sample, diagnostics in eligible_records(raw_root):
        scanned_candidates = ordinal + 1
        if ordinal > maximum:
            break
        if ordinal not in wanted:
            continue
        found.add(ordinal)
        order = identity_order(sample["segmentations"], diagnostics)
        target = colorize(sample["segmentations"], order)
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
        source = {
            "dataset": "Google Research Kubric MOVi-E 256x256 v1.0.0",
            "split": "train",
            "sample_id": (
                f"movi_e/256x256/1.0.0/train/shard-{record.shard_index:05d}/"
                f"record-{record.record_index:05d}/{sample['video_name']}"
            ),
            "uri": RAW_PREFIX + "/",
        }
        optional = {
            "official_video_name": sample["video_name"],
            "source_shard": record.shard_path.name,
            "source_shard_index": record.shard_index,
            "source_record_index": record.record_index,
            "source_record_sha256": sample["record_sha256"],
            "source_num_instances": sample["num_instances"],
            "identity_order_source_labels": order,
            "identity_assignment": (
                "first >=16-pixel frame, centroid x/y, source label; tiny-only objects last by "
                "first nonzero frame, centroid x/y, source label"
            ),
            "ambiguity_filter": (
                "exclude a duplicate asset appearance when that track has an internal absence "
                "longer than one consecutive frame"
            ),
            "diagnostics": diagnostics,
            "rgb_tensor_sha256": hashlib.sha256(sample["video"].tobytes()).hexdigest(),
            "segmentation_tensor_sha256": hashlib.sha256(
                sample["segmentations"].tobytes()
            ).hexdigest(),
        }
        pipeline = {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit}
        destination = output_root / sample_id
        if destination.exists():
            status, checked = write_sample(
                TaskSample(
                    sample_id, Path("unused"), Path("unused"), PROMPT,
                    task, source, pipeline, optional,
                ), output_root,
            )
            validate_sample(checked, commit)
        else:
            with tempfile.TemporaryDirectory(prefix="task491-") as temporary_name:
                temporary = Path(temporary_name)
                encode_video(sample["video"], temporary / "input_video.mp4")
                encode_video(target, temporary / "target_video.mp4")
                status, checked = write_sample(
                    TaskSample(
                        sample_id, temporary / "input_video.mp4", temporary / "target_video.mp4",
                        PROMPT, task, source, pipeline, optional,
                    ), output_root,
                )
                validate_sample(checked, commit)
        if status == "written":
            written += 1
        else:
            skipped += 1
    if found != wanted:
        raise ValueError(f"selected eligible candidates were not found: {sorted(wanted - found)}")
    return {
        "selected_ordinals": selected,
        "eligible_candidates_scanned": scanned_candidates,
        "written": written,
        "skipped": skipped,
        "output_root": str(output_root),
        "pipeline_commit": commit,
    }


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")

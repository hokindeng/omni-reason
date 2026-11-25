from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from reference.metadata_contract.core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    FPS,
    FRAME_COUNT,
    HEIGHT,
    PANEL_LABELS,
    PIPELINE_VERSION,
    POSITIONS,
    SOURCE_DATASET,
    SOURCE_ROOT_URI,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)
from .source import sha256_file


def probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = stream["avg_frame_rate"].split("/", 1)
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(numerator) / float(denominator),
        "num_frames": int(stream["nb_read_frames"]),
    }


def build_metadata(
    sample_root: Path,
    sample: dict[str, Any],
    episodes: dict[str, Any],
    pipeline_commit: str,
    selection_sha256: str,
    inventory_sha256: str,
) -> dict[str, Any]:
    sample_id = sample_root.name
    input_media = {"file": "input_video.mp4", **probe_video(sample_root / "input_video.mp4")}
    target_media = {"file": "target_video.mp4", **probe_video(sample_root / "target_video.mp4")}
    expected = {"width": WIDTH, "height": HEIGHT, "fps": float(FPS), "num_frames": FRAME_COUNT}
    if {key: input_media[key] for key in expected} != expected or {key: target_media[key] for key in expected} != expected:
        raise ValueError("generated media contract drift")
    references = []
    for relative, mime, properties in (
        ("reference/instruction.png", "image/png", {"width": WIDTH, "height": 180}),
        ("reference/instruction.txt", "text/plain", {}),
    ):
        path = sample_root / relative
        references.append({"path": relative, "mime_type": mime, "bytes": path.stat().st_size, "sha256": sha256_file(path), "properties": properties})
    correct_index = ord(sample["correct_panel"]) - ord("A")
    candidate_records = []
    for panel, key in zip(PANEL_LABELS, sample["candidates"]):
        episode = episodes[key]
        candidate_records.append({
            "panel": panel,
            "episode_key": key,
            "episode_index": episode["episode_index"],
            "source_file_path": episode["source_file_path"],
            "source_shard": episode["shard"],
            "source_frames_zero_based_half_open": [episode["window_start"], episode["window_start"] + FRAME_COUNT],
            "official_language_annotations": episode["annotations"],
            "task_family": episode["task_family"],
            "matches_reference": panel == sample["correct_panel"],
        })
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": "train debugging subset",
            "sample_id": f"episode-{episodes[sample['reference_episode']]['episode_index']}",
            "uri": f"{SOURCE_ROOT_URI}/{episodes[sample['reference_episode']]['shard']}",
        },
        "media": {"input": input_media, "target": target_media},
        "reference": {"directory": "reference", "assets": references},
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": pipeline_commit},
        "optional": {
            "task_semantics": "natural_language_conditioned_four_way_real_robot_video_matching",
            "reference_instruction": episodes[sample["reference_episode"]]["annotations"][0],
            "reference_episode_key": sample["reference_episode"],
            "candidate_order": list(PANEL_LABELS),
            "candidate_records": candidate_records,
            "correct_panel": sample["correct_panel"],
            "correct_candidate_index": correct_index,
            "negative_uniqueness_check": "all_three_official_language_fields_checked_and_pairwise_distinct_task_families",
            "target_edit": "green_border_and_MATCH_in_gutter_only",
            "panel_positions_xy": [list(position) for position in POSITIONS],
            "coverage": sample["coverage"],
            "gate_b_selection_sha256": selection_sha256,
            "source_inventory_sha256": inventory_sha256,
            "official_source_root": "gs://gresearch/robotics/droid_100/1.0.0/",
            "review_only_validation": True,
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=pipeline_commit)
    (sample_root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


def build_full_metadata(
    sample_root: Path,
    sample: dict[str, Any],
    episodes: dict[str, dict[str, Any]],
    pipeline_commit: str,
    census_digest: str,
    source_lock_digest: str,
) -> dict[str, Any]:
    sample_id = sample_root.name
    input_media = {"file": "input_video.mp4", **probe_video(sample_root / "input_video.mp4")}
    target_media = {"file": "target_video.mp4", **probe_video(sample_root / "target_video.mp4")}
    expected = {"width": WIDTH, "height": HEIGHT, "fps": float(FPS), "num_frames": FRAME_COUNT}
    if {key: input_media[key] for key in expected} != expected or {key: target_media[key] for key in expected} != expected:
        raise ValueError("generated Full media contract drift")
    references = []
    for relative, mime, properties in (
        ("reference/instruction.png", "image/png", {"width": WIDTH, "height": 180}),
        ("reference/instruction.txt", "text/plain", {}),
    ):
        path = sample_root / relative
        references.append({"path": relative, "mime_type": mime, "bytes": path.stat().st_size, "sha256": sha256_file(path), "properties": properties})
    candidate_records = []
    for panel, episode_id in zip(PANEL_LABELS, sample["candidates"]):
        episode = episodes[episode_id]
        candidate_records.append({
            "panel": panel,
            "episode_key": episode_id,
            "episode_index": episode["rlds_episode_index"],
            "source_file_path": episode["source_file_path"],
            "source_shard": episode["source_shard"],
            "source_frames_zero_based_half_open": [episode["window_start"], episode["window_start"] + FRAME_COUNT],
            "official_language_annotations": episode["annotations"],
            "official_current_task": episode["official_current_task"],
            "task_family": episode["task_family"],
            "matches_reference": panel == sample["correct_panel"],
        })
    reference = episodes[sample["reference_episode"]]
    reference_instruction = reference["annotations"][reference["reference_annotation_index"]]
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": "DROID r2d2_faceblur/1.0.0 Full RLDS",
            "split": sample["split"],
            "sample_id": reference["episode_id"],
            "uri": f"generator://droid/1.0.0/{reference['source_shard']}",
        },
        "media": {"input": input_media, "target": target_media},
        "reference": {"directory": "reference", "assets": references},
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": pipeline_commit},
        "optional": {
            "task_semantics": "natural_language_conditioned_four_way_real_robot_video_matching",
            "reference_instruction": reference_instruction,
            "reference_annotation_index": reference["reference_annotation_index"],
            "reference_episode_key": reference["episode_id"],
            "candidate_order": list(PANEL_LABELS),
            "candidate_records": candidate_records,
            "correct_panel": sample["correct_panel"],
            "correct_candidate_index": ord(sample["correct_panel"]) - ord("A"),
            "negative_uniqueness_check": "all_three_official_language_fields_checked_and_pairwise_distinct_sealed_semantic_task_families",
            "target_edit": "green_border_and_MATCH_in_gutter_only",
            "panel_positions_xy": [list(position) for position in POSITIONS],
            "coverage": [
                f"split:{sample['split']}",
                "pairwise_distinct_sealed_semantic_task_families",
                f"correct_panel:{sample['correct_panel']}",
            ],
            "full_census_sha256": census_digest,
            "source_inventory_sha256": source_lock_digest,
            "official_source_root": "gs://gresearch/robotics/droid/1.0.0/",
            "review_only_validation": False,
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=pipeline_commit)
    (sample_root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata

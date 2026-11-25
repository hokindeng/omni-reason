from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from core import compute_sample_fingerprint, validate_metadata

from . import config
from .contract import (
    CLIP_FRAMES,
    CONTEXT_MARGIN,
    INPUT_FRAMES,
    OUTPUT_SIZE,
    PROMPT,
    SOURCE_FPS,
    input_left_indexes,
    shifted_indexes,
    target_indexes,
    target_positions_in_input,
)
from .demo import decode_all, encode, normalized, sha256_file
from .inventory import REQUIRED_ASSETS, Candidate
from .qc import decode_output, media_facts, monotonic_pts


def _asset_bindings(
    candidate: Candidate, raw_inventory: dict[str, Any]
) -> dict[str, Any]:
    bindings: dict[str, Any] = {}
    for name in REQUIRED_ASSETS:
        source_path = candidate.assets[name]["path"]
        if source_path not in raw_inventory["objects"]:
            raise ValueError(
                f"Raw inventory lacks selected source object: {source_path}"
            )
        row = raw_inventory["objects"][source_path]
        bindings[name] = {
            "uri": row["uri"],
            "version_id": row["version_id"],
            "sha256": row["sha256"],
            "bytes": int(row["bytes"]),
            "etag": row["etag"],
        }
    return bindings


def _validate_local_sources(
    candidate: Candidate, source_root: Path, bindings: dict[str, Any]
) -> None:
    for name in REQUIRED_ASSETS:
        path = source_root / candidate.scene_path / name
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != bindings[name]["bytes"]:
            raise ValueError(f"Raw source size mismatch: {path}")
        if sha256_file(path) != bindings[name]["sha256"]:
            raise ValueError(f"Raw source SHA-256 mismatch: {path}")


def build_metadata(
    candidate: Candidate,
    *,
    commit: str,
    raw_inventory: dict[str, Any],
    bindings: dict[str, Any],
) -> dict[str, Any]:
    targets = list(target_indexes(candidate.window_start))
    input_left = list(input_left_indexes(candidate.window_start))
    shifted = list(shifted_indexes(candidate.window_start, candidate.offset))
    optional = {
        "dataset_release": config.DATASET_RELEASE,
        "dataset_revision": config.DATASET_REVISION,
        "source_role": candidate.source_role,
        "scene_path": candidate.scene_path,
        "window_start": candidate.window_start,
        "input_cam_00_indexes": input_left,
        "input_cam_01_indexes": shifted,
        "target_indexes": targets,
        "target_cam_00_positions_in_input": list(
            range(CONTEXT_MARGIN, CONTEXT_MARGIN + CLIP_FRAMES)
        ),
        "target_cam_01_positions_in_input": list(
            target_positions_in_input(candidate.window_start, candidate.offset)
        ),
        "temporal_offset_frames": candidate.offset,
        "source_support": [min(input_left + shifted + targets), max(input_left + shifted + targets)],
        "raw_inventory_sha256": raw_inventory["inventory_sha256"],
        "source_assets": bindings,
    }
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "StereoGenBench",
            "split": candidate.task_split,
            "sample_id": candidate.source_sample_id,
            "uri": f"{raw_inventory['raw_prefix']}/{candidate.scene_path}/",
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": OUTPUT_SIZE[0],
                "height": OUTPUT_SIZE[1],
                "fps": SOURCE_FPS,
                "num_frames": INPUT_FRAMES,
            },
            "target": {
                "file": "target_video.mp4",
                "width": OUTPUT_SIZE[0],
                "height": OUTPUT_SIZE[1],
                "fps": SOURCE_FPS,
                "num_frames": CLIP_FRAMES,
            },
        },
        "pipeline": {
            "name": config.TASK_NAME,
            "version": config.PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def validate_formal_sample(
    sample_dir: Path,
    *,
    candidate: Candidate,
    commit: str,
    source_root: Path,
    raw_inventory: dict[str, Any],
) -> dict[str, Any]:
    files = sorted(path.name for path in sample_dir.iterdir())
    if files != ["input_video.mp4", "metadata.json", "prompt.txt", "target_video.mp4"]:
        raise ValueError("sample does not contain exactly the canonical four files")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("Prompt bytes drift")
    bindings = _asset_bindings(candidate, raw_inventory)
    _validate_local_sources(candidate, source_root, bindings)
    expected_metadata = build_metadata(
        candidate, commit=commit, raw_inventory=raw_inventory, bindings=bindings
    )
    if metadata != expected_metadata:
        raise ValueError("metadata does not match the frozen source/candidate contract")

    left = decode_all(source_root / candidate.scene_path / "cam_00_rgb.mp4")
    right = decode_all(source_root / candidate.scene_path / "cam_01_rgb.mp4")
    input_frames = decode_output(sample_dir / "input_video.mp4")
    target_frames = decode_output(sample_dir / "target_video.mp4")
    if len(input_frames) != INPUT_FRAMES or len(target_frames) != CLIP_FRAMES:
        raise ValueError("incomplete output decode")
    input_facts = media_facts(sample_dir / "input_video.mp4")
    target_facts = media_facts(sample_dir / "target_video.mp4")
    expected_input_facts = {
        "width": OUTPUT_SIZE[0],
        "height": OUTPUT_SIZE[1],
        "fps": SOURCE_FPS,
        "frames": INPUT_FRAMES,
    }
    expected_target_facts = {
        "width": OUTPUT_SIZE[0],
        "height": OUTPUT_SIZE[1],
        "fps": SOURCE_FPS,
        "frames": CLIP_FRAMES,
    }
    if input_facts != expected_input_facts or target_facts != expected_target_facts:
        raise ValueError("output media contract mismatch")
    if not monotonic_pts(sample_dir / "input_video.mp4", INPUT_FRAMES) or not monotonic_pts(
        sample_dir / "target_video.mp4", CLIP_FRAMES
    ):
        raise ValueError("output PTS is not strictly monotonic")

    input_left = input_left_indexes(candidate.window_start)
    shifted = shifted_indexes(candidate.window_start, candidate.offset)
    targets = target_indexes(candidate.window_start)
    target_right_positions = target_positions_in_input(
        candidate.window_start, candidate.offset
    )
    max_input_left_error = 0
    max_target_error = 0
    max_input_right_error = 0
    max_exposed_left_error = 0
    max_exposed_right_error = 0
    target_stereo_differences: list[int] = []
    for input_frame, left_index, shifted_index in zip(
        input_frames, input_left, shifted, strict=True
    ):
        expected_left = normalized(left[left_index])
        expected_shifted = normalized(right[shifted_index])
        max_input_left_error = max(
            max_input_left_error,
            int(
                np.max(
                    np.abs(
                        input_frame[:, :512].astype(np.int16)
                        - expected_left.astype(np.int16)
                    )
                )
            ),
        )
        max_input_right_error = max(
            max_input_right_error,
            int(
                np.max(
                    np.abs(
                        input_frame[:, 512:].astype(np.int16)
                        - expected_shifted.astype(np.int16)
                    )
                )
            ),
        )
    for index, (target_frame, source_index) in enumerate(
        zip(target_frames, targets, strict=True)
    ):
        expected_left = normalized(left[source_index])
        expected_right = normalized(right[source_index])
        max_target_error = max(
            max_target_error,
            int(
                np.max(
                    np.abs(
                        target_frame[:, :512].astype(np.int16)
                        - expected_left.astype(np.int16)
                    )
                )
            ),
            int(
                np.max(
                    np.abs(
                        target_frame[:, 512:].astype(np.int16)
                        - expected_right.astype(np.int16)
                    )
                )
            ),
        )
        max_exposed_left_error = max(
            max_exposed_left_error,
            int(
                np.max(
                    np.abs(
                        input_frames[CONTEXT_MARGIN + index][:, :512].astype(np.int16)
                        - target_frame[:, :512].astype(np.int16)
                    )
                )
            ),
        )
        max_exposed_right_error = max(
            max_exposed_right_error,
            int(
                np.max(
                    np.abs(
                        input_frames[target_right_positions[index]][:, 512:].astype(np.int16)
                        - target_frame[:, 512:].astype(np.int16)
                    )
                )
            ),
        )
        target_stereo_differences.append(
            int(
                np.max(
                    np.abs(
                        target_frame[:, :512].astype(np.int16)
                        - target_frame[:, 512:].astype(np.int16)
                    )
                )
            )
        )
    if (
        max_input_left_error > 3
        or max_target_error > 3
        or max_input_right_error > 3
        or max_exposed_left_error > 3
        or max_exposed_right_error > 3
        or not target_stereo_differences
        or not all(value > 3 for value in target_stereo_differences)
    ):
        raise ValueError("decoded Input/Target relationship mismatch")
    if sha256_file(sample_dir / "input_video.mp4") == sha256_file(
        sample_dir / "target_video.mp4"
    ):
        raise ValueError("desynchronized Input unexpectedly equals synchronized Target")
    return {
        "sample_id": candidate.sample_id,
        "split": candidate.task_split,
        "scene_path": candidate.scene_path,
        "window_start": candidate.window_start,
        "offset": candidate.offset,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "input_sha256": sha256_file(sample_dir / "input_video.mp4"),
        "target_sha256": sha256_file(sample_dir / "target_video.mp4"),
        "prompt_sha256": sha256_file(sample_dir / "prompt.txt"),
        "metadata_sha256": sha256_file(sample_dir / "metadata.json"),
        "max_cam00_context_decoded_error": max_input_left_error,
        "max_target_source_decoded_error": max_target_error,
        "max_shifted_source_decoded_error": max_input_right_error,
        "max_target_left_exposure_error": max_exposed_left_error,
        "max_target_right_exposure_error": max_exposed_right_error,
        "min_target_stereo_panel_difference": min(target_stereo_differences),
        "status": "PASS",
    }


def generate_candidate(
    candidate: Candidate,
    *,
    commit: str,
    source_root: Path,
    output_root: Path,
    raw_inventory: dict[str, Any],
) -> dict[str, Any]:
    destination = output_root / candidate.sample_id
    if destination.exists():
        return {
            "status": "SKIPPED_VALID",
            "sample": validate_formal_sample(
                destination,
                candidate=candidate,
                commit=commit,
                source_root=source_root,
                raw_inventory=raw_inventory,
            ),
        }
    bindings = _asset_bindings(candidate, raw_inventory)
    _validate_local_sources(candidate, source_root, bindings)
    left = decode_all(source_root / candidate.scene_path / "cam_00_rgb.mp4")
    right = decode_all(source_root / candidate.scene_path / "cam_01_rgb.mp4")
    targets = target_indexes(candidate.window_start)
    input_left = input_left_indexes(candidate.window_start)
    shifted = shifted_indexes(candidate.window_start, candidate.offset)
    target_frames = [
        np.hstack((normalized(left[i]), normalized(right[i]))) for i in targets
    ]
    input_frames = [
        np.hstack((normalized(left[i]), normalized(right[j])))
        for i, j in zip(input_left, shifted, strict=True)
    ]
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{candidate.sample_id}.", dir=output_root
    ) as temporary:
        staged = Path(temporary)
        encode(input_frames, staged / "input_video.mp4", expected_frames=INPUT_FRAMES)
        encode(target_frames, staged / "target_video.mp4", expected_frames=CLIP_FRAMES)
        (staged / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        metadata = build_metadata(
            candidate, commit=commit, raw_inventory=raw_inventory, bindings=bindings
        )
        (staged / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        sample = validate_formal_sample(
            staged,
            candidate=candidate,
            commit=commit,
            source_root=source_root,
            raw_inventory=raw_inventory,
        )
        os.rename(staged, destination)
    return {"status": "GENERATED", "sample": sample}

from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .contract import (
    CLIP_FRAMES,
    CONTEXT_MARGIN,
    INPUT_FRAMES,
    OFFSETS,
    OUTPUT_SIZE,
    PROMPT,
    SOURCE_FPS,
    input_left_indexes,
    shifted_indexes,
    target_indexes,
    target_positions_in_input,
)
from .demo import decode_all, normalized, sha256_file


def decode_output(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


def media_facts(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    facts = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    return facts


def monotonic_pts(path: Path, expected_frames: int) -> bool:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    points = [
        float(line.strip().rstrip(","))
        for line in result.stdout.splitlines()
        if line.strip()
    ]
    return len(points) == expected_frames and all(
        a < b for a, b in itertools.pairwise(points)
    )


def audit_sample(sample_dir: Path, source_root: Path) -> dict:
    sample_dir = sample_dir.resolve()
    source_root = source_root.resolve()
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    scene_path = metadata["scene_path"]
    start = metadata["window_start"]
    offset = metadata["offset"]
    left = decode_all(source_root / scene_path / "cam_00_rgb.mp4")
    right = decode_all(source_root / scene_path / "cam_01_rgb.mp4")
    input_frames = decode_output(sample_dir / "input_video.mp4")
    target_frames = decode_output(sample_dir / "target_video.mp4")
    checks: dict[str, bool] = {}
    checks["four_files"] = sorted(p.name for p in sample_dir.iterdir()) == [
        "input_video.mp4",
        "metadata.json",
        "prompt.txt",
        "target_video.mp4",
    ]
    checks["prompt_exact"] = (sample_dir / "prompt.txt").read_text(
        encoding="utf-8"
    ) == PROMPT + "\n"
    checks["offset_allowed"] = offset in OFFSETS
    checks["offset_nonzero"] = offset != 0
    expected_left_context = input_left_indexes(start)
    expected_shifted = shifted_indexes(start, offset)
    expected_target = target_indexes(start)
    expected_target_right_positions = target_positions_in_input(start, offset)
    checks["index_contract"] = (
        metadata["input_cam_00_indexes"] == list(expected_left_context)
        and metadata["input_cam_01_indexes"] == list(expected_shifted)
        and metadata["target_indexes"] == list(expected_target)
        and metadata["target_cam_00_positions_in_input"]
        == list(range(CONTEXT_MARGIN, CONTEXT_MARGIN + CLIP_FRAMES))
        and metadata["target_cam_01_positions_in_input"]
        == list(expected_target_right_positions)
    )
    checks["no_wrap_padding_duplication"] = (
        min(expected_left_context) >= 0
        and max(expected_left_context) < 81
        and min(expected_shifted) >= 0
        and max(expected_shifted) < 81
        and len(set(expected_left_context)) == INPUT_FRAMES
        and len(set(expected_shifted)) == INPUT_FRAMES
    )
    checks["every_target_frame_present_in_input"] = (
        set(expected_target).issubset(expected_left_context)
        and set(expected_target).issubset(expected_shifted)
    )
    expected_input_media = {
        "width": OUTPUT_SIZE[0],
        "height": OUTPUT_SIZE[1],
        "fps": SOURCE_FPS,
        "frames": INPUT_FRAMES,
    }
    expected_target_media = {
        "width": OUTPUT_SIZE[0],
        "height": OUTPUT_SIZE[1],
        "fps": SOURCE_FPS,
        "frames": CLIP_FRAMES,
    }
    input_facts = media_facts(sample_dir / "input_video.mp4")
    target_facts = media_facts(sample_dir / "target_video.mp4")
    checks["input_media"] = input_facts == expected_input_media
    checks["target_media"] = target_facts == expected_target_media
    checks["monotonic_pts"] = monotonic_pts(
        sample_dir / "input_video.mp4", INPUT_FRAMES
    ) and monotonic_pts(sample_dir / "target_video.mp4", CLIP_FRAMES)
    checks["complete_decode"] = (
        len(input_frames) == INPUT_FRAMES and len(target_frames) == CLIP_FRAMES
    )
    max_input_left_error = 0
    max_target_error = 0
    max_input_right_error = 0
    max_exposed_left_error = 0
    max_exposed_right_error = 0
    target_stereo_differences: list[int] = []
    if checks["complete_decode"]:
        for inp, left_index, right_index in zip(
            input_frames, expected_left_context, expected_shifted, strict=True
        ):
            expected_input_left = normalized(left[left_index])
            expected_input_right = normalized(right[right_index])
            max_input_left_error = max(
                max_input_left_error,
                int(
                    np.max(
                        np.abs(
                            inp[:, :512].astype(np.int16)
                            - expected_input_left.astype(np.int16)
                        )
                    )
                ),
            )
            max_input_right_error = max(
                max_input_right_error,
                int(
                    np.max(
                        np.abs(
                            inp[:, 512:].astype(np.int16)
                            - expected_input_right.astype(np.int16)
                        )
                    )
                ),
            )
        for k, (tgt, source_index) in enumerate(
            zip(target_frames, expected_target, strict=True)
        ):
            expected_target_left = normalized(left[source_index])
            expected_target_right = normalized(right[source_index])
            max_target_error = max(
                max_target_error,
                int(
                    np.max(
                        np.abs(
                            tgt[:, :512].astype(np.int16)
                            - expected_target_left.astype(np.int16)
                        )
                    )
                ),
                int(
                    np.max(
                        np.abs(
                            tgt[:, 512:].astype(np.int16)
                            - expected_target_right.astype(np.int16)
                        )
                    )
                ),
            )
            left_position = CONTEXT_MARGIN + k
            right_position = expected_target_right_positions[k]
            max_exposed_left_error = max(
                max_exposed_left_error,
                int(
                    np.max(
                        np.abs(
                            input_frames[left_position][:, :512].astype(np.int16)
                            - tgt[:, :512].astype(np.int16)
                        )
                    )
                ),
            )
            max_exposed_right_error = max(
                max_exposed_right_error,
                int(
                    np.max(
                        np.abs(
                            input_frames[right_position][:, 512:].astype(np.int16)
                            - tgt[:, 512:].astype(np.int16)
                        )
                    )
                ),
            )
            target_stereo_differences.append(
                int(
                    np.max(
                        np.abs(
                            tgt[:, :512].astype(np.int16)
                            - tgt[:, 512:].astype(np.int16)
                        )
                    )
                )
            )
    checks["cam_00_exact_context"] = max_input_left_error <= 3
    checks["target_synchronized"] = max_target_error <= 3
    checks["cam_01_exact_offset"] = max_input_right_error <= 3
    checks["target_is_input_frame_selection"] = (
        max_exposed_left_error <= 3 and max_exposed_right_error <= 3
    )
    checks["target_preserves_distinct_cam_01_view"] = bool(
        target_stereo_differences
    ) and all(value > 3 for value in target_stereo_differences)
    checks["input_target_not_identical"] = sha256_file(
        sample_dir / "input_video.mp4"
    ) != sha256_file(sample_dir / "target_video.mp4")
    identity = {
        "dataset_release": metadata["dataset_release"],
        "sample_repo_revision": metadata["sample_repo_revision"],
        "pipeline_version": metadata["pipeline_version"],
        "scene_path": scene_path,
        "window_start": start,
        "offset": offset,
    }
    expected_identity = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    checks["identity_fingerprint"] = (
        metadata.get("identity_sha256") == expected_identity
    )
    checks["source_completion_marker"] = (
        source_root / scene_path / "_scene_complete.json"
    ).is_file()
    checks["source_hashes"] = metadata["source_sha256"] == {
        "cam_00_rgb.mp4": sha256_file(source_root / scene_path / "cam_00_rgb.mp4"),
        "cam_01_rgb.mp4": sha256_file(source_root / scene_path / "cam_01_rgb.mp4"),
    }
    result = {
        "sample": sample_dir.name,
        "scene_path": scene_path,
        "window_start": start,
        "offset": offset,
        "input_media": input_facts,
        "target_media": target_facts,
        "max_cam00_context_decoded_error": max_input_left_error,
        "max_target_source_decoded_error": max_target_error,
        "max_shifted_source_decoded_error": max_input_right_error,
        "max_target_left_exposure_error": max_exposed_left_error,
        "max_target_right_exposure_error": max_exposed_right_error,
        "min_target_stereo_panel_difference": min(target_stereo_differences, default=0),
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }
    return result


def payload_digest(sample_dir: Path) -> str:
    digest = hashlib.sha256()
    for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"):
        digest.update(name.encode())
        digest.update((sample_dir / name).read_bytes())
    return digest.hexdigest()

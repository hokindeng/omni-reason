"""Canonical four-file writing, media probing, resume, and no-overwrite."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import imageio_ffmpeg
import numpy as np

from core.base import compute_sample_fingerprint, validate_metadata
from . import config


EXPECTED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def encode_video(frames: np.ndarray, destination: Path, fps: float) -> None:
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("video frames must be uint8 NxHxWx3")
    height, width = frames.shape[1:3]
    import subprocess
    process = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s:v", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
            "-an", "-map_metadata", "-1", "-c:v", "libx264",
            "-preset", "medium", "-crf", "12", "-pix_fmt", "yuv420p",
            "-threads", "1", "-movflags", "+faststart", str(destination),
        ],
        input=frames.tobytes(),
        check=True,
        capture_output=True,
    )
    if process.stderr:
        raise RuntimeError(process.stderr.decode("utf-8", errors="replace"))


def probe_video(
    path: Path,
    *,
    width: int,
    height: int,
    fps: float,
) -> dict[str, int | float]:
    import subprocess
    decoded = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        check=True,
        capture_output=True,
    ).stdout
    frame_bytes = width * height * 3
    if not decoded or len(decoded) % frame_bytes:
        raise ValueError(f"decoded video byte geometry differs: {path}")
    return {
        "width": int(width),
        "height": int(height),
        "fps": float(fps),
        "num_frames": len(decoded) // frame_bytes,
    }


def validate_sample_directory(
    sample_root: Path,
    *,
    expected_commit: str,
) -> dict[str, Any]:
    if not sample_root.is_dir():
        raise ValueError(f"sample directory is missing: {sample_root}")
    files = {path.name for path in sample_root.iterdir()}
    if files != EXPECTED_FILES:
        raise ValueError(f"sample has wrong four-file inventory: {sorted(files)}")
    for name in EXPECTED_FILES:
        if not (sample_root / name).is_file() or (sample_root / name).stat().st_size <= 0:
            raise ValueError(f"sample file is missing or empty: {name}")
    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_root.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["task"] != {
        "id": config.TASK_ID,
        "name": config.TASK_NAME,
        "modality": "v2v",
    }:
        raise ValueError("sample Task identity differs")
    if metadata["pipeline"]["name"] != config.PIPELINE_NAME:
        raise ValueError("sample pipeline name differs")
    expected_prompt = config.prompt_for_environment(metadata["source"]["split"])
    if (sample_root / "prompt.txt").read_text(encoding="utf-8") != expected_prompt + "\n":
        raise ValueError("sample Prompt differs from the frozen environment-specific TV2V Prompt")
    input_media = probe_video(
        sample_root / "input_video.mp4",
        width=int(metadata["media"]["input"]["width"]),
        height=int(metadata["media"]["input"]["height"]),
        fps=float(metadata["media"]["input"]["fps"]),
    )
    target_media = probe_video(
        sample_root / "target_video.mp4",
        width=int(metadata["media"]["target"]["width"]),
        height=int(metadata["media"]["target"]["height"]),
        fps=float(metadata["media"]["target"]["fps"]),
    )
    if metadata["media"]["input"] != {"file": "input_video.mp4", **input_media}:
        raise ValueError("Input media differs from Metadata")
    if metadata["media"]["target"] != {"file": "target_video.mp4", **target_media}:
        raise ValueError("Target media differs from Metadata")
    if (
        target_media["width"] != input_media["width"]
        or target_media["height"] != input_media["height"] + config.STATE_BAR_HEIGHT_PX
    ):
        raise ValueError("Target must preserve the native Input view and append the bottom state bar")
    if (
        input_media["fps"] != target_media["fps"]
        or input_media["num_frames"] != target_media["num_frames"]
    ):
        raise ValueError("Input and Target timing differ")
    return {"sample_id": sample_root.name, "valid": True}


def build_sample(
    *,
    output_root: Path,
    sample_id: str,
    source_episode_id: int,
    source_start_step: int,
    source_stop_step: int,
    spec: config.EnvironmentSpec,
    input_frames: np.ndarray,
    target_frames: np.ndarray,
    transitions: Sequence[str],
    replay_manifest: dict[str, Any],
    pipeline_commit: str,
) -> dict[str, Any]:
    destination = output_root / sample_id
    if destination.exists():
        result = validate_sample_directory(
            destination,
            expected_commit=pipeline_commit,
        )
        return {"resumed": True, **result}
    input_height, input_width = input_frames.shape[1:3]
    target_height, target_width = target_frames.shape[1:3]
    if (
        target_width != input_width
        or target_height != input_height + config.STATE_BAR_HEIGHT_PX
    ):
        raise ValueError("Target must preserve the native Input view and append the bottom state bar")
    if len(input_frames) != len(target_frames):
        raise ValueError("Input and Target frame counts differ")
    if len(input_frames) != config.WINDOW_STEPS:
        raise ValueError("formal sample must contain exactly 81 processed frames")
    source_frame_count = source_stop_step - source_start_step
    frame_mapping = replay_manifest.get("frame_mapping_source_steps")
    repeated_frame_count = replay_manifest.get("repeated_frame_count")
    if (
        source_frame_count <= 0
        or source_frame_count > config.WINDOW_STEPS
        or not isinstance(frame_mapping, list)
        or len(frame_mapping) != config.WINDOW_STEPS
        or sorted(set(frame_mapping)) != list(range(source_start_step, source_stop_step))
        or any(left > right for left, right in zip(frame_mapping, frame_mapping[1:]))
        or repeated_frame_count != config.WINDOW_STEPS - source_frame_count
        or replay_manifest.get("minimum_repeated_frame_count") != repeated_frame_count
        or replay_manifest.get("all_source_frames_used") is not True
    ):
        raise ValueError("source/output frame mapping is not the minimum-repeat all-frame mapping")
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{sample_id}.", dir=output_root) as temporary:
        sample_root = Path(temporary) / sample_id
        sample_root.mkdir()
        encode_video(input_frames, sample_root / "input_video.mp4", config.FPS)
        encode_video(target_frames, sample_root / "target_video.mp4", config.FPS)
        prompt = config.prompt_for_environment(spec)
        (sample_root / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        input_media = {
            "file": "input_video.mp4",
            **probe_video(
                sample_root / "input_video.mp4",
                width=input_width,
                height=input_height,
                fps=config.FPS,
            ),
        }
        target_media = {
            "file": "target_video.mp4",
            **probe_video(
                sample_root / "target_video.mp4",
                width=target_width,
                height=target_height,
                fps=config.FPS,
            ),
        }
        if (
            input_media["fps"] != target_media["fps"]
            or input_media["num_frames"] != target_media["num_frames"]
        ):
            raise ValueError("Input and Target timing differ")
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {
                "id": config.TASK_ID,
                "name": config.TASK_NAME,
                "modality": "v2v",
            },
            "source": {
                "dataset": config.DATASET,
                "split": spec.slug,
                "sample_id": f"{spec.env_id}/episode_{source_episode_id}",
                "uri": (
                    f"generator://maniskill/{config.DATASET_REVISION}/"
                    f"{spec.slug}/episode_{source_episode_id}"
                ),
            },
            "media": {"input": input_media, "target": target_media},
            "pipeline": {
                "name": config.PIPELINE_NAME,
                "version": config.PIPELINE_VERSION,
                "commit": pipeline_commit,
            },
            "optional": {
                "task_semantics": "tool_mediated_contact_topology_state_visualization",
                "conditioning": {
                    "type": "prompt-only-v2v",
                    "separate_reference_assets": False,
                },
                "evaluation": {
                    "target_video_scored_frame_start": 0,
                    "target_video_scored_frame_end_exclusive": int(len(target_frames)),
                    "scored_target_frame_count": int(len(target_frames)),
                },
                "temporal_mapping": {
                    "target_frame_t_uses_state": "S_(source_step_t+1)",
                    "source_window_steps": source_frame_count,
                    "output_video_frames": config.WINDOW_STEPS,
                    "frame_sampling_policy": config.FRAME_SAMPLING_POLICY,
                    "all_source_frames_used": True,
                    "frame_mapping_source_steps": frame_mapping,
                    "repeated_frame_count": repeated_frame_count,
                    "minimum_repeated_frame_count": repeated_frame_count,
                },
                "source_window": {
                    "environment": spec.env_id,
                    "episode_id": source_episode_id,
                    "start_step": source_start_step,
                    "stop_step_exclusive": source_stop_step,
                    "transitions": list(transitions),
                },
                "runtime": {
                    "maniskill_commit": spec.source_commit,
                    "control_mode": spec.control_mode,
                    "sim_backend": spec.sim_backend,
                    "repeats": config.DETERMINISM_REPEATS,
                    "replay_manifest_sha256": hashlib.sha256(
                        json.dumps(
                            replay_manifest,
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode()
                    ).hexdigest(),
                },
                "rendering": {
                    "roles": list(spec.roles),
                    "contact_marker_rgb": list(config.CONTACT_RGB),
                    "contact_marker_radius_px": config.CONTACT_RADIUS_PX,
                    "grasp_outline_rgb": list(config.GRASP_RGB),
                    "engaged_outline_rgb": list(config.ENGAGED_RGB),
                    "bottom_state_bar": {
                        "height_px": config.STATE_BAR_HEIGHT_PX,
                        "phase_labels": list(config.STATE_PHASE_LABELS),
                        "truth_source": (
                            "episode-monotonic latch over replay-confirmed "
                            "grasped/engaged/success predicates"
                        ),
                        "phase_progression_policy": "episode-forward-only-no-regression",
                        "source_view_preserved_at_native_size": True,
                        "exactly_one_current_phase": True,
                    },
                    "other_text_or_panels": False,
                    "force_magnitude": False,
                },
            },
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=sample_id,
            expected_commit=pipeline_commit,
            require_1_2=True,
        )
        (sample_root / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample_directory(sample_root, expected_commit=pipeline_commit)
        os.rename(sample_root, destination)
    return {"resumed": False, "sample_id": sample_id, "valid": True}

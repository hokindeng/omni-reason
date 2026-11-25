"""Build one canonical four-file Task 417 sample."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile

from core import compute_sample_fingerprint, validate_metadata

from . import config
from .labels import build_amplitudes
from .media import render_target, transcode_input
from .source import SourceItem, read_gripper_distance, sha256_file, validate_source_files


EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def validate_existing_sample(
    item: SourceItem,
    *,
    sample_dir: Path,
    pipeline_commit: str,
) -> dict:
    files = {path.name for path in sample_dir.iterdir() if path.is_file()}
    if files != EXPECTED_FILES:
        raise ValueError(f"resume sample inventory differs: {item.sample_id}")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=item.sample_id,
        expected_commit=pipeline_commit,
        require_1_2=True,
    )
    if metadata["source"]["sample_id"] != item.source_stem:
        raise ValueError(f"resume source identity differs: {item.sample_id}")
    optional = metadata["optional"]
    expected = {
        "source_camera3_sha256": item.camera3_sha256,
        "source_trajectory_sha256": item.trajectory_sha256,
    }
    for key, value in expected.items():
        if optional.get(key) != value:
            raise ValueError(f"resume {key} differs: {item.sample_id}")
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != config.PROMPT + "\n":
        raise ValueError(f"resume prompt differs: {item.sample_id}")
    for role in ("input", "target"):
        if optional.get(f"{role}_video_sha256") != sha256_file(
            sample_dir / f"{role}_video.mp4"
        ):
            raise ValueError(f"resume {role} digest differs: {item.sample_id}")
    return {
        "sample_id": item.sample_id,
        "source_stem": item.source_stem,
        "num_frames": metadata["media"]["input"]["num_frames"],
        "amplitude_range": optional["amplitude_range"],
        "status": "existing-validated",
    }


def _media_record(name: str, value: dict) -> dict:
    return {
        "file": f"{name}_video.mp4",
        "width": int(value["width"]),
        "height": int(value["height"]),
        "fps": float(value["fps"]),
        "num_frames": int(value["num_frames"]),
    }


def build_sample(
    item: SourceItem,
    *,
    raw_root: Path,
    output_root: Path,
    pipeline_commit: str,
) -> dict:
    final_dir = output_root / item.sample_id
    if final_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing sample: {final_dir}")
    source_video, trajectory = validate_source_files(item, raw_root)
    distances = read_gripper_distance(trajectory)
    if len(distances) < config.MIN_SOURCE_FRAMES:
        raise ValueError(
            "source has no trajectory rows: "
            f"{item.source_stem} has {len(distances)} frames"
        )
    amplitudes = build_amplitudes(distances)
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{item.sample_id}-", dir=output_root))
    try:
        input_path = temporary / "input_video.mp4"
        target_path = temporary / "target_video.mp4"
        input_media = transcode_input(source_video, input_path)
        if input_media["num_frames"] != len(amplitudes):
            raise ValueError(
                f"decoded frames/trajectory rows differ for {item.source_stem}: "
                f"{input_media['num_frames']} != {len(amplitudes)}"
            )
        target_media = render_target(input_path, target_path, amplitudes, input_media)
        if target_media["num_frames"] != input_media["num_frames"]:
            raise ValueError("target/input frame counts differ")
        if target_media["fps"] != input_media["fps"]:
            raise ValueError("target/input frame rates differ")
        amplitude_values = [float(record["amplitude"]) for record in amplitudes]
        amplitude_range = [min(amplitude_values), max(amplitude_values)]
        metadata = {
            "schema_version": "1.2",
            "sample_id": item.sample_id,
            "task": {
                "id": config.TASK_ID,
                "name": config.TASK_NAME,
                "modality": "v2v",
            },
            "source": {
                "dataset": config.SOURCE_DATASET,
                "split": item.split,
                "sample_id": item.source_stem,
                "uri": item.source_uri,
            },
            "media": {
                "input": _media_record("input", input_media),
                "target": _media_record("target", target_media),
            },
            "pipeline": {
                "name": config.PIPELINE_NAME,
                "version": config.PIPELINE_VERSION,
                "commit": pipeline_commit,
            },
            "optional": {
                "source_revision": config.SOURCE_REVISION,
                "source_code_revision": config.SOURCE_CODE_REVISION,
                "source_camera": "camera3",
                "source_camera3_path": item.camera3_path,
                "source_camera3_sha256": item.camera3_sha256,
                "source_trajectory_path": item.trajectory_path,
                "source_trajectory_sha256": item.trajectory_sha256,
                "frame_pairing": "decoded camera3 frame index equals aligned trajectory row index",
                "label_signal": "gripper_distance",
                "amplitude_distance_min": config.AMPLITUDE_DISTANCE_MIN,
                "amplitude_distance_max": config.AMPLITUDE_DISTANCE_MAX,
                "amplitude_range": amplitude_range,
                "input_video_sha256": sha256_file(input_path),
                "target_video_sha256": sha256_file(target_path),
            },
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=item.sample_id,
            expected_commit=pipeline_commit,
            require_1_2=True,
        )
        (temporary / "prompt.txt").write_text(config.PROMPT + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(final_dir)
        return {
            "sample_id": item.sample_id,
            "source_stem": item.source_stem,
            "num_frames": input_media["num_frames"],
            "amplitude_range": amplitude_range,
        }
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

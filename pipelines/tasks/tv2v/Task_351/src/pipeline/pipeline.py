from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np

from core import compute_sample_fingerprint, validate_metadata

from .config import (
    EXPECTED_FILES, FPS, PIPELINE_NAME, PIPELINE_VERSION, PROMPT,
    SUPPORTED_FRAME_SIZES, TASK_ID, TASK_NAME, sample_id,
)
from .media import probe_video, write_h264
from .physics import inspect_source, load_frame, rigid_convex_penetration_summary
from .render import render_input, render_target
from .source import load_inventory, stage_source


def repository_root() -> Path:
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], check=True, capture_output=True,
        text=True, encoding="utf-8", cwd=Path(__file__).resolve().parent,
    )
    return Path(result.stdout.strip())


def _commit(*, formal: bool, supplied: str | None) -> str:
    from core import resolve_clean_commit

    if formal:
        commit = resolve_clean_commit(repository_root())
        if supplied is not None and supplied != commit:
            raise ValueError("--pipeline-commit does not match clean git HEAD")
        return commit
    if supplied is not None:
        if len(supplied) != 40 or any(c not in "0123456789abcdef" for c in supplied):
            raise ValueError("--pipeline-commit must be a lowercase 40-character SHA")
        return supplied
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True,
        text=True, encoding="utf-8", cwd=repository_root(),
    )
    return result.stdout.strip()


def _frame_images(path: Path, info: dict[str, Any], *, target: bool) -> Iterator[np.ndarray]:
    with h5py.File(path, "r") as handle:
        for key in info["frame_keys"]:
            state = load_frame(handle, info, key)
            image = render_target(state) if target else render_input(state)
            yield np.asarray(image, dtype=np.uint8)


def _physics_summary(path: Path, info: dict[str, Any]) -> dict[str, Any]:
    speeds: list[float] = []
    flex_target = False
    with h5py.File(path, "r") as handle:
        penetration = rigid_convex_penetration_summary(handle, info)
        for key in info["frame_keys"]:
            frame = handle[f"frames/{key}"]
            flex_target = flex_target or (
                "particles" in frame and str(info["target_id"]) in frame["particles"]
            )
            speeds.append(load_frame(handle, info, key).speed)
    array = np.asarray(speeds, dtype=np.float64)
    return {
        "flex_target": flex_target,
        "relative_speed_mps_min": round(float(array.min()), 9),
        "relative_speed_mps_mean": round(float(array.mean()), 9),
        "relative_speed_mps_max": round(float(array.max()), 9),
        "moving_frame_count": int(np.count_nonzero(array >= 0.01)),
        **penetration,
    }


def _metadata(row: dict[str, Any], info: dict[str, Any], physics: dict[str, Any], commit: str) -> dict[str, Any]:
    sid = sample_id(row["candidate_index"])
    frames = len(info["frame_keys"])
    width = info["frame_width"]
    height = info["frame_height"]
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": sid,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "Physion physics-benchmarking-neurips2021",
            "split": row["split"],
            "sample_id": row["upstream_member"],
            "uri": row["s3_uri"],
        },
        "media": {
            "input": {"file": "input_video.mp4", "width": width, "height": height, "fps": FPS, "num_frames": frames},
            "target": {"file": "target_video.mp4", "width": width, "height": height, "fps": FPS, "num_frames": frames},
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "scenario": row["scenario"],
            "upstream_member": row["upstream_member"],
            "source_sha256": row["sha256"],
            "source_s3_version_id": row["s3_version_id"],
            "source_frame_width": width,
            "source_frame_height": height,
            "object_a_id": info["target_id"],
            "object_a_model": info["target_model"],
            "object_b_id": info["zone_id"],
            "object_b_model": info["zone_model"],
            **physics,
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sid, expected_commit=commit, require_1_2=True)
    return metadata


def _valid_existing(path: Path, *, commit: str) -> bool:
    if not path.is_dir() or {item.name for item in path.iterdir()} != EXPECTED_FILES:
        return False
    if any(not (path / name).is_file() or (path / name).stat().st_size == 0 for name in EXPECTED_FILES):
        return False
    if (path / "prompt.txt").read_text(encoding="utf-8").strip() != PROMPT:
        return False
    try:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=path.name, expected_commit=commit, require_1_2=True)
        if metadata["pipeline"]["name"] != PIPELINE_NAME or metadata["pipeline"]["version"] != PIPELINE_VERSION:
            return False
        for role in ("input", "target"):
            probe = probe_video(path / f"{role}_video.mp4")
            declared = metadata["media"][role]
            if (
                probe["codec"] != "h264"
                or probe["pixel_format"] != "yuv420p"
                or (probe["width"], probe["height"], probe["num_frames"])
                != (declared["width"], declared["height"], declared["num_frames"])
                or probe["decoded_frames"] != declared["num_frames"]
                or abs(float(probe["fps"]) - float(declared["fps"])) > 0.01
            ):
                return False
    except (ValueError, json.JSONDecodeError, OSError, RuntimeError):
        return False
    return True


def _generate_one(row: dict[str, Any], source: Path, output_root: Path, commit: str) -> dict[str, Any]:
    sid = sample_id(row["candidate_index"])
    destination = output_root / sid
    if destination.exists():
        if _valid_existing(destination, commit=commit):
            return {"sample_id": sid, "status": "skipped_valid"}
        raise FileExistsError(f"refusing to overwrite invalid or incompatible sample: {destination}")
    info = inspect_source(str(source))
    frame_size = (info["frame_width"], info["frame_height"])
    if frame_size not in SUPPORTED_FRAME_SIZES:
        raise ValueError(
            f"unsupported native source frame size {frame_size}; "
            f"expected one of {sorted(SUPPORTED_FRAME_SIZES)}"
        )
    physics = _physics_summary(source, info)
    temp = Path(tempfile.mkdtemp(prefix=f".{sid}-", dir=output_root))
    try:
        input_count = write_h264(
            temp / "input_video.mp4", _frame_images(source, info, target=False),
            width=frame_size[0], height=frame_size[1], fps=FPS,
        )
        target_count = write_h264(
            temp / "target_video.mp4", _frame_images(source, info, target=True),
            width=frame_size[0], height=frame_size[1], fps=FPS,
        )
        if input_count != len(info["frame_keys"]) or target_count != input_count:
            raise ValueError("encoded media frame count mismatch")
        (temp / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        metadata = _metadata(row, info, physics, commit)
        (temp / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        if {item.name for item in temp.iterdir()} != EXPECTED_FILES:
            raise ValueError("sample does not contain exactly four canonical files")
        os.replace(temp, destination)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return {"sample_id": sid, "status": "generated", "physics": physics}


def generate_dataset(
    *, manifest: Path, output_root: Path, num_samples: int,
    source_root: Path | None = None, cache_root: Path | None = None,
    formal: bool = False, pipeline_commit: str | None = None,
) -> dict[str, Any]:
    sources = load_inventory(manifest)
    if num_samples <= 0 or num_samples > len(sources):
        raise ValueError(f"--num-samples must be between 1 and {len(sources)}")
    commit = _commit(formal=formal, supplied=pipeline_commit)
    output_root.mkdir(parents=True, exist_ok=True)
    results = []
    for row in sources[:num_samples]:
        source = stage_source(row, source_root=source_root, cache_root=cache_root)
        results.append(_generate_one(row, source, output_root, commit))
    return {
        "schema": "task-351-generation-report/1", "pipeline_commit": commit,
        "requested_samples": num_samples, "results": results,
    }

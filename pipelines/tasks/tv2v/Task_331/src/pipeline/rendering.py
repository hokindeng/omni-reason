"""Exact Raw materialization and offline Task_331 Isaac rendering."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import (
    APP_RENDERER,
    HEIGHT,
    RENDER_REPORT_SCHEMA,
    RENDERER_MODE,
    RENDERER_SEED,
    RENDERER_SHA256,
    SCENE_PALETTE,
    SEGMENTATION_ANNOTATOR,
    SEGMENTATION_COLORIZE,
    SEMANTIC_CONTRACT,
    SEMANTIC_LABEL_TYPE,
    SOURCE_BUCKET,
    WIDTH,
)
from .models import Candidate


class CandidateExcluded(ValueError):
    """A candidate fails a declared derived-output visibility requirement."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_renderer(path: Path) -> None:
    if not path.is_file():
        raise ValueError(f"renderer is missing: {path}")
    digest = sha256_file(path)
    if digest != RENDERER_SHA256:
        raise ValueError(f"renderer SHA-256 mismatch: {digest} != {RENDERER_SHA256}")


def _validate_cached_motion(path: Path, candidate: Candidate) -> None:
    if path.stat().st_size != candidate.raw_size:
        raise ValueError(f"cached motion size mismatch: {path}")
    if sha256_file(path) != candidate.raw_sha256:
        raise ValueError(f"cached motion SHA-256 mismatch: {path}")


def materialize_motion(s3: Any, candidate: Candidate, cache_root: Path) -> Path:
    cache_root.mkdir(parents=True, exist_ok=True)
    destination = cache_root / f"{candidate.raw_sha256}.parquet"
    if destination.exists():
        _validate_cached_motion(destination, candidate)
        return destination
    response = s3.get_object(
        Bucket=SOURCE_BUCKET,
        Key=candidate.raw_key,
        VersionId=candidate.raw_version_id,
    )
    if response.get("VersionId") != candidate.raw_version_id:
        raise ValueError("motion readback returned the wrong VersionId")
    if response.get("ContentLength") != candidate.raw_size:
        raise ValueError("motion readback returned the wrong byte count")
    body = response["Body"]
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{candidate.raw_sha256}.",
        suffix=".partial",
        dir=str(cache_root),
    )
    temp_path = Path(temp_name)
    digest = hashlib.sha256()
    size = 0
    try:
        with os.fdopen(descriptor, "wb") as handle:
            while True:
                chunk = body.read(8 * 1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if size != candidate.raw_size or digest.hexdigest() != candidate.raw_sha256:
            raise ValueError("exact-VersionId motion readback failed integrity checks")
        try:
            os.link(temp_path, destination)
        except FileExistsError:
            _validate_cached_motion(destination, candidate)
        _validate_cached_motion(destination, candidate)
    finally:
        body.close()
        temp_path.unlink(missing_ok=True)
    return destination


def _renderer_args(
    *,
    renderer_command: Sequence[str],
    renderer_script: Path,
    motion_path: Path,
    output_dir: Path,
    mode: str,
) -> list[str]:
    if not renderer_command:
        raise ValueError("renderer command is empty")
    return [
        *renderer_command,
        str(renderer_script),
        "--motion-file",
        str(motion_path),
        "--output-dir",
        str(output_dir),
        "--mode",
        mode,
        "--width",
        str(WIDTH),
        "--height",
        str(HEIGHT),
        "--headless",
        "--device",
        "cuda:0",
    ]


def _run_renderer(command: list[str]) -> dict[str, Any]:
    # Keep the child attached to the formal runner's stdout/stderr so Isaac
    # checkpoints and frame progress are visible while a long render is in
    # flight.  Capturing both pipes hides all progress until process exit and
    # makes a healthy shader warm-up indistinguishable from a stalled render.
    result = subprocess.run(
        command,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"renderer failed with exit code {result.returncode}")
    return {
        "returncode": result.returncode,
        "stdout_tail": "",
        "stderr_tail": "",
    }


def _digest(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or not set(value) <= set("0123456789abcdef")
    ):
        raise ValueError(f"invalid renderer {label}")
    return value


def _load_report(directory: Path, mode: str, candidate: Candidate) -> dict[str, Any]:
    report_path = directory / "render_report.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid renderer report: {report_path}") from error
    expected = {
        "schema": RENDER_REPORT_SCHEMA,
        "mode": mode,
        "frame_count": candidate.frame_count,
        "fps": candidate.fps,
        "width": WIDTH,
        "height": HEIGHT,
        "seed": RENDERER_SEED,
        "app_renderer": APP_RENDERER,
        "renderer_mode": RENDERER_MODE,
        "segmentation_annotator": SEGMENTATION_ANNOTATOR,
        "segmentation_colorize": SEGMENTATION_COLORIZE,
        "semantic_label_type": SEMANTIC_LABEL_TYPE,
        "scene_palette": SCENE_PALETTE,
        "robot_name": "sharpa_wave",
        "object_names": list(candidate.object_names),
        "object_asset_ids": list(candidate.object_asset_ids),
        "role_materials": SEMANTIC_CONTRACT["input" if mode == "neutral" else "target"],
        "visibility_thresholds": {
            "minimum_role_pixels": SEMANTIC_CONTRACT["minimum_role_pixels"],
            "minimum_visible_frame_fraction": SEMANTIC_CONTRACT[
                "minimum_visible_frame_fraction"
            ],
        },
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"renderer report {key} mismatch for {mode}")
    _digest(report.get("robot_trajectory_sha256"), "robot trajectory digest")
    _digest(report.get("object_trajectory_sha256"), "object trajectory digest")
    for key in (
        "camera_eye",
        "camera_lookat",
        "camera_bounds_min",
        "camera_bounds_max",
    ):
        value = report.get(key)
        if not isinstance(value, list) or len(value) != 3:
            raise ValueError(f"renderer report {key} is invalid for {mode}")
    if float(report.get("camera_distance_m", 0.0)) <= 0.0:
        raise ValueError(f"renderer camera distance is invalid for {mode}")
    for key in ("semantic_class_frame_sha256", "raw_frame_sha256"):
        hashes = report.get(key)
        if (
            not isinstance(hashes, list)
            or len(hashes) != candidate.frame_count
            or not all(
                isinstance(value, str)
                and len(value) == 64
                and set(value) <= set("0123456789abcdef")
                for value in hashes
            )
        ):
            raise ValueError(f"renderer {key} values are invalid for {mode}")
    visibility = report.get("semantic_visibility")
    if mode == "neutral" and visibility is not None:
        raise ValueError("neutral renderer must not report semantic color visibility")
    if mode == "semantic":
        if not isinstance(visibility, dict):
            raise ValueError("semantic renderer has no visibility report")
        for role in ("tool", "target"):
            role_visibility = visibility.get(role)
            if not isinstance(role_visibility, dict):
                raise ValueError(f"semantic renderer has no {role} visibility")
            counts = role_visibility.get("per_frame_pixels")
            if (
                not isinstance(counts, list)
                or len(counts) != candidate.frame_count
                or not all(isinstance(value, int) and value >= 0 for value in counts)
            ):
                raise ValueError(f"semantic {role} pixel counts are invalid")
            fraction = role_visibility.get("visible_frame_fraction")
            if not isinstance(fraction, (int, float)):
                raise ValueError(f"semantic {role} visible fraction is invalid")
            if float(fraction) < float(
                SEMANTIC_CONTRACT["minimum_visible_frame_fraction"]
            ):
                raise CandidateExcluded(
                    f"{role}_visible_frame_fraction_below_threshold:{fraction:.6f}"
                )
    video_path = directory / f"{mode}.mp4"
    if not video_path.is_file() or video_path.stat().st_size <= 0:
        raise ValueError(f"renderer video is missing for {mode}")
    if report.get("video_bytes") != video_path.stat().st_size:
        raise ValueError(f"renderer video byte count mismatch for {mode}")
    if report.get("video_sha256") != sha256_file(video_path):
        raise ValueError(f"renderer video SHA-256 mismatch for {mode}")
    return report


def render_pair(
    candidate: Candidate,
    *,
    renderer_command: Sequence[str],
    renderer_script: Path,
    motion_path: Path,
    work_dir: Path,
) -> dict[str, Any]:
    verify_renderer(renderer_script)
    neutral_dir = work_dir / "neutral-render"
    semantic_dir = work_dir / "semantic-render"
    if neutral_dir.exists() or semantic_dir.exists():
        raise ValueError("renderer output directories already exist")
    logs = {
        mode: _run_renderer(
            _renderer_args(
                renderer_command=renderer_command,
                renderer_script=renderer_script,
                motion_path=motion_path,
                output_dir=neutral_dir if mode == "neutral" else semantic_dir,
                mode=mode,
            )
        )
        for mode in ("neutral", "semantic")
    }
    neutral = _load_report(neutral_dir, "neutral", candidate)
    semantic = _load_report(semantic_dir, "semantic", candidate)
    invariant_keys = (
        "schema",
        "motion_file",
        "frame_count",
        "fps",
        "width",
        "height",
        "seed",
        "kit_args",
        "app_renderer",
        "renderer_mode",
        "segmentation_annotator",
        "segmentation_colorize",
        "semantic_label_type",
        "scene_palette",
        "semantic_label_bindings",
        "robot_name",
        "object_names",
        "object_asset_ids",
        "robot_trajectory_sha256",
        "object_trajectory_sha256",
        "camera_eye",
        "camera_lookat",
        "camera_distance_m",
        "camera_extent_m",
        "camera_bounds_min",
        "camera_bounds_max",
        "visibility_thresholds",
        "semantic_class_frame_sha256",
    )
    for key in invariant_keys:
        if neutral.get(key) != semantic.get(key):
            raise ValueError(f"neutral/semantic renderer invariant differs: {key}")
    if neutral["video_sha256"] == semantic["video_sha256"]:
        raise ValueError("neutral and semantic videos are unexpectedly identical")
    return {
        "neutral_dir": neutral_dir,
        "semantic_dir": semantic_dir,
        "neutral_report": neutral,
        "semantic_report": semantic,
        "renderer_logs": logs,
    }

"""Canonical four-file packaging for deterministic Kubric scene bundles."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

from PIL import Image

from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)

from . import config
from .models import SceneBundle
from .overlay import render_overlay_sequences, verify_overlay_sequences


CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ffmpeg_executable() -> str:
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg or the pinned imageio-ffmpeg package is required"
        ) from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_rgb_frames(path: Path) -> list[Image.Image]:
    command = [
        _ffmpeg_executable(),
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    result = subprocess.run(command, check=True, capture_output=True)
    frame_bytes = config.WIDTH * config.HEIGHT * 3
    expected_bytes = frame_bytes * config.NUM_FRAMES
    if len(result.stdout) != expected_bytes:
        raise ValueError(
            f"{path}: decoded payload is {len(result.stdout)} bytes, expected {expected_bytes}"
        )
    return [
        Image.frombytes(
            "RGB",
            (config.WIDTH, config.HEIGHT),
            result.stdout[index * frame_bytes : (index + 1) * frame_bytes],
        )
        for index in range(config.NUM_FRAMES)
    ]


def encode_frames(frames_root: Path, output_path: Path) -> None:
    command = [
        _ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "image2",
        "-framerate",
        str(config.FPS),
        "-start_number",
        "0",
        "-i",
        str(frames_root / "frame_%05d.png"),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryslow",
        "-tune",
        "animation",
        "-crf",
        "10",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "1",
        "-bf",
        "0",
        "-threads",
        "1",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        "-y",
        str(output_path),
    ]
    subprocess.run(command, check=True)


def _metadata(
    bundle: SceneBundle,
    *,
    candidate_index: int,
    commit: str,
    overlay_audit: dict[str, object] | None = None,
) -> OrderedDict[str, object]:
    current_sample_id = config.sample_id(candidate_index)
    optional = OrderedDict(
        [
            ("seed", bundle.seed),
            ("candidate_index", candidate_index),
            ("scene_config", bundle.scene_config),
            (
                "query_selection_rule",
                "first-frame-eroded-grid-object-balanced-separated-pixel-centers-v3",
            ),
            ("query_frame_range", [0, config.QUERY_FRAMES - 1]),
            ("point_colors_rgb", [list(color) for color in config.POINT_COLORS]),
            ("gt_tracks", [track.as_json() for track in bundle.tracks]),
            (
                "overlay_audit",
                overlay_audit
                or {
                    "schema": "task307-preencode-overlay-audit/1",
                    "status": "NOT_RUN_TEST_FIXTURE",
                },
            ),
            (
                "upstream_locks",
                OrderedDict(
                    [
                        ("kubric_commit", config.KUBRIC_COMMIT),
                        ("tapnet_commit", config.TAPNET_COMMIT),
                        ("kubruntu_image", config.KUBRUNTU_IMAGE),
                        ("derived_image_id", config.CANONICAL_DERIVED_IMAGE),
                        ("blender_version", config.BLENDER_VERSION),
                    ]
                ),
            ),
        ]
    )
    metadata: OrderedDict[str, object] = OrderedDict(
        [
            ("schema_version", "1.2"),
            ("sample_id", current_sample_id),
            (
                "task",
                OrderedDict(
                    [
                        ("id", config.TASK_ID),
                        ("name", config.TASK_NAME),
                        ("modality", "v2v"),
                    ]
                ),
            ),
            (
                "source",
                OrderedDict(
                    [
                        ("dataset", f"{config.TASK_NAME}_procedural"),
                        ("split", "generated"),
                        ("sample_id", bundle.candidate_id),
                        ("uri", f"generator://{config.TASK_ID}/{bundle.candidate_id}"),
                    ]
                ),
            ),
            (
                "media",
                OrderedDict(
                    [
                        (
                            "input",
                            OrderedDict(
                                [
                                    ("file", "input_video.mp4"),
                                    ("width", config.WIDTH),
                                    ("height", config.HEIGHT),
                                    ("fps", float(config.FPS)),
                                    ("num_frames", config.NUM_FRAMES),
                                ]
                            ),
                        ),
                        (
                            "target",
                            OrderedDict(
                                [
                                    ("file", "target_video.mp4"),
                                    ("width", config.WIDTH),
                                    ("height", config.HEIGHT),
                                    ("fps", float(config.FPS)),
                                    ("num_frames", config.NUM_FRAMES),
                                ]
                            ),
                        ),
                    ]
                ),
            ),
            (
                "pipeline",
                OrderedDict(
                    [
                        ("name", config.PIPELINE_NAME),
                        ("version", config.PIPELINE_VERSION),
                        ("commit", commit),
                    ]
                ),
            ),
            ("optional", optional),
            ("identity", OrderedDict([("sample_fingerprint", "")])),
        ]
    )
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)  # type: ignore[index]
    return metadata


def validate_sample(
    sample_root: Path, *, commit: str, candidate_index: int
) -> dict[str, object]:
    if {item.name for item in sample_root.iterdir()} != CANONICAL_FILES:
        raise ValueError(
            f"{sample_root}: sample must contain exactly the canonical four files"
        )
    if any(
        (sample_root / filename).stat().st_size <= 0 for filename in CANONICAL_FILES
    ):
        raise ValueError(f"{sample_root}: canonical files must be non-empty")
    if (sample_root / "prompt.txt").read_text(encoding="utf-8") != config.PROMPT + "\n":
        raise ValueError(
            f"{sample_root}: prompt bytes do not match the frozen Task_307 prompt"
        )
    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=config.sample_id(candidate_index),
        expected_commit=commit,
        require_1_2=True,
    )
    expected_candidate = config.candidate_id(candidate_index)
    if metadata["source"]["sample_id"] != expected_candidate:
        raise ValueError(f"{sample_root}: candidate identity drift")
    if (
        metadata["source"]["uri"]
        != f"generator://{config.TASK_ID}/{expected_candidate}"
    ):
        raise ValueError(f"{sample_root}: procedural source URI drift")
    for role in ("input", "target"):
        decode_rgb_frames(sample_root / f"{role}_video.mp4")
    return {
        "sample_id": sample_root.name,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "file_sha256": {
            filename: _sha256(sample_root / filename)
            for filename in sorted(CANONICAL_FILES)
        },
    }


def build_sample_from_bundle(
    bundle_root: str | Path,
    output_root: str | Path,
    *,
    candidate_index: int,
    commit: str,
) -> dict[str, object]:
    bundle = SceneBundle.load(bundle_root)
    if bundle.candidate_id != config.candidate_id(candidate_index):
        raise ValueError(
            "scene bundle candidate ID does not match deterministic enumeration"
        )
    if bundle.seed != config.candidate_seed(candidate_index):
        raise ValueError("scene bundle seed does not match deterministic enumeration")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    final_root = output_root / config.sample_id(candidate_index)
    if final_root.exists():
        result = validate_sample(
            final_root, commit=commit, candidate_index=candidate_index
        )
        result["status"] = "skipped-valid-existing"
        return result

    with tempfile.TemporaryDirectory(
        prefix=f".{final_root.name}.", dir=output_root
    ) as temp_text:
        temp_root = Path(temp_text)
        input_frames = temp_root / "input_frames"
        target_frames = temp_root / "target_frames"
        render_result = render_overlay_sequences(bundle, input_frames, target_frames)
        overlay_audit = verify_overlay_sequences(
            bundle,
            input_frames,
            target_frames,
            render_result,
        )
        encode_frames(input_frames, temp_root / "input_video.mp4")
        encode_frames(target_frames, temp_root / "target_video.mp4")
        (temp_root / "prompt.txt").write_text(config.PROMPT + "\n", encoding="utf-8")
        metadata = _metadata(
            bundle,
            candidate_index=candidate_index,
            commit=commit,
            overlay_audit=overlay_audit,
        )
        (temp_root / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for transient in (input_frames, target_frames):
            shutil.rmtree(transient)
        validate_sample(temp_root, commit=commit, candidate_index=candidate_index)
        os.rename(temp_root, final_root)
    result = validate_sample(final_root, commit=commit, candidate_index=candidate_index)
    result["status"] = "generated"
    return result


def generate_dataset(
    output_root: str | Path,
    *,
    repository_root: str | Path,
    candidate_indices: Iterable[int],
) -> dict[str, object]:
    from .kubric_worker import generate_scene_bundle

    commit = resolve_clean_commit(repository_root)
    selected = list(candidate_indices)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(item < 0 for item in selected)
    ):
        raise ValueError(
            "candidate indices must be a non-empty unique non-negative list"
        )
    results: list[dict[str, object]] = []
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    for candidate_index in selected:
        existing = output_root / config.sample_id(candidate_index)
        if existing.exists():
            result = validate_sample(
                existing, commit=commit, candidate_index=candidate_index
            )
            result["status"] = "skipped-valid-existing"
            results.append(result)
            continue
        with tempfile.TemporaryDirectory(
            prefix=f"task307-scene-{candidate_index:09d}-"
        ) as bundle_root:
            generate_scene_bundle(bundle_root, candidate_index=candidate_index)
            results.append(
                build_sample_from_bundle(
                    bundle_root,
                    output_root,
                    candidate_index=candidate_index,
                    commit=commit,
                )
            )
    return {
        "schema": "task307-generation-result/1",
        "task_id": config.TASK_ID,
        "commit": commit,
        "candidate_indices": selected,
        "results": results,
    }

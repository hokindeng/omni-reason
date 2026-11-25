from __future__ import annotations

import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg

from core import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import (
    FPS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    SOURCE_ARCHIVE_SHA256,
    SOURCE_ARCHIVE_URI,
    SOURCE_ARCHIVE_VERSION_ID,
    SOURCE_REVISION,
    STATE_COLORS,
    TASK_ID,
    TASK_NAME,
    WINDOW_FRAMES,
)
from .render import build_frames, encode_rgb_frames
from .source import Candidate, inventory

EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


@dataclass(frozen=True)
class GenerationResult:
    sample_id: str
    path: Path
    status: str


def _media_record(role: str) -> dict[str, object]:
    return {
        "file": f"{role}_video.mp4",
        "width": OUTPUT_WIDTH,
        "height": OUTPUT_HEIGHT,
        "fps": float(FPS),
        "num_frames": WINDOW_FRAMES,
    }


def _metadata(
    candidate: Candidate, audit: dict[str, object], commit: str
) -> dict[str, object]:
    optional = {
        "sequence_id": candidate.sequence_id,
        "window_start_frame": candidate.window_start,
        "window_stop_frame_exclusive": candidate.window_stop,
        "camera": "front_camera",
        "annotation_scope": "pedestrian-only",
        "ignored_actor_types": [
            "vehicles",
            "bicycles",
            "motorcycles",
            "riders",
            "other non-pedestrian objects",
        ],
        "trajectory_history_frames": 10,
        "trajectory_history_seconds": 1.0,
        "projection_policy": "near-plane-clipped official cuboid; clipped area >= 12 pixels",
        "sibling_policy": "canonical min(uuid,sibling_id), largest valid projection per frame",
        "source_revision": SOURCE_REVISION,
        "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "source_archive_version_id": SOURCE_ARCHIVE_VERSION_ID,
        "render_audit": audit,
        "state_colors_rgb": {
            key: list(value) for key, value in sorted(STATE_COLORS.items())
        },
    }
    metadata: dict[str, object] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "PandaSet",
            "split": candidate.split,
            "sample_id": candidate.stable_key,
            "uri": SOURCE_ARCHIVE_URI,
        },
        "media": {"input": _media_record("input"), "target": _media_record("target")},
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)  # type: ignore[index]
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def _video_frames(path: Path) -> int:
    frames, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    return int(frames)


def validate_sample_directory(
    path: Path, *, expected_commit: str, expected_sample_id: str | None = None
) -> None:
    actual = {item.name for item in path.iterdir()} if path.is_dir() else set()
    if actual != EXPECTED_FILES:
        raise ValueError(f"{path} must contain exactly four canonical files")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or path.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if (path / "prompt.txt").read_text(encoding="utf-8").strip() != PROMPT:
        raise ValueError(f"Prompt drift in {path}")
    for role in ("input", "target"):
        video = path / f"{role}_video.mp4"
        if not video.is_file() or video.stat().st_size == 0:
            raise ValueError(f"Missing {video}")
        if _video_frames(video) != WINDOW_FRAMES:
            raise ValueError(f"{video} does not decode to {WINDOW_FRAMES} frames")


class Task348Pipeline:
    def __init__(self, repository_root: Path, *, allow_dirty_for_testing: bool = False):
        self.repository_root = repository_root.resolve()
        self.commit = (
            "0" * 40
            if allow_dirty_for_testing
            else resolve_clean_commit(self.repository_root)
        )

    def inventory(
        self, raw_root: Path, *, validate_sequences: bool = True
    ) -> tuple[Candidate, ...]:
        return inventory(raw_root, validate_sequences=validate_sequences)

    def generate_one(self, candidate: Candidate, output_root: Path) -> GenerationResult:
        destination = output_root / candidate.sample_id
        if destination.exists():
            validate_sample_directory(destination, expected_commit=self.commit)
            return GenerationResult(candidate.sample_id, destination, "resumed")
        output_root.mkdir(parents=True, exist_ok=True)
        staging = output_root / f".{candidate.sample_id}.staging-{uuid.uuid4().hex}"
        if staging.exists():
            raise ValueError(f"Unexpected staging collision: {staging}")
        staging.mkdir()
        try:
            inputs, targets, audit = build_frames(candidate)
            encode_rgb_frames(inputs, staging / "input_video.mp4", crf=18)
            encode_rgb_frames(targets, staging / "target_video.mp4", crf=12)
            (staging / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            metadata = _metadata(candidate, audit.as_dict(), self.commit)
            (staging / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            validate_sample_directory(
                staging,
                expected_commit=self.commit,
                expected_sample_id=candidate.sample_id,
            )
            os.replace(staging, destination)
        except BaseException:
            if staging.exists():
                shutil.rmtree(staging)
            raise
        return GenerationResult(candidate.sample_id, destination, "generated")

    def generate(
        self,
        raw_root: Path,
        output_root: Path,
        *,
        num_samples: int | None = None,
        sample_indices: set[int] | None = None,
    ) -> list[GenerationResult]:
        candidates = self.inventory(raw_root)
        if sample_indices is not None:
            absent = sample_indices - {candidate.index for candidate in candidates}
            if absent:
                raise ValueError(f"Unknown candidate indices: {sorted(absent)}")
            selected = [
                candidate
                for candidate in candidates
                if candidate.index in sample_indices
            ]
        else:
            selected = (
                list(candidates[:num_samples])
                if num_samples is not None
                else list(candidates)
            )
        return [self.generate_one(candidate, output_root) for candidate in selected]


def verify_archive(path: Path) -> None:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SOURCE_ARCHIVE_SHA256:
        raise ValueError(f"PandaSet archive SHA-256 mismatch: {digest.hexdigest()}")

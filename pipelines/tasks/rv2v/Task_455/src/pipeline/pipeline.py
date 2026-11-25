"""Atomic, resumable Task 455 sample generation."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import h5py

from core.base import validate_sample_directory

from .config import CANONICAL_ROOT_ENTRIES, PROMPT, REFERENCE_PATH
from .media import (
    assert_media_contract,
    assert_reference_image,
    build_expected_frames,
    write_reference_image,
    write_video,
)
from .metadata import build_metadata
from .source import Candidate, SourceLayout


def _write_new_bytes(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        written = 0
        while written < len(payload):
            count = os.write(descriptor, payload[written:])
            if count <= 0:
                raise OSError("short write")
            written += count
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _expected_frames(handle: h5py.File, layout: SourceLayout, candidate: Candidate):
    return build_expected_frames(
        handle[layout.pixels_path],
        offset=candidate.episode_offset,
        boundary=candidate.boundary,
        goal_frame=candidate.goal_frame,
        target_end=candidate.target_end,
    )


def _validate_existing(
    handle: h5py.File,
    layout: SourceLayout,
    candidate: Candidate,
    destination: Path,
    *,
    commit: str,
) -> tuple[Path, bool]:
    if not destination.is_dir():
        raise ValueError(f"existing sample path is not a directory: {destination}")
    children = list(destination.iterdir())
    if {item.name for item in children} != CANONICAL_ROOT_ENTRIES:
        raise ValueError(
            f"existing sample does not have the canonical RV2V shape: {destination}"
        )
    core_files = [item for item in children if item.name != "reference"]
    if any(not item.is_file() or item.stat().st_size <= 0 for item in core_files):
        raise ValueError(
            f"existing sample contains an empty or non-file payload: {destination}"
        )
    input_frames, target_frames, goal_frame = _expected_frames(handle, layout, candidate)
    input_info = assert_media_contract(
        destination / "input_video.mp4",
        expected_frames=input_frames,
        expected_width=layout.pixel_width,
        expected_height=layout.pixel_height,
    )
    target_info = assert_media_contract(
        destination / "target_video.mp4",
        expected_frames=target_frames,
        expected_width=layout.pixel_width,
        expected_height=layout.pixel_height,
    )
    reference_path = destination / REFERENCE_PATH
    assert_reference_image(reference_path, expected_frame=goal_frame)
    if (destination / "prompt.txt").read_bytes() != (PROMPT + "\n").encode("utf-8"):
        raise ValueError(
            f"existing Prompt bytes do not match the frozen rule: {destination}"
        )
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    validate_sample_directory(destination, expected_commit=commit)
    if metadata != build_metadata(
        candidate,
        commit=commit,
        input_info=input_info,
        target_info=target_info,
        reference_path=reference_path,
        reference_width=layout.pixel_width,
        reference_height=layout.pixel_height,
    ):
        raise ValueError(
            f"existing Metadata differs from the exact source candidate: {destination}"
        )
    return destination, True


def generate_sample(
    handle: h5py.File,
    layout: SourceLayout,
    candidate: Candidate,
    *,
    output_root: Path,
    commit: str,
) -> tuple[Path, bool]:
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / candidate.sample_id
    if destination.exists():
        return _validate_existing(handle, layout, candidate, destination, commit=commit)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=output_root)
    )
    try:
        input_frames, target_frames, goal_frame = _expected_frames(handle, layout, candidate)
        input_path = temporary / "input_video.mp4"
        target_path = temporary / "target_video.mp4"
        reference_path = temporary / REFERENCE_PATH
        write_video(input_path, input_frames)
        write_video(target_path, target_frames)
        write_reference_image(reference_path, goal_frame)
        input_info = assert_media_contract(
            input_path,
            expected_frames=input_frames,
            expected_width=layout.pixel_width,
            expected_height=layout.pixel_height,
        )
        target_info = assert_media_contract(
            target_path,
            expected_frames=target_frames,
            expected_width=layout.pixel_width,
            expected_height=layout.pixel_height,
        )
        assert_reference_image(reference_path, expected_frame=goal_frame)
        _write_new_bytes(temporary / "prompt.txt", (PROMPT + "\n").encode("utf-8"))
        metadata = build_metadata(
            candidate,
            commit=commit,
            input_info=input_info,
            target_info=target_info,
            reference_path=reference_path,
            reference_width=layout.pixel_width,
            reference_height=layout.pixel_height,
        )
        _write_new_bytes(
            temporary / "metadata.json",
            (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        if {item.name for item in temporary.iterdir()} != CANONICAL_ROOT_ENTRIES:
            raise ValueError("new sample does not have the canonical RV2V shape")
        temporary.rename(destination)
        return destination, False
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

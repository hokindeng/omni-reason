from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from core import validate_metadata

from .config import PROMPT_BYTES
from .video import VideoFacts, validate_existing_pair


EXPECTED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def validate_sample(
    destination: Path,
    *,
    hazy_frames: tuple[np.ndarray, ...],
    gt_frames: tuple[np.ndarray, ...],
    expected_metadata: dict[str, Any],
    expected_commit: str,
) -> tuple[VideoFacts, VideoFacts]:
    files = {
        path.name
        for path in destination.iterdir()
        if not path.name.startswith(".")
    }
    if files != EXPECTED_FILES:
        raise ValueError(f"sample does not contain exactly four files: {destination}")
    if any((destination / filename).stat().st_size <= 0 for filename in files):
        raise ValueError(f"sample contains an empty file: {destination}")
    if (destination / "prompt.txt").read_bytes() != PROMPT_BYTES:
        raise ValueError(f"sample Prompt bytes differ from Task 132: {destination}")
    metadata = json.loads(
        (destination / "metadata.json").read_text(encoding="utf-8")
    )
    validate_metadata(
        metadata,
        sample_id=destination.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata != expected_metadata:
        raise ValueError(f"sample metadata differs from deterministic projection: {destination}")
    input_facts, target_facts = validate_existing_pair(
        destination,
        hazy_frames,
        gt_frames,
    )
    for role, facts in (("input", input_facts), ("target", target_facts)):
        declared = metadata["media"][role]
        if (
            declared["width"] != facts.width
            or declared["height"] != facts.height
            or abs(float(declared["fps"]) - facts.fps) > 0.01
            or declared["num_frames"] != facts.num_frames
        ):
            raise ValueError(f"{role} media metadata mismatch: {destination}")
    return input_facts, target_facts


def write_sample(
    *,
    destination: Path,
    hazy_frames: tuple[np.ndarray, ...],
    gt_frames: tuple[np.ndarray, ...],
    input_video: Path,
    target_video: Path,
    metadata: dict[str, Any],
    expected_commit: str,
) -> tuple[VideoFacts, VideoFacts]:
    if destination.exists():
        return validate_sample(
            destination,
            hazy_frames=hazy_frames,
            gt_frames=gt_frames,
            expected_metadata=metadata,
            expected_commit=expected_commit,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_parent = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    temporary = temporary_parent / destination.name
    temporary.mkdir()
    try:
        shutil.copy2(input_video, temporary / "input_video.mp4")
        shutil.copy2(target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_bytes(PROMPT_BYTES)
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        facts = validate_sample(
            temporary,
            hazy_frames=hazy_frames,
            gt_frames=gt_frames,
            expected_metadata=metadata,
            expected_commit=expected_commit,
        )
        temporary.rename(destination)
        temporary_parent.rmdir()
        return facts
    except Exception:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        raise

"""Atomic four-file sample handling and Metadata 1.2 validation."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .config import OPTION_LABELS, TASK_ID, TASK_NAME, validate_prompt
from .media import video_metadata
from .source import sha256_file

CORE_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    metadata: dict[str, Any]


def canonical_fingerprint(metadata: dict[str, Any]) -> str:
    return compute_sample_fingerprint(metadata)


def validate_sample(directory: Path, expected_commit: str | None = None) -> None:
    entries = {path.name for path in directory.iterdir()}
    if entries != CORE_FILES:
        raise ValueError(f"sample must contain exactly four files: {sorted(entries)}")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=directory.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    options = metadata["optional"]["caption_options"]
    if [option["label"] for option in options] != list(OPTION_LABELS):
        raise ValueError("Metadata caption option labels are not canonical")
    correct = [option for option in options if option["is_correct"]]
    if len(correct) != 1:
        raise ValueError("Metadata must mark exactly one correct caption option")
    if metadata["optional"]["correct_option_label"] != correct[0]["label"]:
        raise ValueError("Metadata correct option label mismatch")
    validate_prompt(
        (directory / "prompt.txt").read_text(encoding="utf-8"),
        [option["text"] for option in options],
        correct[0]["text"],
    )
    if metadata["task"] != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": "v2v",
    }:
        raise ValueError("sample task identity mismatch")
    if not re.fullmatch(
        rf"{re.escape(TASK_ID)}_{re.escape(TASK_NAME)}_\d{{9}}", directory.name
    ):
        raise ValueError("sample ID is not canonical")
    for role in ("input", "target"):
        observed = video_metadata(directory / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for field in ("width", "height", "num_frames"):
            if int(observed[field]) != int(declared[field]):
                raise ValueError(f"{role} {field} mismatch")
        if abs(float(observed["fps"]) - float(declared["fps"])) > 0.0001:
            raise ValueError(f"{role} FPS mismatch")
    if (
        sha256_file(directory / "input_video.mp4")
        != metadata["optional"]["input_sha256"]
    ):
        raise ValueError("Input bytes differ from the recorded normalized video")


def write_sample(sample: TaskSample, output_root: Path) -> tuple[Path, bool]:
    destination = output_root / sample.sample_id
    expected_commit = sample.metadata["pipeline"]["commit"]
    if destination.exists():
        validate_sample(destination, expected_commit)
        return destination, True
    output_root.mkdir(parents=True, exist_ok=True)
    parent = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}-", dir=output_root))
    temporary = parent / sample.sample_id
    temporary.mkdir()
    try:
        shutil.copy2(sample.input_video, temporary / "input_video.mp4")
        shutil.copy2(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(sample.prompt, encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(temporary, expected_commit)
        temporary.rename(destination)
        parent.rmdir()
    except Exception:
        shutil.rmtree(parent, ignore_errors=True)
        raise
    return destination, False

"""Task 410 RV2V Metadata 1.0 helpers and atomic five-part publishing."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from reference.metadata_contract.core.base import (
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)


REFERENCE_PATH = "reference/official_state_exemplars.png"
EXPECTED_ROOT_ENTRIES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference",
}
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    reference_image: Path
    prompt: str
    metadata: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_fingerprint(metadata: dict[str, Any]) -> str:
    return compute_sample_fingerprint(metadata)


def video_metadata(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    result: dict[str, int | float] = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(float(capture.get(cv2.CAP_PROP_FPS)), 6),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(float(value) for value in result.values()) <= 0:
        raise ValueError(f"invalid video metadata: {path}: {result}")
    return result


def image_metadata(path: Path) -> dict[str, int]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"unreadable Reference image: {path}")
    return {"width": int(image.shape[1]), "height": int(image.shape[0])}


def validate_sample(directory: Path, expected_commit: str | None = None) -> None:
    observed = {item.name for item in directory.iterdir() if not item.name.startswith(".")}
    if observed != EXPECTED_ROOT_ENTRIES:
        raise ValueError(f"invalid five-part RV2V sample: {directory}: {sorted(observed)}")
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if prompt != prompt.strip() + "\n":
        raise ValueError("prompt must have one normalized trailing newline")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=directory.name,
        expected_commit=expected_commit,
    )
    validate_sample_directory(directory, expected_commit=expected_commit)
    assets = metadata["reference"]["assets"]
    if len(assets) != 1:
        raise ValueError("Task 410 requires exactly one Reference legend image")
    asset = assets[0]
    if asset["path"] != REFERENCE_PATH or asset["mime_type"] != "image/png":
        raise ValueError("Task 410 Reference path or MIME type drift")
    if asset["properties"] != image_metadata(directory / REFERENCE_PATH):
        raise ValueError("Reference image properties differ from Metadata")
    for role in ("input", "target"):
        declared = metadata["media"][role]
        observed_media = video_metadata(directory / declared["file"])
        for key in ("width", "height", "num_frames"):
            if int(observed_media[key]) != int(declared[key]):
                raise ValueError(f"{role} {key} mismatch")
        if abs(float(observed_media["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} fps mismatch")
    optional = metadata["optional"]
    if optional.get("reference_controls") != [
        "fixed answer-free official multi-focal visual state exemplars",
        "each exemplar uses planes 0, 1, and 2 from one official lifespan/frame/deep[t]",
        "fixed answer-free Target Output General Template panel with placeholders only",
    ]:
        raise ValueError("Reference control contract drift")
    if optional.get("reference_contains_sample_answer") is not False:
        raise ValueError("Reference must be answer-free")
    template = optional.get("reference_output_template")
    if not isinstance(template, dict) or template.get("form") != "panel" or template.get("sample_specific") is not False or template.get("answer_free") is not True:
        raise ValueError("Reference output template contract drift")
    if template.get("placeholders") != [
        "CURRENT STATE: [STATE]",
        "STATE CONTINUES",
        "STATE TRANSITION: [FROM] TO [TO]",
        "STATE HISTORY: [TIMELINE]",
    ] or template.get("layout") != "large center focal plane at left; two auxiliary focal planes stacked beside it; CURRENT STATE and conditional STATE CONTINUES or STATE TRANSITION in the right panel; horizontal STATE HISTORY timeline bar spanning the bottom":
        raise ValueError("Reference output template layout drift")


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
        (temporary / "reference").mkdir()
        shutil.copy2(sample.reference_image, temporary / REFERENCE_PATH)
        (temporary / "prompt.txt").write_text(
            sample.prompt.strip() + "\n", encoding="utf-8"
        )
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


def resolve_clean_commit(repository_root: Path) -> str:
    status = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    )
    if status.stdout:
        raise ValueError("formal Validation/Full Generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit")
    return commit

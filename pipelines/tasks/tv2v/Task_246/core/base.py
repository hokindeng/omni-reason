"""Task-agnostic four-file writer and Metadata 1.2 validator."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import cv2

EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
TOP_LEVEL_ORDER = [
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
]
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class SampleValidationError(ValueError):
    """Raised when a canonical sample is inconsistent."""


class SampleExistsError(FileExistsError):
    """Raised when generation would replace different output."""


@dataclass(frozen=True)
class TaskSample:
    prompt: str
    input_video: Path
    target_video: Path
    metadata: Mapping[str, Any]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sample_fingerprint(metadata: Mapping[str, Any]) -> str:
    payload = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _git(repository_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository_root), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def resolve_development_commit(repository_root: str | Path) -> str:
    commit = _git(Path(repository_root), "rev-parse", "HEAD")
    if not FULL_COMMIT.fullmatch(commit):
        raise SampleValidationError("repository HEAD is not a full lowercase SHA")
    return commit


def resolve_clean_commit(repository_root: str | Path) -> str:
    root = Path(repository_root)
    if _git(root, "status", "--porcelain=v1", "--untracked-files=all"):
        raise SampleValidationError("formal generation requires a clean worktree")
    return resolve_development_commit(root)


def probe_video(path: str | Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SampleValidationError(f"cannot open video: {path}")
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame is None or frame.shape[:2] != (height, width):
            capture.release()
            raise SampleValidationError(f"invalid decoded frame: {path}")
        frames += 1
    capture.release()
    if min(width, height, fps, frames) <= 0:
        raise SampleValidationError(f"invalid video properties: {path}")
    return {"width": width, "height": height, "fps": fps, "num_frames": frames}


def _require_exact(value: Any, keys: list[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise SampleValidationError(f"metadata.{field} must use canonical keys/order")
    return value


def validate_metadata(
    metadata: dict[str, Any], *, sample_id: str, expected_commit: str | None = None
) -> None:
    if list(metadata) != TOP_LEVEL_ORDER or metadata.get("schema_version") != "1.2":
        raise SampleValidationError("metadata must use canonical Metadata 1.2 order")
    if metadata.get("sample_id") != sample_id:
        raise SampleValidationError("metadata sample_id does not match directory")
    task = _require_exact(metadata.get("task"), ["id", "name", "modality"], "task")
    if task["modality"] != "v2v":
        raise SampleValidationError("task.modality must be v2v")
    source = _require_exact(
        metadata.get("source"), ["dataset", "split", "sample_id", "uri"], "source"
    )
    if not source["uri"].startswith("s3://"):
        raise SampleValidationError("source.uri must be s3://")
    media = _require_exact(metadata.get("media"), ["input", "target"], "media")
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_exact(media.get(role), media_keys, f"media.{role}")
        if item["file"] != f"{role}_video.mp4":
            raise SampleValidationError(f"invalid {role} filename")
        if min(item["width"], item["height"], item["fps"], item["num_frames"]) <= 0:
            raise SampleValidationError(f"invalid {role} media values")
    pipeline = _require_exact(
        metadata.get("pipeline"), ["name", "version", "commit"], "pipeline"
    )
    if not FULL_COMMIT.fullmatch(pipeline["commit"]):
        raise SampleValidationError("pipeline.commit must be a full lowercase SHA")
    if expected_commit is not None and pipeline["commit"] != expected_commit:
        raise SampleValidationError("pipeline.commit does not match expected commit")
    if not isinstance(metadata.get("optional"), dict):
        raise SampleValidationError("optional must be an object")
    identity = _require_exact(metadata.get("identity"), ["sample_fingerprint"], "identity")
    if not SHA256.fullmatch(identity["sample_fingerprint"]):
        raise SampleValidationError("invalid sample fingerprint")
    if identity["sample_fingerprint"] != sample_fingerprint(metadata):
        raise SampleValidationError("sample fingerprint mismatch")


def validate_sample(
    directory: str | Path,
    *,
    expected_sample_id: str | None = None,
    expected_commit: str | None = None,
) -> dict[str, Any]:
    root = Path(directory)
    if not root.is_dir() or {item.name for item in root.iterdir()} != EXPECTED_FILES:
        raise SampleValidationError(f"{root}: expected exactly four canonical files")
    if any((root / name).stat().st_size <= 0 for name in EXPECTED_FILES):
        raise SampleValidationError(f"{root}: empty canonical file")
    sample_id = expected_sample_id or root.name
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=sample_id, expected_commit=expected_commit)
    if not (root / "prompt.txt").read_text(encoding="utf-8").strip():
        raise SampleValidationError(f"{root}: empty prompt")
    measured: dict[str, Any] = {}
    for role in ("input", "target"):
        measured[role] = probe_video(root / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if measured[role][key] != declared[key]:
                raise SampleValidationError(f"{root}: {role} {key} mismatch")
        if abs(measured[role]["fps"] - float(declared["fps"])) > 0.05:
            raise SampleValidationError(f"{root}: {role} fps mismatch")
    return measured


def write_sample(
    output_root: str | Path,
    sample_id: str,
    sample: TaskSample,
    *,
    expected_commit: str,
) -> str:
    root = Path(output_root)
    destination = root / sample_id
    metadata = dict(sample.metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=expected_commit)
    if destination.exists():
        validate_sample(
            destination,
            expected_sample_id=sample_id,
            expected_commit=expected_commit,
        )
        expected_prompt = sample.prompt.rstrip() + "\n"
        if (destination / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
            raise SampleExistsError(f"refusing to overwrite different sample: {sample_id}")
        return "verified-existing"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{sample_id}.", dir=root) as temporary:
        stage = Path(temporary)
        shutil.copyfile(sample.input_video, stage / "input_video.mp4")
        shutil.copyfile(sample.target_video, stage / "target_video.mp4")
        (stage / "prompt.txt").write_text(sample.prompt.rstrip() + "\n", encoding="utf-8")
        (stage / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        validate_sample(stage, expected_sample_id=sample_id, expected_commit=expected_commit)
        Path(stage).replace(destination)
    return "generated"


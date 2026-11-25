"""Canonical RV2V Metadata 1.0 and five-part sample validator."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
DIGEST = re.compile(r"^[0-9a-f]{64}$")
SAMPLE_ID = re.compile(
    r"^Task_341_robot_command_state_tracking_error_visualization_[0-9]{9}$"
)
TOP_LEVEL_ORDER = [
    "schema_version", "sample_id", "task", "source", "media",
    "reference", "pipeline", "optional", "identity",
]
CORE_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "reference": metadata["reference"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(canonical_json(logical_identity).encode()).hexdigest()


def _positive(value: Any, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{field} must be positive")


def validate_metadata(
    metadata: dict[str, Any], *, sample_id: str | None = None,
    expected_commit: str | None = None,
) -> None:
    if list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical top-level fields and order")
    if metadata["schema_version"] != "1.0":
        raise ValueError("metadata.schema_version must equal 1.0")
    if not SAMPLE_ID.fullmatch(metadata["sample_id"]):
        raise ValueError("metadata.sample_id is not the canonical Task 341 ID")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id differs from its directory")
    if metadata["task"] != {
        "id": "Task_341",
        "name": "robot_command_state_tracking_error_visualization",
        "modality": "rv2v",
    }:
        raise ValueError("metadata.task is not canonical Task 341")
    source = metadata["source"]
    if list(source) != ["dataset", "split", "sample_id", "uri"]:
        raise ValueError("metadata.source fields/order are invalid")
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("metadata.source.uri must use s3:// or generator://")
    allowed_sources = {
        "droid_100-train-debugging-subset":
            "DROID droid_100/1.0.0 RGB with droid_raw/1.0.1 physical timestamps",
        "raw-success-paired-candidate-census":
            "DROID droid_raw/1.0.1 successful trajectories",
    }
    if source["split"] not in allowed_sources or source["dataset"] != allowed_sources[source["split"]]:
        raise ValueError("Task 341 source dataset/split pair is not canonical")
    media = metadata["media"]
    if list(media) != ["input", "target"]:
        raise ValueError("metadata.media fields/order are invalid")
    for role in ("input", "target"):
        item = media[role]
        if list(item) != ["file", "width", "height", "fps", "num_frames"]:
            raise ValueError(f"metadata.media.{role} fields/order are invalid")
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        for key in ("width", "height", "fps", "num_frames"):
            _positive(item[key], f"metadata.media.{role}.{key}")
    reference = metadata["reference"]
    if list(reference) != ["directory", "assets"] or reference["directory"] != "reference":
        raise ValueError("metadata.reference is invalid")
    assets = reference["assets"]
    if not isinstance(assets, list) or not assets:
        raise ValueError("metadata.reference.assets must be non-empty")
    paths: list[str] = []
    for asset in assets:
        if list(asset) != ["path", "mime_type", "bytes", "sha256", "properties"]:
            raise ValueError("reference asset fields/order are invalid")
        path = PurePosixPath(asset["path"])
        if path.is_absolute() or len(path.parts) < 2 or path.parts[0] != "reference":
            raise ValueError("reference asset path is unsafe")
        if any(part in {"", ".", ".."} or part.startswith(".") for part in path.parts[1:]):
            raise ValueError("reference asset path is unsafe")
        if asset["mime_type"] != "video/mp4":
            raise ValueError("Task 341 Reference must be video/mp4")
        _positive(asset["bytes"], "reference asset bytes")
        if not DIGEST.fullmatch(asset["sha256"]):
            raise ValueError("reference asset SHA-256 is invalid")
        properties = asset["properties"]
        if list(properties) != ["width", "height", "fps", "num_frames"]:
            raise ValueError("reference video properties/order are invalid")
        for key, value in properties.items():
            _positive(value, f"reference.properties.{key}")
        paths.append(asset["path"])
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        raise ValueError("reference assets must be path-sorted and unique")
    pipeline = metadata["pipeline"]
    if list(pipeline) != ["name", "version", "commit"]:
        raise ValueError("metadata.pipeline fields/order are invalid")
    if not FULL_COMMIT.fullmatch(pipeline["commit"]):
        raise ValueError("metadata.pipeline.commit must be a full lowercase SHA")
    if expected_commit is not None and pipeline["commit"] != expected_commit:
        raise ValueError("metadata.pipeline.commit differs from expected commit")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = metadata["identity"]
    if list(identity) != ["sample_fingerprint"]:
        raise ValueError("metadata.identity fields/order are invalid")
    if identity["sample_fingerprint"] != compute_sample_fingerprint(metadata):
        raise ValueError("sample fingerprint mismatch")


def validate_sample_directory(
    sample_directory: str | Path, *, expected_commit: str | None = None,
) -> dict[str, Any]:
    root = Path(sample_directory)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("sample path must be a real directory")
    if {item.name for item in root.iterdir()} != {*CORE_FILES, "reference"}:
        raise ValueError("sample root must contain four core files and reference/")
    for filename in CORE_FILES:
        path = root / filename
        if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
            raise ValueError(f"{filename} must be a non-empty regular file")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=root.name, expected_commit=expected_commit)
    reference_root = root / "reference"
    if not reference_root.is_dir() or reference_root.is_symlink():
        raise ValueError("reference must be a real directory")
    observed: dict[str, Path] = {}
    for path in reference_root.rglob("*"):
        if path.is_symlink():
            raise ValueError("reference must not contain symlinks")
        if path.is_file():
            observed[path.relative_to(root).as_posix()] = path
    declared = {asset["path"]: asset for asset in metadata["reference"]["assets"]}
    if not observed or set(observed) != set(declared):
        raise ValueError("reference inventory differs from metadata")
    for relative, path in observed.items():
        if path.stat().st_size != declared[relative]["bytes"]:
            raise ValueError(f"reference byte count differs: {relative}")
        if sha256_file(path) != declared[relative]["sha256"]:
            raise ValueError(f"reference SHA-256 differs: {relative}")
    return {
        "schema": "rv2v-sample-validation/1", "sample_id": root.name,
        "core_object_count": 4, "reference_object_count": len(observed),
        "payload_object_count": 4 + len(observed), "valid": True,
    }

"""Canonical RV2V Metadata 1.0 and five-part sample validator."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import imageio_ffmpeg
from PIL import Image


METADATA_SCHEMA_CURRENT = "1.0"
MODALITY = "rv2v"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
DIGEST = re.compile(r"^[0-9a-f]{64}$")
TASK_ID = re.compile(r"^Task_[0-9]+$")
TASK_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
SAMPLE_INDEX = re.compile(r"^[0-9]{9}$")
MIME_TYPE = re.compile(
    r"^[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*$"
)
TOP_LEVEL_ORDER = [
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "reference",
    "pipeline",
    "optional",
    "identity",
]
CORE_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)
ROOT_ENTRIES = frozenset((*CORE_FILES, "reference"))
MEDIA_KEYS = ["file", "width", "height", "fps", "num_frames"]
REFERENCE_ASSET_KEYS = ["path", "mime_type", "bytes", "sha256", "properties"]
REFERENCE_PROPERTY_KEYS = frozenset({"width", "height", "fps", "num_frames"})


def validate_canonical_sample_id(
    sample_id: Any,
    *,
    task_id: Any,
    task_name: Any,
) -> str:
    """Require `<task_id>_<task_name>_<9-digit-id>` for the declared task."""
    if not isinstance(task_id, str) or not TASK_ID.fullmatch(task_id):
        raise ValueError("metadata.task.id must use Task_<number>")
    if not isinstance(task_name, str) or not TASK_NAME.fullmatch(task_name):
        raise ValueError("metadata.task.name is not canonical")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("metadata.sample_id must be a non-empty string")
    prefix = f"{task_id}_{task_name}_"
    if not sample_id.startswith(prefix) or not SAMPLE_INDEX.fullmatch(
        sample_id[len(prefix) :]
    ):
        raise ValueError(
            "metadata.sample_id must equal "
            f"{task_id}_{task_name}_<9-digit-id> for the declared task"
        )
    return sample_id


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    """Hash logical identity, including the complete Reference inventory."""
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "reference": metadata["reference"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(
        _canonical_json(logical_identity).encode("utf-8")
    ).hexdigest()


def _require_keys(
    value: Any,
    keys: list[str],
    *,
    field: str,
    canonical_order: bool,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"metadata.{field} must be an object")
    if set(value) != set(keys):
        raise ValueError(
            f"metadata.{field} must contain exactly {', '.join(keys)}"
        )
    if canonical_order and list(value) != keys:
        raise ValueError(
            f"metadata.{field} must use canonical order: {', '.join(keys)}"
        )
    return value


def _positive_number(value: Any, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{field} must be positive")


def _validate_media_item(item: Any, role: str, canonical_order: bool) -> None:
    media = _require_keys(
        item,
        MEDIA_KEYS,
        field=f"media.{role}",
        canonical_order=canonical_order,
    )
    if media["file"] != f"{role}_video.mp4":
        raise ValueError(f"metadata.media.{role}.file is not canonical")
    for key in ("width", "height", "num_frames"):
        if isinstance(media[key], bool) or not isinstance(media[key], int):
            raise ValueError(f"metadata.media.{role}.{key} must be an integer")
        _positive_number(media[key], f"metadata.media.{role}.{key}")
    _positive_number(media["fps"], f"metadata.media.{role}.fps")


def _validate_reference_path(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("metadata.reference asset path must be non-empty")
    if "\\" in value:
        raise ValueError("metadata.reference asset paths must use POSIX separators")
    path = PurePosixPath(value)
    parts = path.parts
    if path.is_absolute() or not parts or parts[0] != "reference":
        raise ValueError("metadata.reference asset path must be under reference/")
    if len(parts) < 2 or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("metadata.reference asset path is unsafe")
    if any(part.startswith(".") for part in parts[1:]):
        raise ValueError("metadata.reference asset path must not contain hidden entries")
    return value


def _validate_reference_asset(
    value: Any,
    *,
    index: int,
    canonical_order: bool,
) -> dict[str, Any]:
    field = f"reference.assets[{index}]"
    asset = _require_keys(
        value,
        REFERENCE_ASSET_KEYS,
        field=field,
        canonical_order=canonical_order,
    )
    _validate_reference_path(asset["path"])
    mime_type = asset["mime_type"]
    if not isinstance(mime_type, str) or not MIME_TYPE.fullmatch(mime_type):
        raise ValueError(f"metadata.{field}.mime_type is invalid")
    if isinstance(asset["bytes"], bool) or not isinstance(asset["bytes"], int):
        raise ValueError(f"metadata.{field}.bytes must be an integer")
    _positive_number(asset["bytes"], f"metadata.{field}.bytes")
    if not isinstance(asset["sha256"], str) or not DIGEST.fullmatch(asset["sha256"]):
        raise ValueError(f"metadata.{field}.sha256 must be lowercase SHA-256")
    properties = asset["properties"]
    if not isinstance(properties, dict):
        raise ValueError(f"metadata.{field}.properties must be an object")
    unknown = set(properties) - REFERENCE_PROPERTY_KEYS
    if unknown:
        raise ValueError(
            f"metadata.{field}.properties contains unsupported keys: "
            + ", ".join(sorted(unknown))
        )
    for key, property_value in properties.items():
        if key in {"width", "height", "num_frames"} and (
            isinstance(property_value, bool) or not isinstance(property_value, int)
        ):
            raise ValueError(f"metadata.{field}.properties.{key} must be an integer")
        _positive_number(property_value, f"metadata.{field}.properties.{key}")
    if mime_type.startswith("image/") and not {"width", "height"}.issubset(properties):
        raise ValueError(f"metadata.{field} image properties require width and height")
    if mime_type.startswith("video/") and not {
        "width",
        "height",
        "fps",
        "num_frames",
    }.issubset(properties):
        raise ValueError(
            f"metadata.{field} video properties require width, height, fps, and num_frames"
        )
    return asset


def validate_metadata(
    metadata: dict[str, Any],
    *,
    sample_id: str | None = None,
    expected_commit: str | None = None,
    canonical_order: bool = True,
    enforce_canonical_sample_id: bool = True,
) -> None:
    """Validate one canonical RV2V Metadata 1.0 record."""
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    if set(metadata) != set(TOP_LEVEL_ORDER):
        raise ValueError("metadata must contain the canonical shared fields")
    if canonical_order and list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical top-level order")
    if metadata["schema_version"] != METADATA_SCHEMA_CURRENT:
        raise ValueError("metadata.schema_version must equal 1.0")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be a non-empty string")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal the sample directory")

    task = _require_keys(
        metadata["task"],
        ["id", "name", "modality"],
        field="task",
        canonical_order=canonical_order,
    )
    if task["modality"] != MODALITY:
        raise ValueError("metadata.task.modality must equal rv2v")
    if not all(isinstance(task[key], str) and task[key] for key in ("id", "name")):
        raise ValueError("metadata.task id/name must be non-empty strings")
    if enforce_canonical_sample_id:
        validate_canonical_sample_id(
            metadata["sample_id"],
            task_id=task["id"],
            task_name=task["name"],
        )

    source = _require_keys(
        metadata["source"],
        ["dataset", "split", "sample_id", "uri"],
        field="source",
        canonical_order=canonical_order,
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("metadata.source.uri must use s3:// or generator://")

    media = _require_keys(
        metadata["media"],
        ["input", "target"],
        field="media",
        canonical_order=canonical_order,
    )
    for role in ("input", "target"):
        _validate_media_item(media[role], role, canonical_order)

    reference = _require_keys(
        metadata["reference"],
        ["directory", "assets"],
        field="reference",
        canonical_order=canonical_order,
    )
    if reference["directory"] != "reference":
        raise ValueError("metadata.reference.directory must equal reference")
    assets = reference["assets"]
    if not isinstance(assets, list) or not assets:
        raise ValueError("metadata.reference.assets must be a non-empty array")
    paths = [
        _validate_reference_asset(
            asset,
            index=index,
            canonical_order=canonical_order,
        )["path"]
        for index, asset in enumerate(assets)
    ]
    if paths != sorted(paths):
        raise ValueError("metadata.reference.assets must use path-sorted order")
    if len(paths) != len(set(paths)):
        raise ValueError("metadata.reference.assets contains duplicate paths")

    pipeline = _require_keys(
        metadata["pipeline"],
        ["name", "version", "commit"],
        field="pipeline",
        canonical_order=canonical_order,
    )
    if not all(
        isinstance(pipeline[key], str) and pipeline[key]
        for key in ("name", "version")
    ):
        raise ValueError("metadata.pipeline name/version must be non-empty")
    commit = pipeline["commit"]
    if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
        raise ValueError(
            "metadata.pipeline.commit must be a full lowercase 40-character SHA"
        )
    if expected_commit is not None and commit != expected_commit:
        raise ValueError(
            "metadata.pipeline.commit does not match the expected generation commit"
        )

    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_keys(
        metadata["identity"],
        ["sample_fingerprint"],
        field="identity",
        canonical_order=canonical_order,
    )
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not DIGEST.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint does not match logical RV2V identity")


def validate_sample_directory(
    sample_directory: str | Path,
    *,
    expected_commit: str | None = None,
) -> dict[str, Any]:
    """Validate filesystem shape and Reference byte identity for one sample."""
    root = Path(sample_directory)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("sample path must be a real directory")
    observed_root = {item.name for item in root.iterdir()}
    if observed_root != ROOT_ENTRIES:
        raise ValueError(
            "sample root must contain exactly four canonical files and reference/"
        )
    for filename in CORE_FILES:
        path = root / filename
        if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
            raise ValueError(f"{filename} must be a non-empty regular file")

    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=root.name,
        expected_commit=expected_commit,
    )
    reference_root = root / "reference"
    if not reference_root.is_dir() or reference_root.is_symlink():
        raise ValueError("reference must be a real directory")
    observed_assets: dict[str, Path] = {}
    for path in reference_root.rglob("*"):
        if path.is_symlink():
            raise ValueError("reference must not contain symlinks")
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            _validate_reference_path(relative)
            if path.stat().st_size <= 0:
                raise ValueError(f"reference asset is empty: {relative}")
            observed_assets[relative] = path
    if not observed_assets:
        raise ValueError("reference must contain at least one asset")
    declared_assets = {
        asset["path"]: asset for asset in metadata["reference"]["assets"]
    }
    if set(observed_assets) != set(declared_assets):
        raise ValueError("reference inventory differs from metadata.reference.assets")
    for relative, path in observed_assets.items():
        declared = declared_assets[relative]
        if path.stat().st_size != declared["bytes"]:
            raise ValueError(f"reference byte count differs: {relative}")
        if _sha256_file(path) != declared["sha256"]:
            raise ValueError(f"reference SHA-256 differs: {relative}")
    return {
        "schema": "rv2v-sample-validation/1",
        "sample_id": root.name,
        "core_object_count": 4,
        "reference_object_count": len(observed_assets),
        "payload_object_count": 4 + len(observed_assets),
        "valid": True,
    }


def validate_metadata_set(
    paths: Iterable[str | Path],
    *,
    expected_commit: str,
) -> dict[str, Any]:
    if not FULL_COMMIT.fullmatch(expected_commit):
        raise ValueError("expected_commit must be a full lowercase commit SHA")
    count = 0
    reference_object_count = 0
    for item in paths:
        path = Path(item)
        metadata = json.loads(path.read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=path.parent.name if path.name == "metadata.json" else None,
            expected_commit=expected_commit,
        )
        reference_object_count += len(metadata["reference"]["assets"])
        count += 1
    if count == 0:
        raise ValueError("metadata set is empty")
    return {
        "schema": "rv2v-metadata-audit/1",
        "metadata_count": count,
        "reference_object_count": reference_object_count,
        "expected_commit": expected_commit,
        "valid": True,
    }


def sha256_file(path: str | Path) -> str:
    """Public task helper for exact media/source byte identity."""
    return _sha256_file(Path(path))


def resolve_clean_commit(repository_root: str | Path) -> str:
    """Bind formal generation to a clean exact repository commit."""
    root = Path(repository_root)
    dirty = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if dirty:
        raise ValueError("formal Validation/Full generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit")
    return commit


def probe_video(path: str | Path) -> dict[str, int | float]:
    """Fully decode one video and return canonical stream properties."""
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    stream = next(reader)
    frame_count = sum(1 for _ in reader)
    width, height = stream["size"]
    return {
        "width": int(width),
        "height": int(height),
        "fps": float(stream["fps"]),
        "num_frames": frame_count,
    }


def verify_video_encoding(path: str | Path, expected_frames: int) -> None:
    """Require H.264/yuv420p, a full decode, and strictly increasing PTS."""
    media_path = Path(path)
    reader = imageio_ffmpeg.read_frames(str(media_path), pix_fmt="rgb24")
    stream = next(reader)
    decoded_frames = sum(1 for _ in reader)
    if stream.get("codec") != "h264":
        raise ValueError(f"media must contain exactly one H.264 stream: {media_path}")
    if stream.get("pix_fmt") != "yuv420p":
        raise ValueError(f"media must use yuv420p: {media_path}")
    if decoded_frames != expected_frames:
        raise ValueError(f"decoded frame count mismatch: {media_path}")
    showinfo = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "info",
            "-i", str(media_path), "-map", "0:v:0", "-vf", "showinfo",
            "-f", "null", "-",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    if "Stream mapping:" not in showinfo.stderr:
        raise ValueError(f"ffmpeg input-stream inventory is missing: {media_path}")
    input_description = showinfo.stderr.split("Stream mapping:", 1)[0]
    input_stream_types = re.findall(
        r"^\s*Stream #0:\d+(?:(?:\([^)]*\))|(?:\[[^]]*\]))*:\s*"
        r"(Video|Audio|Subtitle|Data|Attachment):",
        input_description,
        flags=re.MULTILINE,
    )
    if input_stream_types != ["Video"]:
        raise ValueError(
            f"media must contain exactly one video stream and no other streams: {media_path}"
        )
    rows = [
        (int(match.group(1)), int(match.group(2)))
        for match in re.finditer(
            r"\bn:\s*([0-9]+)\s+pts:\s*(-?[0-9]+)",
            showinfo.stderr,
        )
    ]
    if len(rows) != expected_frames or [row[0] for row in rows] != list(
        range(expected_frames)
    ):
        raise ValueError(f"decoded frame/PTS count mismatch: {media_path}")
    timestamps = [row[1] for row in rows]
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError(f"non-monotonic presentation timestamps: {media_path}")


def validate_sample(
    path: str | Path,
    *,
    expected_commit: str | None = None,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    """Validate the canonical RV2V shape, two videos, and one PNG Reference."""
    root = Path(path)
    contract = validate_sample_directory(root, expected_commit=expected_commit)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if expected_sample_id is not None and metadata["sample_id"] != expected_sample_id:
        raise ValueError("metadata.sample_id must equal the requested sample ID")
    prompt = (root / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip() or not prompt.endswith("\n"):
        raise ValueError("prompt.txt must be non-empty UTF-8 with one trailing newline")
    for role in ("input", "target"):
        expected = dict(metadata["media"][role])
        expected.pop("file")
        video_path = root / f"{role}_video.mp4"
        if probe_video(video_path) != expected:
            raise ValueError(f"{role} decoded properties disagree with metadata")
        verify_video_encoding(video_path, int(expected["num_frames"]))
    reference = metadata["reference"]["assets"]
    if len(reference) != 1 or reference[0]["path"] != "reference/reference_image.png":
        raise ValueError("Task 375 requires exactly one canonical Reference image")
    if reference[0]["mime_type"] != "image/png":
        raise ValueError("Task 375 Reference must be image/png")
    reference_path = root / reference[0]["path"]
    with Image.open(reference_path) as image:
        image.load()
        decoded_properties = {"width": image.width, "height": image.height}
        if image.format != "PNG" or image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Task 375 Reference must be a single RGB PNG image")
    if decoded_properties != reference[0]["properties"]:
        raise ValueError("Reference decoded properties disagree with metadata")
    if contract["payload_object_count"] != 5:
        raise ValueError("Task 375 sample must contain five payload objects")
    return metadata


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    reference_image: Path
    prompt: str
    metadata: dict[str, Any]


def write_sample(sample: TaskSample, output_root: str | Path) -> tuple[Path, bool]:
    """Create one five-object sample atomically, or verify an exact resume."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / sample.sample_id
    if os.path.lexists(destination):
        validate_sample(destination, expected_commit=sample.metadata["pipeline"]["commit"])
        return destination, True
    staging_root = root / f".staging-{sample.sample_id}"
    if os.path.lexists(staging_root):
        raise FileExistsError(f"temporary sample collision: {staging_root}")
    staging_root.mkdir()
    temporary = staging_root / sample.sample_id
    temporary.mkdir()
    try:
        reference = temporary / "reference"
        reference.mkdir()
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        shutil.copyfile(sample.reference_image, reference / "reference_image.png")
        (temporary / "prompt.txt").write_text(
            sample.prompt.rstrip("\n") + "\n", encoding="utf-8"
        )
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(
            temporary,
            expected_commit=sample.metadata["pipeline"]["commit"],
            expected_sample_id=sample.sample_id,
        )
        os.replace(temporary, destination)
        staging_root.rmdir()
    except Exception:
        # Preserve failed staging bytes for diagnosis.  Their canonical,
        # deterministic name blocks an implicit retry until an operator makes
        # an explicit disposition; they are never counted as samples.
        raise
    return destination, False

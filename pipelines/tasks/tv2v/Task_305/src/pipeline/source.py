"""Content-addressed, policy-gated source inventory and pose loading."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO
from urllib.parse import urlparse

import numpy as np

from .config import DEFAULT_CONFIG, PipelineConfig
from .s3_range import S3RangeReader, probe_s3_object
from .trajectory import select_best_window_start, validate_camera_to_world

SCENE_HASH = re.compile(r"^[0-9a-f]{64}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
BATCH = re.compile(r"^(?:[1-9]|10|11)K$")
INVENTORY_KEYS = [
    "schema_version",
    "source_mode",
    "dataset",
    "dataset_repository_revision",
    "official_manifest",
    "resolution",
    "raw_s3_prefix",
    "selection",
    "scenes",
    "inventory_sha256",
]
MIXED_INVENTORY_KEYS = [
    "schema_version",
    "source_mode",
    "source_order",
    "source_policy",
    "selection",
    "candidates",
    "inventory_sha256",
]
MIXED_CANDIDATE_KEYS = [
    "ordinal",
    "source_family",
    "logical_id",
    "group_id",
    "split",
    "policy_status",
    "dataset",
    "dataset_repository_revision",
    "admission",
    "archive",
    "content",
]
MIXED_ADMISSION_KEYS = [
    "status",
    "raw_receipt",
    "privacy",
    "attribution",
]
EVIDENCE_REFERENCE_KEYS = ["record_path", "record_sha256"]
PRIVACY_EVIDENCE_KEYS = [
    "status",
    "record_path",
    "record_sha256",
    "frames_screened",
    "selected_frame_content_sha256",
]
ATTRIBUTION_EVIDENCE_KEYS = [
    "status",
    "record_path",
    "record_sha256",
    "license",
    "license_url",
    "source_url",
    "modification_notice",
    "no_endorsement_notice",
    "metadata_conflict_disclosed",
]
TARTANAIR_RAW_RECEIPT_KEYS = [
    "schema_version",
    "task_id",
    "source_family",
    "dataset_revision",
    "official_manifest",
    "archive",
    "status",
]
TARTANAIR_MANIFEST_RECEIPT_KEYS = [
    "uri",
    "bytes",
    "line_count",
    "sha256",
    "raw_uri",
    "raw_version_id",
    "raw_relative_path",
    "line_number",
    "row",
    "row_sha256",
]
TARTANAIR_RAW_ARCHIVE_KEYS = [
    "official_path",
    "uri",
    "version_id",
    "bytes",
    "sha256",
    "relative_path",
]
TARTANAIR_PRIVACY_RECORD_KEYS = [
    "schema_version",
    "task_id",
    "source_family",
    "logical_id",
    "archive_sha256",
    "selected_frame_paths_sha256",
    "selected_frame_content_sha256",
    "frames_screened",
    "status",
]
TARTANAIR_PRIVACY_RECORD_V2_KEYS = [
    "schema_version",
    "task_id",
    "source_family",
    "logical_id",
    "archive_sha256",
    "archive_version_id",
    "selected_frame_paths_sha256",
    "selected_frame_content_sha256",
    "frames_screened",
    "technical_candidate_box_count",
    "population_sha256",
    "human_review",
    "status",
]
TARTANAIR_ATTRIBUTION_RECORD_KEYS = [
    "schema_version",
    "task_id",
    "source_family",
    "logical_id",
    "archive_sha256",
    "source_url",
    "license",
    "license_url",
    "modification_notice",
    "no_endorsement_notice",
    "metadata_conflict_disclosed",
    "status",
]
MIXED_CONTENT_KEYS = [
    "scene_root",
    "pose_path",
    "pose_sha256",
    "pose_format",
    "pose_conversion",
    "image_directory",
    "camera_name",
    "image_width",
    "image_height",
    "source_frame_count",
    "window_start",
    "window_frame_count",
    "selected_frame_paths_sha256",
    "selected_frame_content_sha256",
]

SOURCE_DL3DV = "dl3dv_10k"
SOURCE_TARTANAIR = "tartanair_v2"
SOURCE_ORDER = (SOURCE_TARTANAIR, SOURCE_DL3DV)
POLICY_ALLOWED = "public-review-allowed"
POLICY_BLOCKED = "policy-blocked"
SOURCE_POLICY = {
    SOURCE_TARTANAIR: POLICY_ALLOWED,
    SOURCE_DL3DV: POLICY_ALLOWED,
}
SOURCE_POLICY_SCHEMA = "task305-source-policy/1"
TARTANAIR_DATA_REVISION = "0d2d145e973832742a2aaa04b7d2ebffc8d82817"
TARTANAIR_MANIFEST_URI = (
    "https://raw.githubusercontent.com/castacks/tartanairpy/"
    "158a6844d782942110967325ca3082f50ab2bfc7/tartanair/download_files.txt"
)
TARTANAIR_MANIFEST_BYTES = 448320
TARTANAIR_MANIFEST_LINE_COUNT = 7766
TARTANAIR_MANIFEST_SHA256 = (
    "2d8c1f2e8821b1245842a70c8587bec6304e4abb0ff80924e70f059ea5b1fff3"
)
TARTANAIR_MANIFEST_RAW_RELATIVE_PATH = Path(
    "manifests",
    SOURCE_TARTANAIR,
    "tartanairpy-158a6844d782942110967325ca3082f50ab2bfc7",
    "download_files.txt",
)
TARTANAIR_SOURCE_URL = "https://tartanair.org/"
TARTANAIR_LICENSE = "CC BY 4.0"
TARTANAIR_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
MIXED_SELECTION_POLICY = (
    "global_source_order_then_native_key; ordinals_assigned_before_policy_filter"
)
GROUP_SPLIT_SCHEMA = "task305-group-split/1"
FORMAL_STAGES = frozenset(
    {"gate-b", "validation", "full", "gate-c", "publication", "final"}
)
SOURCE_STAGES = frozenset({"local-smoke", *FORMAL_STAGES})


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_frame_content_digest(
    relative_paths: list[str] | tuple[str, ...],
    paths: list[Path] | tuple[Path, ...],
) -> str:
    if len(relative_paths) != len(paths) or not paths:
        raise ValueError(
            "selected frame content digest requires paired non-empty inputs"
        )
    digest = hashlib.sha256()
    for relative_path, path in zip(relative_paths, paths, strict=True):
        encoded_path = relative_path.encode("utf-8")
        size = path.stat().st_size
        digest.update(len(encoded_path).to_bytes(4, "big"))
        digest.update(encoded_path)
        digest.update(size.to_bytes(8, "big"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _inventory_digest(value: dict[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "inventory_sha256"}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _safe_relative(value: str, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty relative path")
    pure = PurePosixPath(value)
    if pure.is_absolute() or ".." in pure.parts or "." in pure.parts:
        raise ValueError(f"{field} must not be absolute or contain dot traversal")
    if any(not part for part in pure.parts):
        raise ValueError(f"{field} contains an empty path component")
    return Path(*pure.parts)


def _batch_rank(value: str) -> int:
    if not BATCH.fullmatch(value):
        raise ValueError(f"invalid DL3DV batch: {value}")
    return int(value[:-1])


def _require_exact_keys(value: Any, keys: list[str], *, field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"{field} must use exact ordered keys: {', '.join(keys)}")
    return value


def _record_file(
    task_root: str | Path,
    reference: Any,
    *,
    field: str,
) -> tuple[Path, dict[str, Any]]:
    """Load one hash-bound, repository-local evidence record."""
    row = _require_exact_keys(reference, EVIDENCE_REFERENCE_KEYS, field=field)
    relative = _safe_relative(row["record_path"], field=f"{field}.record_path")
    if not relative.parts or relative.parts[0] not in {"core", "eval"}:
        raise ValueError(f"{field}.record_path must be under core/ or eval/")
    digest = row["record_sha256"]
    if not isinstance(digest, str) or SHA256.fullmatch(digest) is None:
        raise ValueError(f"{field}.record_sha256 must be lowercase SHA-256")
    root = Path(task_root).resolve()
    unresolved = root / relative
    path = unresolved.resolve()
    components = [unresolved, *unresolved.parents]
    if (
        root not in path.parents
        or any(item.is_symlink() for item in components if item != root)
        or not path.is_file()
    ):
        raise ValueError(f"{field} record is absent, unsafe, or outside Task 305")
    if sha256_file(path) != digest:
        raise ValueError(f"{field} record SHA-256 disagrees with the inventory")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{field} record must be a JSON object")
    return path, value


def evidence_reference_for_path(
    path: str | Path,
    *,
    task_root: str | Path,
) -> dict[str, str]:
    """Create a stable reference for an existing Task 305 evidence file."""
    root = Path(task_root).resolve()
    unresolved = Path(os.path.abspath(path))
    resolved = unresolved.resolve()
    components = [unresolved, *unresolved.parents]
    if (
        root not in resolved.parents
        or any(item.is_symlink() for item in components if item != root)
        or not resolved.is_file()
    ):
        raise ValueError("evidence record must be a regular file under Task 305")
    relative = resolved.relative_to(root)
    if not relative.parts or relative.parts[0] not in {"core", "eval"}:
        raise ValueError("evidence record must be under Task 305 core/ or eval/")
    return {
        "record_path": relative.as_posix(),
        "record_sha256": sha256_file(resolved),
    }


def load_task_evidence_record(
    task_root: str | Path,
    reference: Any,
    *,
    field: str,
) -> dict[str, Any]:
    """Public evidence loader used by deterministic inventory builders."""
    _, value = _record_file(task_root, reference, field=field)
    return value


def _manifest_archive_bytes(row: str) -> tuple[str, int]:
    fields = row.split()
    if len(fields) != 3 or fields[2] != "G":
        raise ValueError("TartanAir manifest row must be '<path> <decimal> G'")
    try:
        size = Decimal(fields[1]) * Decimal(1_000_000_000)
    except InvalidOperation as error:
        raise ValueError(
            "TartanAir manifest row has an invalid decimal size"
        ) from error
    if size != size.to_integral_value() or size <= 0:
        raise ValueError("TartanAir manifest row does not encode whole positive bytes")
    return fields[0], int(size)


def parse_tartanair_raw_receipt(value: Any) -> dict[str, Any]:
    """Validate the canonical Raw receipt and its official manifest membership."""
    row = _require_exact_keys(
        value,
        TARTANAIR_RAW_RECEIPT_KEYS,
        field="TartanAir Raw receipt",
    )
    if (
        row["schema_version"] != "task305-tartanair-raw-receipt/1"
        or row["task_id"] != "Task_305"
        or row["source_family"] != SOURCE_TARTANAIR
        or row["dataset_revision"] != TARTANAIR_DATA_REVISION
        or row["status"] != "PASS"
    ):
        raise ValueError("TartanAir Raw receipt identity or PASS status is invalid")
    manifest = _require_exact_keys(
        row["official_manifest"],
        TARTANAIR_MANIFEST_RECEIPT_KEYS,
        field="TartanAir Raw receipt official_manifest",
    )
    manifest_relative = _safe_relative(
        manifest["raw_relative_path"],
        field="TartanAir Raw receipt official_manifest.raw_relative_path",
    )
    if (
        manifest["uri"] != TARTANAIR_MANIFEST_URI
        or manifest["bytes"] != TARTANAIR_MANIFEST_BYTES
        or manifest["line_count"] != TARTANAIR_MANIFEST_LINE_COUNT
        or manifest["sha256"] != TARTANAIR_MANIFEST_SHA256
        or manifest["raw_uri"]
        != DEFAULT_CONFIG.raw_s3_prefix
        + TARTANAIR_MANIFEST_RAW_RELATIVE_PATH.as_posix()
        or not isinstance(manifest["raw_version_id"], str)
        or not manifest["raw_version_id"]
        or manifest_relative != TARTANAIR_MANIFEST_RAW_RELATIVE_PATH
        or not isinstance(manifest["line_number"], int)
        or isinstance(manifest["line_number"], bool)
        or not 1 <= manifest["line_number"] <= TARTANAIR_MANIFEST_LINE_COUNT
        or not isinstance(manifest["row"], str)
        or not manifest["row"]
        or "\n" in manifest["row"]
        or "\r" in manifest["row"]
        or not isinstance(manifest["row_sha256"], str)
        or SHA256.fullmatch(manifest["row_sha256"]) is None
        or hashlib.sha256((manifest["row"] + "\n").encode("utf-8")).hexdigest()
        != manifest["row_sha256"]
    ):
        raise ValueError("TartanAir Raw receipt manifest identity is invalid")
    archive = _require_exact_keys(
        row["archive"],
        TARTANAIR_RAW_ARCHIVE_KEYS,
        field="TartanAir Raw receipt archive",
    )
    official_path, declared_bytes = _manifest_archive_bytes(manifest["row"])
    official_relative = _safe_relative(
        official_path,
        field="TartanAir Raw receipt official_manifest.row path",
    )
    relative_path = _safe_relative(
        archive["relative_path"], field="TartanAir Raw receipt archive.relative_path"
    )
    expected_relative = Path("archives", SOURCE_TARTANAIR, official_relative)
    if (
        archive["official_path"] != official_path
        or relative_path != expected_relative
        or archive["bytes"] != declared_bytes
        or not isinstance(archive["version_id"], str)
        or not archive["version_id"]
        or not isinstance(archive["sha256"], str)
        or SHA256.fullmatch(archive["sha256"]) is None
        or not isinstance(archive["uri"], str)
        or not archive["uri"]
    ):
        raise ValueError(
            "TartanAir Raw receipt archive does not match its manifest row"
        )
    return row


def verify_tartanair_manifest_file(
    path: str | Path,
    receipt: dict[str, Any],
) -> None:
    """Verify the complete pinned manifest and the receipt's exact member row."""
    manifest = receipt["official_manifest"]
    manifest_path = Path(path)
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("official manifest must be a regular file")
    if manifest_path.stat().st_size != TARTANAIR_MANIFEST_BYTES:
        raise ValueError("official manifest byte count is not frozen")
    if sha256_file(manifest_path) != TARTANAIR_MANIFEST_SHA256:
        raise ValueError("official manifest SHA-256 is not frozen")
    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except UnicodeError as error:
        raise ValueError("official manifest is not valid UTF-8") from error
    if len(lines) != TARTANAIR_MANIFEST_LINE_COUNT:
        raise ValueError("official manifest line count is not frozen")
    if lines[manifest["line_number"] - 1] != manifest["row"]:
        raise ValueError("Raw receipt row is not a member of the official manifest")


@dataclass(frozen=True)
class ArchiveRecord:
    uri: str
    version_id: str
    bytes: int
    sha256: str
    relative_path: Path

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "version_id": self.version_id,
            "bytes": self.bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class SceneContent:
    scene_root: Path
    transforms_path: Path
    transforms_sha256: str
    image_directory: Path
    image_width: int
    image_height: int
    source_frame_count: int
    window_start: int
    window_frame_count: int
    selected_frame_paths_sha256: str
    selected_frame_content_sha256: str
    pose_format: str = "nerfstudio-transforms-json"
    pose_conversion: str = "identity-opengl-c2w-z-up/v1"
    camera_name: str = "source-camera"


@dataclass(frozen=True)
class SceneRecord:
    ordinal: int
    batch: str
    scene_hash: str
    split: str
    archive: ArchiveRecord
    content: SceneContent
    source_family: str = SOURCE_DL3DV
    logical_id: str = ""
    group_id: str = ""
    policy_status: str = POLICY_BLOCKED
    dataset: str = "DL3DV-10K"
    dataset_repository_revision: str = ""
    admission: dict[str, Any] = dataclass_field(default_factory=dict)

    @property
    def sample_id(self) -> str:
        return f"Task_305_camera_egomotion_trajectory_visualization_{self.ordinal:09d}"

    @property
    def source_sample_id(self) -> str:
        return self.logical_id or self.scene_hash


@dataclass(frozen=True)
class SourceInventory:
    source_mode: str
    resolution: str
    raw_s3_prefix: str
    scenes: tuple[SceneRecord, ...]
    inventory_sha256: str
    official_manifest: dict[str, Any]
    schema_version: str = "task305-source-inventory/1"
    source_policy: dict[str, Any] = dataclass_field(default_factory=dict)
    selection: dict[str, Any] = dataclass_field(default_factory=dict)

    @property
    def development_canary(self) -> bool:
        return self.source_mode == "synthetic-canary"

    @property
    def candidates(self) -> tuple[SceneRecord, ...]:
        """Generic spelling retained alongside the historical ``scenes`` API."""
        return self.scenes


def canonical_group_split(source_family: str, group_id: str) -> str:
    """Assign an entire source group to a deterministic 90/10 split."""
    if source_family not in SOURCE_ORDER:
        raise ValueError("source_family is not part of the frozen source order")
    if not isinstance(group_id, str) or not group_id:
        raise ValueError("source group_id must be non-empty")
    payload = (
        b"task305-split-v1\0"
        + source_family.encode("ascii")
        + b"\0"
        + group_id.encode("utf-8")
    )
    bucket = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % 10
    return "validation" if bucket == 0 else "train"


def mixed_candidate_sort_key(
    source_family: str,
    logical_id: str,
) -> tuple[Any, ...]:
    """Return the frozen global/native key used before policy filtering."""
    if not isinstance(source_family, str):
        raise TypeError("source_family must be text")
    if source_family not in SOURCE_ORDER:
        raise ValueError(f"unsupported Task 305 source family: {source_family}")
    if not isinstance(logical_id, str) or not logical_id:
        raise ValueError("source logical_id must be non-empty")
    source_rank = SOURCE_ORDER.index(source_family)
    parts = logical_id.split("/")
    if source_family == SOURCE_DL3DV:
        if len(parts) != 2:
            raise ValueError("DL3DV logical_id must be <batch>/<scene_sha256>")
        batch, scene_hash = parts
        if SCENE_HASH.fullmatch(scene_hash) is None:
            raise ValueError("DL3DV logical_id must end in a lowercase SHA-256")
        return source_rank, _batch_rank(batch), scene_hash
    if len(parts) != 4:
        raise ValueError(
            "TartanAir logical_id must be <environment>/<difficulty>/<trajectory>/<camera>"
        )
    environment, difficulty, trajectory, camera = parts
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", environment) is None:
        raise ValueError("TartanAir environment is not a stable path segment")
    difficulty_rank = {"Data_easy": 0, "Data_hard": 1}.get(difficulty)
    if difficulty_rank is None:
        raise ValueError("TartanAir difficulty must be Data_easy or Data_hard")
    match = re.fullmatch(r"P([0-9]+)", trajectory)
    if match is None:
        raise ValueError("TartanAir trajectory must use the P<number> form")
    if camera != "lcam_front":
        raise ValueError("Task 305 TartanAir adapter freezes camera lcam_front")
    return (
        source_rank,
        environment.encode("utf-8"),
        difficulty_rank,
        int(match[1]),
        camera,
    )


def enforce_source_policy(
    records: tuple[SceneRecord, ...] | list[SceneRecord],
    *,
    stage: str,
) -> None:
    """Fail closed when a formal delivery stage includes a blocked source."""
    if stage not in SOURCE_STAGES:
        raise ValueError(
            "stage must be local-smoke, gate-b, validation, full, gate-c, "
            "publication, or final"
        )
    if stage not in FORMAL_STAGES:
        return
    blocked = [
        f"{record.source_family}:{record.source_sample_id}"
        for record in records
        if SOURCE_POLICY.get(record.source_family) != POLICY_ALLOWED
        or record.policy_status != POLICY_ALLOWED
    ]
    if blocked:
        raise ValueError(
            "[TASK305_SOURCE_POLICY_BLOCKED] "
            f"{stage} blocks candidate inclusion: " + ", ".join(blocked)
        )


def _parse_scene(value: Any, *, config: PipelineConfig) -> SceneRecord:
    row = _require_exact_keys(
        value,
        ["ordinal", "batch", "scene_hash", "split", "archive", "content"],
        field="scene",
    )
    ordinal = row["ordinal"]
    if not isinstance(ordinal, int) or isinstance(ordinal, bool) or ordinal < 0:
        raise ValueError("scene.ordinal must be a non-negative integer")
    batch = row["batch"]
    _batch_rank(batch)
    scene_hash = row["scene_hash"]
    if not isinstance(scene_hash, str) or not SCENE_HASH.fullmatch(scene_hash):
        raise ValueError("scene.scene_hash must be lowercase SHA-256 text")
    split = row["split"]
    if not isinstance(split, str) or not split:
        raise ValueError("scene.split must be non-empty")

    archive_value = _require_exact_keys(
        row["archive"],
        ["uri", "version_id", "bytes", "sha256", "relative_path"],
        field="scene.archive",
    )
    if not isinstance(archive_value["uri"], str) or not archive_value["uri"]:
        raise ValueError("scene.archive.uri must be non-empty")
    if (
        not isinstance(archive_value["version_id"], str)
        or not archive_value["version_id"]
    ):
        raise ValueError("scene.archive.version_id must be non-empty")
    if (
        not isinstance(archive_value["bytes"], int)
        or isinstance(archive_value["bytes"], bool)
        or archive_value["bytes"] <= 0
    ):
        raise ValueError("scene.archive.bytes must be positive")
    if not isinstance(archive_value["sha256"], str) or not SHA256.fullmatch(
        archive_value["sha256"]
    ):
        raise ValueError("scene.archive.sha256 must be lowercase SHA-256")
    archive = ArchiveRecord(
        uri=archive_value["uri"],
        version_id=archive_value["version_id"],
        bytes=archive_value["bytes"],
        sha256=archive_value["sha256"],
        relative_path=_safe_relative(
            archive_value["relative_path"], field="scene.archive.relative_path"
        ),
    )

    content_value = _require_exact_keys(
        row["content"],
        [
            "scene_root",
            "transforms_path",
            "transforms_sha256",
            "image_directory",
            "image_width",
            "image_height",
            "source_frame_count",
            "window_start",
            "window_frame_count",
            "selected_frame_paths_sha256",
            "selected_frame_content_sha256",
        ],
        field="scene.content",
    )
    for field in (
        "transforms_sha256",
        "selected_frame_paths_sha256",
        "selected_frame_content_sha256",
    ):
        if not isinstance(content_value[field], str) or not SHA256.fullmatch(
            content_value[field]
        ):
            raise ValueError(f"scene.content.{field} must be lowercase SHA-256")
    integer_fields = (
        "image_width",
        "image_height",
        "source_frame_count",
        "window_start",
        "window_frame_count",
    )
    for field in integer_fields:
        item = content_value[field]
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise ValueError(f"scene.content.{field} must be a non-negative integer")
    if (
        content_value["image_width"] < config.minimum_frame_width
        or content_value["image_height"] < config.minimum_frame_height
        or content_value["image_width"] % 2
        or content_value["image_height"] % 2
    ):
        raise ValueError("source inventory image geometry cannot satisfy Task 305")
    if content_value["source_frame_count"] < config.frames_per_sample:
        raise ValueError("source scene is shorter than one Task 305 sample")
    if content_value["window_frame_count"] != config.frames_per_sample:
        raise ValueError("source inventory window_frame_count is not frozen at 60")
    if (
        content_value["window_start"] + content_value["window_frame_count"]
        > content_value["source_frame_count"]
    ):
        raise ValueError("source inventory window exceeds the source frames")
    content = SceneContent(
        scene_root=_safe_relative(
            content_value["scene_root"], field="scene.content.scene_root"
        ),
        transforms_path=_safe_relative(
            content_value["transforms_path"], field="scene.content.transforms_path"
        ),
        transforms_sha256=content_value["transforms_sha256"],
        image_directory=_safe_relative(
            content_value["image_directory"], field="scene.content.image_directory"
        ),
        image_width=content_value["image_width"],
        image_height=content_value["image_height"],
        source_frame_count=content_value["source_frame_count"],
        window_start=content_value["window_start"],
        window_frame_count=content_value["window_frame_count"],
        selected_frame_paths_sha256=content_value["selected_frame_paths_sha256"],
        selected_frame_content_sha256=content_value["selected_frame_content_sha256"],
    )
    return SceneRecord(
        ordinal=ordinal,
        batch=batch,
        scene_hash=scene_hash,
        split=split,
        archive=archive,
        content=content,
        logical_id=f"{batch}/{scene_hash}",
        group_id=scene_hash,
        dataset_repository_revision=config.source_repository_revision,
    )


def parse_source_inventory(
    value: Any,
    *,
    allow_synthetic: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> SourceInventory:
    """Validate and parse an already-decoded Task 305 source inventory."""
    _require_exact_keys(value, INVENTORY_KEYS, field="source inventory")
    if value["schema_version"] != "task305-source-inventory/1":
        raise ValueError("unsupported Task 305 source inventory schema")
    source_mode = value["source_mode"]
    if source_mode not in {"formal", "synthetic-canary"}:
        raise ValueError("source_mode must be formal or synthetic-canary")
    if source_mode == "synthetic-canary" and not allow_synthetic:
        raise ValueError(
            "synthetic canary inventory is forbidden for formal generation"
        )
    if value["dataset"] != config.source_dataset:
        raise ValueError("source inventory dataset is not DL3DV-10K")
    if value["dataset_repository_revision"] != config.source_repository_revision:
        raise ValueError(
            "source inventory uses a different official repository revision"
        )
    official = _require_exact_keys(
        value["official_manifest"],
        ["uri", "row_count", "sha256"],
        field="source inventory official_manifest",
    )
    if not isinstance(official["uri"], str) or not official["uri"]:
        raise ValueError("official manifest URI must be non-empty")
    if (
        not isinstance(official["row_count"], int)
        or isinstance(official["row_count"], bool)
        or official["row_count"] <= 0
    ):
        raise ValueError("official manifest row_count must be positive")
    if not isinstance(official["sha256"], str) or not SHA256.fullmatch(
        official["sha256"]
    ):
        raise ValueError("official manifest sha256 is invalid")
    if (
        source_mode == "formal"
        and official["sha256"] != config.official_manifest_sha256
    ):
        raise ValueError(
            "formal inventory does not bind the inspected official manifest"
        )
    if source_mode == "formal" and (
        official["uri"] != config.official_manifest_uri
        or official["row_count"] != config.official_manifest_rows
    ):
        raise ValueError("formal inventory manifest URI/row count is not frozen")
    resolution = value["resolution"]
    if source_mode == "formal" and resolution not in {"480P", "960P"}:
        raise ValueError("formal Task 305 source resolution must be 480P or 960P")
    if source_mode == "synthetic-canary" and resolution != "SYNTHETIC":
        raise ValueError("synthetic canary resolution marker is invalid")
    raw_s3_prefix = value["raw_s3_prefix"]
    if not isinstance(raw_s3_prefix, str) or not raw_s3_prefix:
        raise ValueError("raw_s3_prefix must be non-empty")
    if source_mode == "formal" and raw_s3_prefix != config.raw_s3_prefix:
        raise ValueError("formal source inventory uses a non-canonical Raw prefix")
    if source_mode == "synthetic-canary" and not raw_s3_prefix.startswith(
        "generator://"
    ):
        raise ValueError("synthetic canary Raw prefix must use generator://")
    selection = _require_exact_keys(
        value["selection"],
        ["policy", "scene_count"],
        field="source inventory selection",
    )
    if selection["policy"] != (
        "one_scene_one_sample; maximum_planar_path_length_among_nonoverlapping_"
        "60_frame_windows; earliest_start_tie"
    ):
        raise ValueError("source inventory selection policy is not frozen")
    if not isinstance(value["scenes"], list) or not value["scenes"]:
        raise ValueError("source inventory scenes must be a non-empty list")
    if selection["scene_count"] != len(value["scenes"]):
        raise ValueError("source inventory scene_count disagrees with scenes")
    scenes = tuple(_parse_scene(row, config=config) for row in value["scenes"])
    if [scene.ordinal for scene in scenes] != list(range(len(scenes))):
        raise ValueError("source inventory ordinals must be contiguous and zero-based")
    expected_order = sorted(
        scenes, key=lambda scene: (_batch_rank(scene.batch), scene.scene_hash)
    )
    if list(scenes) != expected_order:
        raise ValueError(
            "source inventory scenes are not in canonical batch/hash order"
        )
    if len({scene.scene_hash for scene in scenes}) != len(scenes):
        raise ValueError("source inventory contains a duplicate scene hash")
    if len({scene.archive.uri for scene in scenes}) != len(scenes):
        raise ValueError("source inventory contains a duplicate archive URI")
    if source_mode == "formal":
        for scene in scenes:
            expected_path = Path(
                "archives",
                resolution,
                "images+poses",
                scene.batch,
                f"{scene.scene_hash}.zip",
            )
            if scene.archive.relative_path != expected_path:
                raise ValueError("formal scene archive path is not canonical")
            if scene.archive.uri != raw_s3_prefix + expected_path.as_posix():
                raise ValueError(
                    "formal scene archive is outside canonical Task 305 Raw"
                )
            if scene.scene_hash not in scene.content.scene_root.parts:
                raise ValueError("formal scene root does not bind its scene hash")
    inventory_sha256 = value["inventory_sha256"]
    if not isinstance(inventory_sha256, str) or not SHA256.fullmatch(inventory_sha256):
        raise ValueError("source inventory digest is invalid")
    if _inventory_digest(value) != inventory_sha256:
        raise ValueError("source inventory digest does not match its canonical content")
    return SourceInventory(
        source_mode=source_mode,
        resolution=resolution,
        raw_s3_prefix=raw_s3_prefix,
        scenes=scenes,
        inventory_sha256=inventory_sha256,
        official_manifest=official,
        schema_version="task305-source-inventory/1",
    )


def _parse_mixed_archive(value: Any, *, field: str) -> ArchiveRecord:
    row = _require_exact_keys(
        value,
        ["uri", "version_id", "bytes", "sha256", "relative_path"],
        field=field,
    )
    if not isinstance(row["uri"], str) or not row["uri"]:
        raise ValueError(f"{field}.uri must be non-empty")
    if not isinstance(row["version_id"], str) or not row["version_id"]:
        raise ValueError(f"{field}.version_id must be non-empty")
    if (
        not isinstance(row["bytes"], int)
        or isinstance(row["bytes"], bool)
        or row["bytes"] <= 0
    ):
        raise ValueError(f"{field}.bytes must be positive")
    if not isinstance(row["sha256"], str) or not SHA256.fullmatch(row["sha256"]):
        raise ValueError(f"{field}.sha256 must be lowercase SHA-256")
    return ArchiveRecord(
        uri=row["uri"],
        version_id=row["version_id"],
        bytes=row["bytes"],
        sha256=row["sha256"],
        relative_path=_safe_relative(
            row["relative_path"], field=f"{field}.relative_path"
        ),
    )


def _parse_admission_reference(
    value: Any,
    *,
    field: str,
    source_mode: str,
) -> dict[str, Any]:
    row = _require_exact_keys(value, EVIDENCE_REFERENCE_KEYS, field=field)
    path = row["record_path"]
    digest = row["record_sha256"]
    if not isinstance(digest, str) or SHA256.fullmatch(digest) is None:
        raise ValueError(f"{field}.record_sha256 must be lowercase SHA-256")
    if source_mode == "formal":
        relative = _safe_relative(path, field=f"{field}.record_path")
        if not relative.parts or relative.parts[0] not in {"core", "eval"}:
            raise ValueError(f"{field}.record_path must be under core/ or eval/")
    elif not isinstance(path, str) or not path.startswith("generator://"):
        raise ValueError(f"synthetic {field}.record_path must use generator://")
    return dict(row)


def _parse_mixed_admission(
    value: Any,
    *,
    source_mode: str,
    source_family: str,
) -> dict[str, Any]:
    row = _require_exact_keys(value, MIXED_ADMISSION_KEYS, field="candidate.admission")
    if source_mode == "formal":
        expected_admission = "source-evidence-pass"
        expected_evidence = "PASS"
    else:
        expected_admission = "local-smoke-only"
        expected_evidence = "LOCAL_SMOKE_ONLY"
    if row["status"] != expected_admission:
        raise ValueError("candidate admission status disagrees with source_mode")
    raw_receipt = _parse_admission_reference(
        row["raw_receipt"],
        field="candidate.admission.raw_receipt",
        source_mode=source_mode,
    )
    privacy = _require_exact_keys(
        row["privacy"],
        PRIVACY_EVIDENCE_KEYS,
        field="candidate.admission.privacy",
    )
    _parse_admission_reference(
        {
            "record_path": privacy["record_path"],
            "record_sha256": privacy["record_sha256"],
        },
        field="candidate.admission.privacy",
        source_mode=source_mode,
    )
    if (
        privacy["status"] != expected_evidence
        or not isinstance(privacy["frames_screened"], int)
        or isinstance(privacy["frames_screened"], bool)
        or privacy["frames_screened"] <= 0
        or not isinstance(privacy["selected_frame_content_sha256"], str)
        or SHA256.fullmatch(privacy["selected_frame_content_sha256"]) is None
    ):
        raise ValueError("candidate privacy evidence is invalid")
    attribution = _require_exact_keys(
        row["attribution"],
        ATTRIBUTION_EVIDENCE_KEYS,
        field="candidate.admission.attribution",
    )
    _parse_admission_reference(
        {
            "record_path": attribution["record_path"],
            "record_sha256": attribution["record_sha256"],
        },
        field="candidate.admission.attribution",
        source_mode=source_mode,
    )
    if (
        attribution["status"] != expected_evidence
        or not isinstance(attribution["license"], str)
        or not attribution["license"].strip()
        or not isinstance(attribution["license_url"], str)
        or not attribution["license_url"].startswith("https://")
        or not isinstance(attribution["source_url"], str)
        or not attribution["source_url"].startswith("https://")
        or not isinstance(attribution["modification_notice"], str)
        or not attribution["modification_notice"].strip()
        or not isinstance(attribution["no_endorsement_notice"], str)
        or not attribution["no_endorsement_notice"].strip()
        or not isinstance(attribution["metadata_conflict_disclosed"], bool)
    ):
        raise ValueError("candidate attribution evidence is invalid")
    if (
        source_mode == "formal"
        and source_family == SOURCE_TARTANAIR
        and (
            attribution["license"] != TARTANAIR_LICENSE
            or attribution["license_url"] != TARTANAIR_LICENSE_URL
            or attribution["source_url"] != TARTANAIR_SOURCE_URL
            or attribution["metadata_conflict_disclosed"] is not True
        )
    ):
        raise ValueError("formal TartanAir attribution identity is not frozen")
    return {
        "status": row["status"],
        "raw_receipt": raw_receipt,
        "privacy": dict(privacy),
        "attribution": dict(attribution),
    }


def _parse_mixed_candidate(
    value: Any,
    *,
    source_mode: str,
    config: PipelineConfig,
) -> SceneRecord:
    row = _require_exact_keys(value, MIXED_CANDIDATE_KEYS, field="candidate")
    ordinal = row["ordinal"]
    if not isinstance(ordinal, int) or isinstance(ordinal, bool) or ordinal < 0:
        raise ValueError("candidate.ordinal must be a non-negative integer")
    source_family = row["source_family"]
    logical_id = row["logical_id"]
    sort_key = mixed_candidate_sort_key(source_family, logical_id)
    group_id = row["group_id"]
    if not isinstance(group_id, str) or not group_id:
        raise ValueError("candidate.group_id must be non-empty")
    expected_policy = SOURCE_POLICY[source_family]
    if row["policy_status"] != expected_policy:
        raise ValueError("candidate policy_status disagrees with frozen source policy")
    expected_split = canonical_group_split(source_family, group_id)
    if row["split"] != expected_split:
        raise ValueError("candidate split disagrees with deterministic group split")
    dataset = row["dataset"]
    expected_dataset = {
        SOURCE_DL3DV: "DL3DV-10K",
        SOURCE_TARTANAIR: "TartanAir V2",
    }[source_family]
    if dataset != expected_dataset:
        raise ValueError("candidate dataset disagrees with source_family")
    revision = row["dataset_repository_revision"]
    if (
        not isinstance(revision, str)
        or re.fullmatch(r"[0-9a-f]{40,64}", revision) is None
    ):
        raise ValueError("candidate dataset revision must be a full commit digest")
    if source_family == SOURCE_DL3DV and revision != config.source_repository_revision:
        raise ValueError("mixed DL3DV candidate uses a different frozen revision")
    if (
        source_mode == "formal"
        and source_family == SOURCE_TARTANAIR
        and revision != TARTANAIR_DATA_REVISION
    ):
        raise ValueError("formal TartanAir candidate uses a different frozen revision")

    admission = _parse_mixed_admission(
        row["admission"],
        source_mode=source_mode,
        source_family=source_family,
    )
    archive = _parse_mixed_archive(row["archive"], field="candidate.archive")
    content_value = _require_exact_keys(
        row["content"], MIXED_CONTENT_KEYS, field="candidate.content"
    )
    for field in (
        "pose_sha256",
        "selected_frame_paths_sha256",
        "selected_frame_content_sha256",
    ):
        if not isinstance(content_value[field], str) or not SHA256.fullmatch(
            content_value[field]
        ):
            raise ValueError(f"candidate.content.{field} must be lowercase SHA-256")
    for field in (
        "image_width",
        "image_height",
        "source_frame_count",
        "window_start",
        "window_frame_count",
    ):
        item = content_value[field]
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise ValueError(f"candidate.content.{field} must be non-negative")
    width = content_value["image_width"]
    height = content_value["image_height"]
    if (
        width < config.minimum_frame_width
        or height < config.minimum_frame_height
        or width % 2
        or height % 2
    ):
        raise ValueError("mixed source image geometry cannot satisfy Task 305")
    if (
        source_mode == "formal"
        and source_family == SOURCE_TARTANAIR
        and (width, height) != (640, 640)
    ):
        raise ValueError("formal TartanAir V2 RGB geometry must be 640x640")
    frame_count = content_value["source_frame_count"]
    window_start = content_value["window_start"]
    window_count = content_value["window_frame_count"]
    if frame_count < config.frames_per_sample:
        raise ValueError("mixed source candidate is shorter than one sample")
    if window_count != config.frames_per_sample:
        raise ValueError("mixed source window_frame_count must be frozen at 60")
    if window_start + window_count > frame_count:
        raise ValueError("mixed source window exceeds source frames")
    if (
        admission["privacy"]["frames_screened"] != window_count
        or admission["privacy"]["selected_frame_content_sha256"]
        != content_value["selected_frame_content_sha256"]
    ):
        raise ValueError("candidate privacy evidence does not bind the selected window")
    pose_format = content_value["pose_format"]
    pose_conversion = content_value["pose_conversion"]
    camera_name = content_value["camera_name"]
    expected_pose = {
        SOURCE_DL3DV: (
            "nerfstudio-transforms-json",
            "identity-opengl-c2w-z-up/v1",
            "source-camera",
        ),
        SOURCE_TARTANAIR: (
            "tartanair-tx-ty-tz-qx-qy-qz-qw-camera-in-world-ned",
            "tartanair-ned-xyzw-to-task305-enu-opengl-c2w/v1",
            "lcam_front",
        ),
    }[source_family]
    if (pose_format, pose_conversion, camera_name) != expected_pose:
        raise ValueError("candidate pose/camera contract disagrees with source_family")
    content = SceneContent(
        scene_root=_safe_relative(
            content_value["scene_root"], field="candidate.content.scene_root"
        ),
        transforms_path=_safe_relative(
            content_value["pose_path"], field="candidate.content.pose_path"
        ),
        transforms_sha256=content_value["pose_sha256"],
        image_directory=_safe_relative(
            content_value["image_directory"],
            field="candidate.content.image_directory",
        ),
        image_width=width,
        image_height=height,
        source_frame_count=frame_count,
        window_start=window_start,
        window_frame_count=window_count,
        selected_frame_paths_sha256=content_value["selected_frame_paths_sha256"],
        selected_frame_content_sha256=content_value["selected_frame_content_sha256"],
        pose_format=pose_format,
        pose_conversion=pose_conversion,
        camera_name=camera_name,
    )
    if source_family == SOURCE_DL3DV:
        _, batch_rank, scene_hash = sort_key
        batch = f"{batch_rank}K"
        if group_id != scene_hash:
            raise ValueError("DL3DV group_id must equal the scene hash")
    else:
        environment, difficulty, trajectory, camera = logical_id.split("/")
        if group_id != environment:
            raise ValueError("TartanAir group_id must equal the environment")
        batch = difficulty
        scene_hash = hashlib.sha256(logical_id.encode("utf-8")).hexdigest()
        if content.scene_root.as_posix() != f"{environment}/{difficulty}/{trajectory}":
            raise ValueError("TartanAir scene_root must exactly bind the logical_id")
        if camera != content.camera_name:
            raise ValueError("TartanAir logical_id camera disagrees with content")
    return SceneRecord(
        ordinal=ordinal,
        batch=batch,
        scene_hash=scene_hash,
        split=row["split"],
        archive=archive,
        content=content,
        source_family=source_family,
        logical_id=logical_id,
        group_id=group_id,
        policy_status=expected_policy,
        dataset=dataset,
        dataset_repository_revision=revision,
        admission=admission,
    )


def parse_mixed_source_inventory(
    value: Any,
    *,
    allow_synthetic: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> SourceInventory:
    """Validate the v2 mixed-source ledger without filtering blocked rows."""
    _require_exact_keys(value, MIXED_INVENTORY_KEYS, field="mixed source inventory")
    if value["schema_version"] != "task305-source-inventory/2":
        raise ValueError("unsupported mixed Task 305 source inventory schema")
    source_mode = value["source_mode"]
    if source_mode not in {"formal", "synthetic-canary"}:
        raise ValueError("source_mode must be formal or synthetic-canary")
    if source_mode == "synthetic-canary" and not allow_synthetic:
        raise ValueError("synthetic mixed inventory is forbidden for formal generation")
    if value["source_order"] != list(SOURCE_ORDER):
        raise ValueError("mixed source_order is not frozen")
    policy = _require_exact_keys(
        value["source_policy"],
        [
            "schema_version",
            "record_path",
            "record_sha256",
            SOURCE_TARTANAIR,
            SOURCE_DL3DV,
        ],
        field="mixed source policy",
    )
    if (
        policy["schema_version"] != SOURCE_POLICY_SCHEMA
        or policy["record_path"] != "core/2026-08-24_source-policy.json"
        or not isinstance(policy["record_sha256"], str)
        or SHA256.fullmatch(policy["record_sha256"]) is None
        or policy[SOURCE_TARTANAIR] != SOURCE_POLICY[SOURCE_TARTANAIR]
        or policy[SOURCE_DL3DV] != SOURCE_POLICY[SOURCE_DL3DV]
    ):
        raise ValueError("mixed source policy is not the frozen fail-closed policy")
    selection = _require_exact_keys(
        value["selection"],
        [
            "policy",
            "split_schema",
            "candidate_count",
            "admission_manifest",
            "formal_cohort_ordinals",
            "cohort_record",
        ],
        field="mixed source selection",
    )
    if selection["policy"] != MIXED_SELECTION_POLICY:
        raise ValueError("mixed source selection policy is not frozen")
    if selection["split_schema"] != GROUP_SPLIT_SCHEMA:
        raise ValueError("mixed source split schema is not frozen")
    if source_mode == "formal":
        _parse_admission_reference(
            selection["admission_manifest"],
            field="mixed source selection admission_manifest",
            source_mode=source_mode,
        )
    else:
        admission_manifest = _require_exact_keys(
            selection["admission_manifest"],
            EVIDENCE_REFERENCE_KEYS,
            field="mixed source selection admission_manifest",
        )
        if (
            not isinstance(admission_manifest["record_path"], str)
            or not admission_manifest["record_path"].startswith("generator://")
            or not isinstance(admission_manifest["record_sha256"], str)
            or SHA256.fullmatch(admission_manifest["record_sha256"]) is None
        ):
            raise ValueError("synthetic admission manifest must use generator://")
    cohort_ordinals = selection["formal_cohort_ordinals"]
    if (
        not isinstance(cohort_ordinals, list)
        or any(
            not isinstance(item, int) or isinstance(item, bool) or item < 0
            for item in cohort_ordinals
        )
        or cohort_ordinals != sorted(set(cohort_ordinals))
    ):
        raise ValueError(
            "formal cohort ordinals must be sorted, unique, and non-negative"
        )
    cohort_record = _require_exact_keys(
        selection["cohort_record"],
        ["status", "record_path", "record_sha256"],
        field="mixed source selection cohort_record",
    )
    if source_mode == "formal":
        if cohort_record["status"] == "PASS":
            _parse_admission_reference(
                {
                    "record_path": cohort_record["record_path"],
                    "record_sha256": cohort_record["record_sha256"],
                },
                field="mixed source selection cohort_record",
                source_mode=source_mode,
            )
        elif cohort_record != {
            "status": "not-sealed",
            "record_path": "",
            "record_sha256": "",
        }:
            raise ValueError("formal cohort record must be PASS or exactly not-sealed")
    elif (
        cohort_record["status"] != "LOCAL_SMOKE_ONLY"
        or not isinstance(cohort_record["record_path"], str)
        or not cohort_record["record_path"].startswith("generator://")
        or not isinstance(cohort_record["record_sha256"], str)
        or SHA256.fullmatch(cohort_record["record_sha256"]) is None
    ):
        raise ValueError("synthetic cohort record must be LOCAL_SMOKE_ONLY")
    rows = value["candidates"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("mixed source candidates must be a non-empty list")
    if selection["candidate_count"] != len(rows):
        raise ValueError("mixed source candidate_count disagrees with candidates")
    if any(ordinal >= len(rows) for ordinal in cohort_ordinals):
        raise ValueError("formal cohort ordinal is outside the candidate ledger")
    candidates = tuple(
        _parse_mixed_candidate(row, source_mode=source_mode, config=config)
        for row in rows
    )
    if [candidate.ordinal for candidate in candidates] != list(range(len(candidates))):
        raise ValueError("mixed source ordinals must be contiguous and zero-based")
    expected = sorted(
        candidates,
        key=lambda candidate: mixed_candidate_sort_key(
            candidate.source_family, candidate.logical_id
        ),
    )
    if list(candidates) != expected:
        raise ValueError("mixed candidates are not in canonical global/native order")
    identities = [
        (candidate.source_family, candidate.logical_id) for candidate in candidates
    ]
    if len(set(identities)) != len(identities):
        raise ValueError("mixed source inventory contains a duplicate candidate")
    archive_bindings: dict[str, tuple[str, int, str, Path]] = {}
    digest_bindings: dict[str, tuple[str, str, int, Path]] = {}
    dl3dv_uris: set[str] = set()
    for candidate in candidates:
        archive = candidate.archive
        uri_binding = (
            archive.version_id,
            archive.bytes,
            archive.sha256,
            archive.relative_path,
        )
        if (
            archive.uri in archive_bindings
            and archive_bindings[archive.uri] != uri_binding
        ):
            raise ValueError("one archive URI has conflicting exact-object bindings")
        archive_bindings[archive.uri] = uri_binding
        digest_binding = (
            archive.uri,
            archive.version_id,
            archive.bytes,
            archive.relative_path,
        )
        if (
            archive.sha256 in digest_bindings
            and digest_bindings[archive.sha256] != digest_binding
        ):
            raise ValueError("one archive digest has conflicting source bindings")
        digest_bindings[archive.sha256] = digest_binding
        if candidate.source_family == SOURCE_DL3DV:
            if archive.uri in dl3dv_uris:
                raise ValueError("mixed DL3DV candidates cannot share an archive URI")
            dl3dv_uris.add(archive.uri)
        if source_mode == "formal":
            expected_prefix = Path("archives", candidate.source_family)
            if archive.relative_path.suffix.lower() != ".zip" or (
                archive.relative_path.parts[:2] != expected_prefix.parts
            ):
                raise ValueError(
                    "formal mixed archive path must be archives/<source_family>/*.zip"
                )
            if archive.uri != config.raw_s3_prefix + archive.relative_path.as_posix():
                raise ValueError(
                    "formal mixed archive is outside canonical Task 305 Raw"
                )
    inventory_sha256 = value["inventory_sha256"]
    if not isinstance(inventory_sha256, str) or not SHA256.fullmatch(inventory_sha256):
        raise ValueError("mixed source inventory digest is invalid")
    if _inventory_digest(value) != inventory_sha256:
        raise ValueError("mixed source inventory digest does not match its content")
    return SourceInventory(
        source_mode=source_mode,
        resolution="MIXED",
        raw_s3_prefix="mixed://task305/",
        scenes=candidates,
        inventory_sha256=inventory_sha256,
        official_manifest={},
        schema_version="task305-source-inventory/2",
        source_policy=dict(policy),
        selection=dict(selection),
    )


def verify_tartanair_candidate_admission(
    candidate: SceneRecord,
    *,
    task_root: str | Path,
    raw_root: str | Path,
) -> dict[str, Any]:
    """Verify every source-side PASS record before formal generation."""
    if candidate.source_family != SOURCE_TARTANAIR:
        raise ValueError("formal candidate evidence verifier supports TartanAir only")
    admission = candidate.admission
    if admission.get("status") != "source-evidence-pass":
        raise ValueError(
            "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] candidate is not source-evidence-pass"
        )
    _, raw_value = _record_file(
        task_root,
        admission.get("raw_receipt"),
        field="candidate.admission.raw_receipt",
    )
    raw = parse_tartanair_raw_receipt(raw_value)
    manifest_relative = Path(raw["official_manifest"]["raw_relative_path"])
    raw_root_path = Path(raw_root).resolve()
    manifest_path = raw_root_path / manifest_relative
    if raw_root_path not in manifest_path.resolve().parents:
        raise ValueError(
            "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] manifest escapes canonical Raw"
        )
    verify_tartanair_manifest_file(manifest_path, raw)
    archive = raw["archive"]
    if (
        raw["dataset_revision"] != candidate.dataset_repository_revision
        or archive["uri"] != candidate.archive.uri
        or archive["version_id"] != candidate.archive.version_id
        or archive["bytes"] != candidate.archive.bytes
        or archive["sha256"] != candidate.archive.sha256
        or archive["relative_path"] != candidate.archive.relative_path.as_posix()
    ):
        raise ValueError(
            "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] Raw receipt does not bind candidate"
        )
    privacy_summary = admission.get("privacy")
    _, privacy_value = _record_file(
        task_root,
        {
            "record_path": privacy_summary.get("record_path"),
            "record_sha256": privacy_summary.get("record_sha256"),
        },
        field="candidate.admission.privacy",
    )
    privacy_schema = privacy_value.get("schema_version")
    if privacy_schema == "task305-tartanair-privacy/1":
        privacy = _require_exact_keys(
            privacy_value,
            TARTANAIR_PRIVACY_RECORD_KEYS,
            field="TartanAir privacy record",
        )
    elif privacy_schema == "task305-tartanair-privacy/3":
        from .publication_evidence import verify_candidate_publication
        privacy = _require_exact_keys(
            privacy_value,
            [("engineering_audit" if key == "human_review" else key)
             for key in TARTANAIR_PRIVACY_RECORD_V2_KEYS],
            field="TartanAir engineering publication disposition",
        )
        verify_candidate_publication(
            privacy, candidate, task_root=task_root,
            load_record=load_task_evidence_record,
        )
    elif privacy_schema == "task305-tartanair-privacy/2":
        privacy = _require_exact_keys(
            privacy_value,
            TARTANAIR_PRIVACY_RECORD_V2_KEYS,
            field="TartanAir privacy record",
        )
        box_count = privacy["technical_candidate_box_count"]
        population_sha256 = privacy["population_sha256"]
        if (
            not isinstance(box_count, int)
            or isinstance(box_count, bool)
            or box_count < 0
            or not isinstance(population_sha256, str)
            or SHA256.fullmatch(population_sha256) is None
            or privacy["archive_version_id"] != candidate.archive.version_id
        ):
            raise ValueError(
                "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] privacy v2 binding is invalid"
            )
        human_reference = privacy["human_review"]
        if box_count == 0:
            if human_reference is not None:
                raise ValueError(
                    "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] zero-candidate privacy "
                    "record cannot claim human review"
                )
        else:
            _, human_value = _record_file(
                task_root,
                human_reference,
                field="TartanAir privacy human review",
            )
            human = _require_exact_keys(
                human_value,
                [
                    "schema_version",
                    "task_id",
                    "population_sha256",
                    "reviewed_candidate_count",
                    "reviewed_candidate_frame_count",
                    "review_set_sha256",
                    "review_bundle",
                    "reviewer",
                    "reviewed_at_utc",
                    "candidates",
                    "status",
                ],
                field="TartanAir privacy human review",
            )
            bundle = _require_exact_keys(
                human["review_bundle"],
                ["public_url", "manifest_sha256"],
                field="TartanAir privacy human review bundle",
            )
            human_rows = human["candidates"]
            if not isinstance(human_rows, list):
                raise ValueError(
                    "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] human review rows are invalid"
                )
            matches = [
                row
                for row in human_rows
                if isinstance(row, dict)
                and row.get("logical_id") == candidate.logical_id
            ]
            if len(matches) != 1:
                raise ValueError(
                    "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] human review candidate "
                    "coverage disagrees"
                )
            reviewed = _require_exact_keys(
                matches[0],
                [
                    "logical_id",
                    "archive_official_path",
                    "archive_version_id",
                    "archive_sha256",
                    "selected_frame_content_sha256",
                    "face_candidate_box_count",
                    "plate_candidate_box_count",
                    "face_candidate_frame_paths",
                    "plate_candidate_frame_paths",
                    "disposition",
                    "notes",
                ],
                field="TartanAir privacy human review candidate",
            )
            face_count = reviewed["face_candidate_box_count"]
            plate_count = reviewed["plate_candidate_box_count"]
            if (
                human["schema_version"]
                != "task305-tartanair-privacy-human-review/1"
                or human["task_id"] != "Task_305"
                or human["population_sha256"] != population_sha256
                or human["status"] != "PASS"
                or human["reviewed_candidate_count"] != len(human_rows)
                or not isinstance(human["reviewed_candidate_frame_count"], int)
                or human["reviewed_candidate_frame_count"] <= 0
                or not isinstance(human["review_set_sha256"], str)
                or SHA256.fullmatch(human["review_set_sha256"]) is None
                or not isinstance(bundle["public_url"], str)
                or not bundle["public_url"].startswith("https://")
                or not isinstance(bundle["manifest_sha256"], str)
                or SHA256.fullmatch(bundle["manifest_sha256"]) is None
                or not isinstance(human["reviewer"], str)
                or not human["reviewer"].strip()
                or not isinstance(human["reviewed_at_utc"], str)
                or not human["reviewed_at_utc"].endswith("Z")
                or reviewed["archive_official_path"] != archive["official_path"]
                or reviewed["archive_version_id"] != candidate.archive.version_id
                or reviewed["archive_sha256"] != candidate.archive.sha256
                or reviewed["selected_frame_content_sha256"]
                != candidate.content.selected_frame_content_sha256
                or not isinstance(face_count, int)
                or isinstance(face_count, bool)
                or face_count < 0
                or not isinstance(plate_count, int)
                or isinstance(plate_count, bool)
                or plate_count < 0
                or face_count + plate_count != box_count
                or not isinstance(reviewed["face_candidate_frame_paths"], list)
                or not isinstance(reviewed["plate_candidate_frame_paths"], list)
                or reviewed["disposition"]
                != "PASS-no-identifiable-real-person-or-license-plate"
                or not isinstance(reviewed["notes"], str)
                or not reviewed["notes"].strip()
            ):
                raise ValueError(
                    "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] human review PASS "
                    "does not bind candidate"
                )
    else:
        raise ValueError(
            "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] unsupported privacy schema"
        )
    if (
        privacy["task_id"] != "Task_305"
        or privacy["source_family"] != SOURCE_TARTANAIR
        or privacy["logical_id"] != candidate.logical_id
        or privacy["archive_sha256"] != candidate.archive.sha256
        or privacy["selected_frame_paths_sha256"]
        != candidate.content.selected_frame_paths_sha256
        or privacy["selected_frame_content_sha256"]
        != candidate.content.selected_frame_content_sha256
        or privacy["frames_screened"] != candidate.content.window_frame_count
        or privacy["status"] != "PASS"
        or privacy_summary.get("status") != "PASS"
        or privacy_summary.get("frames_screened") != privacy["frames_screened"]
        or privacy_summary.get("selected_frame_content_sha256")
        != privacy["selected_frame_content_sha256"]
    ):
        raise ValueError(
            "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] privacy PASS does not bind candidate"
        )
    attribution_summary = admission.get("attribution")
    _, attribution_value = _record_file(
        task_root,
        {
            "record_path": attribution_summary.get("record_path"),
            "record_sha256": attribution_summary.get("record_sha256"),
        },
        field="candidate.admission.attribution",
    )
    attribution = _require_exact_keys(
        attribution_value,
        TARTANAIR_ATTRIBUTION_RECORD_KEYS,
        field="TartanAir attribution record",
    )
    if (
        attribution["schema_version"] != "task305-tartanair-attribution/1"
        or attribution["task_id"] != "Task_305"
        or attribution["source_family"] != SOURCE_TARTANAIR
        or attribution["logical_id"] != candidate.logical_id
        or attribution["archive_sha256"] != candidate.archive.sha256
        or attribution["source_url"] != TARTANAIR_SOURCE_URL
        or attribution["license"] != TARTANAIR_LICENSE
        or attribution["license_url"] != TARTANAIR_LICENSE_URL
        or not isinstance(attribution["modification_notice"], str)
        or not attribution["modification_notice"].strip()
        or not isinstance(attribution["no_endorsement_notice"], str)
        or not attribution["no_endorsement_notice"].strip()
        or attribution["metadata_conflict_disclosed"] is not True
        or attribution["status"] != "PASS"
    ):
        raise ValueError(
            "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] attribution PASS is invalid"
        )
    for field in (
        "status",
        "source_url",
        "license",
        "license_url",
        "modification_notice",
        "no_endorsement_notice",
        "metadata_conflict_disclosed",
    ):
        if attribution_summary.get(field) != attribution[field]:
            raise ValueError(
                "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] attribution summary drifted"
            )
    return {
        "raw_receipt": dict(admission["raw_receipt"]),
        "official_manifest": dict(raw["official_manifest"]),
        "privacy": dict(privacy_summary),
        "attribution": dict(attribution_summary),
    }


def load_source_inventory(
    path: str | Path,
    *,
    allow_synthetic: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> SourceInventory:
    inventory_path = Path(path)
    value = json.loads(inventory_path.read_text(encoding="utf-8"))
    if isinstance(value, dict) and value.get("schema_version") == (
        "task305-source-inventory/2"
    ):
        return parse_mixed_source_inventory(
            value,
            allow_synthetic=allow_synthetic,
            config=config,
        )
    return parse_source_inventory(
        value,
        allow_synthetic=allow_synthetic,
        config=config,
    )


def seal_inventory(value: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with its canonical inventory digest filled in."""
    if set(value) != set(INVENTORY_KEYS):
        raise ValueError("inventory draft does not contain the expected top-level keys")
    ordered = {key: value[key] for key in INVENTORY_KEYS}
    ordered["inventory_sha256"] = _inventory_digest(ordered)
    return ordered


def seal_mixed_inventory(value: dict[str, Any]) -> dict[str, Any]:
    """Return an exact-order v2 ledger with its canonical digest filled in."""
    if set(value) != set(MIXED_INVENTORY_KEYS):
        raise ValueError("mixed inventory draft has unexpected top-level keys")
    ordered = {key: value[key] for key in MIXED_INVENTORY_KEYS}
    ordered["inventory_sha256"] = _inventory_digest(ordered)
    return ordered


def _split_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def _stream_sha256(handle: BinaryIO, destination: BinaryIO) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        destination.write(chunk)
        digest.update(chunk)
        total += len(chunk)
    return total, digest.hexdigest()


class SceneArchiveResolver:
    def __init__(
        self,
        raw_root: str | Path,
        cache_root: str | Path,
        *,
        config: PipelineConfig = DEFAULT_CONFIG,
        s3_client: Any | None = None,
    ) -> None:
        self.raw_root = Path(raw_root).resolve()
        self.cache_root = Path(cache_root).resolve()
        self.config = config
        self._s3_client = s3_client
        self.raw_root.mkdir(parents=True, exist_ok=True)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def _verify_archive(self, path: Path, record: ArchiveRecord) -> None:
        if not path.is_file():
            raise ValueError(f"source archive is not a regular file: {path}")
        if path.stat().st_size != record.bytes:
            raise ValueError(f"source archive byte count mismatch: {path.name}")
        if sha256_file(path) != record.sha256:
            raise ValueError(f"source archive SHA-256 mismatch: {path.name}")

    def _client(self) -> Any:
        if self._s3_client is None:
            import boto3

            self._s3_client = boto3.client("s3")
        return self._s3_client

    def _tartanair_marker_value(self, scene: SceneRecord) -> dict[str, Any]:
        return {
            "archive_uri": scene.archive.uri,
            "archive_version_id": scene.archive.version_id,
            "archive_bytes": scene.archive.bytes,
            "archive_sha256": scene.archive.sha256,
            "logical_id": scene.logical_id,
            "pose_sha256": scene.content.transforms_sha256,
            "window_start": scene.content.window_start,
            "window_frame_count": scene.content.window_frame_count,
            "selected_frame_paths_sha256": (
                scene.content.selected_frame_paths_sha256
            ),
            "selected_frame_content_sha256": (
                scene.content.selected_frame_content_sha256
            ),
        }

    def _tartanair_cache_destination(self, scene: SceneRecord) -> Path:
        key = hashlib.sha256(
            canonical_json(self._tartanair_marker_value(scene)).encode("utf-8")
        ).hexdigest()
        return self.cache_root / "tartanair-selected" / key

    def _tartanair_selected_relative_paths(
        self, scene: SceneRecord
    ) -> tuple[str, ...]:
        start = scene.content.window_start
        stop = start + scene.content.window_frame_count
        return tuple(
            f"image_lcam_front/{index:06d}_lcam_front.png"
            for index in range(start, stop)
        )

    def _verify_tartanair_selected_cache(
        self, destination: Path, scene: SceneRecord
    ) -> None:
        marker = destination / ".task305-extraction.json"
        marker_payload = canonical_json(self._tartanair_marker_value(scene)) + "\n"
        if (
            destination.is_symlink()
            or not destination.is_dir()
            or not marker.is_file()
            or marker.is_symlink()
            or marker.read_text(encoding="utf-8") != marker_payload
        ):
            raise ValueError("TartanAir selected cache marker has drifted")
        expected_root_entries = {
            ".task305-extraction.json",
            scene.content.transforms_path.as_posix(),
            scene.content.image_directory.as_posix(),
        }
        if {path.name for path in destination.iterdir()} != expected_root_entries:
            raise ValueError(
                "TartanAir selected cache root census has drifted"
            )
        pose = destination / scene.content.transforms_path
        if (
            pose.is_symlink()
            or not pose.is_file()
            or sha256_file(pose) != scene.content.transforms_sha256
        ):
            raise ValueError("TartanAir selected cache pose has drifted")
        image_root = destination / scene.content.image_directory
        if image_root.is_symlink() or not image_root.is_dir():
            raise ValueError("TartanAir selected cache image directory is invalid")
        image_entries = list(image_root.iterdir())
        relative_paths = self._tartanair_selected_relative_paths(scene)
        paths = tuple(destination / path for path in relative_paths)
        observed = sorted(path.name for path in image_entries)
        expected = sorted(path.name for path in paths)
        if (
            observed != expected
            or any(path.is_symlink() or not path.is_file() for path in image_entries)
        ):
            raise ValueError("TartanAir selected cache file census has drifted")
        if (
            selected_frame_content_digest(relative_paths, paths)
            != scene.content.selected_frame_content_sha256
        ):
            raise ValueError("TartanAir selected cache content has drifted")

    @staticmethod
    def _extract_zip_member(
        bundle: zipfile.ZipFile,
        member: zipfile.ZipInfo,
        destination: Path,
    ) -> None:
        mode = member.external_attr >> 16
        if (
            member.is_dir()
            or member.flag_bits & 0x1
            or stat.S_ISLNK(mode)
            or member.file_size <= 0
            or member.file_size > 64 * 1024 * 1024
        ):
            raise ValueError("TartanAir selected ZIP member is unsafe")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with bundle.open(member, "r") as source, destination.open("xb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)

    def _extract_tartanair_selected(
        self, destination: Path, scene: SceneRecord
    ) -> None:
        bucket, key = _split_s3_uri(scene.archive.uri)
        client = self._client()
        head = client.head_object(
            Bucket=bucket,
            Key=key,
            VersionId=scene.archive.version_id,
        )
        metadata_sha256 = head.get("Metadata", {}).get("sha256")
        if (
            head.get("VersionId") != scene.archive.version_id
            or head.get("ContentLength") != scene.archive.bytes
            or head.get("ServerSideEncryption") != "AES256"
            or head.get("ContentType") != "application/zip"
            or metadata_sha256 not in {None, scene.archive.sha256}
        ):
            raise ValueError("TartanAir exact-version Raw head has drifted")
        identity = probe_s3_object(
            client,
            bucket=bucket,
            key=key,
            version_id=scene.archive.version_id,
            expected_size=scene.archive.bytes,
        )
        reader = S3RangeReader(client, identity)
        try:
            with zipfile.ZipFile(reader, "r") as bundle:
                prefix = scene.content.scene_root.as_posix()
                pose_name = f"{prefix}/{scene.content.transforms_path.as_posix()}"
                image_prefix = (
                    f"{prefix}/{scene.content.image_directory.as_posix()}/"
                )
                by_name: dict[str, zipfile.ZipInfo] = {}
                image_indices: list[int] = []
                pattern = re.compile(
                    rf"^{re.escape(image_prefix)}([0-9]{{6}})_lcam_front\.png$"
                )
                for member in bundle.infolist():
                    name = member.filename.rstrip("/")
                    if name == pose_name or name.startswith(image_prefix):
                        if name in by_name:
                            raise ValueError(
                                "TartanAir ZIP repeats a selected-scene member"
                            )
                        by_name[name] = member
                    match = pattern.fullmatch(name)
                    if match is not None:
                        image_indices.append(int(match[1]))
                if pose_name not in by_name:
                    raise ValueError("TartanAir ZIP is missing the frozen pose")
                if sorted(image_indices) != list(
                    range(scene.content.source_frame_count)
                ):
                    raise ValueError(
                        "TartanAir ZIP frame census disagrees with inventory"
                    )
                self._extract_zip_member(
                    bundle,
                    by_name[pose_name],
                    destination / scene.content.transforms_path,
                )
                for relative in self._tartanair_selected_relative_paths(scene):
                    name = f"{prefix}/{relative}"
                    member = by_name.get(name)
                    if member is None:
                        raise ValueError(
                            "TartanAir ZIP is missing a frozen selected frame"
                        )
                    self._extract_zip_member(bundle, member, destination / relative)
        finally:
            reader.close()

    def resolve_tartanair_selected(self, scene: SceneRecord) -> Path:
        if scene.source_family != SOURCE_TARTANAIR:
            raise ValueError("selected TartanAir resolver received another source")
        destination = self._tartanair_cache_destination(scene)
        if destination.exists() or destination.is_symlink():
            self._verify_tartanair_selected_cache(destination, scene)
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
        )
        try:
            self._extract_tartanair_selected(temporary, scene)
            marker = temporary / ".task305-extraction.json"
            marker.write_text(
                canonical_json(self._tartanair_marker_value(scene)) + "\n",
                encoding="utf-8",
            )
            self._verify_tartanair_selected_cache(temporary, scene)
            if destination.exists():
                raise FileExistsError("TartanAir selected cache appeared during extract")
            os.replace(temporary, destination)
        except BaseException:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise
        return destination

    def _download_archive(self, destination: Path, record: ArchiveRecord) -> None:
        bucket, key = _split_s3_uri(record.uri)
        response = self._client().get_object(
            Bucket=bucket,
            Key=key,
            VersionId=record.version_id,
        )
        body = response["Body"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            if response.get("VersionId") != record.version_id:
                raise ValueError(
                    "S3 response VersionId disagrees with source inventory"
                )
            if int(response.get("ContentLength", -1)) != record.bytes:
                raise ValueError(
                    "S3 response byte count disagrees with source inventory"
                )
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{destination.name}.",
                suffix=".partial",
                dir=destination.parent,
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                total, digest = _stream_sha256(body, handle)
            if total != record.bytes or digest != record.sha256:
                raise ValueError(
                    "downloaded exact-version Raw archive failed verification"
                )
            if destination.exists():
                self._verify_archive(destination, record)
                temporary.unlink()
                return
            os.replace(temporary, destination)
        except BaseException:
            if temporary is not None and temporary.exists():
                temporary.unlink()
            raise
        finally:
            body.close()

    def resolve_archive(self, record: ArchiveRecord) -> Path:
        path = (self.raw_root / record.relative_path).resolve()
        if self.raw_root not in path.parents:
            raise ValueError("archive relative path escapes raw_root")
        if not path.exists():
            if not record.uri.startswith("s3://"):
                raise FileNotFoundError(f"local canary archive is missing: {path}")
            self._download_archive(path, record)
        self._verify_archive(path, record)
        return path

    def _validated_zip_members(
        self,
        bundle: zipfile.ZipFile,
    ) -> list[tuple[zipfile.ZipInfo, PurePosixPath, str]]:
        seen: set[str] = set()
        total = 0
        validated: list[tuple[zipfile.ZipInfo, PurePosixPath, str]] = []
        members = bundle.infolist()
        if len(members) > self.config.maximum_zip_entries:
            raise ValueError("source ZIP has too many entries")
        for member in members:
            if member.flag_bits & 0x1:
                raise ValueError("encrypted source ZIP entries are unsupported")
            if "\\" in member.filename:
                raise ValueError("source ZIP contains a non-POSIX path separator")
            pure = PurePosixPath(member.filename)
            if pure.is_absolute() or ".." in pure.parts or "." in pure.parts:
                raise ValueError("source ZIP contains path traversal")
            normalized = pure.as_posix().rstrip("/")
            if not normalized:
                continue
            if normalized == ".task305-extraction.json":
                raise ValueError("source ZIP collides with the extraction marker")
            if normalized in seen:
                raise ValueError("source ZIP contains a duplicate normalized path")
            seen.add(normalized)
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError("source ZIP symlinks are forbidden")
            total += member.file_size
            if total > self.config.maximum_uncompressed_scene_bytes:
                raise ValueError("source ZIP exceeds the uncompressed scene limit")
            validated.append((member, pure, normalized))
        return validated

    def _safe_extract(self, archive: Path, destination: Path) -> None:
        with zipfile.ZipFile(archive, "r") as bundle:
            members = self._validated_zip_members(bundle)
            for member, pure, _ in members:
                target = destination.joinpath(*pure.parts)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member, "r") as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)

    def _verify_extracted_cache(self, archive: Path, destination: Path) -> None:
        """Compare every cached byte with the hash-bound ZIP on every reuse."""
        observed_files: set[str] = set()
        observed_directories: set[str] = set()
        for current, directory_names, file_names in os.walk(
            destination,
            topdown=True,
            followlinks=False,
        ):
            current_path = Path(current)
            for name in directory_names:
                path = current_path / name
                mode = path.lstat().st_mode
                if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
                    raise ValueError("scene cache contains an unsafe directory entry")
                observed_directories.add(path.relative_to(destination).as_posix())
            for name in file_names:
                path = current_path / name
                if path == destination / ".task305-extraction.json":
                    continue
                mode = path.lstat().st_mode
                if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
                    raise ValueError("scene cache contains an unsafe file entry")
                observed_files.add(path.relative_to(destination).as_posix())

        with zipfile.ZipFile(archive, "r") as bundle:
            members = self._validated_zip_members(bundle)
            expected_files: set[str] = set()
            expected_directories: set[str] = set()
            for member, pure, normalized in members:
                parents = list(pure.parents)
                for parent in parents:
                    if parent != PurePosixPath("."):
                        expected_directories.add(parent.as_posix())
                if member.is_dir():
                    expected_directories.add(normalized)
                    continue
                expected_files.add(normalized)
                extracted = destination.joinpath(*pure.parts)
                if extracted.stat().st_size != member.file_size:
                    raise ValueError("scene cache file size differs from source ZIP")
                source_digest = hashlib.sha256()
                with bundle.open(member, "r") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        source_digest.update(chunk)
                if sha256_file(extracted) != source_digest.hexdigest():
                    raise ValueError("scene cache content differs from source ZIP")
        if observed_files != expected_files:
            raise ValueError("scene cache file census differs from source ZIP")
        if observed_directories != expected_directories:
            raise ValueError("scene cache directory census differs from source ZIP")

    def resolve_scene_root(self, scene: SceneRecord) -> Path:
        if (
            scene.source_family == SOURCE_TARTANAIR
            and scene.content.selected_frame_content_sha256 != "0" * 64
        ):
            return self.resolve_tartanair_selected(scene)
        archive = self.resolve_archive(scene.archive)
        destination = self.cache_root / scene.archive.sha256
        marker_value = {
            "archive_sha256": scene.archive.sha256,
            "archive_bytes": scene.archive.bytes,
        }
        marker_payload = canonical_json(marker_value) + "\n"
        marker = destination / ".task305-extraction.json"
        if destination.exists():
            if destination.is_symlink():
                raise ValueError("scene cache destination must not be a symlink")
            if (
                not marker.is_file()
                or marker.read_text(encoding="utf-8") != marker_payload
            ):
                raise ValueError(
                    "existing scene cache is partial or belongs to another archive"
                )
            self._verify_extracted_cache(archive, destination)
        else:
            temporary = Path(
                tempfile.mkdtemp(
                    prefix=f".{scene.archive.sha256}.", dir=self.cache_root
                )
            )
            try:
                self._safe_extract(archive, temporary)
                marker_path = temporary / ".task305-extraction.json"
                marker_path.write_text(marker_payload, encoding="utf-8")
                self._verify_extracted_cache(archive, temporary)
                if destination.exists():
                    raise FileExistsError("scene cache appeared during extraction")
                os.replace(temporary, destination)
            except BaseException:
                if temporary.exists():
                    shutil.rmtree(temporary)
                raise
        scene_root = (destination / scene.content.scene_root).resolve()
        if destination.resolve() not in scene_root.parents:
            raise ValueError("scene_root escapes the extracted archive")
        if not scene_root.is_dir():
            raise ValueError("frozen scene_root is absent from the source archive")
        return scene_root


@dataclass(frozen=True)
class LoadedScene:
    record: SceneRecord
    scene_root: Path
    transforms_path: Path
    frame_paths: tuple[Path, ...]
    frame_relative_paths: tuple[str, ...]
    matrices: tuple[np.ndarray, ...]
    selected_frame_paths_override: tuple[Path, ...] = ()
    selected_relative_paths_override: tuple[str, ...] = ()

    @property
    def selected_frame_paths(self) -> tuple[Path, ...]:
        if self.selected_frame_paths_override:
            return self.selected_frame_paths_override
        start = self.record.content.window_start
        stop = start + self.record.content.window_frame_count
        return self.frame_paths[start:stop]

    @property
    def selected_matrices(self) -> tuple[np.ndarray, ...]:
        start = self.record.content.window_start
        stop = start + self.record.content.window_frame_count
        return self.matrices[start:stop]

    @property
    def selected_relative_paths(self) -> tuple[str, ...]:
        if self.selected_relative_paths_override:
            return self.selected_relative_paths_override
        start = self.record.content.window_start
        stop = start + self.record.content.window_frame_count
        return self.frame_relative_paths[start:stop]


def _candidate_with_extensions(path: Path) -> list[Path]:
    if path.suffix:
        return [path]
    return [path.with_suffix(suffix) for suffix in (".png", ".jpg", ".jpeg", ".JPG")]


def _resolve_frame_path(
    scene_root: Path,
    declared_path: str,
    image_directory: Path,
) -> Path:
    normalized = declared_path.removeprefix("./")
    declared = _safe_relative(normalized, field="frame.file_path")
    basename = Path(declared.name)
    preferred = scene_root / image_directory / basename
    preferred_matches = [
        path for path in _candidate_with_extensions(preferred) if path.is_file()
    ]
    if len(preferred_matches) > 1:
        raise ValueError(f"ambiguous image extension for {declared_path}")
    if preferred_matches:
        return preferred_matches[0].resolve()
    direct = scene_root / declared
    direct_matches = [
        path for path in _candidate_with_extensions(direct) if path.is_file()
    ]
    if len(direct_matches) > 1:
        raise ValueError(f"ambiguous declared image extension for {declared_path}")
    if direct_matches:
        return direct_matches[0].resolve()
    raise FileNotFoundError(
        f"frame referenced by transforms.json is absent: {declared_path}"
    )


def load_scene(
    record: SceneRecord,
    resolver: SceneArchiveResolver,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> LoadedScene:
    scene_root = resolver.resolve_scene_root(record)
    transforms_path = (scene_root / record.content.transforms_path).resolve()
    if scene_root not in transforms_path.parents or not transforms_path.is_file():
        raise ValueError("frozen transforms_path is absent or escapes scene_root")
    if sha256_file(transforms_path) != record.content.transforms_sha256:
        raise ValueError("transforms.json SHA-256 disagrees with source inventory")
    transforms = json.loads(transforms_path.read_text(encoding="utf-8"))
    frames = transforms.get("frames") if isinstance(transforms, dict) else None
    if not isinstance(frames, list) or not frames:
        raise ValueError("transforms.json must contain a non-empty frames list")
    if len(frames) != record.content.source_frame_count:
        raise ValueError("transforms.json frame count disagrees with source inventory")
    frame_paths: list[Path] = []
    relative_paths: list[str] = []
    matrices: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise TypeError(f"transforms frame {index} is not an object")
        declared_path = frame.get("file_path")
        if not isinstance(declared_path, str) or not declared_path:
            raise ValueError(f"transforms frame {index} has no file_path")
        path = _resolve_frame_path(
            scene_root, declared_path, record.content.image_directory
        )
        if scene_root not in path.parents:
            raise ValueError("resolved source image escapes scene_root")
        matrix_value = frame.get("transform_matrix")
        matrix = validate_camera_to_world(np.asarray(matrix_value), config=config)
        frame_paths.append(path)
        relative_paths.append(path.relative_to(scene_root).as_posix())
        matrices.append(matrix)
    if len(set(frame_paths)) != len(frame_paths):
        raise ValueError("transforms.json resolves two frames to the same source image")
    selected_start = select_best_window_start(matrices, config=config)
    if selected_start != record.content.window_start:
        raise ValueError(
            "frozen window_start disagrees with deterministic pose selection"
        )
    stop = selected_start + config.frames_per_sample
    paths_digest = hashlib.sha256(
        canonical_json(relative_paths[selected_start:stop]).encode("utf-8")
    ).hexdigest()
    if paths_digest != record.content.selected_frame_paths_sha256:
        raise ValueError("selected frame-path digest disagrees with source inventory")
    content_digest = selected_frame_content_digest(
        relative_paths[selected_start:stop],
        frame_paths[selected_start:stop],
    )
    if content_digest != record.content.selected_frame_content_sha256:
        raise ValueError(
            "selected frame-content digest disagrees with source inventory"
        )
    return LoadedScene(
        record=record,
        scene_root=scene_root,
        transforms_path=transforms_path,
        frame_paths=tuple(frame_paths),
        frame_relative_paths=tuple(relative_paths),
        matrices=tuple(matrices),
    )


def load_candidate(
    record: SceneRecord,
    resolver: SceneArchiveResolver,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> LoadedScene:
    """Dispatch a frozen candidate to its source-specific pose adapter."""
    if record.source_family == SOURCE_DL3DV:
        return load_scene(record, resolver, config=config)
    if record.source_family == SOURCE_TARTANAIR:
        from .tartanair import load_tartanair_scene

        return load_tartanair_scene(record, resolver, config=config)
    raise ValueError(f"unsupported Task 305 source family: {record.source_family}")

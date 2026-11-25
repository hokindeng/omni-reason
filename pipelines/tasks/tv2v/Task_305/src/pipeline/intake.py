"""Fail-closed local census for already-staged DL3DV scene archives."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from PIL import Image

from .config import DEFAULT_CONFIG, PipelineConfig
from .source import (
    canonical_json,
    parse_source_inventory,
    seal_inventory,
    sha256_file,
)
from .trajectory import select_best_window_start, validate_camera_to_world

SCENE_HASH = re.compile(r"^[0-9a-f]{64}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
BATCH = re.compile(r"^(?:[1-9]|10|11)K$")
SPLIT = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
OFFICIAL_MANIFEST_HEADER = ["hash", "sensibility label", "batch", "duration"]
ADMISSION_KEYS = [
    "schema_version",
    "dataset",
    "dataset_repository_revision",
    "resolution",
    "raw_s3_prefix",
    "admissions",
]
ADMISSION_ROW_KEYS = ["batch", "scene_hash", "split", "archive"]
ARCHIVE_KEYS = ["uri", "version_id", "bytes", "sha256", "relative_path"]
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".JPG")
RESOLUTION_DOWNSCALE_FACTORS = {"480P": 8, "960P": 4}
SELECTION_POLICY = (
    "one_scene_one_sample; maximum_planar_path_length_among_nonoverlapping_"
    "60_frame_windows; earliest_start_tie"
)
MAXIMUM_TRANSFORMS_BYTES = 100_000_000


@dataclass(frozen=True)
class Admission:
    batch: str
    scene_hash: str
    split: str
    uri: str
    version_id: str
    bytes: int
    sha256: str
    relative_path: PurePosixPath


def _require_exact_keys(value: Any, keys: list[str], *, field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"{field} must use exact ordered keys: {', '.join(keys)}")
    return value


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"JSON contains a duplicate object key: {key}")
        value[key] = item
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"JSON contains a non-finite number: {value}")


def _load_strict_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )


def _safe_posix_path(value: Any, *, field: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError(f"{field} must be a non-empty POSIX relative path")
    if value.startswith("/") or value.endswith("/"):
        raise ValueError(f"{field} must name a relative file path")
    components = value.split("/")
    if any(component in {"", ".", ".."} for component in components):
        raise ValueError(f"{field} contains empty or dot traversal components")
    return PurePosixPath(*components)


def _batch_rank(value: str) -> int:
    if not isinstance(value, str) or not BATCH.fullmatch(value):
        raise ValueError(f"invalid DL3DV batch: {value}")
    return int(value[:-1])


def _parse_admission(value: Any, *, resolution: str, raw_prefix: str) -> Admission:
    row = _require_exact_keys(value, ADMISSION_ROW_KEYS, field="admission")
    batch = row["batch"]
    _batch_rank(batch)
    scene_hash = row["scene_hash"]
    if not isinstance(scene_hash, str) or not SCENE_HASH.fullmatch(scene_hash):
        raise ValueError("admission.scene_hash must be lowercase SHA-256 text")
    split = row["split"]
    if not isinstance(split, str) or not SPLIT.fullmatch(split):
        raise ValueError("admission.split must be a stable lowercase identifier")
    archive = _require_exact_keys(
        row["archive"], ARCHIVE_KEYS, field="admission.archive"
    )
    uri = archive["uri"]
    version_id = archive["version_id"]
    byte_count = archive["bytes"]
    digest = archive["sha256"]
    if not isinstance(uri, str) or not uri:
        raise ValueError("admission.archive.uri must be non-empty")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError("admission.archive.version_id must be non-empty")
    if (
        not isinstance(byte_count, int)
        or isinstance(byte_count, bool)
        or byte_count <= 0
    ):
        raise ValueError("admission.archive.bytes must be a positive integer")
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError("admission.archive.sha256 must be lowercase SHA-256")
    relative_path = _safe_posix_path(
        archive["relative_path"], field="admission.archive.relative_path"
    )
    expected_path = PurePosixPath(
        "archives", resolution, "images+poses", batch, f"{scene_hash}.zip"
    )
    if relative_path != expected_path:
        raise ValueError(f"admission archive path must be {expected_path.as_posix()}")
    if uri != raw_prefix + expected_path.as_posix():
        raise ValueError("admission archive URI does not match canonical Task 305 Raw")
    return Admission(
        batch=batch,
        scene_hash=scene_hash,
        split=split,
        uri=uri,
        version_id=version_id,
        bytes=byte_count,
        sha256=digest,
        relative_path=relative_path,
    )


def load_admission_receipt(
    path: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[str, tuple[Admission, ...]]:
    """Load a local receipt that binds already-staged immutable Raw objects."""
    config.validate()
    value = _load_strict_json(Path(path))
    receipt = _require_exact_keys(value, ADMISSION_KEYS, field="admission receipt")
    if receipt["schema_version"] != "task305-source-admission/1":
        raise ValueError("unsupported Task 305 admission schema")
    if receipt["dataset"] != config.source_dataset:
        raise ValueError("admission receipt dataset is not DL3DV-10K")
    if receipt["dataset_repository_revision"] != config.source_repository_revision:
        raise ValueError("admission receipt repository revision is not frozen")
    resolution = receipt["resolution"]
    if resolution not in {"480P", "960P"}:
        raise ValueError("admission receipt resolution must be 480P or 960P")
    raw_prefix = receipt["raw_s3_prefix"]
    if raw_prefix != config.raw_s3_prefix or not raw_prefix.endswith("/"):
        raise ValueError("admission receipt Raw prefix is not canonical")
    rows = receipt["admissions"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("admission receipt must contain at least one archive")
    admissions = tuple(
        _parse_admission(row, resolution=resolution, raw_prefix=raw_prefix)
        for row in rows
    )
    if len({item.scene_hash for item in admissions}) != len(admissions):
        raise ValueError("admission receipt contains a duplicate scene hash")
    if len({item.uri for item in admissions}) != len(admissions):
        raise ValueError("admission receipt contains a duplicate archive URI")
    return resolution, tuple(
        sorted(admissions, key=lambda item: (_batch_rank(item.batch), item.scene_hash))
    )


def inspect_official_manifest(
    path: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, str]:
    """Verify the frozen public CSV and return scene-hash to batch mappings."""
    manifest_path = Path(path)
    payload = manifest_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != config.official_manifest_sha256:
        raise ValueError("official manifest SHA-256 is not the frozen value")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("official manifest is not UTF-8") from error
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    if reader.fieldnames != OFFICIAL_MANIFEST_HEADER:
        raise ValueError("official manifest header is not frozen")
    scenes: dict[str, str] = {}
    row_count = 0
    for row_count, row in enumerate(reader, start=1):
        if list(row) != OFFICIAL_MANIFEST_HEADER or None in row.values():
            raise ValueError(f"official manifest row {row_count} is malformed")
        scene_hash = row["hash"]
        batch = row["batch"]
        sensitivity = row["sensibility label"]
        duration_text = row["duration"]
        if not SCENE_HASH.fullmatch(scene_hash):
            raise ValueError(f"official manifest row {row_count} has an invalid hash")
        if batch != "problem":
            _batch_rank(batch)
        if not sensitivity:
            raise ValueError(
                f"official manifest row {row_count} has no sensitivity label"
            )
        if duration_text:
            try:
                duration = float(duration_text)
            except ValueError as error:
                raise ValueError(
                    f"official manifest row {row_count} has an invalid duration"
                ) from error
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(
                    f"official manifest row {row_count} has a non-positive duration"
                )
        if scene_hash in scenes:
            raise ValueError("official manifest contains a duplicate scene hash")
        scenes[scene_hash] = batch
    if row_count != config.official_manifest_rows:
        raise ValueError("official manifest row count is not frozen")
    return scenes


def _normalized_member_name(value: str) -> str:
    if not value or "\\" in value or "\x00" in value:
        raise ValueError("source ZIP contains an invalid member name")
    while value.startswith("./"):
        value = value[2:]
    directory = value.endswith("/")
    stripped = value.rstrip("/")
    if not stripped or stripped.startswith("/"):
        raise ValueError("source ZIP contains an absolute or empty member name")
    components = stripped.split("/")
    if any(component in {"", ".", ".."} for component in components):
        raise ValueError("source ZIP contains empty or dot traversal components")
    normalized = PurePosixPath(*components).as_posix()
    return normalized + "/" if directory else normalized


def _index_zip(
    bundle: zipfile.ZipFile,
    *,
    config: PipelineConfig,
) -> dict[str, zipfile.ZipInfo]:
    members = bundle.infolist()
    if len(members) > config.maximum_zip_entries:
        raise ValueError("source ZIP has too many entries")
    seen: set[str] = set()
    seen_casefold: set[str] = set()
    files: dict[str, zipfile.ZipInfo] = {}
    total = 0
    for member in members:
        if member.flag_bits & 0x1:
            raise ValueError("encrypted source ZIP entries are unsupported")
        normalized_with_marker = _normalized_member_name(member.filename)
        normalized = normalized_with_marker.rstrip("/")
        folded = normalized.casefold()
        if normalized in seen or folded in seen_casefold:
            raise ValueError("source ZIP contains a duplicate or case-colliding path")
        seen.add(normalized)
        seen_casefold.add(folded)
        mode = member.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ValueError("source ZIP symlinks are forbidden")
        if member.is_dir():
            if member.create_system == 3 and mode and not stat.S_ISDIR(mode):
                raise ValueError("source ZIP directory has an invalid file mode")
            continue
        if member.create_system == 3 and mode and not stat.S_ISREG(mode):
            raise ValueError("source ZIP contains a non-regular file")
        total += member.file_size
        if total > config.maximum_uncompressed_scene_bytes:
            raise ValueError("source ZIP exceeds the uncompressed scene limit")
        files[normalized] = member
    if not files:
        raise ValueError("source ZIP contains no files")
    return files


def _frame_path(value: Any, *, index: int) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise ValueError(f"transforms frame {index} has no file_path")
    normalized = value
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return _safe_posix_path(normalized, field=f"transforms frame {index} file_path")


def _path_variants(path: PurePosixPath) -> tuple[PurePosixPath, ...]:
    if path.suffix:
        return (path,)
    return tuple(path.with_suffix(extension) for extension in IMAGE_EXTENSIONS)


def _matching_files(
    path: PurePosixPath,
    files: dict[str, zipfile.ZipInfo],
) -> list[PurePosixPath]:
    return [variant for variant in _path_variants(path) if variant.as_posix() in files]


def _resolve_frame_members(
    scene_root: PurePosixPath,
    declared_paths: list[PurePosixPath],
    files: dict[str, zipfile.ZipInfo],
) -> tuple[PurePosixPath, list[PurePosixPath]]:
    direct: list[PurePosixPath] = []
    direct_complete = True
    for declared in declared_paths:
        matches = _matching_files(scene_root / declared, files)
        if len(matches) > 1:
            raise ValueError("a declared frame has ambiguous image extensions")
        if not matches:
            direct_complete = False
            break
        direct.append(matches[0])
    if direct_complete:
        parents = {path.parent for path in direct}
        if len(parents) != 1:
            raise ValueError("declared source frames do not share one image directory")
        image_directory = next(iter(parents)).relative_to(scene_root)
        if image_directory == PurePosixPath("."):
            raise ValueError("source frames directly under scene_root are unsupported")
        return image_directory, direct

    first_names = {path.name for path in _path_variants(declared_paths[0])}
    candidate_directories: set[PurePosixPath] = set()
    for name in files:
        path = PurePosixPath(name)
        try:
            relative = path.relative_to(scene_root)
        except ValueError:
            continue
        if relative.name in first_names:
            candidate_directories.add(path.parent)
    complete_candidates: list[tuple[PurePosixPath, list[PurePosixPath]]] = []
    for directory in sorted(candidate_directories, key=lambda item: item.as_posix()):
        resolved: list[PurePosixPath] = []
        for declared in declared_paths:
            matches = _matching_files(directory / declared.name, files)
            if len(matches) != 1:
                break
            resolved.append(matches[0])
        else:
            complete_candidates.append((directory, resolved))
    if not complete_candidates:
        raise FileNotFoundError(
            "no single image directory contains every transforms.json frame"
        )
    if len(complete_candidates) > 1:
        raise ValueError(
            "multiple image directories satisfy transforms.json; source resolution is ambiguous"
        )
    directory, resolved = complete_candidates[0]
    image_directory = directory.relative_to(scene_root)
    if image_directory == PurePosixPath("."):
        raise ValueError("source frames directly under scene_root are unsupported")
    return image_directory, resolved


def _read_member(bundle: zipfile.ZipFile, member: zipfile.ZipInfo) -> bytes:
    try:
        payload = bundle.read(member)
    except (RuntimeError, zipfile.BadZipFile) as error:
        raise ValueError(
            "source ZIP member failed CRC or decompression checks"
        ) from error
    if len(payload) != member.file_size:
        raise ValueError("source ZIP member byte count changed while reading")
    return payload


def _validate_resolution_geometry(
    transforms: dict[str, Any],
    image_directory: PurePosixPath,
    width: int,
    height: int,
    *,
    resolution: str,
) -> None:
    try:
        factor = RESOLUTION_DOWNSCALE_FACTORS[resolution]
    except KeyError as error:
        raise ValueError("unsupported formal source resolution") from error
    expected_directory = f"images_{factor}"
    if image_directory.name != expected_directory:
        raise ValueError(
            f"{resolution} source images must resolve under {expected_directory}"
        )
    declared_width = transforms.get("w")
    declared_height = transforms.get("h")
    for key, value in (("w", declared_width), ("h", declared_height)):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
        ):
            raise ValueError(f"transforms.json {key} must be a positive integer")
    if (declared_width, declared_height) != (width * factor, height * factor):
        raise ValueError(
            "transforms.json geometry does not match the frozen resolution "
            "downsample factor"
        )


def _inspect_scene_archive(
    archive_path: Path,
    admission: Admission,
    *,
    ordinal: int,
    resolution: str,
    config: PipelineConfig,
) -> dict[str, Any]:
    if archive_path.is_symlink() or not archive_path.is_file():
        raise ValueError("local Raw archive must be a regular non-symlink file")
    if archive_path.stat().st_size != admission.bytes:
        raise ValueError("local Raw archive byte count disagrees with admission")
    if sha256_file(archive_path) != admission.sha256:
        raise ValueError("local Raw archive SHA-256 disagrees with admission")
    try:
        bundle_context = zipfile.ZipFile(archive_path, "r")
    except zipfile.BadZipFile as error:
        raise ValueError("local Raw archive is not a valid ZIP") from error
    with bundle_context as bundle:
        files = _index_zip(bundle, config=config)
        transforms_names = [
            name for name in files if PurePosixPath(name).name == "transforms.json"
        ]
        if len(transforms_names) != 1:
            raise ValueError("source ZIP must contain exactly one transforms.json")
        transforms_name = transforms_names[0]
        transforms_member = files[transforms_name]
        if transforms_member.file_size > MAXIMUM_TRANSFORMS_BYTES:
            raise ValueError("transforms.json exceeds the intake size limit")
        transforms_bytes = _read_member(bundle, transforms_member)
        try:
            transforms = json.loads(
                transforms_bytes.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_json_constant,
            )
        except UnicodeDecodeError as error:
            raise ValueError("transforms.json is not UTF-8") from error
        frames = transforms.get("frames") if isinstance(transforms, dict) else None
        if not isinstance(frames, list) or not frames:
            raise ValueError("transforms.json must contain a non-empty frames list")
        declared_paths: list[PurePosixPath] = []
        matrices: list[np.ndarray] = []
        for index, frame in enumerate(frames):
            if not isinstance(frame, dict):
                raise TypeError(f"transforms frame {index} is not an object")
            declared_paths.append(_frame_path(frame.get("file_path"), index=index))
            matrices.append(
                validate_camera_to_world(
                    np.asarray(frame.get("transform_matrix")),
                    config=config,
                )
            )
        window_start = select_best_window_start(matrices, config=config)
        scene_root = PurePosixPath(transforms_name).parent
        if scene_root == PurePosixPath("."):
            raise ValueError(
                "transforms.json directly under the ZIP root is unsupported"
            )
        if admission.scene_hash not in scene_root.parts:
            raise ValueError("source ZIP root does not bind its admitted scene hash")
        image_directory, frame_members = _resolve_frame_members(
            scene_root, declared_paths, files
        )
        if len(set(frame_members)) != len(frame_members):
            raise ValueError("transforms.json resolves two frames to the same image")
        relative_paths = [
            path.relative_to(scene_root).as_posix() for path in frame_members
        ]
        stop = window_start + config.frames_per_sample
        paths_digest = hashlib.sha256(
            canonical_json(relative_paths[window_start:stop]).encode("utf-8")
        ).hexdigest()
        content_digest = hashlib.sha256()
        geometry: tuple[int, int] | None = None
        for index, (path, relative_path) in enumerate(
            zip(frame_members, relative_paths, strict=True)
        ):
            payload = _read_member(bundle, files[path.as_posix()])
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    size = image.size
                    image.verify()
            except (Image.DecompressionBombError, OSError, SyntaxError) as error:
                raise ValueError(
                    f"source frame {index} is not a valid image"
                ) from error
            if geometry is None:
                geometry = size
            elif size != geometry:
                raise ValueError("source scene frames do not share one geometry")
            if window_start <= index < stop:
                encoded_path = relative_path.encode("utf-8")
                content_digest.update(len(encoded_path).to_bytes(4, "big"))
                content_digest.update(encoded_path)
                content_digest.update(len(payload).to_bytes(8, "big"))
                content_digest.update(payload)
        if geometry is None:
            raise ValueError("source scene contains no readable frames")
        width, height = geometry
        if (
            width < config.minimum_frame_width
            or height < config.minimum_frame_height
            or width % 2
            or height % 2
        ):
            raise ValueError("source image geometry cannot satisfy Task 305")
        _validate_resolution_geometry(
            transforms,
            image_directory,
            width,
            height,
            resolution=resolution,
        )
    return {
        "ordinal": ordinal,
        "batch": admission.batch,
        "scene_hash": admission.scene_hash,
        "split": admission.split,
        "archive": {
            "uri": admission.uri,
            "version_id": admission.version_id,
            "bytes": admission.bytes,
            "sha256": admission.sha256,
            "relative_path": admission.relative_path.as_posix(),
        },
        "content": {
            "scene_root": scene_root.as_posix(),
            "transforms_path": "transforms.json",
            "transforms_sha256": hashlib.sha256(transforms_bytes).hexdigest(),
            "image_directory": image_directory.as_posix(),
            "image_width": width,
            "image_height": height,
            "source_frame_count": len(frames),
            "window_start": window_start,
            "window_frame_count": config.frames_per_sample,
            "selected_frame_paths_sha256": paths_digest,
            "selected_frame_content_sha256": content_digest.hexdigest(),
        },
    }


def build_formal_source_inventory(
    admission_receipt: str | Path,
    official_manifest: str | Path,
    raw_root: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Inspect local immutable archives and return a sealed formal inventory."""
    resolution, admissions = load_admission_receipt(admission_receipt, config=config)
    official_scenes = inspect_official_manifest(official_manifest, config=config)
    root = Path(raw_root).resolve()
    if not root.is_dir():
        raise ValueError("raw_root must be an existing directory")
    scenes: list[dict[str, Any]] = []
    for ordinal, admission in enumerate(admissions):
        if official_scenes.get(admission.scene_hash) != admission.batch:
            raise ValueError(
                "admitted scene batch/hash is absent from the frozen official manifest"
            )
        candidate = root.joinpath(*admission.relative_path.parts)
        archive_path = candidate.resolve()
        if root not in archive_path.parents:
            raise ValueError("admission archive path escapes raw_root")
        scenes.append(
            _inspect_scene_archive(
                candidate,
                admission,
                ordinal=ordinal,
                resolution=resolution,
                config=config,
            )
        )
    draft = {
        "schema_version": "task305-source-inventory/1",
        "source_mode": "formal",
        "dataset": config.source_dataset,
        "dataset_repository_revision": config.source_repository_revision,
        "official_manifest": {
            "uri": config.official_manifest_uri,
            "row_count": config.official_manifest_rows,
            "sha256": config.official_manifest_sha256,
        },
        "resolution": resolution,
        "raw_s3_prefix": config.raw_s3_prefix,
        "selection": {
            "policy": SELECTION_POLICY,
            "scene_count": len(scenes),
        },
        "scenes": scenes,
        "inventory_sha256": "",
    }
    inventory = seal_inventory(draft)
    parse_source_inventory(inventory, config=config)
    return inventory

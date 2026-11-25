"""Fail-closed SoccerNet-GSR v1.3 label census and window manifest builder."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
import re
import secrets
import stat
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType
from typing import Any, Mapping

from PIL import Image, UnidentifiedImageError

from .config import (
    EXPECTED_FRAMES_PER_SEQUENCE,
    EXPECTED_SEQUENCE_COUNTS,
    MIN_LABEL_VERSION,
    PEOPLE_ROLES,
    SOURCE_FPS,
    SPLIT_RANK,
    SPLITS,
    TASK_ID,
    TASK_NAME,
    TEAM_VALUES,
    VIDEO_SIZE,
    WINDOW_FRAMES,
)
from .contracts import validate_candidate
from .render_contract import (
    AmbiguousDisplayIdentity,
    LabelLayoutError,
    RenderContractError,
    canonicalize_window,
    normalize_jersey,
    project_pitch_coordinate,
    render_contract_sha256,
)


class SourceError(ValueError):
    """The extracted source cannot produce authoritative Task 433 targets."""


SEQUENCE_RE = re.compile(r"^SNGS-(\d{3})$")
FRAME_RE = re.compile(r"^(\d{6})\.jpg$", re.IGNORECASE)
LABEL_FILENAME = "Labels-GameState.json"

SOURCE_IDENTITY_CONTRACT_PATH = (
    Path(__file__).resolve().parents[2]
    / "source_manifests"
    / "source_identity_contract.json"
)
SOURCE_IDENTITY_CONTRACT_SCHEMA = "task433-source-identity-contract/2"
SEALED_MEMBER_INVENTORY_SCHEMA = "task433-sealed-member-inventory/1"
SEALED_MEMBER_INVENTORY_MODE = "sha256-of-source-member-bytes-with-full-jpeg-decode"
UNVERIFIED_MEMBER_INVENTORY_MODE = "test-only-unverified-path-fixture"
EXPECTED_LABEL_COUNT = sum(EXPECTED_SEQUENCE_COUNTS.values())
EXPECTED_JPEG_COUNT = EXPECTED_LABEL_COUNT * EXPECTED_FRAMES_PER_SEQUENCE
EXPECTED_MEMBER_COUNT = EXPECTED_LABEL_COUNT + EXPECTED_JPEG_COUNT

PUBLICATION_PROTOCOL = "task433-create-only-dirfd-commit-marker-v2"
PUBLICATION_STATE_RULE = (
    "published only when the commit marker and both hash-bound payloads "
    "exist and verify"
)
WRITE_POLICY = "create-only-atomic-commit-marker-untrusted-staging-residue"


@dataclass(frozen=True)
class _PublicationPaths:
    directory: Path
    directory_identity: tuple[int, int, int]
    manifest: Path
    audit: Path
    marker: Path


@dataclass(frozen=True)
class VerifiedManifestPublication:
    """One immutable publication snapshot captured after complete verification."""

    marker_path: Path
    manifest_path: Path
    audit_path: Path
    marker_bytes: bytes
    manifest_bytes: bytes
    audit_bytes: bytes
    marker: Mapping[str, Any]
    audit: Mapping[str, Any]
    candidates: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class _TrustedSourceAuthority:
    sequence_ids_by_split: Mapping[str, tuple[str, ...]]
    archive_identities: tuple[Mapping[str, Any], ...]
    member_inventory_sha256: str
    member_count: int
    jpeg_count: int
    label_count: int


@dataclass(frozen=True)
class LoadedCandidateWindow:
    """Immutable source snapshot used by the Gate B encoder and decoder oracle."""

    candidate: Mapping[str, Any]
    frame_relative_paths: tuple[str, ...]
    frame_bytes: tuple[bytes, ...]
    frame_sha256: tuple[str, ...]
    public_frames: tuple[tuple[Mapping[str, Any], ...], ...]
    # Empty only for retained six-second diagnostic utilities. Formal generation
    # requires the complete source clip and never falls back to those utilities.
    input_frame_relative_paths: tuple[str, ...] = ()
    input_frame_bytes: tuple[bytes, ...] = ()
    input_frame_sha256: tuple[str, ...] = ()
    context_people: tuple[tuple[Mapping[str, Any], ...], ...] = ()


def _validated_frame_filename(filename: str) -> re.Match[str]:
    """Accept only the two path spellings used by official extracted sequences."""

    if "\\" in filename:
        raise SourceError(f"unsafe frame filename: {filename!r}")
    posix_path = PurePosixPath(filename)
    basename = posix_path.name
    match = FRAME_RE.fullmatch(basename)
    if match is None or filename not in {basename, f"img1/{basename}"}:
        raise SourceError(f"unsafe or unexpected frame filename: {filename!r}")
    return match


def _canonical_dataset_root(dataset_root: Path) -> Path:
    """Resolve the source root once and require an existing directory."""

    try:
        resolved = dataset_root.resolve(strict=True)
    except OSError as error:
        raise SourceError(f"cannot resolve dataset root {dataset_root}: {error}") from error
    if not resolved.is_dir():
        raise SourceError(f"dataset root is not a directory: {resolved}")
    return resolved


def _resolved_within(path: Path, container: Path, kind: str) -> Path:
    """Resolve one source path and prove that it remains inside ``container``."""

    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise SourceError(f"cannot resolve {kind} {path}: {error}") from error
    try:
        resolved.relative_to(container)
    except ValueError as error:
        raise SourceError(
            f"{kind} escapes canonical dataset root: {path} -> {resolved}"
        ) from error
    return resolved


def _canonical_split_root(dataset_root: Path, split: str) -> Path:
    """Return the exact canonical split directory below a frozen source root."""

    lexical = dataset_root / split
    resolved = _resolved_within(lexical, dataset_root, "split directory")
    if not resolved.is_dir():
        raise SourceError(f"split path is not a directory: {lexical}")
    if resolved.parent != dataset_root or resolved.name != split:
        raise SourceError(f"split directory is not the exact {split!r} child of dataset root")
    return resolved


def _canonical_sequence_and_label(
    dataset_root: Path,
    split_root: Path,
    label_path: Path,
) -> tuple[Path, Path, os.stat_result, os.stat_result]:
    """Bind an ordinary official label to its exact canonical sequence directory."""

    lexical_label = Path(os.path.abspath(os.fspath(label_path)))
    if lexical_label.name != LABEL_FILENAME:
        raise SourceError(f"unexpected label filename: {lexical_label.name!r}")
    lexical_sequence = lexical_label.parent
    resolved_sequence = _resolved_within(
        lexical_sequence,
        dataset_root,
        "sequence directory",
    )
    if not resolved_sequence.is_dir():
        raise SourceError(f"sequence path is not a directory: {lexical_sequence}")
    if (
        resolved_sequence.parent != split_root
        or resolved_sequence.name != lexical_sequence.name
    ):
        raise SourceError(
            "sequence directory is not the exact named child of its canonical split"
        )

    try:
        sequence_metadata = os.stat(resolved_sequence, follow_symlinks=False)
        label_metadata = os.stat(lexical_label, follow_symlinks=False)
    except OSError as error:
        raise SourceError(f"cannot inspect label file {lexical_label}: {error}") from error
    if not stat.S_ISDIR(sequence_metadata.st_mode):
        raise SourceError(f"sequence must be an ordinary directory: {resolved_sequence}")
    if not stat.S_ISREG(label_metadata.st_mode):
        raise SourceError(
            "label must be an ordinary file, not a symlink or special file: "
            f"{lexical_label}"
        )
    resolved_label = _resolved_within(lexical_label, dataset_root, "label file")
    if resolved_label.parent != resolved_sequence or resolved_label.name != LABEL_FILENAME:
        raise SourceError("label is not the exact Labels-GameState.json file in its sequence")
    return resolved_sequence, resolved_label, sequence_metadata, label_metadata


def _stat_identity(metadata: os.stat_result) -> tuple[int, int, int, int, int]:
    """Fields that must remain stable while one source snapshot is captured."""

    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _directory_identity(metadata: os.stat_result) -> tuple[int, int, int]:
    """Identity and type/mode frozen for one ordinary directory binding."""

    return metadata.st_dev, metadata.st_ino, metadata.st_mode


def _read_fd_bytes(descriptor: int) -> bytes:
    chunks: list[bytes] = []
    while True:
        block = os.read(descriptor, 8 * 1024 * 1024)
        if not block:
            return b"".join(chunks)
        chunks.append(block)


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _member_inventory_sha256(members: list[dict[str, Any]]) -> str:
    return _canonical_digest(
        {
            "schema_version": SEALED_MEMBER_INVENTORY_SCHEMA,
            "members": members,
        }
    )


def _window_member_inventory_sha256(members: list[dict[str, str]]) -> str:
    return _canonical_digest(
        {
            "schema_version": "task433-window-member-inventory/1",
            "members": members,
        }
    )


def _complete_inventory_sha256(sequences: list[dict[str, Any]]) -> str:
    return _canonical_digest(
        {
            "schema_version": SEALED_MEMBER_INVENTORY_SCHEMA,
            "sequences": sequences,
        }
    )


def _open_stable_directory(
    path: Path,
    expected_identity: tuple[int, int, int] | None = None,
) -> tuple[int, os.stat_result]:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        named_before = os.stat(path, follow_symlinks=False)
        descriptor = os.open(path, flags)
        opened = os.fstat(descriptor)
        named_after = os.stat(path, follow_symlinks=False)
    except OSError as error:
        if "descriptor" in locals():
            os.close(descriptor)
        raise SourceError(f"cannot bind ordinary directory {path}: {error}") from error
    if (
        not stat.S_ISDIR(named_before.st_mode)
        or not stat.S_ISDIR(opened.st_mode)
        or not stat.S_ISDIR(named_after.st_mode)
        or _directory_identity(named_before) != _directory_identity(opened)
        or _directory_identity(opened) != _directory_identity(named_after)
        or (
            expected_identity is not None
            and _directory_identity(opened) != expected_identity
        )
    ):
        os.close(descriptor)
        raise SourceError(f"directory identity changed while binding {path}")
    return descriptor, opened


def _assert_directory_identity(path: Path, expected: os.stat_result) -> None:
    try:
        named = os.stat(path, follow_symlinks=False)
    except OSError as error:
        raise SourceError(f"directory identity changed while reading {path}") from error
    if (
        not stat.S_ISDIR(named.st_mode)
        or _directory_identity(named) != _directory_identity(expected)
    ):
        raise SourceError(f"directory identity changed while reading {path}")


def _read_stable_member(
    parent: Path,
    name: str,
    *,
    expected_parent: os.stat_result | None = None,
) -> tuple[bytes, os.stat_result]:
    """Read one ordinary member through a stable, non-symlink directory handle."""

    expected_identity = (
        _directory_identity(expected_parent) if expected_parent is not None else None
    )
    parent_fd, parent_stat = _open_stable_directory(parent, expected_identity)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = -1
    try:
        descriptor = os.open(name, flags, dir_fd=parent_fd)
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise SourceError(f"source member is not an ordinary file: {parent / name}")
        content = _read_fd_bytes(descriptor)
        after = os.fstat(descriptor)
        named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        _assert_directory_identity(parent, parent_stat)
        if (
            _stat_identity(before) != _stat_identity(after)
            or _stat_identity(after) != _stat_identity(named)
            or len(content) != after.st_size
        ):
            raise SourceError(f"source member changed while reading: {parent / name}")
        return content, after
    except OSError as error:
        raise SourceError(f"cannot capture source member {parent / name}: {error}") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        os.close(parent_fd)


def _version(value: Any) -> tuple[int, ...]:
    try:
        parsed = tuple(int(part) for part in str(value).split("."))
    except ValueError as error:
        raise SourceError(f"invalid label version: {value!r}") from error
    if not parsed:
        raise SourceError("empty label version")
    return parsed


def _finite_coordinate(value: Any, field: str) -> float:
    try:
        coordinate = float(value)
    except (TypeError, ValueError) as error:
        raise SourceError(f"invalid {field}: {value!r}") from error
    if not math.isfinite(coordinate):
        raise SourceError(f"non-finite {field}: {value!r}")
    return coordinate


def _track_id(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise SourceError(f"invalid track_id: {value!r}")
    normalized = str(value).strip()
    if not normalized:
        raise SourceError("empty track_id")
    return normalized


def _image_id(value: Any) -> str:
    """Normalize the string-or-integer image IDs used by official releases."""

    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise SourceError(f"invalid image_id: {value!r}")
    normalized = str(value).strip()
    if not normalized:
        raise SourceError("empty image_id")
    if re.fullmatch(r"[+-]?\d+", normalized):
        return str(int(normalized))
    return normalized


def _load_label_snapshot(
    path: Path,
    *,
    sequence_dir: Path,
    expected_sequence: os.stat_result,
    expected_label: os.stat_result,
) -> tuple[dict[str, Any], str]:
    try:
        content, observed = _read_stable_member(
            sequence_dir,
            LABEL_FILENAME,
            expected_parent=expected_sequence,
        )
        if _stat_identity(observed) != _stat_identity(expected_label):
            raise SourceError(f"label identity changed before capture: {path}")
        payload = json.loads(content.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SourceError(f"cannot read {path}: {error}") from error
    if not isinstance(payload, dict):
        raise SourceError(f"label root must be an object: {path}")
    return payload, hashlib.sha256(content).hexdigest()


def _frame_table(
    payload: dict[str, Any],
    *,
    expected_frames: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    images = payload.get("images")
    if not isinstance(images, list) or len(images) != expected_frames:
        raise SourceError(
            f"expected {expected_frames} image records, observed "
            f"{len(images) if isinstance(images, list) else 'non-list'}"
        )
    ordered: list[dict[str, Any]] = []
    image_id_to_frame: dict[str, int] = {}
    seen_image_ids: set[str] = set()
    for image in images:
        if not isinstance(image, dict):
            raise SourceError("image record must be an object")
        image_id = _image_id(image.get("image_id"))
        if image_id in seen_image_ids:
            raise SourceError(f"duplicate image_id: {image_id}")
        seen_image_ids.add(image_id)
        filename = image.get("file_name")
        if not isinstance(filename, str):
            raise SourceError(f"image {image_id} has no file_name")
        match = _validated_frame_filename(filename)
        if (image.get("width"), image.get("height")) != VIDEO_SIZE:
            raise SourceError(
                f"image {image_id} is not the official {VIDEO_SIZE[0]}x{VIDEO_SIZE[1]} geometry"
            )
        frame_number = int(match.group(1))
        ordered.append({"image_id": image_id, "file_name": filename, "frame_number": frame_number})

    ordered.sort(key=lambda row: row["frame_number"])
    observed_numbers = [row["frame_number"] for row in ordered]
    expected_numbers = list(range(1, expected_frames + 1))
    if observed_numbers != expected_numbers:
        raise SourceError("frame filenames are not the complete contiguous official sequence")
    for frame_index, image in enumerate(ordered):
        image_id_to_frame[image["image_id"]] = frame_index
    return ordered, image_id_to_frame


def _resolve_frame_path(
    sequence_dir: Path,
    filename: str,
    *,
    dataset_root: Path,
) -> Path:
    _validated_frame_filename(filename)
    candidates = [sequence_dir / filename]
    if PurePosixPath(filename).parent == PurePosixPath("."):
        candidates.append(sequence_dir / "img1" / filename)
    resolved_sequence = _resolved_within(sequence_dir, dataset_root, "sequence directory")
    existing: list[Path] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            resolved_candidate = _resolved_within(candidate, dataset_root, "frame file")
            resolved_candidate.relative_to(resolved_sequence)
        except (SourceError, ValueError) as error:
            raise SourceError(
                f"frame path escapes its exact sequence directory: {filename!r}"
            ) from error
        existing.append(candidate)
    if len(existing) != 1:
        raise SourceError(
            f"expected exactly one extracted JPEG for {filename!r}; found {len(existing)}"
        )
    return existing[0]


def _read_official_jpeg(
    path: Path,
    *,
    sequence_dir: Path | None = None,
    expected_sequence: os.stat_result | None = None,
    expected_parent: os.stat_result | None = None,
) -> tuple[bytes, str]:
    """Capture and fully decode one stable ordinary official JPEG."""

    try:
        parent_metadata = expected_parent or os.stat(path.parent, follow_symlinks=False)
        if sequence_dir is not None and expected_sequence is not None:
            _assert_directory_identity(sequence_dir, expected_sequence)
    except OSError as error:
        raise SourceError(f"cannot inspect frame parent {path.parent}: {error}") from error
    content, _metadata = _read_stable_member(
        path.parent,
        path.name,
        expected_parent=parent_metadata,
    )
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.format != "JPEG":
                raise SourceError(f"source frame is not a JPEG: {path}")
            if image.size != VIDEO_SIZE:
                raise SourceError(
                    "source frame is not the official "
                    f"{VIDEO_SIZE[0]}x{VIDEO_SIZE[1]} geometry: {path}"
                )
            image.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        raise SourceError(f"cannot fully decode source JPEG {path}: {error}") from error
    if sequence_dir is not None and expected_sequence is not None:
        _assert_directory_identity(sequence_dir, expected_sequence)
    return content, hashlib.sha256(content).hexdigest()


def _decode_official_jpeg(
    path: Path,
    *,
    sequence_dir: Path | None = None,
    expected_sequence: os.stat_result | None = None,
    expected_parent: os.stat_result | None = None,
) -> tuple[str, int]:
    """Fully decode one stable ordinary JPEG and verify its real raster size."""

    _content, digest = _read_official_jpeg(
        path,
        sequence_dir=sequence_dir,
        expected_sequence=expected_sequence,
        expected_parent=expected_parent,
    )
    return digest, len(_content)


def _normalized_person_rows(
    payload: dict[str, Any],
    image_id_to_frame: Mapping[str, int],
    *,
    invalid_geometry_frames: dict[int, str] | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], Counter[str], int, int, int]:
    """Normalize official person rows once for both census and Gate B rendering."""

    annotations = payload.get("annotations")
    if not isinstance(annotations, list):
        raise SourceError("annotations must be a list")
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seen_identity: set[tuple[int, str]] = set()
    roles: Counter[str] = Counter()
    excluded_non_people = 0
    jersey_count = 0
    team_count = 0
    for annotation in annotations:
        if not isinstance(annotation, dict) or annotation.get("supercategory") != "object":
            continue
        attributes = annotation.get("attributes")
        if not isinstance(attributes, dict):
            raise SourceError("object annotation has no attributes object")
        role = attributes.get("role")
        if role == "ball":
            excluded_non_people += 1
            continue
        if role not in PEOPLE_ROLES:
            raise SourceError(f"unknown or missing person role: {role!r}")
        image_id = _image_id(annotation.get("image_id"))
        if image_id not in image_id_to_frame:
            raise SourceError(f"annotation references unknown image_id: {image_id!r}")
        frame_index = image_id_to_frame[image_id]
        track_id = _track_id(annotation.get("track_id"))
        identity = (frame_index, track_id)
        if identity in seen_identity:
            raise SourceError(f"duplicate track {track_id!r} in frame {frame_index}")
        seen_identity.add(identity)
        team = attributes.get("team")
        if team not in TEAM_VALUES:
            raise SourceError(f"invalid team annotation: {team!r}")
        try:
            jersey = normalize_jersey(attributes.get("jersey"))
        except RenderContractError as error:
            raise SourceError(f"invalid jersey annotation: {error}") from error
        if team is not None:
            team_count += 1
        if jersey is not None:
            jersey_count += 1
        roles[role] += 1
        pitch = annotation.get("bbox_pitch")
        if not isinstance(pitch, dict):
            if invalid_geometry_frames is None:
                raise SourceError(f"person {track_id!r} has no official bbox_pitch")
            invalid_geometry_frames[frame_index] = "unusable_person_geometry"
            continue
        x = _finite_coordinate(pitch.get("x_bottom_middle"), "x_bottom_middle")
        y = _finite_coordinate(pitch.get("y_bottom_middle"), "y_bottom_middle")
        try:
            pixel_x, pixel_y = project_pitch_coordinate(x, y)
        except RenderContractError as error:
            if invalid_geometry_frames is None:
                raise SourceError(
                    f"person {track_id!r} cannot satisfy Target contract: {error}"
                ) from error
            invalid_geometry_frames[frame_index] = "unusable_person_geometry"
            continue
        by_frame[frame_index].append(
            {
                "track_id": track_id,
                "role": role,
                "team": team,
                "jersey": None if jersey is None else str(jersey),
                "x_bottom_middle": x,
                "y_bottom_middle": y,
                "pixel_x": pixel_x,
                "pixel_y": pixel_y,
            }
        )
    return by_frame, roles, excluded_non_people, jersey_count, team_count


def validate_annotation_aggregate(source_rows: int, candidate_rows: int, stride_frames: int) -> None:
    """Bound counted window rows by maximum reuse of one actual source frame.

    Source rows count every annotated appearance once; sliding-window rows
    count it once per containing window. These are different populations.
    """
    starts = window_starts(EXPECTED_FRAMES_PER_SEQUENCE, WINDOW_FRAMES, stride_frames)
    coverage = [0] * EXPECTED_FRAMES_PER_SEQUENCE
    for start in starts:
        for frame in range(start, start + WINDOW_FRAMES):
            coverage[frame] += 1
    maximum_reuse = max(coverage)
    if candidate_rows > source_rows * maximum_reuse:
        raise SourceError("Task 433 candidate person aggregate exceeds source rows and permitted window overlap")


def window_starts(total_frames: int, window_frames: int, stride_frames: int) -> range:
    """Deterministic full windows only; stride may be as small as one frame."""
    if any(type(v) is not int or v <= 0 for v in (total_frames, window_frames, stride_frames)):
        raise SourceError("window length and stride must be positive integers")
    if window_frames > total_frames or stride_frames > window_frames:
        raise SourceError("window must fit source; stride must not exceed window length")
    return range(0, total_frames - window_frames + 1, stride_frames)


def parse_sequence(
    dataset_root: Path,
    split: str,
    label_path: Path,
    *,
    expected_frames: int = EXPECTED_FRAMES_PER_SEQUENCE,
    window_frames: int = WINDOW_FRAMES,
    stride_frames: int | None = None,
    check_images: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse one official sequence and return deterministic synchronized sliding windows."""

    if split not in SPLITS:
        raise SourceError(f"unsupported split: {split}")
    dataset_root = _canonical_dataset_root(dataset_root)
    dataset_metadata = os.stat(dataset_root, follow_symlinks=False)
    split_root = _canonical_split_root(dataset_root, split)
    sequence_dir, label_path, sequence_metadata, label_metadata = _canonical_sequence_and_label(
        dataset_root,
        split_root,
        label_path,
    )
    match = SEQUENCE_RE.fullmatch(sequence_dir.name)
    if match is None or int(match.group(1)) == 0:
        raise SourceError(f"unexpected sequence directory: {sequence_dir.name!r}")
    starts = window_starts(expected_frames, window_frames, window_frames if stride_frames is None else stride_frames)

    payload, label_sha256 = _load_label_snapshot(
        label_path,
        sequence_dir=sequence_dir,
        expected_sequence=sequence_metadata,
        expected_label=label_metadata,
    )
    info = payload.get("info")
    if not isinstance(info, dict) or _version(info.get("version")) < MIN_LABEL_VERSION:
        raise SourceError(f"{sequence_dir.name} labels are older than required v1.3")
    if "frame_rate" in info and int(info["frame_rate"]) != SOURCE_FPS:
        raise SourceError(f"{sequence_dir.name} is not {SOURCE_FPS} fps")
    if "seq_length" in info and int(info["seq_length"]) != expected_frames:
        raise SourceError(f"{sequence_dir.name} has unexpected seq_length")

    images, image_id_to_frame = _frame_table(payload, expected_frames=expected_frames)
    resolved_frames = [
        _resolve_frame_path(
            sequence_dir,
            image["file_name"],
            dataset_root=dataset_root,
        )
        for image in images
    ] if check_images else []
    relative_frames = (
        [frame_path.relative_to(dataset_root).as_posix() for frame_path in resolved_frames]
        if check_images
        else [
            (Path(split) / sequence_dir.name / image["file_name"]).as_posix()
            for image in images
        ]
    )
    if check_images:
        parent_metadata = {
            parent: os.stat(parent, follow_symlinks=False)
            for parent in {path.parent for path in resolved_frames}
        }
        frame_captures = [
            _decode_official_jpeg(
                frame_path,
                sequence_dir=sequence_dir,
                expected_sequence=sequence_metadata,
                expected_parent=parent_metadata[frame_path.parent],
            )
            for frame_path in resolved_frames
        ]
        frame_digests = [digest for digest, _size in frame_captures]
        frame_sizes = [size for _digest, size in frame_captures]
        inventory_mode = SEALED_MEMBER_INVENTORY_MODE
    else:
        # This mode exists only for source-shape unit tests.  The production
        # publication validator rejects it, so a path census cannot masquerade
        # as byte-level Raw authority.
        frame_digests = [
            hashlib.sha256(f"UNVERIFIED:{path}".encode("utf-8")).hexdigest()
            for path in relative_frames
        ]
        frame_sizes = [0] * len(relative_frames)
        inventory_mode = UNVERIFIED_MEMBER_INVENTORY_MODE
    _assert_directory_identity(sequence_dir, sequence_metadata)
    _assert_directory_identity(dataset_root, dataset_metadata)
    frame_members = [
        {"path": path, "kind": "jpeg", "bytes": size, "sha256": digest}
        for path, digest, size in zip(
            relative_frames,
            frame_digests,
            frame_sizes,
            strict=True,
        )
    ]
    sequence_members = [
        {
            "path": label_path.relative_to(dataset_root).as_posix(),
            "kind": "label",
            "bytes": label_metadata.st_size,
            "sha256": label_sha256,
        },
        *frame_members,
    ]
    sequence_inventory_sha256 = _member_inventory_sha256(sequence_members)

    invalid_geometry_frames: dict[int, str] = {}
    (
        by_frame,
        roles,
        excluded_non_people,
        jersey_count,
        team_count,
    ) = _normalized_person_rows(
        payload, image_id_to_frame, invalid_geometry_frames=invalid_geometry_frames
    )

    sequence_number = int(match.group(1))
    label_relative = label_path.relative_to(dataset_root).as_posix()
    windows: list[dict[str, Any]] = []
    excluded_windows: Counter[str] = Counter()
    for start in starts:
        end = start + window_frames
        if any(index in invalid_geometry_frames for index in range(start, end)):
            excluded_windows["unusable_person_geometry"] += 1
            continue
        try:
            canonical = canonicalize_window(by_frame, start, end)
        except AmbiguousDisplayIdentity:
            excluded_windows["ambiguous_observable_display_identity"] += 1
            continue
        except LabelLayoutError:
            excluded_windows["unresolvable_jersey_tag_layout"] += 1
            continue
        except RenderContractError as error:
            raise SourceError(
                f"{sequence_dir.name} frames [{start},{end}) violate visible Target contract: {error}"
            ) from error
        window_people = sum(len(by_frame[index]) for index in range(start, end))
        windows.append(
            {
                "logical_source_id": f"{split}:{sequence_dir.name}:frames-{start:06d}-{end - 1:06d}",
                "split": split,
                "sequence": sequence_dir.name,
                "sequence_number": sequence_number,
                "window_index": start // window_frames,
                "start_frame_index": start,
                "end_frame_index_exclusive": end,
                "frame_count": window_frames,
                "source_fps": SOURCE_FPS,
                "first_frame": relative_frames[start],
                "last_frame": relative_frames[end - 1],
                "frame_member_inventory_sha256": _window_member_inventory_sha256(
                    [
                        {"path": member["path"], "sha256": member["sha256"]}
                        for member in frame_members[start:end]
                    ]
                ),
                "label_path": label_relative,
                "label_sha256": label_sha256,
                "person_annotation_rows": window_people,
                "canonical_display_track_count": len(canonical.display_by_source_track),
                "canonical_visible_state_sha256": canonical.visible_state_sha256,
                "display_identity_authority": "observable-first-appearance-v1;raw-track-id-forbidden",
                "render_contract_sha256": render_contract_sha256(),
                "target_authority": "official-v1.3-bbox_pitch-bottom-middle",
            }
        )

    audit = {
        "sequence": sequence_dir.name,
        "split": split,
        "label_version": str(info["version"]),
        "frames": expected_frames,
        "windows": len(windows),
        "person_annotation_rows": sum(roles.values()),
        "person_roles": dict(sorted(roles.items())),
        "annotated_team_rows": team_count,
        "annotated_jersey_rows": jersey_count,
        "excluded_non_person_object_rows": excluded_non_people,
        "frames_without_annotated_people": sum(
            not by_frame[index] and index not in invalid_geometry_frames
            for index in range(expected_frames)
        ),
        "label_sha256": label_sha256,
        "member_inventory_mode": inventory_mode,
        "member_inventory_sha256": sequence_inventory_sha256,
        "member_inventory": sequence_members if check_images else None,
        "member_count": len(sequence_members),
        "jpeg_count": len(frame_members),
        "label_count": 1,
        "excluded_windows": dict(sorted(excluded_windows.items())),
    }
    return windows, audit


def _load_candidate_window_bound(
    dataset_root: Path,
    candidate: Mapping[str, Any],
    *,
    full_context: bool = False,
    expected_members: Mapping[str, Mapping[str, Any]] | None = None,
) -> LoadedCandidateWindow:
    """Recapture one verified candidate's exact JPEG bytes and public Target rows.

    The manifest remains the selection authority. This loader independently
    rebinds the label digest, frame paths, frame bytes, and visible-state digest
    before the encoder can write anything.
    """

    row = dict(candidate)
    validate_candidate(row)
    dataset_root = _canonical_dataset_root(dataset_root)
    dataset_metadata = os.stat(dataset_root, follow_symlinks=False)
    split_root = _canonical_split_root(dataset_root, row["split"])
    requested_label = dataset_root / row["label_path"]
    (
        sequence_dir,
        label_path,
        sequence_metadata,
        label_metadata,
    ) = _canonical_sequence_and_label(dataset_root, split_root, requested_label)
    if sequence_dir.name != row["sequence"]:
        raise SourceError("candidate sequence does not match its exact label parent")

    payload, label_sha256 = _load_label_snapshot(
        label_path,
        sequence_dir=sequence_dir,
        expected_sequence=sequence_metadata,
        expected_label=label_metadata,
    )
    if label_sha256 != row["label_sha256"]:
        raise SourceError("candidate label SHA-256 changed after manifest publication")
    info = payload.get("info")
    if not isinstance(info, dict) or _version(info.get("version")) < MIN_LABEL_VERSION:
        raise SourceError(f"{sequence_dir.name} labels are older than required v1.3")
    if "frame_rate" in info and int(info["frame_rate"]) != SOURCE_FPS:
        raise SourceError(f"{sequence_dir.name} is not {SOURCE_FPS} fps")
    if "seq_length" in info and int(info["seq_length"]) != EXPECTED_FRAMES_PER_SEQUENCE:
        raise SourceError(f"{sequence_dir.name} has unexpected seq_length")

    images, image_id_to_frame = _frame_table(
        payload,
        expected_frames=EXPECTED_FRAMES_PER_SEQUENCE,
    )
    invalid_geometry_frames: dict[int, str] = {}
    by_frame, _roles, _non_people, _jerseys, _teams = _normalized_person_rows(
        payload,
        image_id_to_frame,
        invalid_geometry_frames=invalid_geometry_frames,
    )
    start = row["start_frame_index"]
    end = row["end_frame_index_exclusive"]
    if any(index in invalid_geometry_frames for index in range(start, end)):
        raise SourceError("candidate contains unusable person geometry")
    try:
        canonical = canonicalize_window(by_frame, start, end)
    except RenderContractError as error:
        raise SourceError("candidate no longer satisfies the frozen Target contract") from error
    person_rows = sum(len(by_frame[index]) for index in range(start, end))
    if person_rows != row["person_annotation_rows"]:
        raise SourceError("candidate person-row count changed after manifest publication")
    if len(canonical.display_by_source_track) != row["canonical_display_track_count"]:
        raise SourceError("candidate display-track count changed after manifest publication")
    if canonical.visible_state_sha256 != row["canonical_visible_state_sha256"]:
        raise SourceError("candidate visible-state digest changed after manifest publication")

    if full_context and expected_members is None:
        raise SourceError("CONTEXT_INPUT_REQUIRES_VERIFIED_MEMBER_INVENTORY")
    frame_paths = [
        _resolve_frame_path(
            sequence_dir,
            image["file_name"],
            dataset_root=dataset_root,
        )
        for image in (images if full_context else images[start:end])
    ]
    relative_paths = tuple(
        frame_path.relative_to(dataset_root).as_posix() for frame_path in frame_paths
    )
    target_paths = relative_paths[start:end] if full_context else relative_paths
    if len(target_paths) != WINDOW_FRAMES:
        raise SourceError("candidate source recapture did not produce exactly 150 frames")
    if target_paths[0] != row["first_frame"] or target_paths[-1] != row["last_frame"]:
        raise SourceError("candidate source endpoints changed after manifest publication")

    parent_metadata = {
        parent: os.stat(parent, follow_symlinks=False)
        for parent in {path.parent for path in frame_paths}
    }
    captured = tuple(
        _read_official_jpeg(
            frame_path,
            sequence_dir=sequence_dir,
            expected_sequence=sequence_metadata,
            expected_parent=parent_metadata[frame_path.parent],
        )
        for frame_path in frame_paths
    )
    target_captured = captured[start:end] if full_context else captured
    if full_context:
        for path, (content, digest) in zip(relative_paths, captured, strict=True):
            member = expected_members.get(path)
            if member is None or member.get("sha256") != digest or member.get("bytes") != len(content):
                raise SourceError("CONTEXT_INPUT_DIFFERS_FROM_VERIFIED_RAW")
    captured_inventory = _window_member_inventory_sha256(
        [
            {"path": path, "sha256": digest}
            for path, (_content, digest) in zip(target_paths, target_captured, strict=True)
        ]
    )
    if captured_inventory != row["frame_member_inventory_sha256"]:
        raise SourceError("candidate JPEG member inventory changed after manifest publication")
    _assert_directory_identity(sequence_dir, sequence_metadata)
    _assert_directory_identity(dataset_root, dataset_metadata)
    public_frames = tuple(
        tuple(MappingProxyType(dict(visible)) for visible in frame)
        for frame in canonical.public_frames
    )
    # Outside-target geometry is irrelevant to the Input pixels. Associate
    # witnesses using the original annotations, including people whose pitch
    # position is unusable outside the target interval. Raw IDs remain private.
    context_people = [[] for _ in images] if full_context else []
    if full_context:
        for ann in payload["annotations"]:
            if ann.get("supercategory") != "object" or ann.get("attributes", {}).get("role") not in PEOPLE_ROLES:
                continue
            display = canonical.display_by_source_track.get(_track_id(ann.get("track_id")))
            if display is None:
                continue
            number = normalize_jersey(ann["attributes"].get("jersey"))
            context_people[image_id_to_frame[_image_id(ann["image_id"])]].append(
                MappingProxyType({"display_id": display, "jersey": None if number is None else str(number)})
            )
    return LoadedCandidateWindow(
        candidate=MappingProxyType(row),
        frame_relative_paths=target_paths,
        frame_bytes=tuple(content for content, _digest in target_captured),
        frame_sha256=tuple(digest for _content, digest in target_captured),
        public_frames=public_frames,
        input_frame_relative_paths=relative_paths if full_context else (),
        input_frame_bytes=tuple(x[0] for x in captured) if full_context else (),
        input_frame_sha256=tuple(x[1] for x in captured) if full_context else (),
        context_people=tuple(tuple(frame) for frame in context_people),
    )


def load_candidate_window(
    dataset_root: Path,
    candidate: Mapping[str, Any],
    *,
    full_context: bool = False,
    expected_members: Mapping[str, Mapping[str, Any]] | None = None,
) -> LoadedCandidateWindow:
    """Hold the selected sequence inode for the complete label/JPEG capture."""

    row = dict(candidate)
    validate_candidate(row)
    canonical_root = _canonical_dataset_root(dataset_root)
    dataset_metadata = os.stat(canonical_root, follow_symlinks=False)
    split_root = _canonical_split_root(canonical_root, row["split"])
    sequence_dir, _label, sequence_metadata, _label_metadata = (
        _canonical_sequence_and_label(
            canonical_root,
            split_root,
            canonical_root / row["label_path"],
        )
    )
    sequence_fd, opened_sequence = _open_stable_directory(
        sequence_dir,
        _directory_identity(sequence_metadata),
    )
    try:
        loaded = _load_candidate_window_bound(canonical_root, row, full_context=full_context, expected_members=expected_members)
        if _directory_identity(os.fstat(sequence_fd)) != _directory_identity(opened_sequence):
            raise SourceError("selected sequence descriptor changed during capture")
        _assert_directory_identity(sequence_dir, opened_sequence)
        _assert_directory_identity(canonical_root, dataset_metadata)
        return loaded
    finally:
        os.close(sequence_fd)


def scan_dataset(
    dataset_root: Path,
    *,
    check_images: bool = True,
    enforce_official_counts: bool = True,
    expected_frames: int = EXPECTED_FRAMES_PER_SEQUENCE,
    window_frames: int = WINDOW_FRAMES,
    stride_frames: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan all labeled splits before returning any candidate."""

    dataset_root = _canonical_dataset_root(dataset_root)
    dataset_metadata = os.stat(dataset_root, follow_symlinks=False)
    all_windows: list[dict[str, Any]] = []
    sequence_audits: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for split in SPLITS:
        split_root = _canonical_split_root(dataset_root, split)
        labels = list(split_root.glob("SNGS-*/Labels-GameState.json"))
        invalid_names = [path.parent.name for path in labels if not SEQUENCE_RE.fullmatch(path.parent.name)]
        if invalid_names:
            raise SourceError(f"invalid sequence directory names: {sorted(invalid_names)}")
        labels.sort(key=lambda path: int(SEQUENCE_RE.fullmatch(path.parent.name).group(1)))
        counts[split] = len(labels)
        if enforce_official_counts and len(labels) != EXPECTED_SEQUENCE_COUNTS[split]:
            raise SourceError(
                f"{split} sequence count {len(labels)} != frozen v1.3 count "
                f"{EXPECTED_SEQUENCE_COUNTS[split]}"
            )
        # Each sequence is independent; map retains deterministic label order.
        # Every label/JPEG still passes the unchanged parser and integrity checks.
        def parse_label(label):
            return parse_sequence(
                dataset_root, split, label, expected_frames=expected_frames,
                window_frames=window_frames, stride_frames=stride_frames, check_images=check_images,
            )
        with ThreadPoolExecutor(max_workers=4) as pool:
            for windows, audit in pool.map(parse_label, labels):
                all_windows.extend(windows)
                sequence_audits.append(audit)
                _assert_directory_identity(dataset_root, dataset_metadata)

    all_windows.sort(
        key=lambda row: (
            SPLIT_RANK[row["split"]],
            row["sequence_number"],
            row["start_frame_index"],
        )
    )
    for ordinal, row in enumerate(all_windows):
        row["ordinal"] = ordinal
        row["sample_id"] = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        validate_candidate(row)
    split_windows = Counter(row["split"] for row in all_windows)
    sealed_sequences = [
        {
            "split": row["split"],
            "sequence": row["sequence"],
            "member_inventory_sha256": row["member_inventory_sha256"],
            "member_count": row["member_count"],
            "jpeg_count": row["jpeg_count"],
            "label_count": row["label_count"],
        }
        for row in sequence_audits
    ]
    inventory_modes = {row["member_inventory_mode"] for row in sequence_audits}
    if len(inventory_modes) != 1:
        raise SourceError("source scan mixed verified and unverified member inventories")
    sealed_members = (
        [member for row in sequence_audits for member in row["member_inventory"]]
        if all(row["member_inventory"] is not None for row in sequence_audits)
        else None
    )
    audit = {
        "sequence_counts": counts,
        "sequence_ids_by_split": {
            split: [
                row["sequence"]
                for row in sequence_audits
                if row["split"] == split
            ]
            for split in SPLITS
        },
        "sequence_count": len(sequence_audits),
        "candidate_windows": len(all_windows),
        "candidate_split_counts": dict(sorted(split_windows.items())),
        "frames_per_sequence": expected_frames,
        "window_frames": window_frames,
        **({"window_stride_frames": stride_frames} if stride_frames is not None and stride_frames != window_frames else {}),
        "person_annotation_rows": sum(row["person_annotation_rows"] for row in sequence_audits),
        "frames_without_annotated_people": sum(
            row["frames_without_annotated_people"] for row in sequence_audits
        ),
        "member_inventory_mode": next(iter(inventory_modes)),
        "sealed_sequence_inventories": sealed_sequences,
        "sealed_member_inventory": sealed_members,
        "sealed_member_inventory_sha256": _complete_inventory_sha256(
            sealed_sequences
        ),
        "sealed_member_count": sum(row["member_count"] for row in sequence_audits),
        "sealed_jpeg_count": sum(row["jpeg_count"] for row in sequence_audits),
        "sealed_label_count": sum(row["label_count"] for row in sequence_audits),
        "source_policy": "official annotated people only; no interpolation or synthesis",
        "display_identity_policy": "observable-first-appearance-v1; raw track ID is join-only",
        "excluded_windows": dict(
            sorted(
                sum(
                    (Counter(row["excluded_windows"]) for row in sequence_audits),
                    Counter(),
                ).items()
            )
        ),
    }
    _assert_directory_identity(dataset_root, dataset_metadata)
    return all_windows, audit


def _archive_member_path(split: str, member_name: str) -> tuple[str, str, int]:
    if "\\" in member_name:
        raise SourceError(f"archive member uses a backslash: {member_name!r}")
    raw_parts = member_name.split("/")
    if any(part in {"", ".", ".."} for part in raw_parts):
        raise SourceError(f"archive member path is unsafe: {member_name!r}")
    path = PurePosixPath(member_name)
    if path.is_absolute():
        raise SourceError(f"archive member path is unsafe: {member_name!r}")
    sequence_positions = [
        index for index, part in enumerate(path.parts) if SEQUENCE_RE.fullmatch(part)
    ]
    if len(sequence_positions) != 1:
        raise SourceError(f"archive member has no unique sequence identity: {member_name!r}")
    suffix = path.parts[sequence_positions[0] :]
    sequence = suffix[0]
    if len(suffix) == 2 and suffix[1] == LABEL_FILENAME:
        return f"{split}/{sequence}/{LABEL_FILENAME}", "label", 0
    if len(suffix) == 2:
        frame_name = suffix[1]
        prefix = ""
    elif len(suffix) == 3 and suffix[1] == "img1":
        frame_name = suffix[2]
        prefix = "img1/"
    else:
        raise SourceError(f"archive member layout is unsupported: {member_name!r}")
    match = _validated_frame_filename(prefix + frame_name)
    return f"{split}/{sequence}/{prefix}{frame_name}", "jpeg", int(match.group(1))


def _capture_one_archive(
    split: str,
    archive_path: Path,
) -> tuple[dict[str, Any], list[tuple[tuple[int, int, int], dict[str, Any]]]]:
    try:
        path = Path(archive_path).resolve(strict=True)
    except OSError as error:
        raise SourceError(f"cannot resolve Task 433 {split} archive: {error}") from error
    parent_fd, parent_metadata = _open_stable_directory(path.parent)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = -1
    try:
        descriptor = os.open(path.name, flags, dir_fd=parent_fd)
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise SourceError(f"Task 433 {split} archive is not an ordinary file")
        archive_digest = hashlib.sha256()
        archive_bytes = 0
        while chunk := os.read(descriptor, 8 * 1024 * 1024):
            archive_digest.update(chunk)
            archive_bytes += len(chunk)
        if archive_bytes != before.st_size:
            raise SourceError(f"Task 433 {split} archive changed while hashing")
        os.lseek(descriptor, 0, os.SEEK_SET)
        leaves: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
        with os.fdopen(os.dup(descriptor), "rb", closefd=True) as archive_file:
            try:
                archive = zipfile.ZipFile(archive_file)
            except zipfile.BadZipFile as error:
                raise SourceError(f"Task 433 {split} archive is not a valid ZIP") from error
            with archive:
                raw_names: set[str] = set()
                for info in archive.infolist():
                    if info.filename in raw_names:
                        raise SourceError(f"duplicate archive member: {info.filename!r}")
                    raw_names.add(info.filename)
                    if info.is_dir():
                        continue
                    if info.flag_bits & 0x1:
                        raise SourceError(
                            f"encrypted archive member is forbidden: {info.filename!r}"
                        )
                    unix_mode = (info.external_attr >> 16) & 0xFFFF
                    if stat.S_IFMT(unix_mode) and not stat.S_ISREG(unix_mode):
                        raise SourceError(
                            f"special archive member is forbidden: {info.filename!r}"
                        )
                    # Official v1.3 archives include one shared release index.
                    # It is archive-bound auxiliary metadata, not a label/JPEG
                    # inventory member. Accept only the exact inspected bytes.
                    if info.filename == "sequences_info.json":
                        if (info.file_size != 20676 or hashlib.sha256(
                            archive.read(info)
                        ).hexdigest() != "ced194d0a75ee25fd2b3ba4dac2505c5edfc2365b507db1fb1e3abdff88db46e"):
                            raise SourceError("unrecognized official archive release index")
                        continue
                    logical_path, kind, member_order = _archive_member_path(
                        split,
                        info.filename,
                    )
                    digest = hashlib.sha256()
                    byte_count = 0
                    with archive.open(info, "r") as source:
                        while chunk := source.read(8 * 1024 * 1024):
                            digest.update(chunk)
                            byte_count += len(chunk)
                    if byte_count != info.file_size:
                        raise SourceError(f"archive member size changed: {info.filename!r}")
                    sequence = PurePosixPath(logical_path).parts[1]
                    leaves.append(
                        (
                            (
                                SPLIT_RANK[split],
                                int(sequence.removeprefix("SNGS-")),
                                member_order,
                            ),
                            {
                                "path": logical_path,
                                "kind": kind,
                                "bytes": byte_count,
                                "sha256": digest.hexdigest(),
                            },
                        )
                    )
        after = os.fstat(descriptor)
        named = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
        _assert_directory_identity(path.parent, parent_metadata)
        if (
            _stat_identity(before) != _stat_identity(after)
            or _stat_identity(after) != _stat_identity(named)
        ):
            raise SourceError(f"Task 433 {split} archive changed during capture")
        return (
            {
                "split": split,
                "file": path.name,
                "bytes": archive_bytes,
                "sha256": archive_digest.hexdigest(),
            },
            leaves,
        )
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        os.close(parent_fd)


def _capture_archive_set(
    archive_paths: Mapping[str, Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if set(archive_paths) != set(SPLITS):
        raise SourceError("Task 433 archive paths must cover train, valid, and test exactly")
    identities: list[dict[str, Any]] = []
    leaves_with_order: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    seen_paths: set[str] = set()
    for split in SPLITS:
        identity, leaves = _capture_one_archive(split, Path(archive_paths[split]))
        identities.append(identity)
        for order, leaf in leaves:
            if leaf["path"] in seen_paths:
                raise SourceError(f"duplicate logical archive member: {leaf['path']!r}")
            seen_paths.add(leaf["path"])
            leaves_with_order.append((order, leaf))
    leaves_with_order.sort(key=lambda item: item[0])
    return identities, [leaf for _order, leaf in leaves_with_order]


def build_manifest(
    dataset_root: Path,
    output_path: Path,
    audit_path: Path,
    *,
    check_images: bool = True,
    archive_paths: Mapping[str, Path] | None = None,
    stride_frames: int | None = None,
) -> dict[str, Any]:
    paths = _publication_paths(output_path, audit_path)
    directory_fd, directory_metadata = _open_stable_directory(
        paths.directory,
        paths.directory_identity,
    )
    try:
        _preflight_publication_entries(paths, directory_fd)
        windows, audit = scan_dataset(dataset_root, check_images=check_images, **({"stride_frames": stride_frames} if stride_frames is not None else {}))
        if archive_paths is None:
            archive_identities = None
        else:
            archive_identities, archive_members = _capture_archive_set(archive_paths)
            if audit["sealed_member_inventory"] != archive_members:
                raise SourceError(
                    "extracted label/JPEG inventory does not exactly match the three archives"
                )
        manifest_bytes = "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in windows
        ).encode("utf-8")
        manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
        audit = {
            **audit,
            "archive_identities": archive_identities,
            "manifest_rows": len(windows),
            "manifest_sha256": manifest_digest,
            "write_policy": WRITE_POLICY,
            "publication": {
                "protocol": PUBLICATION_PROTOCOL,
                "manifest_file": paths.manifest.name,
                "audit_file": paths.audit.name,
                "commit_marker_file": paths.marker.name,
                "state_rule": PUBLICATION_STATE_RULE,
            },
        }
        audit_bytes = _canonical_json_bytes(audit)
        marker = {
            "schema_version": "2.0",
            "protocol": PUBLICATION_PROTOCOL,
            "state": "COMMITTED",
            "manifest": {
                "file": paths.manifest.name,
                "bytes": len(manifest_bytes),
                "sha256": manifest_digest,
            },
            "audit": {
                "file": paths.audit.name,
                "bytes": len(audit_bytes),
                "sha256": hashlib.sha256(audit_bytes).hexdigest(),
            },
        }
        marker_bytes = _canonical_json_bytes(marker)
        _assert_directory_identity(paths.directory, directory_metadata)
        _commit_publication(
            paths,
            directory_fd,
            manifest_bytes,
            audit_bytes,
            marker_bytes,
        )
        _verify_manifest_publication(
            paths,
            directory_fd,
            trusted_sequence_ids_by_split=audit["sequence_ids_by_split"],
        )
        _assert_directory_identity(paths.directory, directory_metadata)
        return audit
    finally:
        os.close(directory_fd)


def _canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _freeze_json(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType(
            {str(key): _freeze_json(nested) for key, nested in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze_json(nested) for nested in value)
    return value


def _publication_paths(output_path: Path, audit_path: Path) -> _PublicationPaths:
    """Freeze three distinct publication names in one existing directory."""

    canonical: dict[str, Path] = {}
    parents: dict[str, Path] = {}
    parent_identities: dict[str, tuple[int, int, int]] = {}
    for label, destination in (("manifest", Path(output_path)), ("audit", Path(audit_path))):
        if ".." in destination.parts or destination.name in {"", ".", ".."}:
            raise SourceError(f"unsafe Task 433 {label} publication path: {destination}")
        try:
            parent = destination.parent.resolve(strict=True)
        except (FileNotFoundError, NotADirectoryError, RuntimeError, OSError) as error:
            raise SourceError(
                f"Task 433 {label} publication directory is not traversable"
            ) from error
        try:
            parent_metadata = os.stat(parent, follow_symlinks=False)
        except OSError as error:
            raise SourceError(
                f"Task 433 {label} publication directory cannot be inspected"
            ) from error
        if not stat.S_ISDIR(parent_metadata.st_mode):
            raise SourceError(
                f"Task 433 {label} publication parent is not a directory"
            )
        parents[label] = parent
        parent_identities[label] = _directory_identity(parent_metadata)
        canonical[label] = parent / destination.name
    if parents["manifest"] != parents["audit"]:
        raise SourceError(
            "manifest and audit must share one canonical directory for marker publication"
        )
    if parent_identities["manifest"] != parent_identities["audit"]:
        raise SourceError(
            "publication directory identity changed while resolving destinations"
        )
    marker = parents["manifest"] / f"{canonical['manifest'].name}.commit.json"
    if len({canonical["manifest"], canonical["audit"], marker}) != 3:
        raise SourceError("manifest, audit, and commit marker paths must be distinct")
    return _PublicationPaths(
        directory=parents["manifest"],
        directory_identity=parent_identities["manifest"],
        manifest=canonical["manifest"],
        audit=canonical["audit"],
        marker=marker,
    )


def publication_marker_path(output_path: Path, audit_path: Path) -> Path:
    """Return the only directory entry that commits a publication."""

    return _publication_paths(output_path, audit_path).marker


def _preflight_publication_entries(paths: _PublicationPaths, directory_fd: int) -> None:
    """Reject unsafe existing entries before expensive source inspection."""

    for destination in (paths.manifest, paths.audit, paths.marker):
        try:
            mode = os.stat(
                destination.name,
                dir_fd=directory_fd,
                follow_symlinks=False,
            ).st_mode
        except FileNotFoundError:
            continue
        except OSError as error:
            raise FileExistsError(
                f"cannot safely inspect publication destination: {destination}"
            ) from error
        if not stat.S_ISREG(mode):
            raise FileExistsError(
                f"publication destination must be a regular file: {destination}"
            )


def _read_regular_file(directory_fd: int, destination: Path) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(destination.name, flags, dir_fd=directory_fd)
    except FileNotFoundError:
        raise
    except OSError as error:
        raise FileExistsError(
            f"cannot safely verify publication destination: {destination}"
        ) from error
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise FileExistsError(
                f"publication destination is not a regular file: {destination}"
            )
        before = _stat_identity(metadata)
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            content = handle.read()
        after = os.fstat(descriptor)
        named = os.stat(
            destination.name,
            dir_fd=directory_fd,
            follow_symlinks=False,
        )
        if (
            before != _stat_identity(after)
            or _stat_identity(after) != _stat_identity(named)
            or len(content) != after.st_size
        ):
            raise FileExistsError(
                f"publication destination changed while reading: {destination}"
            )
        return content
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _verify_exact_file(directory_fd: int, destination: Path, content: bytes) -> None:
    observed = _read_regular_file(directory_fd, destination)
    if observed != content:
        raise FileExistsError(
            f"refusing conflicting create-only publication file: {destination}"
        )


def _staging_prefix(destination: Path, content: bytes) -> str:
    digest = hashlib.sha256(content).hexdigest()
    return f".{destination.name}.{digest}."


def _create_or_verify_file(directory_fd: int, destination: Path, content: bytes) -> None:
    """Create one formal file or reuse only an exact interrupted-run copy.

    The random staging name is deliberately never unlinked automatically.  A
    pathname can be replaced between any identity check and ``unlink(2)``;
    retaining an explicitly untrusted hidden residue is safer than deleting an
    inode that may belong to another publisher.
    """

    try:
        os.stat(destination.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        _verify_exact_file(directory_fd, destination, content)
        return
    prefix = f"{_staging_prefix(destination, content)}{os.getpid()}."
    descriptor = -1
    temporary_name = ""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    for _attempt in range(128):
        temporary_name = f"{prefix}{secrets.token_hex(12)}.tmp"
        try:
            descriptor = os.open(
                temporary_name,
                flags,
                0o600,
                dir_fd=directory_fd,
            )
            break
        except FileExistsError:
            continue
    if descriptor < 0:
        raise SourceError(f"cannot allocate publication staging file for {destination}")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(
                temporary_name,
                destination.name,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
                follow_symlinks=False,
            )
        except FileExistsError:
            _verify_exact_file(directory_fd, destination, content)
        else:
            os.fsync(directory_fd)
            _verify_exact_file(directory_fd, destination, content)
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _commit_publication(
    paths: _PublicationPaths,
    directory_fd: int,
    manifest_bytes: bytes,
    audit_bytes: bytes,
    marker_bytes: bytes,
) -> None:
    """Recover or publish two payloads with the marker as atomic commit point."""

    # The already-bound directory descriptor both serializes compliant
    # publishers and anchors every read/link against parent swaps.
    fcntl.flock(directory_fd, fcntl.LOCK_EX)
    try:
        try:
            os.stat(paths.marker.name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            marker_exists = False
        else:
            marker_exists = True
        if marker_exists:
            _verify_exact_file(directory_fd, paths.marker, marker_bytes)
            try:
                _verify_exact_file(directory_fd, paths.manifest, manifest_bytes)
                _verify_exact_file(directory_fd, paths.audit, audit_bytes)
            except FileNotFoundError as error:
                raise SourceError(
                    "committed Task 433 publication is missing a bound payload"
                ) from error
            return

        for destination, content in (
            (paths.manifest, manifest_bytes),
            (paths.audit, audit_bytes),
        ):
            try:
                os.stat(destination.name, dir_fd=directory_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            else:
                _verify_exact_file(directory_fd, destination, content)

        _create_or_verify_file(directory_fd, paths.manifest, manifest_bytes)
        _create_or_verify_file(directory_fd, paths.audit, audit_bytes)
        _create_or_verify_file(directory_fd, paths.marker, marker_bytes)

        _verify_exact_file(directory_fd, paths.manifest, manifest_bytes)
        _verify_exact_file(directory_fd, paths.audit, audit_bytes)
        _verify_exact_file(directory_fd, paths.marker, marker_bytes)
    finally:
        fcntl.flock(directory_fd, fcntl.LOCK_UN)


_AUDIT_KEYS = frozenset(
    {
        "sequence_counts",
        "sequence_ids_by_split",
        "sequence_count",
        "candidate_windows",
        "candidate_split_counts",
        "frames_per_sequence",
        "window_frames",
        "person_annotation_rows",
        "frames_without_annotated_people",
        "member_inventory_mode",
        "sealed_sequence_inventories",
        "sealed_member_inventory",
        "sealed_member_inventory_sha256",
        "sealed_member_count",
        "sealed_jpeg_count",
        "sealed_label_count",
        "archive_identities",
        "source_policy",
        "display_identity_policy",
        "excluded_windows",
        "manifest_rows",
        "manifest_sha256",
        "write_policy",
        "publication",
    }
)
_EXCLUSION_REASONS = frozenset(
    {
        "ambiguous_observable_display_identity",
        "unresolvable_jersey_tag_layout",
        "unusable_person_geometry",
    }
)


def _require_exact_keys(value: Any, expected: frozenset[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != set(expected):
        observed = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise SourceError(f"Task 433 {label} has wrong exact schema: {observed!r}")


def _nonnegative_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SourceError(f"Task 433 {label} must be a non-negative integer")
    return value


def _validated_sequence_authority(
    value: Any,
    label: str,
) -> dict[str, tuple[str, ...]]:
    """Validate one complete, canonically ordered split/sequence allowlist."""

    if not isinstance(value, dict) or set(value) != set(SPLITS):
        raise SourceError(f"Task 433 {label} must cover every frozen split")
    result: dict[str, tuple[str, ...]] = {}
    for split in SPLITS:
        sequence_ids = value[split]
        if not isinstance(sequence_ids, (list, tuple)):
            raise SourceError(f"Task 433 {label}.{split} must be an ordered list")
        if any(
            not isinstance(sequence, str)
            or (match := SEQUENCE_RE.fullmatch(sequence)) is None
            or int(match.group(1)) == 0
            for sequence in sequence_ids
        ):
            raise SourceError(
                f"Task 433 {label}.{split} contains a noncanonical sequence ID"
            )
        canonical = tuple(
            sorted(sequence_ids, key=lambda sequence: int(sequence.removeprefix("SNGS-")))
        )
        if tuple(sequence_ids) != canonical or len(set(sequence_ids)) != len(sequence_ids):
            raise SourceError(
                f"Task 433 {label}.{split} is not unique numeric sequence order"
            )
        if len(sequence_ids) != EXPECTED_SEQUENCE_COUNTS[split]:
            raise SourceError(
                f"Task 433 {label}.{split} does not contain the frozen "
                f"{EXPECTED_SEQUENCE_COUNTS[split]} sequence identities"
            )
        result[split] = canonical
    return result


def _sequence_authority_sha256(value: Mapping[str, tuple[str, ...]]) -> str:
    payload = {
        "sequence_ids_by_split": {
            split: list(value[split])
            for split in SPLITS
        }
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _trusted_source_identity_sha256(
    *,
    sequence_ids_by_split: Mapping[str, tuple[str, ...]],
    archive_identities: tuple[Mapping[str, Any], ...],
    member_inventory: Mapping[str, Any],
) -> str:
    return _canonical_digest(
        {
            "sequence_ids_by_split": {
                split: list(sequence_ids_by_split[split]) for split in SPLITS
            },
            "archive_identities": [dict(row) for row in archive_identities],
            "member_inventory": dict(member_inventory),
        }
    )


def _validated_archive_identities(value: Any) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, list) or len(value) != len(SPLITS):
        raise SourceError("Task 433 source authority must bind exactly three archives")
    archives: list[Mapping[str, Any]] = []
    for expected_split, row in zip(SPLITS, value, strict=True):
        if not isinstance(row, dict) or set(row) != {"split", "file", "bytes", "sha256"}:
            raise SourceError("Task 433 archive identity has a non-exact schema")
        size = row["bytes"]
        filename = row["file"]
        digest = row["sha256"]
        if row["split"] != expected_split:
            raise SourceError("Task 433 archive identities are not in frozen split order")
        if (
            not isinstance(filename, str)
            or not filename
            or PurePosixPath(filename).name != filename
            or not filename.lower().endswith(".zip")
        ):
            raise SourceError("Task 433 archive identity has an unsafe filename")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise SourceError("Task 433 archive identity has an invalid byte count")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise SourceError("Task 433 archive identity has an invalid SHA-256")
        archives.append(MappingProxyType(dict(row)))
    return tuple(archives)


def _validated_trusted_member_inventory(value: Any) -> dict[str, Any]:
    expected_keys = {
        "schema_version",
        "sha256",
        "member_count",
        "jpeg_count",
        "label_count",
    }
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise SourceError("Task 433 trusted member inventory has a non-exact schema")
    if value["schema_version"] != SEALED_MEMBER_INVENTORY_SCHEMA:
        raise SourceError("Task 433 trusted member inventory schema is unsupported")
    if (
        not isinstance(value["sha256"], str)
        or re.fullmatch(r"[0-9a-f]{64}", value["sha256"]) is None
    ):
        raise SourceError("Task 433 trusted member inventory has an invalid SHA-256")
    expected_counts = {
        "member_count": EXPECTED_MEMBER_COUNT,
        "jpeg_count": EXPECTED_JPEG_COUNT,
        "label_count": EXPECTED_LABEL_COUNT,
    }
    for field, expected in expected_counts.items():
        if (
            not isinstance(value[field], int)
            or isinstance(value[field], bool)
            or value[field] != expected
        ):
            raise SourceError(f"Task 433 trusted member inventory {field} is invalid")
    return dict(value)


def _committed_source_authority() -> _TrustedSourceAuthority:
    """Load archive, sequence, and complete extracted-member trust roots."""

    try:
        contract = json.loads(
            SOURCE_IDENTITY_CONTRACT_PATH.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise SourceError("cannot read committed Task 433 source identity contract") from error
    expected_keys = {
        "schema_version",
        "source_status",
        "trusted_sequence_ids_by_split",
        "trusted_sequence_identity_sha256",
        "trusted_archive_identities",
        "trusted_member_inventory",
        "trusted_source_identity_sha256",
        "basis",
    }
    if (
        not isinstance(contract, dict)
        or set(contract) != expected_keys
        or contract.get("schema_version") != SOURCE_IDENTITY_CONTRACT_SCHEMA
        or not isinstance(contract.get("basis"), str)
        or not contract["basis"]
    ):
        raise SourceError("invalid committed Task 433 source identity contract")
    status = contract["source_status"]
    trusted = contract["trusted_sequence_ids_by_split"]
    digest = contract["trusted_sequence_identity_sha256"]
    archives = contract["trusted_archive_identities"]
    member_inventory = contract["trusted_member_inventory"]
    source_digest = contract["trusted_source_identity_sha256"]
    if status == "BLOCKED":
        if any(
            value is not None
            for value in (trusted, digest, archives, member_inventory, source_digest)
        ):
            raise SourceError(
                "blocked Task 433 source identity contract cannot claim an authority"
            )
        raise SourceError(
            "BLOCKED_SOURCE_PREFLIGHT: the committed Task 433 contract has no "
            "reviewed exact split/sequence identity allowlist"
        )
    if status != "PASS":
        raise SourceError("unsupported Task 433 source identity contract status")
    authority = _validated_sequence_authority(
        trusted,
        "committed sequence identity authority",
    )
    if (
        not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or digest != _sequence_authority_sha256(authority)
    ):
        raise SourceError("Task 433 committed sequence identity digest is invalid")
    validated_archives = _validated_archive_identities(archives)
    validated_inventory = _validated_trusted_member_inventory(member_inventory)
    if (
        not isinstance(source_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", source_digest) is None
        or source_digest
        != _trusted_source_identity_sha256(
            sequence_ids_by_split=authority,
            archive_identities=validated_archives,
            member_inventory=validated_inventory,
        )
    ):
        raise SourceError("Task 433 combined trusted source identity digest is invalid")
    return _TrustedSourceAuthority(
        sequence_ids_by_split=MappingProxyType(authority),
        archive_identities=validated_archives,
        member_inventory_sha256=validated_inventory["sha256"],
        member_count=validated_inventory["member_count"],
        jpeg_count=validated_inventory["jpeg_count"],
        label_count=validated_inventory["label_count"],
    )


def _committed_sequence_authority() -> dict[str, tuple[str, ...]]:
    """Compatibility accessor; production validation uses the complete authority."""

    return dict(_committed_source_authority().sequence_ids_by_split)


def _parse_manifest_snapshot(manifest_bytes: bytes) -> list[dict[str, Any]]:
    if manifest_bytes and not manifest_bytes.endswith(b"\n"):
        raise SourceError("Task 433 manifest must end with one complete JSONL row")
    candidates: list[dict[str, Any]] = []
    try:
        text = manifest_bytes.decode("utf-8")
        lines = text.splitlines()
        previous_order: tuple[int, int, int] | None = None
        sequence_bindings: dict[tuple[str, str], tuple[str, str]] = {}
        logical_ids: set[str] = set()
        for ordinal, line in enumerate(lines):
            candidate = json.loads(line)
            if not isinstance(candidate, dict):
                raise SourceError(f"Task 433 manifest row {ordinal} is not an object")
            validate_candidate(candidate)
            candidate_ordinal = candidate.get("ordinal")
            if (
                not isinstance(candidate_ordinal, int)
                or isinstance(candidate_ordinal, bool)
                or candidate_ordinal != ordinal
            ):
                raise SourceError(
                    f"Task 433 manifest row {ordinal} has a noncontiguous ordinal"
                )
            if candidate.get("split") not in SPLITS:
                raise SourceError(f"Task 433 manifest row {ordinal} has an invalid split")
            expected_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
            if candidate.get("sample_id") != expected_id:
                raise SourceError(
                    f"Task 433 manifest row {ordinal} has a noncanonical sample ID"
                )
            canonical = json.dumps(
                candidate, sort_keys=True, separators=(",", ":")
            )
            if line != canonical:
                raise SourceError(f"Task 433 manifest row {ordinal} is not canonical JSON")
            order = (
                SPLIT_RANK[candidate["split"]],
                candidate["sequence_number"],
                candidate["start_frame_index"],
            )
            if previous_order is not None and order <= previous_order:
                raise SourceError(
                    f"Task 433 manifest row {ordinal} violates deterministic source order"
                )
            previous_order = order
            if candidate["logical_source_id"] in logical_ids:
                raise SourceError(f"Task 433 manifest row {ordinal} repeats a logical source")
            logical_ids.add(candidate["logical_source_id"])
            sequence_key = (candidate["split"], candidate["sequence"])
            binding = (candidate["label_path"], candidate["label_sha256"])
            if sequence_key in sequence_bindings and sequence_bindings[sequence_key] != binding:
                raise SourceError(
                    f"Task 433 manifest row {ordinal} changes one sequence's label binding"
                )
            sequence_bindings[sequence_key] = binding
            candidates.append(candidate)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        if isinstance(error, SourceError):
            raise
        raise SourceError("invalid Task 433 manifest JSONL") from error
    return candidates


def _validate_candidate_member_bindings(
    candidates: list[dict[str, Any]],
    sealed_members_by_sequence: Mapping[tuple[str, str], list[dict[str, Any]]],
) -> None:
    """Bind every candidate label/window digest to the sealed audit leaves."""

    for candidate in candidates:
        sequence_key = (candidate["split"], candidate["sequence"])
        members = sealed_members_by_sequence.get(sequence_key)
        if members is None or len(members) != EXPECTED_FRAMES_PER_SEQUENCE + 1:
            raise SourceError("Task 433 candidate has no complete sealed sequence inventory")
        label_member = members[0]
        if (
            label_member["path"] != candidate["label_path"]
            or label_member["sha256"] != candidate["label_sha256"]
        ):
            raise SourceError("Task 433 candidate label digest does not match its sealed leaf")
        start = candidate["start_frame_index"]
        end = candidate["end_frame_index_exclusive"]
        frame_members = members[start + 1 : end + 1]
        if len(frame_members) != WINDOW_FRAMES:
            raise SourceError("Task 433 candidate has an incomplete sealed frame window")
        if (
            frame_members[0]["path"] != candidate["first_frame"]
            or frame_members[-1]["path"] != candidate["last_frame"]
        ):
            raise SourceError("Task 433 candidate endpoints do not match sealed JPEG leaves")
        observed_digest = _window_member_inventory_sha256(
            [
                {"path": member["path"], "sha256": member["sha256"]}
                for member in frame_members
            ]
        )
        if observed_digest != candidate["frame_member_inventory_sha256"]:
            raise SourceError(
                "Task 433 candidate frame digest does not match its 150 sealed JPEG leaves"
            )


def _validate_audit_snapshot(
    audit: Any,
    audit_bytes: bytes,
    manifest_bytes: bytes,
    candidates: list[dict[str, Any]],
    paths: _PublicationPaths,
    trusted_sequence_ids_by_split: Mapping[str, tuple[str, ...]],
    trusted_source_authority: _TrustedSourceAuthority | None = None,
) -> None:
    _require_exact_keys(audit, _AUDIT_KEYS | ({"window_stride_frames"} if "window_stride_frames" in audit else set()), "publication audit")
    if audit_bytes != _canonical_json_bytes(audit):
        raise SourceError("Task 433 publication audit is not canonical JSON")
    expected_publication = {
        "protocol": PUBLICATION_PROTOCOL,
        "manifest_file": paths.manifest.name,
        "audit_file": paths.audit.name,
        "commit_marker_file": paths.marker.name,
        "state_rule": PUBLICATION_STATE_RULE,
    }
    if audit["write_policy"] != WRITE_POLICY or audit["publication"] != expected_publication:
        raise SourceError("Task 433 publication audit has a false publication contract")
    for field in (
        "sequence_count",
        "candidate_windows",
        "frames_per_sequence",
        "window_frames",
        "person_annotation_rows",
        "frames_without_annotated_people",
        "manifest_rows",
        "sealed_member_count",
        "sealed_jpeg_count",
        "sealed_label_count",
    ):
        _nonnegative_int(audit[field], field)
    if (
        not isinstance(audit["member_inventory_mode"], str)
        or not audit["member_inventory_mode"]
        or not isinstance(audit["sealed_member_inventory_sha256"], str)
        or re.fullmatch(r"[0-9a-f]{64}", audit["sealed_member_inventory_sha256"])
        is None
    ):
        raise SourceError("Task 433 sealed member inventory header is invalid")
    for field in ("sequence_counts", "candidate_split_counts"):
        value = audit[field]
        if not isinstance(value, dict) or any(
            key not in SPLITS or _nonnegative_int(count, f"{field}.{key}") < 0
            for key, count in value.items()
        ):
            raise SourceError(f"Task 433 {field} is invalid")
    if set(audit["sequence_counts"]) != set(SPLITS):
        raise SourceError("Task 433 sequence_counts must cover every split")
    audit_sequence_ids = _validated_sequence_authority(
        audit["sequence_ids_by_split"],
        "publication audit sequence_ids_by_split",
    )
    if audit_sequence_ids != dict(trusted_sequence_ids_by_split):
        raise SourceError(
            "Task 433 publication sequence identities do not match the reviewed authority"
        )
    if any(
        audit["sequence_counts"][split] != len(audit_sequence_ids[split])
        for split in SPLITS
    ):
        raise SourceError("Task 433 sequence identity/count census is inconsistent")
    sealed_sequences = audit["sealed_sequence_inventories"]
    if not isinstance(sealed_sequences, list):
        raise SourceError("Task 433 sealed sequence inventory must be an ordered list")
    expected_sequence_order = [
        (split, sequence)
        for split in SPLITS
        for sequence in audit_sequence_ids[split]
    ]
    observed_sequence_order: list[tuple[str, str]] = []
    for row in sealed_sequences:
        if not isinstance(row, dict) or set(row) != {
            "split",
            "sequence",
            "member_inventory_sha256",
            "member_count",
            "jpeg_count",
            "label_count",
        }:
            raise SourceError("Task 433 sealed sequence inventory has a non-exact schema")
        if (
            not isinstance(row["member_inventory_sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", row["member_inventory_sha256"]) is None
            or row["member_count"] != EXPECTED_FRAMES_PER_SEQUENCE + 1
            or row["jpeg_count"] != EXPECTED_FRAMES_PER_SEQUENCE
            or row["label_count"] != 1
            or any(
                isinstance(row[field], bool) or not isinstance(row[field], int)
                for field in ("member_count", "jpeg_count", "label_count")
            )
        ):
            raise SourceError("Task 433 sealed sequence inventory values are invalid")
        observed_sequence_order.append((row["split"], row["sequence"]))
    if observed_sequence_order != expected_sequence_order:
        raise SourceError("Task 433 sealed sequence inventory order/coverage is invalid")
    if audit["sealed_member_inventory_sha256"] != _complete_inventory_sha256(
        sealed_sequences
    ):
        raise SourceError("Task 433 sealed member inventory digest is inconsistent")
    sealed_counts = {
        "sealed_member_count": sum(row["member_count"] for row in sealed_sequences),
        "sealed_jpeg_count": sum(row["jpeg_count"] for row in sealed_sequences),
        "sealed_label_count": sum(row["label_count"] for row in sealed_sequences),
    }
    if any(audit[field] != count for field, count in sealed_counts.items()):
        raise SourceError("Task 433 sealed member inventory counts are inconsistent")
    sealed_members = audit["sealed_member_inventory"]
    sealed_members_by_sequence: dict[
        tuple[str, str], list[dict[str, Any]]
    ] = {}
    if sealed_members is not None:
        if not isinstance(sealed_members, list):
            raise SourceError("Task 433 sealed member inventory must be a list or null")
        cursor = 0
        for sequence_row in sealed_sequences:
            count = sequence_row["member_count"]
            members = sealed_members[cursor : cursor + count]
            cursor += count
            if len(members) != count:
                raise SourceError("Task 433 sealed member inventory is truncated")
            prefix = f"{sequence_row['split']}/{sequence_row['sequence']}/"
            for member_index, member in enumerate(members):
                if not isinstance(member, dict) or set(member) != {
                    "path",
                    "kind",
                    "bytes",
                    "sha256",
                }:
                    raise SourceError("Task 433 sealed member row has a non-exact schema")
                if (
                    not isinstance(member["bytes"], int)
                    or isinstance(member["bytes"], bool)
                    or member["bytes"] <= 0
                    or not isinstance(member["sha256"], str)
                    or re.fullmatch(r"[0-9a-f]{64}", member["sha256"]) is None
                    or not isinstance(member["path"], str)
                    or not member["path"].startswith(prefix)
                ):
                    raise SourceError("Task 433 sealed member row has invalid values")
                if member_index == 0:
                    if member["kind"] != "label" or member["path"] != prefix + LABEL_FILENAME:
                        raise SourceError("Task 433 sequence seal must begin with its label")
                else:
                    expected_frame = member_index
                    accepted_paths = {
                        prefix + f"{expected_frame:06d}.jpg",
                        prefix + "img1/" + f"{expected_frame:06d}.jpg",
                    }
                    if member["kind"] != "jpeg" or member["path"] not in accepted_paths:
                        raise SourceError("Task 433 sequence seal has a noncanonical JPEG row")
            if _member_inventory_sha256(members) != sequence_row["member_inventory_sha256"]:
                raise SourceError("Task 433 sequence member seal does not match its leaves")
            sealed_members_by_sequence[
                (sequence_row["split"], sequence_row["sequence"])
            ] = members
        if cursor != len(sealed_members):
            raise SourceError("Task 433 sealed member inventory has excess rows")
        if len(sealed_members) != audit["sealed_member_count"]:
            raise SourceError("Task 433 sealed member inventory count is false")
        _validate_candidate_member_bindings(candidates, sealed_members_by_sequence)
    if trusted_source_authority is not None:
        if audit["member_inventory_mode"] != SEALED_MEMBER_INVENTORY_MODE:
            raise SourceError("Task 433 production publication lacks byte-sealed Raw inventory")
        if (
            audit["sealed_member_inventory_sha256"]
            != trusted_source_authority.member_inventory_sha256
            or audit["sealed_member_count"] != trusted_source_authority.member_count
            or audit["sealed_jpeg_count"] != trusted_source_authority.jpeg_count
            or audit["sealed_label_count"] != trusted_source_authority.label_count
        ):
            raise SourceError("Task 433 publication does not match committed member authority")
        if sealed_members is None:
            raise SourceError("Task 433 production publication omits sealed member leaves")
        trusted_archives = [dict(row) for row in trusted_source_authority.archive_identities]
        if audit["archive_identities"] != trusted_archives:
            raise SourceError("Task 433 publication does not match committed archive identities")
    elif audit["archive_identities"] is not None:
        _validated_archive_identities(audit["archive_identities"])
    exclusions = audit["excluded_windows"]
    if not isinstance(exclusions, dict) or any(
        not isinstance(reason, str)
        or not reason
        or reason not in _EXCLUSION_REASONS
        or _nonnegative_int(count, f"excluded_windows.{reason}") < 0
        for reason, count in exclusions.items()
    ):
        raise SourceError("Task 433 excluded_windows is invalid")
    if audit["sequence_count"] != sum(audit["sequence_counts"].values()):
        raise SourceError("Task 433 sequence aggregate is inconsistent")
    if audit["sequence_counts"] != EXPECTED_SEQUENCE_COUNTS:
        raise SourceError("Task 433 publication does not bind the frozen source census")
    if (
        audit["frames_per_sequence"] != EXPECTED_FRAMES_PER_SEQUENCE
        or audit["window_frames"] != WINDOW_FRAMES
    ):
        raise SourceError("Task 433 publication has a non-frozen temporal census")
    starts = window_starts(EXPECTED_FRAMES_PER_SEQUENCE, WINDOW_FRAMES, audit.get("window_stride_frames", WINDOW_FRAMES))
    if any(row["start_frame_index"] not in starts for row in candidates):
        raise SourceError("candidate does not match sealed sliding-window stride")
    expected_source_windows = sum(EXPECTED_SEQUENCE_COUNTS.values()) * len(starts)
    if audit["candidate_windows"] + sum(exclusions.values()) != expected_source_windows:
        raise SourceError("Task 433 accepted/excluded window census is inconsistent")
    if audit["frames_without_annotated_people"] > (
        audit["sequence_count"] * audit["frames_per_sequence"]
    ):
        raise SourceError("Task 433 empty-frame aggregate exceeds the source timeline")
    expected_split_counts = dict(
        sorted(Counter(row["split"] for row in candidates).items())
    )
    if audit["candidate_split_counts"] != expected_split_counts:
        raise SourceError("Task 433 candidate split aggregate is inconsistent")
    if any(
        count > EXPECTED_SEQUENCE_COUNTS[split] * len(starts)
        for split, count in audit["candidate_split_counts"].items()
    ):
        raise SourceError("Task 433 candidate split count exceeds its source census")
    candidate_sequence_ids = {
        split: tuple(
            sorted(
                {
                    row["sequence"]
                    for row in candidates
                    if row["split"] == split
                },
                key=lambda sequence: int(sequence.removeprefix("SNGS-")),
            )
        )
        for split in SPLITS
    }
    if any(
        not set(candidate_sequence_ids[split]).issubset(audit_sequence_ids[split])
        for split in SPLITS
    ):
        raise SourceError("Task 433 candidate sequence is outside the reviewed authority")
    if (
        audit["manifest_rows"] != len(candidates)
        or audit["candidate_windows"] != len(candidates)
        or audit["manifest_sha256"] != hashlib.sha256(manifest_bytes).hexdigest()
    ):
        raise SourceError("Task 433 manifest audit binding is inconsistent")
    validate_annotation_aggregate(
        audit["person_annotation_rows"],
        sum(row["person_annotation_rows"] for row in candidates),
        audit.get("window_stride_frames", WINDOW_FRAMES),
    )
    if audit["source_policy"] != (
        "official annotated people only; no interpolation or synthesis"
    ) or audit["display_identity_policy"] != (
        "observable-first-appearance-v1; raw track ID is join-only"
    ):
        raise SourceError("Task 433 source or display identity policy changed")


def _verify_manifest_publication(
    paths: _PublicationPaths,
    directory_fd: int,
    *,
    trusted_sequence_ids_by_split: Any,
    trusted_source_authority: _TrustedSourceAuthority | None = None,
) -> VerifiedManifestPublication:
    """Verify a complete snapshot through one already-bound directory handle."""

    trusted_sequence_ids = _validated_sequence_authority(
        trusted_sequence_ids_by_split,
        "trusted sequence identity authority",
    )
    fcntl.flock(directory_fd, fcntl.LOCK_SH)
    try:
        try:
            marker_bytes = _read_regular_file(directory_fd, paths.marker)
        except FileNotFoundError as error:
            raise SourceError(
                "Task 433 payloads are not published without a commit marker"
            ) from error
        try:
            marker = json.loads(marker_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
            raise SourceError("invalid Task 433 publication commit marker") from error
        _require_exact_keys(
            marker,
            frozenset({"schema_version", "protocol", "state", "manifest", "audit"}),
            "publication marker",
        )
        for label in ("manifest", "audit"):
            _require_exact_keys(
                marker[label],
                frozenset({"file", "bytes", "sha256"}),
                f"publication marker {label} binding",
            )
        try:
            manifest_bytes = _read_regular_file(directory_fd, paths.manifest)
            audit_bytes = _read_regular_file(directory_fd, paths.audit)
        except FileNotFoundError as error:
            raise SourceError(
                "committed Task 433 publication is missing a bound payload"
            ) from error
        expected_marker = {
            "schema_version": "2.0",
            "protocol": PUBLICATION_PROTOCOL,
            "state": "COMMITTED",
            "manifest": {
                "file": paths.manifest.name,
                "bytes": len(manifest_bytes),
                "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            },
            "audit": {
                "file": paths.audit.name,
                "bytes": len(audit_bytes),
                "sha256": hashlib.sha256(audit_bytes).hexdigest(),
            },
        }
        if marker != expected_marker or marker_bytes != _canonical_json_bytes(expected_marker):
            raise SourceError("Task 433 marker or payload binding is not exact")
        candidates = _parse_manifest_snapshot(manifest_bytes)
        try:
            audit = json.loads(audit_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
            raise SourceError("invalid Task 433 publication audit JSON") from error
        _validate_audit_snapshot(
            audit,
            audit_bytes,
            manifest_bytes,
            candidates,
            paths,
            trusted_sequence_ids,
            trusted_source_authority,
        )
        return VerifiedManifestPublication(
            marker_path=paths.marker,
            manifest_path=paths.manifest,
            audit_path=paths.audit,
            marker_bytes=marker_bytes,
            manifest_bytes=manifest_bytes,
            audit_bytes=audit_bytes,
            marker=_freeze_json(marker),
            audit=_freeze_json(audit),
            candidates=tuple(_freeze_json(candidate) for candidate in candidates),
        )
    finally:
        fcntl.flock(directory_fd, fcntl.LOCK_UN)


def verify_manifest_publication(
    output_path: Path,
    audit_path: Path,
) -> VerifiedManifestPublication:
    """Accept only a complete marker-bound Task 433 publication."""

    trusted_source_authority = _committed_source_authority()
    trusted_sequence_ids = dict(trusted_source_authority.sequence_ids_by_split)
    paths = _publication_paths(output_path, audit_path)
    directory_fd, directory_metadata = _open_stable_directory(
        paths.directory,
        paths.directory_identity,
    )
    try:
        snapshot = _verify_manifest_publication(
            paths,
            directory_fd,
            trusted_sequence_ids_by_split=trusted_sequence_ids,
            trusted_source_authority=trusted_source_authority,
        )
        _assert_directory_identity(paths.directory, directory_metadata)
        return snapshot
    finally:
        os.close(directory_fd)

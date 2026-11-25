"""Immutable remote census of the complete official TartanAir lcam_front set."""

from __future__ import annotations

import hashlib
import io
import re
import stat
import zipfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

import requests
from PIL import Image, UnidentifiedImageError

from .config import DEFAULT_CONFIG, PipelineConfig
from .http_range import HTTPRangeReader, probe_http_object
from .privacy import PrivacyTechnicalScanner, screen_record
from .source import (
    SOURCE_TARTANAIR,
    TARTANAIR_DATA_REVISION,
    TARTANAIR_MANIFEST_BYTES,
    TARTANAIR_MANIFEST_LINE_COUNT,
    TARTANAIR_MANIFEST_SHA256,
    TARTANAIR_MANIFEST_URI,
    canonical_json,
    sha256_file,
)
from .tartanair import CAMERA_NAME, POSE_CONVERSION, POSE_FORMAT, parse_tartanair_pose_text
from .trajectory import project_camera_trajectory, select_best_window_start

CENSUS_SCHEMA = "task305-tartanair-remote-census/1"
OFFICIAL_OBJECT_BASE = (
    "https://airlab-cloud.andrew.cmu.edu:8080/swift/v1/"
    "AUTH_ac8533a83cff4d48bc8c608ad222d330/tartanair_v2"
)
MANIFEST_ROW = re.compile(r"^(\S+) ([0-9]+(?:\.[0-9]+)?) G$")
ARCHIVE_PATH = re.compile(
    r"^([^/]+)/(Data_(?:easy|hard))/image_lcam_front\.zip$"
)
TRAJECTORY_NAME = re.compile(r"^P[0-9]{3}$")
CENSUS_MAX_ZIP_ENTRIES = 250_000
CENSUS_MAX_UNCOMPRESSED_BYTES = 250_000_000_000


@dataclass(frozen=True)
class ManifestArchive:
    line_number: int
    row: str
    official_path: str
    declared_bytes: int
    environment: str
    difficulty: str

    @property
    def url(self) -> str:
        return f"{OFFICIAL_OBJECT_BASE}/{quote(self.official_path, safe='/')}"

    @property
    def logical_prefix(self) -> str:
        return f"{self.environment}/{self.difficulty}"


def parse_pinned_lcam_front_manifest(path: str | Path) -> tuple[ManifestArchive, ...]:
    manifest = Path(path)
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("official manifest must be a regular file")
    if manifest.stat().st_size != TARTANAIR_MANIFEST_BYTES:
        raise ValueError("official manifest byte count is not frozen")
    if sha256_file(manifest) != TARTANAIR_MANIFEST_SHA256:
        raise ValueError("official manifest SHA-256 is not frozen")
    lines = manifest.read_text(encoding="utf-8").splitlines()
    if len(lines) != TARTANAIR_MANIFEST_LINE_COUNT:
        raise ValueError("official manifest line count is not frozen")
    archives: list[ManifestArchive] = []
    seen: set[str] = set()
    for line_number, row in enumerate(lines, start=1):
        parsed = MANIFEST_ROW.fullmatch(row)
        if parsed is None:
            raise ValueError(f"invalid official manifest row {line_number}")
        official_path, size_gb = parsed.groups()
        match = ARCHIVE_PATH.fullmatch(official_path)
        if match is None:
            continue
        if official_path in seen:
            raise ValueError("official manifest repeats an lcam_front archive")
        seen.add(official_path)
        try:
            declared = Decimal(size_gb) * Decimal(1_000_000_000)
            declared_bytes = int(declared)
        except (InvalidOperation, ValueError) as error:
            raise ValueError("official manifest has an invalid byte declaration") from error
        if declared != declared_bytes or declared_bytes <= 0:
            raise ValueError("official manifest byte declaration is not integral")
        environment, difficulty = match.groups()
        archives.append(
            ManifestArchive(
                line_number=line_number,
                row=row,
                official_path=official_path,
                declared_bytes=declared_bytes,
                environment=environment,
                difficulty=difficulty,
            )
        )
    if len(archives) != 148:
        raise ValueError(f"expected 148 lcam_front archives, observed {len(archives)}")
    return tuple(archives)


def _safe_members(
    bundle: zipfile.ZipFile, archive: ManifestArchive
) -> tuple[list[zipfile.ZipInfo], int]:
    members = bundle.infolist()
    if not members or len(members) > CENSUS_MAX_ZIP_ENTRIES:
        raise ValueError("source ZIP entry count is outside the census safety bound")
    seen: set[str] = set()
    seen_casefold: set[str] = set()
    total = 0
    prefix = PurePosixPath(archive.environment, archive.difficulty)
    validated: list[zipfile.ZipInfo] = []
    for member in members:
        if member.flag_bits & 0x1:
            raise ValueError("encrypted source ZIP entries are unsupported")
        if "\\" in member.filename:
            raise ValueError("source ZIP contains a non-POSIX path separator")
        pure = PurePosixPath(member.filename)
        if pure.is_absolute() or "." in pure.parts or ".." in pure.parts:
            raise ValueError("source ZIP contains path traversal")
        normalized = pure.as_posix().rstrip("/")
        if not normalized:
            continue
        if normalized in seen or normalized.casefold() in seen_casefold:
            raise ValueError("source ZIP contains a duplicate or case-colliding path")
        seen.add(normalized)
        seen_casefold.add(normalized.casefold())
        if tuple(pure.parts[:2]) != tuple(prefix.parts):
            raise ValueError("source ZIP member escapes its manifest environment/difficulty")
        mode = member.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ValueError("source ZIP symlinks are forbidden")
        total += member.file_size
        if total > CENSUS_MAX_UNCOMPRESSED_BYTES:
            raise ValueError("source ZIP exceeds the census uncompressed-byte bound")
        validated.append(member)
    return validated, total


def _digest_selected(
    bundle: zipfile.ZipFile,
    members: list[zipfile.ZipInfo],
    relative_paths: list[str],
    scanner: PrivacyTechnicalScanner,
) -> tuple[str, int, int, int, dict[str, Any]]:
    digest = hashlib.sha256()
    width: int | None = None
    height: int | None = None
    selected_bytes = 0
    frame_results: list[tuple[str, int, int]] = []
    for member, relative_path in zip(members, relative_paths, strict=True):
        payload = bundle.read(member)
        if len(payload) != member.file_size:
            raise ValueError("selected image payload size differs from ZIP metadata")
        try:
            with Image.open(io.BytesIO(payload)) as image:
                image.verify()
            with Image.open(io.BytesIO(payload)) as image:
                if image.format != "PNG" or image.mode != "RGB":
                    raise ValueError("selected TartanAir frame must be an RGB PNG")
                current_width, current_height = image.size
        except UnidentifiedImageError as error:
            raise ValueError("selected TartanAir frame is not a valid image") from error
        if current_width % 2 or current_height % 2:
            raise ValueError("selected TartanAir frame geometry must be even")
        if width is None:
            width, height = current_width, current_height
        elif (current_width, current_height) != (width, height):
            raise ValueError("selected TartanAir frames have mixed geometry")
        faces, plates = scanner.screen_frame(payload)
        frame_results.append((relative_path, faces, plates))
        encoded = relative_path.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
        selected_bytes += len(payload)
    if width is None or height is None:
        raise ValueError("trajectory has no selected frames")
    return digest.hexdigest(), width, height, selected_bytes, screen_record(frame_results)


def inspect_zip_contents(
    bundle: zipfile.ZipFile,
    archive: ManifestArchive,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    members, uncompressed_bytes = _safe_members(bundle, archive)
    prefix = re.escape(archive.logical_prefix)
    privacy_scanner = PrivacyTechnicalScanner()
    pose_pattern = re.compile(rf"^{prefix}/(P[0-9]{{3}})/pose_lcam_front\.txt$")
    image_pattern = re.compile(
        rf"^{prefix}/(P[0-9]{{3}})/image_lcam_front/([0-9]{{6}})_lcam_front\.png$"
    )
    poses: dict[str, zipfile.ZipInfo] = {}
    images: dict[str, list[tuple[int, zipfile.ZipInfo]]] = {}
    file_count = 0
    directory_count = 0
    for member in members:
        if member.is_dir():
            directory_count += 1
            continue
        file_count += 1
        pose_match = pose_pattern.fullmatch(member.filename)
        if pose_match is not None:
            trajectory = pose_match.group(1)
            if trajectory in poses:
                raise ValueError("source ZIP repeats a trajectory pose file")
            poses[trajectory] = member
            continue
        image_match = image_pattern.fullmatch(member.filename)
        if image_match is not None:
            trajectory, frame = image_match.groups()
            images.setdefault(trajectory, []).append((int(frame), member))
            continue
        raise ValueError(f"unexpected source ZIP file: {member.filename}")
    trajectory_names = sorted(set(poses) | set(images))
    if not trajectory_names or any(
        TRAJECTORY_NAME.fullmatch(name) is None for name in trajectory_names
    ):
        raise ValueError("source ZIP has no valid P### trajectories")

    records: list[dict[str, Any]] = []
    for trajectory in trajectory_names:
        logical_id = f"{archive.logical_prefix}/{trajectory}/{CAMERA_NAME}"
        base: dict[str, Any] = {
            "logical_id": logical_id,
            "scene_root": f"{archive.logical_prefix}/{trajectory}",
            "status": "excluded",
        }
        try:
            pose_member = poses.get(trajectory)
            ordered = sorted(images.get(trajectory, []), key=lambda item: item[0])
            indices = [index for index, _ in ordered]
            if pose_member is None:
                raise ValueError("missing pose_lcam_front.txt")
            if not ordered or indices != list(range(len(ordered))):
                raise ValueError("image indices are not contiguous from 000000")
            pose_payload = bundle.read(pose_member)
            matrices = parse_tartanair_pose_text(
                pose_payload.decode("utf-8"), config=config
            )
            if len(matrices) != len(ordered):
                raise ValueError("image/pose counts do not pair one-to-one")
            window_start = select_best_window_start(matrices, config=config)
            window_stop = window_start + config.frames_per_sample
            selected_members = [member for _, member in ordered[window_start:window_stop]]
            selected_paths = [
                f"image_lcam_front/{member.filename.rsplit('/', 1)[1]}"
                for member in selected_members
            ]
            (
                content_digest,
                width,
                height,
                selected_bytes,
                privacy_screen,
            ) = _digest_selected(bundle, selected_members, selected_paths, privacy_scanner)
            projected = project_camera_trajectory(
                matrices[window_start:window_stop], config=config
            )
            base.update(
                {
                    "status": "eligible",
                    "pose_path": "pose_lcam_front.txt",
                    "pose_sha256": hashlib.sha256(pose_payload).hexdigest(),
                    "pose_format": POSE_FORMAT,
                    "pose_conversion": POSE_CONVERSION,
                    "image_directory": "image_lcam_front",
                    "camera_name": CAMERA_NAME,
                    "image_width": width,
                    "image_height": height,
                    "source_frame_count": len(matrices),
                    "window_start": window_start,
                    "window_frame_count": config.frames_per_sample,
                    "selected_frame_paths_sha256": hashlib.sha256(
                        canonical_json(selected_paths).encode("utf-8")
                    ).hexdigest(),
                    "selected_frame_content_sha256": content_digest,
                    "selected_frame_bytes": selected_bytes,
                    "planar_path_length": projected.planar_path_length,
                    "planar_span": projected.planar_span,
                    "privacy_technical_screen": privacy_screen,
                }
            )
        except requests.RequestException:
            raise
        except (OSError, UnicodeError, ValueError, zipfile.BadZipFile) as error:
            base["exclusion_reason"] = str(error)
        records.append(base)
    eligible_count = sum(record["status"] == "eligible" for record in records)
    return {
        "zip": {
            "member_count": len(members),
            "file_count": file_count,
            "directory_count": directory_count,
            "uncompressed_bytes": uncompressed_bytes,
        },
        "trajectory_count": len(records),
        "eligible_count": eligible_count,
        "privacy_detector": privacy_scanner.detector_record(),
        "excluded_count": len(records) - eligible_count,
        "trajectories": records,
    }


def census_remote_archive(
    archive: ManifestArchive,
    *,
    session: requests.Session | None = None,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    identity = probe_http_object(
        archive.url,
        expected_size=archive.declared_bytes,
        session=session,
    )
    reader = HTTPRangeReader(identity, session=session)
    try:
        with zipfile.ZipFile(reader, "r") as bundle:
            census = inspect_zip_contents(bundle, archive, config=config)
        return {
            "schema_version": CENSUS_SCHEMA,
            "task_id": "Task_305",
            "source_family": SOURCE_TARTANAIR,
            "dataset_revision": TARTANAIR_DATA_REVISION,
            "official_manifest": {
                "url": TARTANAIR_MANIFEST_URI,
                "bytes": TARTANAIR_MANIFEST_BYTES,
                "line_count": TARTANAIR_MANIFEST_LINE_COUNT,
                "sha256": TARTANAIR_MANIFEST_SHA256,
                "line_number": archive.line_number,
                "row": archive.row,
                "official_path": archive.official_path,
                "declared_bytes": archive.declared_bytes,
            },
            "http_object": {
                "url": identity.url,
                "bytes": identity.size,
                "etag": identity.etag,
                "last_modified": identity.last_modified,
                "static_large_object": identity.static_large_object,
            },
            **census,
            "range_read": {
                "request_count": reader.request_count,
                "bytes_downloaded": reader.bytes_downloaded,
            },
            "status": "census-pass",
        }
    finally:
        reader.close()

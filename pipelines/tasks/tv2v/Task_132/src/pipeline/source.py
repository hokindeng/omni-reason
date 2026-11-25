from __future__ import annotations

import hashlib
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np

from .config import (
    ALLOWED_BETAS,
    ALLOWED_SOURCES,
    ALLOWED_SPLITS,
    EXPECTED_CANDIDATES,
    EXPECTED_LINEAGES,
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_ETAG,
    SOURCE_ARCHIVE_LAST_MODIFIED,
    SOURCE_ARCHIVE_NAME,
    SOURCE_ARCHIVE_URL,
    SOURCE_PACKAGE_PREFIX,
    TASK_ID,
    TASK_NAME,
)
from .s3_store import S3Store


_DIGEST = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_digest(digests: tuple[str, ...]) -> str:
    return hashlib.sha256(
        b"".join(bytes.fromhex(digest) for digest in digests)
    ).hexdigest()


def _require_digest(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _safe_component(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or "\x00" in value
    ):
        raise ValueError(f"{field} is not a safe path component")
    return value


@dataclass(frozen=True)
class Variant:
    beta: str
    hazy_folder: str
    frame_sha256: tuple[str, ...]
    sequence_sha256: str


@dataclass(frozen=True)
class Lineage:
    index: int
    source: str
    split: str
    source_split: str
    lineage_id: str
    frame_names: tuple[str, ...]
    gt_frame_sha256: tuple[str, ...]
    gt_sequence_sha256: str
    width: int
    height: int
    object_uri: str
    object_bytes: int
    object_sha256: str
    object_version_id: str
    member_manifest_sha256: str
    variants: tuple[Variant, ...]

    @property
    def cache_relative_path(self) -> Path:
        return Path(
            self.source,
            self.split,
            f"{self.index:06d}-{self.object_sha256[:16]}.tar",
        )


@dataclass(frozen=True)
class Candidate:
    index: int
    lineage: Lineage
    variant: Variant

    @property
    def source_id(self) -> str:
        return (
            f"{self.lineage.source}/{self.lineage.split}/"
            f"{self.lineage.lineage_id}/{self.variant.beta}"
        )


@dataclass(frozen=True)
class SourceInventory:
    path: Path
    file_sha256: str
    archive_sha256: str
    total_source_bytes: int
    lineages: tuple[Lineage, ...]
    candidates: tuple[Candidate, ...]

    def selected(
        self,
        *,
        num_samples: int | None,
        sample_indices: tuple[int, ...] | None,
    ) -> tuple[Candidate, ...]:
        if sample_indices is not None:
            return tuple(self.candidates[index] for index in sorted(sample_indices))
        if num_samples is not None:
            return self.candidates[:num_samples]
        return self.candidates


def _parse_variant(item: Any, frame_count: int, lineage_index: int) -> Variant:
    if not isinstance(item, dict) or set(item) != {
        "beta",
        "hazy_folder",
        "frame_sha256",
        "sequence_sha256",
    }:
        raise ValueError(f"lineage {lineage_index} variant fields are invalid")
    beta = item["beta"]
    if beta not in ALLOWED_BETAS:
        raise ValueError(f"lineage {lineage_index} contains an invalid beta")
    hazy_folder = _safe_component(
        item["hazy_folder"], f"lineage {lineage_index} hazy_folder"
    )
    frame_sha256 = tuple(item["frame_sha256"])
    if len(frame_sha256) != frame_count:
        raise ValueError(f"lineage {lineage_index} hazy frame count mismatch")
    for frame_index, digest in enumerate(frame_sha256):
        _require_digest(
            digest,
            f"lineage {lineage_index} beta {beta} frame {frame_index}",
        )
    observed_sequence = sequence_digest(frame_sha256)
    declared_sequence = _require_digest(
        item["sequence_sha256"],
        f"lineage {lineage_index} beta {beta} sequence",
    )
    if observed_sequence != declared_sequence:
        raise ValueError(f"lineage {lineage_index} hazy sequence digest mismatch")
    return Variant(
        beta=beta,
        hazy_folder=hazy_folder,
        frame_sha256=frame_sha256,
        sequence_sha256=declared_sequence,
    )


def _parse_lineage(item: Any, expected_index: int) -> Lineage:
    if not isinstance(item, dict) or set(item) != {
        "index",
        "source",
        "split",
        "source_split",
        "lineage_id",
        "frame_names",
        "gt_frame_sha256",
        "gt_sequence_sha256",
        "width",
        "height",
        "object",
        "member_manifest_sha256",
        "variants",
    }:
        raise ValueError(f"lineage {expected_index} fields are invalid")
    if item["index"] != expected_index:
        raise ValueError("lineage indices are not continuous")
    source = item["source"]
    split = item["split"]
    if source not in ALLOWED_SOURCES or split not in ALLOWED_SPLITS:
        raise ValueError(f"lineage {expected_index} source/split is not allowed")
    source_split = _safe_component(
        item["source_split"], f"lineage {expected_index} source_split"
    )
    lineage_id = _safe_component(
        item["lineage_id"], f"lineage {expected_index} lineage_id"
    )
    frame_names = tuple(item["frame_names"])
    if not frame_names or len(frame_names) != len(set(frame_names)):
        raise ValueError(f"lineage {expected_index} frame names are empty or duplicate")
    if tuple(sorted(frame_names, key=lambda value: value.encode("utf-8"))) != frame_names:
        raise ValueError(f"lineage {expected_index} frame names are not ordered")
    for frame_name in frame_names:
        _safe_component(frame_name, f"lineage {expected_index} frame name")
        if PurePosixPath(frame_name).suffix.lower() not in {".jpg", ".jpeg"}:
            raise ValueError(f"lineage {expected_index} contains a non-JPEG frame")
    gt_frame_sha256 = tuple(item["gt_frame_sha256"])
    if len(gt_frame_sha256) != len(frame_names):
        raise ValueError(f"lineage {expected_index} GT frame count mismatch")
    for frame_index, digest in enumerate(gt_frame_sha256):
        _require_digest(digest, f"lineage {expected_index} GT frame {frame_index}")
    gt_sequence_sha256 = _require_digest(
        item["gt_sequence_sha256"], f"lineage {expected_index} GT sequence"
    )
    if sequence_digest(gt_frame_sha256) != gt_sequence_sha256:
        raise ValueError(f"lineage {expected_index} GT sequence digest mismatch")
    if (
        not isinstance(item["width"], int)
        or not isinstance(item["height"], int)
        or min(item["width"], item["height"]) <= 0
    ):
        raise ValueError(f"lineage {expected_index} geometry is invalid")

    obj = item["object"]
    if not isinstance(obj, dict) or set(obj) != {
        "uri",
        "bytes",
        "sha256",
        "version_id",
    }:
        raise ValueError(f"lineage {expected_index} object fields are invalid")
    object_uri = obj["uri"]
    if (
        not isinstance(object_uri, str)
        or not object_uri.startswith(SOURCE_PACKAGE_PREFIX)
        or "cityscapes" in object_uri.lower()
    ):
        raise ValueError(f"lineage {expected_index} object URI is outside Task 132 Raw")
    if not isinstance(obj["bytes"], int) or obj["bytes"] <= 0:
        raise ValueError(f"lineage {expected_index} object size is invalid")
    variants = tuple(
        _parse_variant(variant, len(frame_names), expected_index)
        for variant in item["variants"]
    )
    if tuple(variant.beta for variant in variants) != ALLOWED_BETAS:
        raise ValueError(f"lineage {expected_index} beta family is incomplete")
    if len({variant.hazy_folder for variant in variants}) != len(variants):
        raise ValueError(f"lineage {expected_index} has duplicate hazy folders")
    return Lineage(
        index=expected_index,
        source=source,
        split=split,
        source_split=source_split,
        lineage_id=lineage_id,
        frame_names=frame_names,
        gt_frame_sha256=gt_frame_sha256,
        gt_sequence_sha256=gt_sequence_sha256,
        width=item["width"],
        height=item["height"],
        object_uri=object_uri,
        object_bytes=obj["bytes"],
        object_sha256=_require_digest(
            obj["sha256"], f"lineage {expected_index} object sha256"
        ),
        object_version_id=str(obj["version_id"]),
        member_manifest_sha256=_require_digest(
            item["member_manifest_sha256"],
            f"lineage {expected_index} member manifest",
        ),
        variants=variants,
    )


def load_source_inventory(path: Path) -> SourceInventory:
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if set(data) != {
        "schema_version",
        "task",
        "source_release",
        "candidate_order",
        "lineage_count",
        "candidate_count",
        "total_source_bytes",
        "lineages",
        "candidates",
    }:
        raise ValueError("source inventory has unexpected fields")
    if data["schema_version"] != "task132-source-inventory/1":
        raise ValueError("source inventory schema mismatch")
    if data["task"] != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("source inventory task identity mismatch")
    release = data["source_release"]
    if set(release) != {
        "name",
        "url",
        "bytes",
        "sha256",
        "last_modified",
        "etag",
        "included_sources",
        "cityscapes_included",
        "transmission_maps_included",
    }:
        raise ValueError("source release record has unexpected fields")
    if (
        release["name"] != SOURCE_ARCHIVE_NAME
        or release["url"] != SOURCE_ARCHIVE_URL
        or release["bytes"] != SOURCE_ARCHIVE_BYTES
        or release["last_modified"] != SOURCE_ARCHIVE_LAST_MODIFIED
        or release["etag"] != SOURCE_ARCHIVE_ETAG
        or tuple(release["included_sources"]) != ALLOWED_SOURCES
        or release["cityscapes_included"] is not False
        or release["transmission_maps_included"] is not False
    ):
        raise ValueError("source release identity/scope differs from Task 132")
    archive_sha256 = _require_digest(release["sha256"], "source archive sha256")
    if data["candidate_order"] != (
        "source-order, split train/test, lineage UTF-8 byte order, beta numeric order"
    ):
        raise ValueError("source inventory ordering rule mismatch")
    if data["lineage_count"] != EXPECTED_LINEAGES:
        raise ValueError("source inventory lineage count mismatch")
    if data["candidate_count"] != EXPECTED_CANDIDATES:
        raise ValueError("source inventory candidate count mismatch")
    if not isinstance(data["lineages"], list):
        raise ValueError("source inventory lineages must be a list")
    lineages = tuple(
        _parse_lineage(item, index) for index, item in enumerate(data["lineages"])
    )
    if len(lineages) != EXPECTED_LINEAGES:
        raise ValueError("source inventory does not contain all lineages")
    ordering = [
        (
            ALLOWED_SOURCES.index(lineage.source),
            ALLOWED_SPLITS.index(lineage.split),
            lineage.lineage_id.encode("utf-8"),
        )
        for lineage in lineages
    ]
    if ordering != sorted(ordering):
        raise ValueError("lineages are not in deterministic Task 132 order")

    candidates: list[Candidate] = []
    for lineage in lineages:
        for variant in lineage.variants:
            candidates.append(
                Candidate(index=len(candidates), lineage=lineage, variant=variant)
            )
    declared_candidates = data["candidates"]
    expected_candidates = [
        {
            "index": candidate.index,
            "lineage_index": candidate.lineage.index,
            "beta": candidate.variant.beta,
        }
        for candidate in candidates
    ]
    if declared_candidates != expected_candidates:
        raise ValueError("candidate projection differs from canonical lineage/beta order")
    if len(candidates) != EXPECTED_CANDIDATES:
        raise ValueError("source inventory does not contain all candidates")
    total_source_bytes = sum(lineage.object_bytes for lineage in lineages)
    if data["total_source_bytes"] != total_source_bytes:
        raise ValueError("source inventory byte total mismatch")
    return SourceInventory(
        path=path,
        file_sha256=hashlib.sha256(raw).hexdigest(),
        archive_sha256=archive_sha256,
        total_source_bytes=total_source_bytes,
        lineages=lineages,
        candidates=tuple(candidates),
    )


def materialize_lineage(
    lineage: Lineage,
    cache_root: Path,
    *,
    profile: str | None,
    region: str,
) -> tuple[Path, str]:
    destination = Path(cache_root) / lineage.cache_relative_path
    if destination.exists():
        if (
            destination.stat().st_size != lineage.object_bytes
            or sha256_file(destination) != lineage.object_sha256
        ):
            raise FileExistsError(
                f"invalid lineage cache entry will not be overwritten: {destination}"
            )
        return destination, "skipped-valid-existing"
    store = S3Store(profile=profile, region=region)
    action = store.download_verified(
        lineage.object_uri,
        destination,
        expected_bytes=lineage.object_bytes,
        expected_sha256=lineage.object_sha256,
    )
    return destination, action


def _read_tar_member(archive: tarfile.TarFile, name: str) -> bytes:
    member = archive.getmember(name)
    if not member.isfile() or member.size <= 0:
        raise ValueError(f"invalid lineage TAR member: {name}")
    stream = archive.extractfile(member)
    if stream is None:
        raise ValueError(f"cannot read lineage TAR member: {name}")
    value = stream.read()
    if len(value) != member.size:
        raise ValueError(f"truncated lineage TAR member: {name}")
    return value


def _decode_frame(
    value: bytes,
    *,
    expected_digest: str,
    width: int,
    height: int,
    field: str,
) -> np.ndarray:
    if hashlib.sha256(value).hexdigest() != expected_digest:
        raise ValueError(f"{field} source-byte digest mismatch")
    frame = cv2.imdecode(np.frombuffer(value, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"{field} JPEG decode failed")
    if frame.shape != (height, width, 3):
        raise ValueError(
            f"{field} geometry mismatch: {frame.shape} != {(height, width, 3)}"
        )
    return frame


def load_candidate_frames(
    candidate: Candidate,
    lineage_tar: Path,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    lineage = candidate.lineage
    expected_names = {"lineage.json"}
    expected_names.update(f"gt/{name}" for name in lineage.frame_names)
    for variant in lineage.variants:
        expected_names.update(
            f"hazy/{variant.beta}/{name}" for name in lineage.frame_names
        )
    with tarfile.open(lineage_tar, mode="r:") as archive:
        observed_names = {member.name for member in archive.getmembers()}
        if observed_names != expected_names:
            raise ValueError("lineage TAR member set differs from source inventory")
        lineage_record = json.loads(_read_tar_member(archive, "lineage.json"))
        if lineage_record != {
            "schema_version": "task132-lineage-package/1",
            "source": lineage.source,
            "split": lineage.split,
            "source_split": lineage.source_split,
            "lineage_id": lineage.lineage_id,
            "frame_names": list(lineage.frame_names),
            "betas": list(ALLOWED_BETAS),
        }:
            raise ValueError("lineage TAR identity record mismatch")
        gt_frames: list[np.ndarray] = []
        hazy_frames: list[np.ndarray] = []
        for frame_index, frame_name in enumerate(lineage.frame_names):
            gt_frames.append(
                _decode_frame(
                    _read_tar_member(archive, f"gt/{frame_name}"),
                    expected_digest=lineage.gt_frame_sha256[frame_index],
                    width=lineage.width,
                    height=lineage.height,
                    field=f"GT frame {frame_index}",
                )
            )
            hazy_frames.append(
                _decode_frame(
                    _read_tar_member(
                        archive,
                        f"hazy/{candidate.variant.beta}/{frame_name}",
                    ),
                    expected_digest=candidate.variant.frame_sha256[frame_index],
                    width=lineage.width,
                    height=lineage.height,
                    field=f"hazy frame {frame_index}",
                )
            )
    return tuple(hazy_frames), tuple(gt_frames)

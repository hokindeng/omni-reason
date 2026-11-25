"""Canonical Raw ZIP verification and complete natural-sequence discovery."""
from __future__ import annotations

import hashlib
import re
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import boto3
from botocore.config import Config as BotoConfig

from .config import (
    ARCHIVES,
    RAW_S3_URI,
    SOURCE_BSD,
    SOURCE_GOPRO,
    ArchiveSpec,
    PipelineConfig,
)
from .s3zip import S3RangeFile

_GOPRO_FRAME = re.compile(r"^\d{6}\.png$")
_BSD_FRAME = re.compile(r"^\d{8}\.png$")
_GOPRO_SPLIT_RANK = {"train": 0, "test": 1}
_BSD_SPLIT_RANK = {"train": 0, "valid": 1, "test": 2}


@dataclass(frozen=True)
class Candidate:
    index: int
    archive: ArchiveSpec
    dataset: str
    split: str
    sequence: str
    input_members: tuple[str, ...]
    target_members: tuple[str, ...]
    frame_names: tuple[str, ...]
    input_prefix: str
    target_prefix: str

    @property
    def stable_key(self) -> str:
        if self.archive.family == "gopro":
            return f"GoPro/{self.split}/{self.sequence}"
        return f"BSD_{self.archive.intensity}/{self.split}/{self.sequence}"

    @property
    def source_width(self) -> int:
        return 1280 if self.archive.family == "gopro" else 640

    @property
    def source_height(self) -> int:
        return 720 if self.archive.family == "gopro" else 480


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _continuous(names: tuple[str, ...], digits: int) -> bool:
    values = [int(name[:digits]) for name in names]
    return values == list(range(values[0], values[0] + len(values)))


def _pair_groups(
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]],
    *,
    archive: ArchiveSpec,
    start_index: int,
) -> list[Candidate]:
    if archive.family == "gopro":
        split_rank = _GOPRO_SPLIT_RANK
        input_role, target_role, digits = "blur_gamma", "sharp", 6
        dataset = SOURCE_GOPRO
    else:
        split_rank = _BSD_SPLIT_RANK
        input_role, target_role, digits = "Blur", "Sharp", 8
        dataset = SOURCE_BSD
    candidates: list[Candidate] = []
    sort_key = lambda item: (
        split_rank[item[0][0]],
        item[0][1] if archive.family == "gopro" else f"{int(item[0][1]):09d}",
    )
    for (split, sequence), roles in sorted(grouped.items(), key=sort_key):
        input_map = roles.get(input_role, {})
        target_map = roles.get(target_role, {})
        input_names = tuple(sorted(input_map, key=lambda name: int(name[:digits])))
        target_names = tuple(sorted(target_map, key=lambda name: int(name[:digits])))
        if not input_names or input_names != target_names:
            raise ValueError(
                f"input/target member-name mismatch for {archive.relative_key}:{split}/{sequence}"
            )
        if not _continuous(input_names, digits):
            raise ValueError(
                f"non-contiguous natural sequence for {archive.relative_key}:{split}/{sequence}"
            )
        input_members = tuple(input_map[name] for name in input_names)
        target_members = tuple(target_map[name] for name in input_names)
        candidates.append(Candidate(
            index=start_index + len(candidates),
            archive=archive,
            dataset=dataset,
            split=split,
            sequence=sequence,
            input_members=input_members,
            target_members=target_members,
            frame_names=input_names,
            input_prefix=str(PurePosixPath(input_members[0]).parent),
            target_prefix=str(PurePosixPath(target_members[0]).parent),
        ))
    return candidates


def _discover_gopro(archive: zipfile.ZipFile, spec: ArchiveSpec, start_index: int) -> list[Candidate]:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("GoPro ZIP contains duplicate member names")
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for member in names:
        parts = PurePosixPath(member).parts
        if len(parts) < 4:
            continue
        split, sequence, role, frame_name = parts[-4:]
        if (
            split not in _GOPRO_SPLIT_RANK
            or role not in {"blur_gamma", "sharp"}
            or not _GOPRO_FRAME.fullmatch(frame_name)
        ):
            continue
        role_map = grouped.setdefault((split, sequence), {"blur_gamma": {}, "sharp": {}})[role]
        if frame_name in role_map:
            raise ValueError(f"duplicate GoPro frame identity: {split}/{sequence}/{role}/{frame_name}")
        role_map[frame_name] = member
    candidates = _pair_groups(grouped, archive=spec, start_index=start_index)
    counts = {
        split: sum(1 for candidate in candidates if candidate.split == split)
        for split in _GOPRO_SPLIT_RANK
    }
    frames = sum(len(candidate.frame_names) for candidate in candidates)
    if counts != {"train": 22, "test": 11}:
        raise ValueError(f"GoPro split counts differ from Gate A: {counts}")
    if len(candidates) != spec.expected_sequences or frames != spec.expected_frame_pairs:
        raise ValueError(
            f"GoPro inventory differs from Gate A: sequences={len(candidates)} frames={frames}"
        )
    return candidates


def _discover_bsd(archive: zipfile.ZipFile, spec: ArchiveSpec, start_index: int) -> list[Candidate]:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError(f"{spec.relative_key} contains duplicate member names")
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for member in names:
        parts = PurePosixPath(member).parts
        if len(parts) < 5:
            continue
        split, sequence, role, channel, frame_name = parts[-5:]
        if (
            split not in _BSD_SPLIT_RANK
            or not sequence.isdigit()
            or role not in {"Blur", "Sharp"}
            or channel != "RGB"
            or not _BSD_FRAME.fullmatch(frame_name)
        ):
            continue
        role_map = grouped.setdefault((split, sequence), {"Blur": {}, "Sharp": {}})[role]
        if frame_name in role_map:
            raise ValueError(
                f"duplicate BSD frame identity: {split}/{sequence}/{role}/RGB/{frame_name}"
            )
        role_map[frame_name] = member
    candidates = _pair_groups(grouped, archive=spec, start_index=start_index)
    expected_counts = {"train": 60, "valid": 20, "test": 20}
    counts = {
        split: sum(1 for candidate in candidates if candidate.split == split)
        for split in _BSD_SPLIT_RANK
    }
    if counts != expected_counts:
        raise ValueError(f"BSD {spec.intensity} split counts differ from Gate A: {counts}")
    for candidate in candidates:
        expected_frames = 150 if candidate.split == "test" else 100
        if len(candidate.frame_names) != expected_frames:
            raise ValueError(
                f"BSD {spec.intensity} {candidate.split}/{candidate.sequence} has "
                f"{len(candidate.frame_names)} frames; expected {expected_frames}"
            )
    frames = sum(len(candidate.frame_names) for candidate in candidates)
    if len(candidates) != spec.expected_sequences or frames != spec.expected_frame_pairs:
        raise ValueError(
            f"BSD {spec.intensity} inventory differs from Gate A: "
            f"sequences={len(candidates)} frames={frames}"
        )
    return candidates


class DatasetArchives:
    """Open canonical local ZIPs or bounded range-backed S3 ZIPs."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        config.validate()
        parsed = urlparse(RAW_S3_URI)
        self.bucket = parsed.netloc
        self.prefix = parsed.path.strip("/")
        self._session = boto3.Session(
            profile_name=config.profile,
            region_name=config.region,
        )
        self.client = self._session.client(
            "s3",
            region_name=config.region,
            config=BotoConfig(
                connect_timeout=30,
                read_timeout=300,
                retries={"max_attempts": 10, "mode": "adaptive"},
            ),
        )
        self._verified_local: set[str] = set()

    def __enter__(self) -> "DatasetArchives":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None

    def _local_path(self, spec: ArchiveSpec) -> Path:
        if self.config.raw_root is None:
            raise RuntimeError("local Raw root is not configured")
        return Path(self.config.raw_root) / spec.relative_key

    @contextmanager
    def open(self, spec: ArchiveSpec):
        if self.config.raw_root is not None:
            path = self._local_path(spec)
            if not path.is_file() or path.stat().st_size != spec.size:
                raise FileNotFoundError(
                    f"canonical local archive missing or wrong-sized: {path}"
                )
            if spec.relative_key not in self._verified_local:
                observed = _sha256(path)
                if observed != spec.sha256:
                    raise ValueError(
                        f"local archive SHA-256 mismatch for {spec.relative_key}: {observed}"
                    )
                self._verified_local.add(spec.relative_key)
            with zipfile.ZipFile(path) as archive:
                yield archive
            return
        key = f"{self.prefix}/{spec.relative_key}"
        stream = S3RangeFile(
            self.client,
            self.bucket,
            key,
            self.config.range_cache_root,
            expected_size=spec.size,
        )
        with zipfile.ZipFile(stream) as archive:
            yield archive

    def inventory(self) -> list[Candidate]:
        candidates: list[Candidate] = []
        for spec in ARCHIVES:
            with self.open(spec) as archive:
                if spec.family == "gopro":
                    discovered = _discover_gopro(archive, spec, len(candidates))
                else:
                    discovered = _discover_bsd(archive, spec, len(candidates))
            candidates.extend(discovered)
        return candidates

    def read_candidate(self, candidate: Candidate) -> list[tuple[str, bytes, bytes]]:
        frames: list[tuple[str, bytes, bytes]] = []
        with self.open(candidate.archive) as archive:
            for name, input_member, target_member in zip(
                candidate.frame_names,
                candidate.input_members,
                candidate.target_members,
            ):
                frames.append((name, archive.read(input_member), archive.read(target_member)))
        return frames

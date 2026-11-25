from __future__ import annotations

import hashlib
import re
import shutil
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import (
    EXPECTED_COUNTS,
    EXPECTED_TOTAL,
    SOURCE_SHA256,
    SOURCE_SIZE,
    SPLIT_ORDER,
    TASK_ID,
    TASK_NAME,
)

MEMBER = re.compile(
    r"^pothole_video/(train|val|test)/(rgb|mask)/([0-9]+)\.mp4$"
)
AUXILIARY_MEMBERS = {
    "__MACOSX/._pothole_video",
    "pothole_video/.DS_Store",
    "__MACOSX/pothole_video/._.DS_Store",
    "pothole_video/test/.DS_Store",
    "__MACOSX/pothole_video/test/._.DS_Store",
    "pothole_video/train/.DS_Store",
    "__MACOSX/pothole_video/train/._.DS_Store",
    "pothole_video/val/.DS_Store",
    "__MACOSX/pothole_video/val/._.DS_Store",
    "pothole_video/test/rgb/.DS_Store",
    "__MACOSX/pothole_video/test/rgb/._.DS_Store",
    "pothole_video/test/mask/.DS_Store",
    "__MACOSX/pothole_video/test/mask/._.DS_Store",
    "pothole_video/train/rgb/.DS_Store",
    "__MACOSX/pothole_video/train/rgb/._.DS_Store",
    "pothole_video/train/mask/.DS_Store",
    "__MACOSX/pothole_video/train/mask/._.DS_Store",
    "__MACOSX/pothole_video/train/rgb/._0049.mp4",
    "__MACOSX/pothole_video/train/mask/._0026.mp4",
    "__MACOSX/pothole_video/train/mask/._0005.mp4",
    "__MACOSX/pothole_video/train/mask/._0001.mp4",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    source_id: str
    input_member: str
    target_member: str
    input_crc32: int
    target_crc32: int
    input_size: int
    target_size: int

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def stable_key(self) -> str:
        return f"{self.split}/{self.source_id}"


class PotholeZipSource:
    def __init__(self, archive: Path, *, verify_source: bool = False):
        self.archive = archive
        self.verify_source = verify_source

    def verify_archive(self) -> dict[str, object]:
        observed_size = self.archive.stat().st_size
        if observed_size != SOURCE_SIZE:
            raise ValueError(
                f"Archive size mismatch: expected {SOURCE_SIZE}, got {observed_size}"
            )
        observed_sha256 = file_sha256(self.archive)
        if observed_sha256 != SOURCE_SHA256:
            raise ValueError(
                f"Archive SHA-256 mismatch: expected {SOURCE_SHA256}, got {observed_sha256}"
            )
        return {"size": observed_size, "sha256": observed_sha256}

    def member_sha256(self, member: str) -> str:
        digest = hashlib.sha256()
        with zipfile.ZipFile(self.archive) as archive, archive.open(member) as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def inventory(self) -> tuple[Candidate, ...]:
        if self.verify_source:
            self.verify_archive()
        records: dict[tuple[str, str], dict[str, zipfile.ZipInfo]] = {}
        seen_auxiliary: set[str] = set()
        with zipfile.ZipFile(self.archive) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"ZIP CRC validation failed at {bad}")
            for info in archive.infolist():
                if info.is_dir():
                    continue
                if info.filename in AUXILIARY_MEMBERS:
                    seen_auxiliary.add(info.filename)
                    continue
                match = MEMBER.fullmatch(info.filename)
                if not match:
                    raise ValueError(f"Unexpected non-directory archive member: {info.filename}")
                split, role, source_id = match.groups()
                key = (split, source_id)
                slot = records.setdefault(key, {})
                if role in slot:
                    raise ValueError(f"Duplicate {role} member for {split}/{source_id}")
                slot[role] = info

        if seen_auxiliary != AUXILIARY_MEMBERS:
            missing = sorted(AUXILIARY_MEMBERS - seen_auxiliary)
            raise ValueError(f"Expected auxiliary archive members are missing: {missing}")

        incomplete = [
            f"{split}/{source_id}"
            for (split, source_id), roles in records.items()
            if set(roles) != {"rgb", "mask"}
        ]
        if incomplete:
            raise ValueError(f"Unpaired RGB/mask members: {incomplete[:10]}")

        ordered = sorted(
            records.items(),
            key=lambda item: (
                SPLIT_ORDER[item[0][0]],
                int(item[0][1]),
                item[0][1],
            ),
        )
        counts = Counter(split for (split, _), _roles in ordered)
        if dict(counts) != EXPECTED_COUNTS:
            raise ValueError(
                f"Split counts differ: expected {EXPECTED_COUNTS}, got {dict(counts)}"
            )
        if len(ordered) != EXPECTED_TOTAL:
            raise ValueError(f"Expected {EXPECTED_TOTAL} pairs, got {len(ordered)}")

        return tuple(
            Candidate(
                index=index,
                split=split,
                source_id=source_id,
                input_member=roles["rgb"].filename,
                target_member=roles["mask"].filename,
                input_crc32=roles["rgb"].CRC,
                target_crc32=roles["mask"].CRC,
                input_size=roles["rgb"].file_size,
                target_size=roles["mask"].file_size,
            )
            for index, ((split, source_id), roles) in enumerate(ordered)
        )

    def extract_pair(
        self,
        candidate: Candidate,
        input_path: Path,
        target_path: Path,
    ) -> tuple[str, str]:
        with zipfile.ZipFile(self.archive) as archive:
            for member, destination in (
                (candidate.input_member, input_path),
                (candidate.target_member, target_path),
            ):
                with archive.open(member) as source, destination.open("xb") as output:
                    shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
        if input_path.stat().st_size != candidate.input_size:
            raise ValueError(f"Extracted RGB size mismatch for {candidate.stable_key}")
        if target_path.stat().st_size != candidate.target_size:
            raise ValueError(f"Extracted mask size mismatch for {candidate.stable_key}")
        return file_sha256(input_path), file_sha256(target_path)

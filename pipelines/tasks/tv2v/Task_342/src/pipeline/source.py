"""Safe, deterministic inventory of the official paired TMT ZIP."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .config import (
    EXPECTED_PAIR_COUNT,
    EXPECTED_SPLIT_COUNTS,
    OFFICIAL_ARCHIVE_NAME,
    PUBLISHER_REPORTED_ARCHIVE_BYTES,
)


@dataclass(frozen=True)
class Candidate:
    pairing_key: str
    split: str
    source_member: str
    target_member: str
    source_bytes: int
    target_bytes: int
    source_crc32: str
    target_crc32: str


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def inventory_sha256(value: dict[str, Any]) -> str:
    unsigned = {key: item for key, item in value.items() if key != "inventory_sha256"}
    return hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()


def _safe_member(name: str) -> PurePosixPath:
    if "\\" in name:
        raise ValueError(f"ZIP member uses a backslash: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"unsafe ZIP member path: {name!r}")
    return path


def _role_key(path: PurePosixPath) -> tuple[str, tuple[str, ...]] | None:
    roles = [(index, part.lower()) for index, part in enumerate(path.parts) if part.lower() in {"turb", "gt", "blur"}]
    if not roles:
        return None
    if len(roles) != 1:
        raise ValueError(f"ambiguous media role in ZIP path: {path}")
    index, role = roles[0]
    key_parts = list(path.parts)
    key_parts[index] = "{role}"
    return role, tuple(key_parts)


def _split_for(key_parts: tuple[str, ...]) -> str:
    lowered = [part.lower() for part in key_parts]
    present = [name for name in ("train", "test") if name in lowered]
    if len(present) > 1:
        raise ValueError(f"ambiguous split in path: {'/'.join(key_parts)}")
    return present[0] if present else "other"


def build_inventory(
    archive: Path,
    *,
    verify_crc: bool = True,
    require_publisher_counts: bool = False,
) -> dict[str, Any]:
    archive = archive.resolve()
    if archive.name != OFFICIAL_ARCHIVE_NAME:
        raise ValueError(f"archive must be named {OFFICIAL_ARCHIVE_NAME}")
    archive_bytes = archive.stat().st_size
    if archive_bytes != PUBLISHER_REPORTED_ARCHIVE_BYTES:
        raise ValueError(
            "archive byte size differs from the publisher-reported official object: "
            f"{archive_bytes} != {PUBLISHER_REPORTED_ARCHIVE_BYTES}"
        )

    with zipfile.ZipFile(archive) as handle:
        infos = handle.infolist()
        names: set[str] = set()
        folded: dict[str, str] = {}
        roles: dict[tuple[str, ...], dict[str, zipfile.ZipInfo]] = {}
        non_directory = 0
        for info in infos:
            path = _safe_member(info.filename.rstrip("/"))
            if info.is_dir():
                continue
            non_directory += 1
            name = path.as_posix()
            if name in names:
                raise ValueError(f"duplicate ZIP member: {name}")
            names.add(name)
            folded_name = name.casefold()
            if folded_name in folded and folded[folded_name] != name:
                raise ValueError(f"case-colliding ZIP members: {folded[folded_name]} and {name}")
            folded[folded_name] = name
            if path.suffix.lower() != ".mp4":
                continue
            parsed = _role_key(path)
            if parsed is None:
                continue
            role, key = parsed
            bucket = roles.setdefault(key, {})
            if role in bucket:
                raise ValueError(f"duplicate {role} member for {'/'.join(key)}")
            bucket[role] = info

        candidates: list[Candidate] = []
        for key, bucket in roles.items():
            if "turb" not in bucket and "gt" not in bucket:
                continue
            missing = {"turb", "gt"} - set(bucket)
            if missing:
                raise ValueError(f"missing {sorted(missing)} counterpart for {'/'.join(key)}")
            source = bucket["turb"]
            target = bucket["gt"]
            candidates.append(
                Candidate(
                    pairing_key="/".join(key),
                    split=_split_for(key),
                    source_member=source.filename,
                    target_member=target.filename,
                    source_bytes=source.file_size,
                    target_bytes=target.file_size,
                    source_crc32=f"{source.CRC:08x}",
                    target_crc32=f"{target.CRC:08x}",
                )
            )

        order = {"train": 0, "test": 1, "other": 2}
        candidates.sort(key=lambda item: (order[item.split], item.pairing_key))
        if verify_crc:
            bad = handle.testzip()
            if bad is not None:
                raise ValueError(f"ZIP CRC verification failed at {bad}")

    split_counts = dict(sorted(Counter(item.split for item in candidates).items()))
    if require_publisher_counts:
        if len(candidates) != EXPECTED_PAIR_COUNT:
            raise ValueError(f"paired-video count {len(candidates)} != expected {EXPECTED_PAIR_COUNT}")
        for split, expected in EXPECTED_SPLIT_COUNTS.items():
            if split_counts.get(split) != expected:
                raise ValueError(f"{split} count {split_counts.get(split)} != expected {expected}")
        if set(split_counts) != set(EXPECTED_SPLIT_COUNTS):
            raise ValueError(f"unexpected split inventory: {split_counts}")

    result: dict[str, Any] = {
        "schema_version": "task342-source-inventory/1",
        "archive_name": archive.name,
        "archive_bytes": archive_bytes,
        "archive_sha256": sha256_file(archive),
        "zip_entry_count": len(infos),
        "zip_non_directory_count": non_directory,
        "crc_verified": verify_crc,
        "candidate_count": len(candidates),
        "split_counts": split_counts,
        "candidates": [asdict(item) for item in candidates],
    }
    result["inventory_sha256"] = inventory_sha256(result)
    return result


def load_inventory(path: Path, archive: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != "task342-source-inventory/1":
        raise ValueError("unsupported source inventory")
    if value.get("inventory_sha256") != inventory_sha256(value):
        raise ValueError("source inventory digest mismatch")
    if value.get("archive_name") != archive.name or value.get("archive_bytes") != archive.stat().st_size:
        raise ValueError("source inventory does not bind the supplied archive")
    if value.get("archive_sha256") != sha256_file(archive):
        raise ValueError("source archive SHA-256 differs from frozen inventory")
    if not value.get("crc_verified"):
        raise ValueError("formal generation requires a CRC-verified source inventory")
    return value

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from .census import CensusError
from .config import FRAME_COUNT


KINDS = {
    "images_rectified_left": "left",
    "images_rectified_right": "right",
    "disparity_image": "disparity",
}


def sha256_file(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _create_or_identical_json(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise CensusError(f"refusing to overwrite changed Raw record: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def _assert_remote_identity(response: Any, expected: dict[str, Any]) -> None:
    observed_url = response.geturl()
    observed_length = response.headers.get("Content-Length")
    if observed_url != expected["url"]:
        raise CensusError(f"source redirect drift: {observed_url}")
    if observed_length is None or int(observed_length) != expected["bytes"]:
        raise CensusError(f"source byte-length drift: {observed_url}")
    for header, key in (("ETag", "etag"), ("Last-Modified", "last_modified")):
        frozen = expected.get(key, "")
        observed = response.headers.get(header, "")
        if frozen and observed != frozen:
            raise CensusError(f"source {header} drift: {observed_url}")


def _download_create_only(destination: Path, expected: dict[str, Any]) -> dict[str, Any]:
    if destination.exists():
        if not destination.is_file() or destination.stat().st_size != expected["bytes"]:
            raise CensusError(f"existing Raw archive identity mismatch: {destination}")
        return {
            "path": str(destination),
            "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
            "status": "verified-local",
        }

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        raise CensusError(f"unresolved partial download requires inspection: {partial}")
    request = urllib.request.Request(expected["url"])
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            _assert_remote_identity(response, expected)
            with partial.open("xb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
                handle.flush()
                os.fsync(handle.fileno())
        if partial.stat().st_size != expected["bytes"]:
            raise CensusError(f"downloaded Raw archive is truncated: {partial}")
        partial.rename(destination)
    except Exception:
        if partial.exists():
            partial.rename(partial.with_name(partial.name + ".failed"))
        raise
    return {
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "status": "verified-local",
    }


def _download_small_verified(destination: Path, expected: dict[str, Any]) -> dict[str, Any]:
    if destination.exists():
        payload = destination.read_bytes()
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(expected["url"], timeout=90) as response:
            _assert_remote_identity(response, expected)
            payload = response.read()
        if len(payload) != expected["bytes"]:
            raise CensusError("timestamp download byte-length mismatch")
        destination.write_bytes(payload)
    observed = hashlib.sha256(payload).hexdigest()
    if observed != expected["sha256"]:
        raise CensusError("timestamp source SHA-256 drift")
    values = [int(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    if len(values) != expected["frame_count"]:
        raise CensusError("timestamp count mismatch")
    if any(right <= left for left, right in zip(values, values[1:])):
        raise CensusError("timestamps are not strictly increasing")
    return {
        "path": str(destination),
        "bytes": len(payload),
        "sha256": observed,
        "frame_count": len(values),
    }


def _zip_png_members(archive: Path) -> list[tuple[zipfile.ZipInfo, str]]:
    rows: list[tuple[zipfile.ZipInfo, str]] = []
    seen: set[str] = set()
    with zipfile.ZipFile(archive) as source:
        broken = source.testzip()
        if broken is not None:
            raise CensusError(f"corrupt ZIP member {broken}: {archive}")
        for member in source.infolist():
            if member.is_dir():
                continue
            pure = PurePosixPath(member.filename)
            if pure.is_absolute() or ".." in pure.parts:
                raise CensusError(f"unsafe ZIP member: {member.filename}")
            if pure.suffix.lower() != ".png":
                continue
            name = pure.name
            if name in seen:
                raise CensusError(f"duplicate PNG basename in ZIP: {name}")
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise CensusError(f"symlink ZIP member forbidden: {member.filename}")
            seen.add(name)
            rows.append((member, name))
    return sorted(rows, key=lambda item: item[1])


def _validate_extracted(directory: Path, expected_names: list[str]) -> None:
    if not directory.is_dir() or directory.is_symlink():
        raise CensusError(f"missing extracted Raw directory: {directory}")
    observed = sorted(path.name for path in directory.iterdir() if path.is_file())
    if observed != expected_names:
        raise CensusError(f"extracted frame-name mismatch: {directory}")
    if any(path.is_symlink() for path in directory.iterdir()):
        raise CensusError(f"symlink in extracted Raw directory: {directory}")


def _extract_create_only(archive: Path, destination: Path) -> dict[str, Any]:
    rows = _zip_png_members(archive)
    expected_names = [name for _member, name in rows]
    if destination.exists():
        _validate_extracted(destination, expected_names)
        return {"frame_count": len(expected_names), "status": "verified-extracted"}

    temporary = destination.with_name(destination.name + ".partial")
    if temporary.exists():
        raise CensusError(f"unresolved partial extraction requires inspection: {temporary}")
    temporary.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive) as source:
            for member, name in rows:
                target = temporary / name
                with source.open(member) as incoming, target.open("xb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
        _validate_extracted(temporary, expected_names)
        temporary.rename(destination)
    except Exception:
        if temporary.exists():
            temporary.rename(temporary.with_name(temporary.name + ".failed"))
        raise
    return {"frame_count": len(expected_names), "status": "verified-extracted"}


def stage_sequence(row: dict[str, Any], raw_root: Path) -> dict[str, Any]:
    sequence = row["sequence"]
    sequence_root = raw_root / "dsec" / "train" / sequence
    archive_root = sequence_root / "archives"
    extracted_root = sequence_root / "extracted"
    assets: dict[str, Any] = {}

    for source_kind, extracted_kind in KINDS.items():
        expected = row["assets"][source_kind]
        archive = archive_root / f"{sequence}_{source_kind}.zip"
        archive_identity = _download_create_only(archive, expected)
        extraction = _extract_create_only(archive, extracted_root / extracted_kind)
        assets[source_kind] = {
            "source": expected,
            "local": archive_identity,
            "extraction": extraction,
        }

    timestamp_expected = row["assets"]["disparity_timestamps"]
    timestamp_path = archive_root / f"{sequence}_disparity_timestamps.txt"
    timestamps = _download_small_verified(timestamp_path, timestamp_expected)
    assets["disparity_timestamps"] = {
        "source": timestamp_expected,
        "local": timestamps,
    }

    left_names = sorted(path.name for path in (extracted_root / "left").glob("*.png"))
    right_names = sorted(path.name for path in (extracted_root / "right").glob("*.png"))
    disparity_names = sorted(
        path.name for path in (extracted_root / "disparity").glob("*.png")
    )
    if len(disparity_names) != row["frame_count"]:
        raise CensusError(f"official disparity frame count mismatch: {sequence}")
    missing_left = sorted(set(disparity_names) - set(left_names))
    missing_right = sorted(set(disparity_names) - set(right_names))
    if missing_left or missing_right:
        raise CensusError(
            f"stereo/disparity synchronization mismatch: {sequence}; "
            f"left={missing_left[:3]}, right={missing_right[:3]}"
        )
    candidate_count, remainder = divmod(len(disparity_names), FRAME_COUNT)
    if candidate_count != row["candidate_count"] or remainder != row["remainder_frames"]:
        raise CensusError(f"candidate arithmetic mismatch: {sequence}")

    result = {
        "schema_version": "task394-raw-verification/1",
        "sequence": sequence,
        "family": row["family"],
        "split": row["split"],
        "assets": assets,
        "verified_counts": {
            "left_rgb_frames": len(left_names),
            "right_rgb_frames": len(right_names),
            "official_disparity_frames": len(disparity_names),
            "complete_candidates": candidate_count,
            "rejected_tail_frames": remainder,
        },
        "synchronization": {
            "all_disparity_names_in_left": True,
            "all_disparity_names_in_right": True,
        },
    }
    unsigned = json.dumps(
        result, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    result["raw_verification_sha256"] = hashlib.sha256(unsigned).hexdigest()
    _create_or_identical_json(sequence_root / "raw-verification.json", result)
    return result

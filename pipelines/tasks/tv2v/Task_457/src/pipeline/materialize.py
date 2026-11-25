"""Secure, atomic materialization helpers for version-bound CLEVRER Raw."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


def _canonical_digest(rows: Iterable[tuple[str, int]]) -> str:
    digest = hashlib.sha256()
    for name, size in sorted(rows):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member(info: zipfile.ZipInfo) -> PurePosixPath | None:
    name = info.filename.replace("\\", "/")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe ZIP member path: {info.filename!r}")
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise ValueError(f"ZIP symlink is forbidden: {info.filename!r}")
    if info.is_dir():
        return None
    if any(part in {"", "."} for part in path.parts):
        raise ValueError(f"non-canonical ZIP member path: {info.filename!r}")
    return path


def scan_tree(root: str | Path) -> dict[str, Any]:
    base = Path(root)
    rows: list[tuple[str, int]] = []
    for item in sorted(base.rglob("*")):
        if item.is_symlink():
            raise ValueError(f"materialized tree contains a symlink: {item}")
        if item.is_file():
            rows.append((item.relative_to(base).as_posix(), item.stat().st_size))
    return {
        "file_count": len(rows),
        "total_bytes": sum(size for _, size in rows),
        "path_size_sha256": _canonical_digest(rows),
    }


def extract_zip_atomic(
    archive_path: str | Path,
    destination: str | Path,
    *,
    receipt_path: str | Path,
    archive_binding: dict[str, Any],
) -> dict[str, Any]:
    archive_file = Path(archive_path)
    target = Path(destination)
    receipt = Path(receipt_path)
    if target.exists() or receipt.exists():
        if not target.is_dir() or not receipt.is_file():
            raise FileExistsError("partial materialization requires operator inspection")
        existing = json.loads(receipt.read_text(encoding="utf-8"))
        observed = scan_tree(target)
        if (
            existing.get("archive") != archive_binding
            or existing.get("tree") != observed
            or existing.get("status") != "VERIFIED"
        ):
            raise ValueError("existing materialization receipt/tree differs")
        return {"state": "verified-existing", **existing}

    target.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    stage_parent = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    payload = stage_parent / "payload"
    payload.mkdir()
    central_rows: list[tuple[str, int]] = []
    try:
        with zipfile.ZipFile(archive_file) as archive:
            members: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
            for info in archive.infolist():
                safe = _safe_member(info)
                if safe is not None:
                    members.append((info, safe))
                    central_rows.append((safe.as_posix(), info.file_size))
            if not members:
                raise ValueError("ZIP archive contains no files")
            if len({path.as_posix() for _, path in members}) != len(members):
                raise ValueError("ZIP archive contains duplicate member paths")
            for info, relative in members:
                output = payload.joinpath(*relative.parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, output.open("xb") as sink:
                    shutil.copyfileobj(source, sink, length=1024 * 1024)
                if output.stat().st_size != info.file_size:
                    raise ValueError(f"extracted member size mismatch: {relative}")
        observed = scan_tree(payload)
        expected = {
            "file_count": len(central_rows),
            "total_bytes": sum(size for _, size in central_rows),
            "path_size_sha256": _canonical_digest(central_rows),
        }
        if observed != expected:
            raise ValueError("extracted tree differs from ZIP central directory")
        os.rename(payload, target)
        value = {
            "schema_version": "task457-materialization-receipt/1",
            "status": "VERIFIED",
            "archive": archive_binding,
            "tree": observed,
            "destination": str(target),
        }
        with receipt.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        return {"state": "materialized", **value}
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent)


def materialize_direct_file(
    downloaded: str | Path,
    destination: str | Path,
    *,
    expected_sha256: str,
) -> dict[str, Any]:
    source = Path(downloaded)
    target = Path(destination)
    digest = _sha256_file(source)
    if digest != expected_sha256:
        raise ValueError("downloaded direct-file SHA-256 mismatch")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        observed = _sha256_file(target)
        if observed != expected_sha256:
            raise FileExistsError(f"refusing to overwrite different file: {target}")
        return {"state": "verified-existing", "destination": str(target), "sha256": observed}
    os.rename(source, target)
    return {"state": "materialized", "destination": str(target), "sha256": digest}

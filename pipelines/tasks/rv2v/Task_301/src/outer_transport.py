"""Unwrap the stored Dropbox transport ZIP without doubling disk use."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import zlib
from pathlib import Path
from typing import BinaryIO
from zipfile import ZIP_STORED, BadZipFile, ZipFile, ZipInfo

PART_NAME = re.compile(r"^RealMCVSR\.(?:z[0-9]{2}|zip)$", re.IGNORECASE)
LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")


def _sort_key(info: ZipInfo) -> tuple[int, int]:
    suffix = Path(info.filename).suffix.lower()
    return (1, 0) if suffix == ".zip" else (0, int(suffix[2:]))


def discover_parts(archive: ZipFile) -> list[ZipInfo]:
    selected: dict[str, ZipInfo] = {}
    for info in archive.infolist():
        base = Path(info.filename).name
        if info.is_dir() or not PART_NAME.fullmatch(base):
            continue
        key = base.lower()
        if key in selected:
            raise ValueError(f"duplicate transport member: {base}")
        if info.compress_type != ZIP_STORED:
            raise ValueError(f"transport member is not stored: {base}")
        if info.flag_bits & 1:
            raise ValueError(f"encrypted transport member: {base}")
        selected[key] = info
    parts = sorted(selected.values(), key=_sort_key)
    if len(parts) < 2 or Path(parts[-1].filename).suffix.lower() != ".zip":
        raise ValueError("complete RealMCVSR split archive was not found")
    expected = [f".z{i:02d}" for i in range(1, len(parts))]
    observed = [Path(info.filename).suffix.lower() for info in parts[:-1]]
    if observed != expected:
        raise ValueError(f"split archive has a gap: {observed}")
    return parts


def member_data_offset(handle: BinaryIO, info: ZipInfo) -> int:
    handle.seek(info.header_offset)
    raw = handle.read(LOCAL_HEADER.size)
    if len(raw) != LOCAL_HEADER.size:
        raise BadZipFile("truncated local header")
    fields = LOCAL_HEADER.unpack(raw)
    if fields[0] != 0x04034B50:
        raise BadZipFile("invalid local header")
    return info.header_offset + LOCAL_HEADER.size + fields[-2] + fields[-1]


def file_digests(path: Path) -> tuple[int, str]:
    checksum = 0
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            checksum = zlib.crc32(chunk, checksum)
            digest.update(chunk)
    return checksum & 0xFFFFFFFF, digest.hexdigest()


def _verify(path: Path, info: ZipInfo) -> str:
    if path.stat().st_size != info.file_size:
        raise ValueError(f"existing part has wrong size: {path}")
    checksum, digest = file_digests(path)
    if checksum != info.CRC:
        raise ValueError(f"existing part has wrong CRC: {path}")
    return digest


def _extract(archive: ZipFile, info: ZipInfo, destination: Path) -> tuple[str, str]:
    output = destination / Path(info.filename).name
    if output.exists():
        return "verified-existing", _verify(output, info)
    partial = output.with_name(output.name + ".partial")
    partial.unlink(missing_ok=True)
    with archive.open(info) as source, partial.open("xb") as target:
        shutil.copyfileobj(source, target, 8 * 1024 * 1024)
        target.flush()
        os.fsync(target.fileno())
    digest = _verify(partial, info)
    partial.replace(output)
    directory = os.open(destination, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return "extracted", digest


def _extract_direct(
    outer_path: Path,
    info: ZipInfo,
    destination: Path,
    data_offset: int,
) -> tuple[str, str]:
    """Copy a stored member with aligned direct reads for bounded EBS throughput."""
    output = destination / Path(info.filename).name
    if output.exists():
        return "verified-existing", _verify(output, info)
    partial = output.with_name(output.name + ".partial")
    partial.unlink(missing_ok=True)
    block_size = 4096
    aligned_offset = data_offset - (data_offset % block_size)
    prefix = data_offset - aligned_offset
    read_bytes = prefix + info.file_size
    block_count = (read_bytes + block_size - 1) // block_size
    process = subprocess.Popen(
        [
            "dd",
            f"if={outer_path}",
            "iflag=direct,skip_bytes,count_bytes",
            "bs=8M",
            f"skip={aligned_offset}",
            f"count={block_count * block_size}",
            "status=none",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert process.stdout is not None
        skipped = process.stdout.read(prefix)
        if len(skipped) != prefix:
            raise OSError("direct source read ended before member payload")
        remaining = info.file_size
        with partial.open("xb") as target:
            while remaining:
                chunk = process.stdout.read(min(8 * 1024 * 1024, remaining))
                if not chunk:
                    raise OSError("direct source read truncated member payload")
                target.write(chunk)
                remaining -= len(chunk)
            process.stdout.read()
            target.flush()
            os.fsync(target.fileno())
        stderr = process.stderr.read() if process.stderr is not None else b""
        returncode = process.wait()
        if returncode != 0:
            raise RuntimeError(
                f"direct source read failed: {stderr.decode(errors='replace').strip()}"
            )
        digest = _verify(partial, info)
        partial.replace(output)
        directory = os.open(destination, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return "extracted", digest
    except Exception:
        if process.poll() is None:
            process.kill()
            process.wait()
        partial.unlink(missing_ok=True)
        raise
    finally:
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()


def _punch(path: Path, offset: int, length: int) -> None:
    fallocate = shutil.which("fallocate")
    if fallocate is None:
        raise RuntimeError("fallocate is required for --punch-source")
    subprocess.run(
        [fallocate, "--punch-hole", "--keep-size", "--offset", str(offset),
         "--length", str(length), str(path)],
        check=True,
    )


def unwrap_transport(
    outer_path: Path, destination: Path, *, punch_source: bool = False
) -> dict[str, object]:
    outer_path = outer_path.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    with outer_path.open("r+b" if punch_source else "rb") as raw:
        with ZipFile(raw) as archive:
            for info in discover_parts(archive):
                offset = member_data_offset(raw, info)
                if punch_source:
                    status, digest = _extract_direct(
                        outer_path, info, destination, offset
                    )
                else:
                    status, digest = _extract(archive, info, destination)
                punched = False
                if punch_source:
                    _punch(outer_path, offset, info.compress_size)
                    punched = True
                records.append({
                    "name": Path(info.filename).name,
                    "bytes": info.file_size,
                    "crc32": f"{info.CRC:08x}",
                    "sha256": digest,
                    "status": status,
                    "source_payload_punched": punched,
                })
    manifest: dict[str, object] = {
        "schema_version": "1",
        "outer_archive": str(outer_path),
        "parts_directory": str(destination.resolve()),
        "parts": records,
        "complete": True,
    }
    (destination / "transport-unpack.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest

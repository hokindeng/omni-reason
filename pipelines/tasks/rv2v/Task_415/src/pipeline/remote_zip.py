"""ZIP64-aware HTTP Range inventory and sparse member extraction.

The extractor never downloads an entire EventKitchen session archive merely to
materialize a handful of members.  It treats the publisher central directory
as the member identity authority and verifies uncompressed size, CRC-32, and
SHA-256 before a create-only atomic link makes a member visible.
"""

from __future__ import annotations

import bz2
import hashlib
import os
import re
import ssl
import struct
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator


EOCD_SIGNATURE = b"PK\x05\x06"
ZIP64_EOCD_SIGNATURE = b"PK\x06\x06"
ZIP64_LOCATOR_SIGNATURE = b"PK\x06\x07"
CENTRAL_SIGNATURE = b"PK\x01\x02"
LOCAL_SIGNATURE = b"PK\x03\x04"
MAX_EOCD_SEARCH = 65_535 + 22
CENTRAL_DIRECTORY_PREFETCH = 8 << 20
ZIP64_EXTRA_ID = 0x0001
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)$")


class RemoteZipError(RuntimeError):
    """The remote archive or requested member violates the frozen contract."""


@dataclass(frozen=True)
class ZipMember:
    name: str
    crc32: int
    compressed_size: int
    uncompressed_size: int
    compression_method: int
    flags: int
    local_header_offset: int

    @property
    def crc32_hex(self) -> str:
        return f"{self.crc32:08x}"


@dataclass(frozen=True)
class ExtractionReceipt:
    archive_url: str
    member: str
    central_directory_crc32: str
    compressed_size: int
    uncompressed_size: int
    sha256: str
    destination: str
    reused_verified_existing: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class HTTPRangeSource:
    """Strict HTTP byte-range reader with stable content-length binding."""

    def __init__(self, url: str, *, timeout_seconds: int = 120):
        self.url = url
        self.timeout_seconds = timeout_seconds
        request = urllib.request.Request(
            url,
            headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
        )
        with self._open(request) as response:
            status = getattr(response, "status", None)
            content_range = response.headers.get("Content-Range", "")
            match = CONTENT_RANGE.fullmatch(content_range)
            first_byte = response.read()
            self.resolved_url = response.geturl()
            self.etag = response.headers.get("ETag")
        if status != 206 or match is None:
            raise RemoteZipError(
                "publisher did not honor the identity byte-range probe: "
                f"status={status} Content-Range={content_range!r}"
            )
        start_seen, end_seen, total_seen = match.groups()
        if start_seen != "0" or end_seen != "0" or total_seen == "*":
            raise RemoteZipError("publisher identity probe returned an invalid archive range")
        if first_byte == b"" or len(first_byte) != 1:
            raise RemoteZipError("publisher identity probe did not return exactly one byte")
        self.size = int(total_seen)
        if self.size <= 0:
            raise RemoteZipError("publisher identity probe lacks a positive archive size")
        self.probe_method = "GET bytes=0-0"

    def _open(self, request: urllib.request.Request):
        """Retry only transient read failures; identity errors remain fail closed."""
        attempts = 8
        for attempt in range(attempts):
            try:
                return urllib.request.urlopen(request, timeout=self.timeout_seconds)
            except urllib.error.HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or attempt == attempts - 1:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, ssl.SSLError):
                if attempt == attempts - 1:
                    raise
            time.sleep(min(2**attempt, 30))
        raise AssertionError("unreachable HTTP retry state")

    def _range_response(self, offset: int, length: int):
        if offset < 0 or length < 0 or offset + length > self.size:
            raise RemoteZipError(
                f"invalid range [{offset},{offset + length}) for {self.size}-byte archive"
            )
        if length <= 0:
            raise RemoteZipError("HTTP Range response length must be positive")
        end = offset + length - 1
        request = urllib.request.Request(
            self.resolved_url,
            headers={
                "Range": f"bytes={offset}-{end}",
                "Accept-Encoding": "identity",
                **({"If-Range": self.etag} if self.etag else {}),
            },
        )
        response = self._open(request)
        status = getattr(response, "status", None)
        content_range = response.headers.get("Content-Range", "")
        match = CONTENT_RANGE.fullmatch(content_range)
        if status != 206 or match is None:
            response.close()
            raise RemoteZipError(
                f"publisher did not honor strict byte range {offset}-{end}: "
                f"status={status} Content-Range={content_range!r}"
            )
        start_seen, end_seen, total_seen = match.groups()
        if int(start_seen) != offset or int(end_seen) != end:
            response.close()
            raise RemoteZipError("publisher returned a different byte range")
        if total_seen != "*" and int(total_seen) != self.size:
            response.close()
            raise RemoteZipError("publisher Content-Range archive size drifted")
        return response

    def read(self, offset: int, length: int) -> bytes:
        if length == 0:
            return b""
        with self._range_response(offset, length) as response:
            payload = response.read()
        if len(payload) != length:
            raise RemoteZipError(f"short byte-range response: expected {length}, got {len(payload)}")
        return payload

    def chunks(self, offset: int, length: int, *, chunk_bytes: int = 64 << 20) -> Iterator[bytes]:
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        if length == 0:
            return
        remaining = length
        with self._range_response(offset, length) as response:
            while remaining:
                payload = response.read(min(chunk_bytes, remaining))
                if not payload:
                    raise RemoteZipError(
                        f"short streamed byte-range response: {remaining} bytes remain"
                    )
                remaining -= len(payload)
                yield payload


def _zip64_values(
    extra: bytes,
    *,
    need_uncompressed: bool,
    need_compressed: bool,
    need_offset: bool,
    need_disk: bool,
) -> tuple[int | None, int | None, int | None, int | None]:
    cursor = 0
    payload: bytes | None = None
    while cursor + 4 <= len(extra):
        field_id, field_length = struct.unpack_from("<HH", extra, cursor)
        cursor += 4
        field = extra[cursor : cursor + field_length]
        cursor += field_length
        if field_id == ZIP64_EXTRA_ID:
            payload = field
            break
    if payload is None:
        raise RemoteZipError("ZIP64 sentinel is present but ZIP64 extra data is absent")
    cursor = 0

    def take(fmt: str, required: bool) -> int | None:
        nonlocal cursor
        if not required:
            return None
        width = struct.calcsize(fmt)
        if cursor + width > len(payload):
            raise RemoteZipError("truncated ZIP64 extra data")
        value = int(struct.unpack_from(fmt, payload, cursor)[0])
        cursor += width
        return value

    return (
        take("<Q", need_uncompressed),
        take("<Q", need_compressed),
        take("<Q", need_offset),
        take("<L", need_disk),
    )


class RemoteZipIndex:
    def __init__(self, source: HTTPRangeSource, members: dict[str, ZipMember]):
        self.source = source
        self.members = members

    @classmethod
    def load(cls, source: HTTPRangeSource) -> "RemoteZipIndex":
        tail_length = min(source.size, max(MAX_EOCD_SEARCH, CENTRAL_DIRECTORY_PREFETCH))
        tail_offset = source.size - tail_length
        tail = source.read(tail_offset, tail_length)

        def read_directory_region(offset: int, length: int) -> bytes:
            relative = offset - tail_offset
            if relative >= 0 and relative + length <= len(tail):
                return tail[relative : relative + length]
            return source.read(offset, length)

        relative_eocd = tail.rfind(EOCD_SIGNATURE)
        if relative_eocd < 0 or relative_eocd + 22 > len(tail):
            raise RemoteZipError("ZIP end-of-central-directory record not found")
        eocd_offset = tail_offset + relative_eocd
        (
            _signature,
            disk_number,
            central_disk,
            disk_entries,
            total_entries,
            central_size,
            central_offset,
            comment_length,
        ) = struct.unpack_from("<4s4H2LH", tail, relative_eocd)
        if relative_eocd + 22 + comment_length != len(tail):
            raise RemoteZipError("EOCD comment length does not terminate the archive")
        if disk_number or central_disk or disk_entries != total_entries:
            raise RemoteZipError("multi-disk ZIP archives are unsupported")
        if (
            total_entries == 0xFFFF
            or central_size == 0xFFFFFFFF
            or central_offset == 0xFFFFFFFF
        ):
            locator_offset = eocd_offset - 20
            locator = read_directory_region(locator_offset, 20)
            signature, locator_disk, zip64_offset, total_disks = struct.unpack(
                "<4sLQL", locator
            )
            if signature != ZIP64_LOCATOR_SIGNATURE or locator_disk != 0 or total_disks != 1:
                raise RemoteZipError("invalid ZIP64 locator")
            prefix = read_directory_region(zip64_offset, 56)
            if prefix[:4] != ZIP64_EOCD_SIGNATURE:
                raise RemoteZipError("ZIP64 EOCD signature is absent")
            record_size = struct.unpack_from("<Q", prefix, 4)[0]
            record = read_directory_region(zip64_offset, 12 + int(record_size))
            if len(record) < 56:
                raise RemoteZipError("truncated ZIP64 EOCD")
            (
                _sig,
                _size,
                _made,
                _needed,
                disk_number,
                central_disk,
                disk_entries,
                total_entries,
                central_size,
                central_offset,
            ) = struct.unpack_from("<4sQ2H2L4Q", record, 0)
            if disk_number or central_disk or disk_entries != total_entries:
                raise RemoteZipError("multi-disk ZIP64 archives are unsupported")
        central = read_directory_region(int(central_offset), int(central_size))
        cursor = 0
        members: dict[str, ZipMember] = {}
        for _ in range(int(total_entries)):
            if cursor + 46 > len(central) or central[cursor : cursor + 4] != CENTRAL_SIGNATURE:
                raise RemoteZipError("central directory entry is truncated or malformed")
            values = struct.unpack_from("<4s6H3L5H2L", central, cursor)
            (
                _sig,
                _made,
                _needed,
                flags,
                method,
                _mtime,
                _mdate,
                crc32,
                compressed,
                uncompressed,
                name_length,
                extra_length,
                entry_comment_length,
                disk_start,
                _internal,
                _external,
                local_offset,
            ) = values
            cursor += 46
            name_bytes = central[cursor : cursor + name_length]
            cursor += name_length
            extra = central[cursor : cursor + extra_length]
            cursor += extra_length + entry_comment_length
            if flags & 0x1:
                raise RemoteZipError("encrypted ZIP members are unsupported")
            encoding = "utf-8" if flags & 0x800 else "cp437"
            name = name_bytes.decode(encoding)
            zip_u, zip_c, zip_o, zip_d = _zip64_values(
                extra,
                need_uncompressed=uncompressed == 0xFFFFFFFF,
                need_compressed=compressed == 0xFFFFFFFF,
                need_offset=local_offset == 0xFFFFFFFF,
                need_disk=disk_start == 0xFFFF,
            ) if (
                uncompressed == 0xFFFFFFFF
                or compressed == 0xFFFFFFFF
                or local_offset == 0xFFFFFFFF
                or disk_start == 0xFFFF
            ) else (None, None, None, None)
            uncompressed = zip_u if zip_u is not None else uncompressed
            compressed = zip_c if zip_c is not None else compressed
            local_offset = zip_o if zip_o is not None else local_offset
            disk_start = zip_d if zip_d is not None else disk_start
            if disk_start != 0:
                raise RemoteZipError("member belongs to another ZIP disk")
            if name in members:
                raise RemoteZipError(f"duplicate central-directory member: {name}")
            members[name] = ZipMember(
                name=name,
                crc32=int(crc32),
                compressed_size=int(compressed),
                uncompressed_size=int(uncompressed),
                compression_method=int(method),
                flags=int(flags),
                local_header_offset=int(local_offset),
            )
        if cursor != len(central):
            raise RemoteZipError("central-directory size does not match parsed entries")
        return cls(source, members)

    def data_offset(self, member: ZipMember) -> int:
        header = self.source.read(member.local_header_offset, 30)
        values = struct.unpack("<4s5H3L2H", header)
        if values[0] != LOCAL_SIGNATURE:
            raise RemoteZipError(f"local header signature is absent for {member.name}")
        local_flags, local_method = values[2], values[3]
        name_length, extra_length = values[-2], values[-1]
        if local_flags != member.flags or local_method != member.compression_method:
            raise RemoteZipError(f"central/local header disagreement for {member.name}")
        name_bytes = self.source.read(member.local_header_offset + 30, name_length)
        encoding = "utf-8" if member.flags & 0x800 else "cp437"
        if name_bytes.decode(encoding) != member.name:
            raise RemoteZipError(f"central/local member-name disagreement for {member.name}")
        return member.local_header_offset + 30 + name_length + extra_length

    def require(self, name: str) -> ZipMember:
        try:
            return self.members[name]
        except KeyError as exc:
            raise RemoteZipError(f"publisher ZIP member is absent: {name}") from exc

    def extract_create_only(
        self,
        name: str,
        destination: str | Path,
        *,
        chunk_bytes: int = 64 << 20,
    ) -> ExtractionReceipt:
        member = self.require(name)
        target = Path(destination)
        if target.exists():
            size, crc32, sha256 = _hash_existing(target, chunk_bytes)
            _verify_payload(member, size=size, crc32=crc32, sha256=sha256)
            return _receipt(self.source, member, target, sha256, reused=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.partial-{os.getpid()}")
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError as exc:
            raise RemoteZipError(f"stale extraction temporary exists: {temporary}") from exc
        digest = hashlib.sha256()
        crc32 = 0
        size = 0
        try:
            with os.fdopen(descriptor, "wb") as output:
                decompressor = _decompressor(member.compression_method)
                data_offset = self.data_offset(member)
                for compressed_chunk in self.source.chunks(
                    data_offset, member.compressed_size, chunk_bytes=chunk_bytes
                ):
                    payload = (
                        compressed_chunk
                        if decompressor is None
                        else decompressor.decompress(compressed_chunk)
                    )
                    if payload:
                        output.write(payload)
                        digest.update(payload)
                        crc32 = zlib.crc32(payload, crc32)
                        size += len(payload)
                if decompressor is not None and hasattr(decompressor, "flush"):
                    payload = decompressor.flush()
                    if payload:
                        output.write(payload)
                        digest.update(payload)
                        crc32 = zlib.crc32(payload, crc32)
                        size += len(payload)
                if decompressor is not None and not getattr(decompressor, "eof", False):
                    raise RemoteZipError(f"compressed member ended before stream EOF: {member.name}")
                output.flush()
                os.fsync(output.fileno())
            sha256 = digest.hexdigest()
            _verify_payload(member, size=size, crc32=crc32, sha256=sha256)
            try:
                os.link(temporary, target)
            except FileExistsError as exc:
                raise RemoteZipError(f"create-only collision at {target}") from exc
            temporary.unlink()
            return _receipt(self.source, member, target, sha256, reused=False)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise


def _decompressor(method: int):
    if method == 0:
        return None
    if method == 8:
        return zlib.decompressobj(-zlib.MAX_WBITS)
    if method == 12:
        return bz2.BZ2Decompressor()
    raise RemoteZipError(f"unsupported ZIP compression method: {method}")


def _hash_existing(path: Path, chunk_bytes: int) -> tuple[int, int, str]:
    digest = hashlib.sha256()
    crc32 = 0
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            size += len(chunk)
            crc32 = zlib.crc32(chunk, crc32)
            digest.update(chunk)
    return size, crc32 & 0xFFFFFFFF, digest.hexdigest()


def _verify_payload(member: ZipMember, *, size: int, crc32: int, sha256: str) -> None:
    if size != member.uncompressed_size:
        raise RemoteZipError(
            f"member size mismatch for {member.name}: {size} != {member.uncompressed_size}"
        )
    if (crc32 & 0xFFFFFFFF) != member.crc32:
        raise RemoteZipError(
            f"member CRC mismatch for {member.name}: {crc32 & 0xFFFFFFFF:08x} "
            f"!= {member.crc32_hex}"
        )
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise RemoteZipError("invalid member SHA-256")


def _receipt(
    source: HTTPRangeSource,
    member: ZipMember,
    target: Path,
    sha256: str,
    *,
    reused: bool,
) -> ExtractionReceipt:
    return ExtractionReceipt(
        archive_url=source.resolved_url,
        member=member.name,
        central_directory_crc32=member.crc32_hex,
        compressed_size=member.compressed_size,
        uncompressed_size=member.uncompressed_size,
        sha256=sha256,
        destination=str(target),
        reused_verified_existing=reused,
    )

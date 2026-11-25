"""Minimal fail-closed NorPix SEQ reader for the bundled MARS top-view files."""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator

from PIL import Image

HEADER_FORMAT = "<i24sii512sIIIIIiIIIdi428s"
HEADER_BYTES = 1024
MAGIC = 0xFEED
JPEG_GRAY_FORMATS = {101, 102}


@dataclass(frozen=True)
class SeqHeader:
    width: int
    height: int
    bit_depth: int
    image_format: int
    allocated_frames: int
    true_image_size: int
    frame_rate: float
    timestamp_bytes: int


class SeqReader:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._handle: BinaryIO = self.path.open("rb")
        self.header = self._read_header()
        self._offsets = self._build_offsets()

    def _read_header(self) -> SeqHeader:
        raw = self._handle.read(HEADER_BYTES)
        if len(raw) != HEADER_BYTES:
            raise ValueError("SEQ header is truncated")
        fields = struct.unpack(HEADER_FORMAT, raw)
        magic, header_size = fields[0], fields[3]
        width, height = fields[5], fields[6]
        bit_depth, image_format = fields[7], fields[10]
        allocated, true_size, frame_rate = fields[11], fields[13], fields[14]
        if magic != MAGIC or header_size != HEADER_BYTES:
            raise ValueError("SEQ magic/header size is invalid")
        if image_format not in JPEG_GRAY_FORMATS:
            raise ValueError(f"unsupported MARS SEQ image format: {image_format}")
        if min(width, height, bit_depth, allocated, frame_rate) <= 0:
            raise ValueError("SEQ header contains non-positive media values")
        return SeqHeader(
            width=width,
            height=height,
            bit_depth=bit_depth,
            image_format=image_format,
            allocated_frames=allocated,
            true_image_size=true_size,
            frame_rate=float(frame_rate),
            timestamp_bytes=0,
        )

    def _scan_offsets(self, timestamp_bytes: int) -> list[tuple[int, int]]:
        offsets: list[tuple[int, int]] = []
        self._handle.seek(HEADER_BYTES)
        file_size = self.path.stat().st_size
        for _ in range(self.header.allocated_frames):
            record_start = self._handle.tell()
            size_raw = self._handle.read(4)
            if len(size_raw) != 4:
                return []
            record_size = struct.unpack("<I", size_raw)[0]
            jpeg_size = record_size - 4
            jpeg_offset = record_start + 4
            next_offset = record_start + record_size + timestamp_bytes
            if jpeg_size <= 0 or next_offset > file_size:
                return []
            marker = self._handle.read(2)
            if marker != b"\xff\xd8":
                return []
            offsets.append((jpeg_offset, jpeg_size))
            self._handle.seek(next_offset)
        return offsets

    def _build_offsets(self) -> tuple[tuple[int, int], ...]:
        # MARS files observed in v1.0 use either 10- or 16-byte timestamps.
        for timestamp_bytes in (10, 16, 8):
            offsets = self._scan_offsets(timestamp_bytes)
            if len(offsets) == self.header.allocated_frames:
                object.__setattr__(
                    self,
                    "header",
                    SeqHeader(
                        **{**self.header.__dict__, "timestamp_bytes": timestamp_bytes}
                    ),
                )
                return tuple(offsets)
        raise ValueError("SEQ frame table does not match allocated_frames")

    def read_frame(self, index: int) -> Image.Image:
        if not 0 <= index < len(self._offsets):
            raise IndexError(index)
        offset, size = self._offsets[index]
        self._handle.seek(offset)
        encoded = self._handle.read(size)
        if len(encoded) != size:
            raise ValueError("SEQ JPEG payload is truncated")
        with Image.open(io.BytesIO(encoded)) as image:
            frame = image.convert("RGB")
            if frame.size != (self.header.width, self.header.height):
                raise ValueError("SEQ frame geometry differs from header")
            return frame.copy()

    def iter_frames(self, start: int, stop: int) -> Iterator[Image.Image]:
        if not 0 <= start <= stop <= len(self._offsets):
            raise ValueError("invalid SEQ frame range")
        for index in range(start, stop):
            yield self.read_frame(index)

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "SeqReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def probe_seq(path: str | Path) -> SeqHeader:
    with SeqReader(path) as reader:
        return reader.header

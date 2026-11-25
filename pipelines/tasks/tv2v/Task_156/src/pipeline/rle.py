from __future__ import annotations

from typing import Any

from PIL import Image


def decode_compressed_counts(encoded: str | bytes) -> tuple[int, ...]:
    """Decode the compact COCO RLE count representation without pycocotools."""
    if isinstance(encoded, bytes):
        try:
            encoded = encoded.decode("ascii")
        except UnicodeDecodeError as error:
            raise ValueError("COCO RLE counts bytes must be ASCII") from error
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("COCO RLE compressed counts must be a non-empty string")

    counts: list[int] = []
    index = 0
    while index < len(encoded):
        value = 0
        shift = 0
        more = True
        final_code = 0
        while more:
            if index >= len(encoded):
                raise ValueError("Truncated COCO RLE compressed counts")
            code = ord(encoded[index]) - 48
            index += 1
            if code < 0 or code > 0x3F:
                raise ValueError("Invalid COCO RLE compressed count character")
            final_code = code
            value |= (code & 0x1F) << (5 * shift)
            more = bool(code & 0x20)
            shift += 1
        if final_code & 0x10:
            value |= -1 << (5 * shift)
        if len(counts) > 2:
            value += counts[-2]
        if value < 0:
            raise ValueError("COCO RLE decoded a negative run length")
        counts.append(value)
    return tuple(counts)


def normalized_rle(rle: Any) -> tuple[int, int, tuple[int, ...]]:
    if not isinstance(rle, dict) or set(rle) != {"size", "counts"}:
        raise ValueError("COCO RLE must contain exactly size and counts")
    size = rle["size"]
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in size)
        or min(size) <= 0
    ):
        raise ValueError("COCO RLE size must be [positive height, positive width]")
    height, width = size
    raw_counts = rle["counts"]
    if isinstance(raw_counts, list):
        if any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0
            for item in raw_counts
        ):
            raise ValueError("Uncompressed COCO RLE counts must be non-negative ints")
        counts = tuple(raw_counts)
    else:
        counts = decode_compressed_counts(raw_counts)
    if not counts or sum(counts) != height * width:
        raise ValueError("COCO RLE run lengths do not equal mask geometry")
    return height, width, counts


def foreground_area(rle: Any) -> int:
    _, _, counts = normalized_rle(rle)
    return sum(counts[1::2])


def decode_rle(rle: Any) -> Image.Image:
    """Decode COCO's column-major binary RLE to an 8-bit Pillow mask."""
    height, width, counts = normalized_rle(rle)
    pixels = bytearray(height * width)
    position = 0
    foreground = False
    for run in counts:
        if foreground and run:
            end = position + run
            for flat_index in range(position, end):
                x, y = divmod(flat_index, height)
                pixels[y * width + x] = 255
        position += run
        foreground = not foreground
    return Image.frombytes("L", (width, height), bytes(pixels))

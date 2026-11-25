#!/usr/bin/env python3
"""Fully decode and structurally audit every extracted Task 135 SDSD PNG."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import re
import struct
import sys
import zlib
from collections import Counter
from pathlib import Path

EXPECTED_FILE_COUNT = 51_250
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SDSD_PATH = re.compile(
    r"^(?P<subset>indoor|outdoor)/(?P<role>input|LQ|GT)/"
    r"pair\d+/\d+\.(?:png)$",
    re.IGNORECASE,
)
CHANNELS_BY_COLOR_TYPE = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate internal PNG CRCs and fully zlib-decode every extracted SDSD "
            "image without modifying source pixels"
        )
    )
    parser.add_argument("--sdsd-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--expected-file-count", type=int, default=EXPECTED_FILE_COUNT)
    return parser.parse_args()


def _parse_png(payload: bytes) -> dict[str, object]:
    if not payload.startswith(PNG_SIGNATURE):
        raise ValueError("invalid PNG signature")
    stream = io.BytesIO(payload)
    stream.seek(len(PNG_SIGNATURE))
    ihdr: tuple[int, int, int, int, int, int, int] | None = None
    idat_parts: list[bytes] = []
    observed_iend = False
    while not observed_iend:
        length_bytes = stream.read(4)
        if len(length_bytes) != 4:
            raise ValueError("truncated PNG chunk length")
        length = struct.unpack(">I", length_bytes)[0]
        chunk_type = stream.read(4)
        chunk_data = stream.read(length)
        crc_bytes = stream.read(4)
        if len(chunk_type) != 4 or len(chunk_data) != length or len(crc_bytes) != 4:
            raise ValueError("truncated PNG chunk")
        expected_crc = struct.unpack(">I", crc_bytes)[0]
        observed_crc = zlib.crc32(chunk_type)
        observed_crc = zlib.crc32(chunk_data, observed_crc) & 0xFFFFFFFF
        if observed_crc != expected_crc:
            label = chunk_type.decode("ascii", errors="replace")
            raise ValueError(f"{label} CRC mismatch")
        if chunk_type == b"IHDR":
            if ihdr is not None or length != 13:
                raise ValueError("invalid or duplicate IHDR")
            ihdr = struct.unpack(">IIBBBBB", chunk_data)
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            if length != 0:
                raise ValueError("non-empty IEND")
            observed_iend = True
    if stream.read(1):
        raise ValueError("trailing bytes after IEND")
    if ihdr is None or not idat_parts:
        raise ValueError("missing IHDR or IDAT")
    width, height, bit_depth, color_type, compression, filter_method, interlace = ihdr
    if width <= 0 or height <= 0:
        raise ValueError("invalid PNG dimensions")
    if compression != 0 or filter_method != 0:
        raise ValueError("unsupported PNG compression or filter method")
    if interlace != 0:
        raise ValueError("interlaced PNG is outside the SDSD decode contract")
    channels = CHANNELS_BY_COLOR_TYPE.get(color_type)
    if channels is None:
        raise ValueError(f"unsupported PNG color type: {color_type}")
    bits_per_row = width * channels * bit_depth
    row_bytes = (bits_per_row + 7) // 8
    try:
        decoded = zlib.decompress(b"".join(idat_parts))
    except zlib.error as exc:
        raise ValueError(f"IDAT zlib decode failed: {exc}") from exc
    expected_decoded_bytes = height * (row_bytes + 1)
    if len(decoded) != expected_decoded_bytes:
        raise ValueError(
            "decoded scanline length mismatch:"
            f" expected={expected_decoded_bytes}, observed={len(decoded)}"
        )
    invalid_filters = {
        decoded[offset]
        for offset in range(0, len(decoded), row_bytes + 1)
        if decoded[offset] not in range(5)
    }
    if invalid_filters:
        raise ValueError(f"invalid PNG row filters: {sorted(invalid_filters)}")
    return {
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "interlace": interlace,
        "decoded_scanline_bytes": len(decoded),
    }


def _audit_one(argument: tuple[Path, str]) -> dict[str, object]:
    path, relative = argument
    try:
        payload = path.read_bytes()
        media = _parse_png(payload)
        return {
            "relative_path": relative,
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "media": media,
            "error": None,
        }
    except Exception as exc:
        return {
            "relative_path": relative,
            "size": path.stat().st_size if path.exists() else None,
            "sha256": None,
            "media": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _safe_write_json(path: Path, payload: dict[str, object]) -> None:
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise FileExistsError(f"refusing to overwrite different report: {path}")
        return
    path.write_text(serialized, encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    root = args.sdsd_root
    if not root.is_dir():
        raise SystemExit(f"SDSD root is not a directory: {root}")
    paths = sorted(path for path in root.rglob("*") if path.is_file())
    arguments: list[tuple[Path, str]] = []
    unexpected_paths: list[str] = []
    for path in paths:
        relative = path.relative_to(root).as_posix()
        if SDSD_PATH.fullmatch(relative) is None:
            unexpected_paths.append(relative)
            continue
        arguments.append((path, relative))
    results: list[dict[str, object]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, result in enumerate(
            executor.map(_audit_one, arguments, chunksize=8), start=1
        ):
            results.append(result)
            if index % 1_000 == 0:
                print(
                    f"decoded {index}/{len(arguments)} PNG files",
                    file=sys.stderr,
                    flush=True,
                )
    failures = [
        {
            "relative_path": result["relative_path"],
            "error": result["error"],
        }
        for result in results
        if result["error"] is not None
    ]
    media_counts: Counter[str] = Counter()
    group_counts: Counter[tuple[str, str]] = Counter()
    group_bytes: Counter[tuple[str, str]] = Counter()
    manifest_digest = hashlib.sha256()
    for result in results:
        relative = str(result["relative_path"])
        match = SDSD_PATH.fullmatch(relative)
        if match is None:
            raise AssertionError(
                f"validated path no longer matches SDSD layout: {relative}"
            )
        group = (match.group("subset").lower(), match.group("role").lower())
        group_counts[group] += 1
        if isinstance(result["size"], int):
            group_bytes[group] += result["size"]
        media = result["media"]
        if isinstance(media, dict):
            media_key = (
                f"{media['width']}x{media['height']}/"
                f"bit-depth-{media['bit_depth']}/"
                f"color-type-{media['color_type']}/"
                f"interlace-{media['interlace']}"
            )
            media_counts[media_key] += 1
        identity_line = json.dumps(
            [relative, result["size"], result["sha256"]],
            separators=(",", ":"),
            ensure_ascii=False,
        )
        manifest_digest.update(identity_line.encode("utf-8"))
        manifest_digest.update(b"\n")
    file_count_matches = len(arguments) == args.expected_file_count
    passed = (
        file_count_matches
        and not failures
        and not unexpected_paths
        and len(results) == len(arguments)
    )
    report: dict[str, object] = {
        "schema_version": "task-135-sdsd-png-decode-audit/1",
        "source_locator": "SDSD/extracted-root",
        "status": "PASS" if passed else "FAIL",
        "expected_png_file_count": args.expected_file_count,
        "observed_png_file_count": len(arguments),
        "file_count_matches": file_count_matches,
        "unexpected_file_count": len(unexpected_paths),
        "unexpected_paths": unexpected_paths,
        "decode_failure_count": len(failures),
        "decode_failures": failures,
        "total_compressed_png_bytes": sum(
            int(result["size"]) for result in results if isinstance(result["size"], int)
        ),
        "groups": [
            {
                "subset": subset,
                "role": role,
                "file_count": group_counts[(subset, role)],
                "compressed_png_bytes": group_bytes[(subset, role)],
            }
            for subset, role in sorted(group_counts)
        ],
        "decoded_media_profiles": [
            {"profile": profile, "file_count": count}
            for profile, count in sorted(media_counts.items())
        ],
        "relative_file_manifest_sha256": manifest_digest.hexdigest(),
        "checks": {
            "png_signature": "complete",
            "chunk_crc": "complete",
            "idat_zlib_decode": "complete",
            "decoded_scanline_length": "complete",
            "row_filter_range": "complete",
            "pixel_values_modified": False,
        },
    }
    _safe_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "observed_png_file_count": report["observed_png_file_count"],
                "decode_failure_count": report["decode_failure_count"],
                "relative_file_manifest_sha256": report[
                    "relative_file_manifest_sha256"
                ],
            },
            indent=2,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

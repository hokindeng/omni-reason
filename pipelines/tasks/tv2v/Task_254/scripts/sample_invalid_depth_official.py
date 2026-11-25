#!/usr/bin/env python3
"""Sample first/middle/last official depth frames via bounded HTTP ranges."""

from __future__ import annotations

import argparse
import binascii
import http.client
import io
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from scripts.census_official import APPLE_BASE, _zip_infos
from src.pipeline.config import DEFAULT_CONFIG

LOCAL_FILE_HEADER = struct.Struct("<IHHHHHIIIHH")
LOCAL_FILE_SIGNATURE = 0x04034B50


def _absolute_range(
    url: str, *, start: int, end: int, attempts: int = 6
) -> bytes:
    if start < 0 or end < start:
        raise ValueError("invalid HTTP byte range")
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "tv2v-task254-depth-audit/1",
                },
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:
                    raise RuntimeError(
                        f"server ignored bounded Range request: HTTP {response.status}"
                    )
                data = response.read()
            if len(data) != end - start + 1:
                raise RuntimeError("official Range response length mismatch")
            return data
        except (
            OSError,
            http.client.IncompleteRead,
            urllib.error.URLError,
            RuntimeError,
        ) as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise RuntimeError(f"failed official Range request for {url}: {last_error}")


def _member_bytes(url: str, info: zipfile.ZipInfo) -> bytes:
    header = _absolute_range(
        url,
        start=info.header_offset,
        end=info.header_offset + LOCAL_FILE_HEADER.size - 1,
    )
    (
        signature,
        _extract_version,
        flags,
        compression,
        _modified_time,
        _modified_date,
        _crc32,
        _compressed_size,
        _uncompressed_size,
        filename_length,
        extra_length,
    ) = LOCAL_FILE_HEADER.unpack(header)
    if signature != LOCAL_FILE_SIGNATURE:
        raise ValueError(f"invalid ZIP local header for {info.filename}")
    if flags & 0x1:
        raise ValueError(f"encrypted ZIP member is unsupported: {info.filename}")
    if compression != info.compress_type:
        raise ValueError(f"ZIP compression method drift for {info.filename}")
    data_start = info.header_offset + LOCAL_FILE_HEADER.size + filename_length + extra_length
    compressed = _absolute_range(
        url,
        start=data_start,
        end=data_start + info.compress_size - 1,
    )
    if compression == zipfile.ZIP_STORED:
        payload = compressed
    elif compression == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(compressed, -zlib.MAX_WBITS)
    else:
        raise ValueError(
            f"unsupported ZIP compression method {compression} for {info.filename}"
        )
    if len(payload) != info.file_size:
        raise ValueError(f"ZIP member size mismatch for {info.filename}")
    if binascii.crc32(payload) & 0xFFFFFFFF != info.CRC:
        raise ValueError(f"ZIP member CRC mismatch for {info.filename}")
    return payload


def _depth_infos(
    infos: list[zipfile.ZipInfo], *, video_id: str
) -> list[zipfile.ZipInfo]:
    marker = f"/{video_id}_frames/lowres_depth/"
    return sorted(
        (
            info
            for info in infos
            if marker in f"/{info.filename.lstrip('/')}"
            and info.filename.endswith(".png")
            and not info.is_dir()
        ),
        key=lambda info: (float(Path(info.filename).stem[len(video_id) + 1 :]), info.filename),
    )


def inspect_sequence(split: str, video_id: str) -> dict[str, Any]:
    url = f"{APPLE_BASE}/threedod/{split}/{video_id}.zip"
    infos, _archive = _zip_infos(url)
    depth_infos = _depth_infos(infos, video_id=video_id)
    if not depth_infos:
        raise ValueError(f"no depth frames in {split}/{video_id}")
    indices = sorted({0, len(depth_infos) // 2, len(depth_infos) - 1})
    frames: list[dict[str, Any]] = []
    for index in indices:
        info = depth_infos[index]
        payload = _member_bytes(url, info)
        with Image.open(io.BytesIO(payload)) as image:
            if image.size != (DEFAULT_CONFIG.width, DEFAULT_CONFIG.height):
                raise ValueError(f"unexpected depth geometry for {info.filename}")
            depth = np.asarray(image).copy()
        if depth.ndim != 2 or depth.dtype.kind not in {"u", "i"}:
            raise ValueError(f"unexpected depth encoding for {info.filename}")
        invalid = depth == DEFAULT_CONFIG.invalid_raw_depth
        valid = depth[~invalid]
        frames.append(
            {
                "frame_index": index,
                "frame_stem": Path(info.filename).stem,
                "invalid_fraction": round(float(np.mean(invalid)), 12),
                "valid_depth_mm_min": int(np.min(valid)) if valid.size else None,
                "valid_depth_mm_max": int(np.max(valid)) if valid.size else None,
            }
        )
    return {"split": split, "video_id": video_id, "sampled_frames": frames}


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _quantiles(values: list[float]) -> dict[str, float]:
    points = np.quantile(np.asarray(values, dtype=np.float64), [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
    return {
        name: round(float(value), 12)
        for name, value in zip(
            ("minimum", "p05", "p25", "median", "p75", "p95", "maximum"),
            points,
            strict=True,
        )
    }


def _result(
    *,
    requested_count: int,
    rows: list[dict[str, Any]],
    failures: list[dict[str, str]],
    final: bool,
) -> dict[str, Any]:
    frame_invalid = [
        float(frame["invalid_fraction"])
        for row in rows
        for frame in row["sampled_frames"]
    ]
    sequence_invalid = [
        float(np.median([frame["invalid_fraction"] for frame in row["sampled_frames"]]))
        for row in rows
    ]
    return {
        "schema": (
            "task254-official-invalid-depth-sample/1"
            if final and not failures and len(rows) == requested_count
            else "task254-official-invalid-depth-checkpoint/1"
        ),
        "sampling": "first-middle-last-depth-frame-per-sequence",
        "requested_sequence_count": requested_count,
        "successful_sequence_count": len(rows),
        "failure_count": len(failures),
        "sampled_frame_count": len(frame_invalid),
        "frame_invalid_fraction_quantiles": _quantiles(frame_invalid) if frame_invalid else {},
        "sequence_median_invalid_fraction_quantiles": (
            _quantiles(sequence_invalid) if sequence_invalid else {}
        ),
        "frames_with_any_invalid_depth": sum(value > 0 for value in frame_invalid),
        "frames_with_all_invalid_depth": sum(value == 1 for value in frame_invalid),
        "sequences": sorted(rows, key=lambda row: (row["split"], row["video_id"])),
        "failures": sorted(failures, key=lambda row: (row["split"], row["video_id"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    identities = [
        (str(row["split"]), str(row["video_id"])) for row in inventory["sequences"]
    ]
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be positive")
        identities = identities[: args.limit]
    requested_keys = set(identities)
    rows: list[dict[str, Any]] = []
    if args.resume_from is not None:
        resume = json.loads(args.resume_from.read_text(encoding="utf-8"))
        rows = [
            row
            for row in resume.get("sequences", [])
            if (str(row["split"]), str(row["video_id"])) in requested_keys
        ]
    reused = {(str(row["split"]), str(row["video_id"])) for row in rows}
    if len(reused) != len(rows):
        raise SystemExit("--resume-from contains duplicate sequence rows")
    pending = [identity for identity in identities if identity not in reused]
    failures: list[dict[str, str]] = []
    completed = 0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(inspect_sequence, split, video_id): (split, video_id)
            for split, video_id in pending
        }
        for future in as_completed(futures):
            split, video_id = futures[future]
            try:
                rows.append(future.result())
            except Exception as error:  # noqa: BLE001 -- audit records all failures.
                failures.append(
                    {
                        "split": split,
                        "video_id": video_id,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
            completed += 1
            if completed % 50 == 0 or completed == len(pending):
                _write_json_atomic(
                    args.output,
                    _result(
                        requested_count=len(identities),
                        rows=rows,
                        failures=failures,
                        final=False,
                    ),
                )
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "completed": completed,
                            "total": len(pending),
                            "reused": len(reused),
                            "failures": len(failures),
                            "elapsed_s": round(time.monotonic() - started, 1),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    result = _result(
        requested_count=len(identities), rows=rows, failures=failures, final=True
    )
    _write_json_atomic(args.output, result)
    print(
        json.dumps(
            {
                "event": "complete",
                "successful_sequences": len(rows),
                "sampled_frames": result["sampled_frame_count"],
                "failures": len(failures),
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

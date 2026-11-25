#!/usr/bin/env python3
"""Read official Apple ZIP central directories and freeze the Task 254 catalog."""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import io
import json
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import pairwise
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.catalog import (
    balanced_segment_ranges,
    build_inventory,
    pair_manifest_sha256,
    timestamp_from_stem,
)
from src.pipeline.config import DEFAULT_CONFIG

APPLE_BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1"
CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


class TailReader(io.RawIOBase):
    """Seekable logical file backed only by its downloaded suffix."""

    def __init__(self, *, total_size: int, start: int, data: bytes) -> None:
        self.total_size = total_size
        self.start = start
        self.data = data
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self.position + offset
        elif whence == io.SEEK_END:
            target = self.total_size + offset
        else:
            raise ValueError(f"unsupported seek whence: {whence}")
        if not 0 <= target <= self.total_size:
            raise OSError("seek outside logical ZIP")
        self.position = target
        return target

    def read(self, size: int = -1) -> bytes:
        if self.position < self.start:
            raise OSError("ZIP central directory extends before downloaded suffix")
        relative = self.position - self.start
        available = len(self.data) - relative
        if available <= 0:
            return b""
        count = available if size is None or size < 0 else min(size, available)
        result = self.data[relative : relative + count]
        self.position += len(result)
        return result


def _request(url: str, *, suffix_bytes: int, attempts: int = 6) -> tuple[bytes, Any]:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes=-{suffix_bytes}",
                    "User-Agent": "tv2v-task254-census/1",
                },
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:
                    raise RuntimeError(
                        f"server ignored bounded Range request for {url}: HTTP {response.status}"
                    )
                data = response.read()
                match = CONTENT_RANGE.fullmatch(
                    str(response.headers.get("Content-Range", ""))
                )
                if match is None:
                    raise RuntimeError(f"missing Content-Range for {url}")
                start, end, _total = (int(item) for item in match.groups())
                if len(data) != end - start + 1:
                    raise RuntimeError(f"incomplete Range response for {url}")
                return data, response.headers
        except (
            OSError,
            http.client.IncompleteRead,
            urllib.error.URLError,
            RuntimeError,
        ) as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise RuntimeError(f"failed to read official ZIP suffix: {url}: {last_error}")


def _zip_infos(url: str) -> tuple[list[zipfile.ZipInfo], dict[str, object]]:
    for suffix_bytes in (512 * 1024, 1024 * 1024, 2 * 1024 * 1024, 4 * 1024 * 1024):
        data, headers = _request(url, suffix_bytes=suffix_bytes)
        match = CONTENT_RANGE.fullmatch(str(headers.get("Content-Range", "")))
        if match is None:
            raise ValueError(f"missing Content-Range for {url}")
        start, end, total = (int(item) for item in match.groups())
        if end - start + 1 != len(data) or end + 1 != total:
            raise ValueError(f"inconsistent Range identity for {url}")
        try:
            with zipfile.ZipFile(TailReader(total_size=total, start=start, data=data)) as archive:
                infos = archive.infolist()
            return infos, {
                "upstream_url": url,
                "bytes": total,
                "etag": str(headers.get("ETag", "")).strip('"'),
                "last_modified": str(headers.get("Last-Modified", "")),
                "accept_ranges": str(headers.get("Accept-Ranges", "")),
                "central_directory_suffix_bytes": len(data),
            }
        except (OSError, zipfile.BadZipFile):
            continue
    raise ValueError(f"ZIP central directory exceeds the bounded 4 MiB suffix: {url}")


def _asset_stems(
    infos: list[zipfile.ZipInfo],
    *,
    video_id: str,
    folder: str,
    suffix: str,
) -> tuple[str, ...]:
    marker = f"/{video_id}_frames/{folder}/"
    result = []
    for info in infos:
        normalized = f"/{info.filename.lstrip('/')}"
        if marker in normalized and normalized.endswith(suffix) and not info.is_dir():
            result.append(Path(info.filename).stem)
    return tuple(sorted(result))


def inspect_sequence(split: str, video_id: str) -> dict[str, Any]:
    url = f"{APPLE_BASE}/threedod/{split}/{video_id}.zip"
    infos, archive_identity = _zip_infos(url)
    rgb = _asset_stems(
        infos, video_id=video_id, folder="lowres_wide", suffix=".png"
    )
    depth = _asset_stems(
        infos, video_id=video_id, folder="lowres_depth", suffix=".png"
    )
    intrinsics = _asset_stems(
        infos,
        video_id=video_id,
        folder="lowres_wide_intrinsics",
        suffix=".pincam",
    )
    rgb_set, depth_set, intrinsics_set = set(rgb), set(depth), set(intrinsics)
    paired = tuple(
        sorted(
            rgb_set & depth_set & intrinsics_set,
            key=lambda stem: (timestamp_from_stem(stem, video_id=video_id), stem),
        )
    )
    if len(paired) < 2:
        raise ValueError(f"{split}/{video_id} has fewer than two paired frames")
    timestamps = [timestamp_from_stem(stem, video_id=video_id) for stem in paired]
    deltas = [right - left for left, right in pairwise(timestamps)]
    if any(delta <= 0 for delta in deltas):
        raise ValueError(f"{split}/{video_id} has non-increasing timestamps")
    ordered_entries = [
        {
            "name": info.filename,
            "bytes": info.file_size,
            "compressed_bytes": info.compress_size,
            "crc32": f"{info.CRC:08x}",
        }
        for info in sorted(infos, key=lambda value: value.filename)
        if not info.is_dir()
    ]
    segments = balanced_segment_ranges(len(paired))
    median_delta = statistics.median(deltas)
    return {
        "split": split,
        "video_id": video_id,
        "rgb_frame_count": len(rgb),
        "depth_frame_count": len(depth),
        "intrinsics_frame_count": len(intrinsics),
        "paired_frame_count": len(paired),
        "rgb_pair_completeness": len(paired) / len(rgb),
        "depth_pair_completeness": len(paired) / len(depth),
        "intrinsics_pair_completeness": len(paired) / len(intrinsics),
        "rgb_only_count": len(rgb_set - depth_set),
        "depth_only_count": len(depth_set - rgb_set),
        "intrinsics_only_count": len(intrinsics_set - rgb_set - depth_set),
        "first_frame_stem": paired[0],
        "last_frame_stem": paired[-1],
        "first_timestamp_s": timestamps[0],
        "last_timestamp_s": timestamps[-1],
        "median_delta_s": median_delta,
        "derived_median_fps": 1.0 / median_delta,
        "pair_manifest_sha256": pair_manifest_sha256(paired),
        "segment_count": len(segments),
        "zip_central_directory_sha256": hashlib.sha256(
            json.dumps(
                ordered_entries, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest(),
        "source_archive": archive_identity,
    }


def load_split_rows(path: Path) -> list[tuple[str, str]]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != DEFAULT_CONFIG.upstream_split_csv_sha256:
        raise ValueError("official 3DOD split CSV SHA-256 mismatch")
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    identities = [(str(row["fold"]), str(row["video_id"])) for row in rows]
    if len(identities) != DEFAULT_CONFIG.source_sequence_count:
        raise ValueError("official 3DOD split CSV does not contain 5,047 sequences")
    return identities


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _checkpoint(
    *,
    output: Path,
    requested_count: int,
    rows: list[dict[str, Any]],
    failures: list[dict[str, str]],
) -> None:
    _write_json_atomic(
        output,
        {
            "schema": "task254-official-census-checkpoint/1",
            "requested_sequence_count": requested_count,
            "completed_sequence_count": len(rows) + len(failures),
            "successful_sequence_count": len(rows),
            "failure_count": len(failures),
            "sequences": sorted(rows, key=lambda row: (row["split"], row["video_id"])),
            "failures": sorted(
                failures, key=lambda row: (row["split"], row["video_id"])
            ),
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--video-id", action="append", default=[])
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="reuse successful sequence rows from an earlier checkpoint",
    )
    args = parser.parse_args()
    identities = load_split_rows(args.split_csv)
    if args.video_id:
        requested = set(args.video_id)
        identities = [item for item in identities if item[1] in requested]
        missing = requested - {item[1] for item in identities}
        if missing:
            raise SystemExit(f"unknown official video IDs: {sorted(missing)}")
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be positive")
        identities = identities[: args.limit]
    complete = len(identities) == DEFAULT_CONFIG.source_sequence_count
    requested_identities = list(identities)
    requested_keys = set(requested_identities)
    lock = threading.Lock()
    completed = 0
    rows: list[dict[str, Any]] = []
    if args.resume_from is not None:
        resume = json.loads(args.resume_from.read_text(encoding="utf-8"))
        for row in resume.get("sequences", []):
            key = (str(row["split"]), str(row["video_id"]))
            if key in requested_keys:
                rows.append(row)
        if len({(row["split"], row["video_id"]) for row in rows}) != len(rows):
            raise SystemExit("--resume-from contains duplicate successful sequence rows")
    reused_keys = {(str(row["split"]), str(row["video_id"])) for row in rows}
    identities = [identity for identity in identities if identity not in reused_keys]
    failures: list[dict[str, str]] = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(inspect_sequence, split, video_id): (split, video_id)
            for split, video_id in identities
        }
        for future in as_completed(futures):
            split, video_id = futures[future]
            try:
                rows.append(future.result())
            except Exception as error:  # noqa: BLE001 -- census must record every failed row.
                failures.append(
                    {
                        "split": split,
                        "video_id": video_id,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
            with lock:
                completed += 1
                if completed % 50 == 0 or completed == len(identities):
                    print(
                        json.dumps(
                            {
                                "event": "progress",
                                "completed": completed,
                                "total": len(identities),
                                "reused": len(reused_keys),
                                "failures": len(failures),
                                "elapsed_s": round(time.monotonic() - started, 1),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    _checkpoint(
                        output=args.output,
                        requested_count=len(requested_identities),
                        rows=rows,
                        failures=failures,
                    )
    if failures:
        result: dict[str, Any] = {
            "schema": "task254-official-census-failure/1",
            "requested_sequence_count": len(requested_identities),
            "completed_sequence_count": len(rows) + len(failures),
            "successful_sequence_count": len(rows),
            "failure_count": len(failures),
            "sequences": sorted(rows, key=lambda row: (row["split"], row["video_id"])),
            "failures": sorted(failures, key=lambda row: (row["split"], row["video_id"])),
        }
    else:
        result = build_inventory(rows, complete_population=complete)
    _write_json_atomic(args.output, result)
    print(
        json.dumps(
            {
                "event": "complete",
                "sequence_count": len(rows),
                "failure_count": len(failures),
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

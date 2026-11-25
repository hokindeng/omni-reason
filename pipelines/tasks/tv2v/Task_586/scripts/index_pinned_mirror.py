#!/usr/bin/env python3
"""Index pinned How2Sign ZIP directories without downloading video payloads."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


REPOSITORY = "aipieces/How2Sign"
REVISION = "1231830fc1e8d77555a245ca22353b144e168111"
DIRECTORIES = {
    "train": "train_raw_videos",
    "val": "val_raw_videos",
    "test": "test_raw_videos",
}
SPLITS = tuple(DIRECTORIES)
EXPECTED_SHARDS = {"train": 83, "val": 14, "test": 8}
USER_AGENT = "task586-range-index/1.0"


def canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def retry_delay(attempt: int) -> None:
    time.sleep(2**attempt)


def api_json(url: str) -> Any:
    for attempt in range(6):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            json.JSONDecodeError,
            TimeoutError,
            urllib.error.URLError,
        ):
            if attempt == 5:
                raise
            retry_delay(attempt)
    raise AssertionError("unreachable")


def discover_shards() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split, directory in DIRECTORIES.items():
        url = (
            f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/"
            f"{REVISION}/{directory}?recursive=true&expand=false&limit=1000"
        )
        for item in api_json(url):
            path = str(item.get("path", ""))
            if item.get("type") != "file" or not path.endswith(".zip"):
                continue
            rows.append(
                {
                    "split": split,
                    "path": path,
                    "size": int(item["size"]),
                    "git_oid": str(item["oid"]),
                }
            )
    rows.sort(key=lambda row: (SPLITS.index(str(row["split"])), str(row["path"])))
    observed = {
        split: sum(row["split"] == split for row in rows) for split in SPLITS
    }
    if observed != EXPECTED_SHARDS:
        raise RuntimeError(f"unexpected pinned mirror shard census: {observed}")
    return rows


class HttpRangeReader(io.RawIOBase):
    """Minimal seekable reader that fails closed if a server ignores Range."""

    def __init__(self, url: str, expected_size: int):
        super().__init__()
        self._position = 0
        self.transferred_bytes = 0
        for attempt in range(6):
            request = urllib.request.Request(
                url, method="HEAD", headers={"User-Agent": USER_AGENT}
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    self._url = response.geturl()
                    self._size = int(response.headers["Content-Length"])
                break
            except (
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                TimeoutError,
                urllib.error.URLError,
            ):
                if attempt == 5:
                    raise
                retry_delay(attempt)
        if self._size != expected_size:
            raise RuntimeError(
                f"pinned file size changed: expected {expected_size}, got {self._size}"
            )

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._position + offset
        elif whence == io.SEEK_END:
            position = self._size + offset
        else:
            raise ValueError(f"unsupported whence: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self._position = position
        return position

    def readinto(self, buffer) -> int:
        if self._position >= self._size:
            return 0
        length = min(len(buffer), self._size - self._position)
        end = self._position + length - 1
        expected_range = f"bytes {self._position}-{end}/{self._size}"
        for attempt in range(6):
            request = urllib.request.Request(
                self._url,
                headers={
                    "Range": f"bytes={self._position}-{end}",
                    "User-Agent": USER_AGENT,
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    if response.status != 206:
                        raise RuntimeError(
                            f"server ignored byte Range with status {response.status}"
                        )
                    if response.headers.get("Content-Range") != expected_range:
                        raise RuntimeError("unexpected Content-Range")
                    data = response.read(length + 1)
                if len(data) != length:
                    raise http.client.IncompleteRead(data, length - len(data))
                break
            except (
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                TimeoutError,
                urllib.error.URLError,
            ):
                if attempt == 5:
                    raise
                retry_delay(attempt)
        buffer[:length] = data
        self._position += length
        self.transferred_bytes += length
        return length


def normalized_video_id(filename: str) -> str:
    suffix = "-rgb_front.mp4"
    if not filename.endswith(suffix):
        raise ValueError(f"unexpected frontal-video filename: {filename}")
    return filename[: -len(".mp4")]


def index_shard(row: dict[str, object]) -> dict[str, object]:
    source_path = str(row["path"])
    url = (
        f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/"
        f"{urllib.parse.quote(source_path, safe='/')}?download=true"
    )
    reader = HttpRangeReader(url, int(row["size"]))
    members: list[dict[str, object]] = []
    with zipfile.ZipFile(io.BufferedReader(reader)) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            basename = Path(info.filename).name
            members.append(
                {
                    "video_id": normalized_video_id(basename),
                    "filename": basename,
                    "member": info.filename,
                    "size": info.file_size,
                    "compressed_size": info.compress_size,
                    "crc32": f"{info.CRC:08x}",
                }
            )
    members.sort(key=lambda item: str(item["video_id"]))
    return {**row, "members": members, "range_bytes": reader.transferred_bytes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        raise SystemExit("--workers must be in [1, 12]")

    rows = discover_shards()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        shards = list(pool.map(index_shard, rows))
    shards.sort(key=lambda row: (SPLITS.index(str(row["split"])), str(row["path"])))

    source_ids: set[tuple[str, str]] = set()
    split_summary: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        split_shards = [row for row in shards if row["split"] == split]
        video_count = 0
        for shard in split_shards:
            for member in shard["members"]:
                key = (split, str(member["video_id"]))
                if key in source_ids:
                    raise RuntimeError(f"duplicate continuous-video ID: {key}")
                source_ids.add(key)
                video_count += 1
        split_summary[split] = {
            "shard_count": len(split_shards),
            "shard_bytes": sum(int(row["size"]) for row in split_shards),
            "video_count": video_count,
        }

    payload = {
        "schema_version": "task586-how2sign-mirror-index/1",
        "task_id": "Task_586",
        "mirror_repository": REPOSITORY,
        "mirror_revision": REVISION,
        "index_method": "ZIP central directories read with fail-closed HTTP byte ranges",
        "split_summary": split_summary,
        "range_bytes": sum(int(row.pop("range_bytes")) for row in shards),
        "shards": shards,
    }
    payload["index_content_sha256"] = hashlib.sha256(canonical_json(payload)).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_json(payload))
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(args.output),
                "shard_count": len(shards),
                "video_count": len(source_ids),
                "range_bytes": payload["range_bytes"],
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

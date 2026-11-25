#!/usr/bin/env python3
"""Build a revision-exact TartanGround lcam_front archive/frame census."""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.catalog import build_inventory  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402


ARCHIVE_RE = re.compile(
    r"^(?P<environment>[^/]+)/Data_(?P<motion>omni|diff|anymal)/"
    r"(?P<trajectory>P\d{4})/(?P<modality>image|depth)_lcam_front\.zip$"
)
IMAGE_MEMBER_RE = re.compile(r"^image_lcam_front/(\d+)_lcam_front\.png$")
DEPTH_MEMBER_RE = re.compile(r"^depth_lcam_front/(\d+)_lcam_front_depth\.png$")


class HttpRangeFile(io.RawIOBase):
    """Small seekable HTTP reader with aligned immutable range caching."""

    def __init__(self, url: str, *, expected_size: int, block_size: int = 256 << 10):
        super().__init__()
        self.url = url
        self.size = expected_size
        self.block_size = block_size
        self.position = 0
        self.cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError("invalid seek mode")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = position
        return position

    def _block(self, index: int) -> bytes:
        if index in self.cache:
            return self.cache[index]
        start = index * self.block_size
        end = min(self.size, start + self.block_size) - 1
        expected = end - start + 1
        last_error: Exception | None = None
        for attempt in range(5):
            request = urllib.request.Request(
                self.url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "Accept-Encoding": "identity",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    payload = response.read()
                    content_range = response.headers.get("Content-Range", "")
                if len(payload) != expected or not content_range.startswith(
                    f"bytes {start}-{end}/"
                ):
                    raise ValueError(
                        f"expected {start}-{end}, got "
                        f"{len(payload)} bytes/{content_range!r}"
                    )
                break
            except Exception as error:  # transient CDN/range failures are retryable
                last_error = error
                if attempt == 4:
                    raise IOError(
                        f"immutable range failed after five attempts for {self.url}"
                    ) from last_error
                time.sleep(min(2**attempt, 8))
        else:
            raise AssertionError("unreachable HTTP range retry state")
        self.cache[index] = payload
        return payload

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        chunks: list[bytes] = []
        remaining = size
        while remaining:
            index, offset = divmod(self.position, self.block_size)
            block = self._block(index)
            take = min(remaining, len(block) - offset)
            if take <= 0:
                raise IOError("HTTP block cache made no read progress")
            chunks.append(block[offset : offset + take])
            self.position += take
            remaining -= take
        return b"".join(chunks)


def git_pointer_inventory(git_dir: Path) -> list[dict[str, Any]]:
    revision = subprocess.check_output(
        ["git", f"--git-dir={git_dir}", "rev-parse", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()
    if revision != DEFAULT_CONFIG.upstream_revision:
        raise ValueError(
            f"dataset checkout is {revision}, expected {DEFAULT_CONFIG.upstream_revision}"
        )
    listing = subprocess.check_output(
        [
            "git",
            f"--git-dir={git_dir}",
            "ls-tree",
            "-r",
            "--format=%(objectname)\t%(path)",
            revision,
        ],
        text=True,
        encoding="utf-8",
    )
    selected: list[tuple[str, str, re.Match[str]]] = []
    for line in listing.splitlines():
        blob_oid, path = line.split("\t", 1)
        match = ARCHIVE_RE.fullmatch(path)
        if match:
            selected.append((blob_oid, path, match))
    batch = subprocess.check_output(
        ["git", f"--git-dir={git_dir}", "cat-file", "--batch"],
        input="".join(f"{oid}\n" for oid, _path, _match in selected).encode("ascii"),
    )
    position = 0
    result: list[dict[str, Any]] = []
    for blob_oid, path, match in selected:
        newline = batch.index(b"\n", position)
        header = batch[position:newline].decode("ascii").split()
        if header[:2] != [blob_oid, "blob"]:
            raise ValueError(f"unexpected git cat-file header for {path}")
        size = int(header[2])
        position = newline + 1
        pointer = batch[position : position + size].decode("utf-8")
        position += size + 1
        fields = dict(item.split(" ", 1) for item in pointer.strip().splitlines())
        if fields.get("version") != "https://git-lfs.github.com/spec/v1":
            raise ValueError(f"{path} is not a Git LFS pointer")
        sha256 = fields["oid"].removeprefix("sha256:")
        payload_size = int(fields["size"])
        result.append(
            {
                **match.groupdict(),
                "path": path,
                "bytes": payload_size,
                "sha256": sha256,
                "git_blob_oid": blob_oid,
            }
        )
    return result


def member_ids(archive: dict[str, Any]) -> list[int]:
    quoted = urllib.parse.quote(str(archive["path"]), safe="/")
    url = (
        f"{DEFAULT_CONFIG.upstream_repository}/resolve/"
        f"{DEFAULT_CONFIG.upstream_revision}/{quoted}?download=true"
    )
    reader = HttpRangeFile(url, expected_size=int(archive["bytes"]))
    pattern = IMAGE_MEMBER_RE if archive["modality"] == "image" else DEPTH_MEMBER_RE
    with zipfile.ZipFile(reader) as source:
        ids: list[int] = []
        for info in source.infolist():
            if info.is_dir():
                continue
            match = pattern.fullmatch(info.filename)
            if match is None:
                raise ValueError(
                    f"unexpected {archive['modality']} member in {archive['path']}: "
                    f"{info.filename}"
                )
            ids.append(int(match.group(1)))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"empty or duplicate frame IDs in {archive['path']}")
    return sorted(ids)


def inspect_pair(source_id: str, pair: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if set(pair) != {"image", "depth"}:
        raise ValueError(f"missing image/depth archive for {source_id}")
    image_ids = member_ids(pair["image"])
    depth_ids = member_ids(pair["depth"])
    if image_ids != depth_ids:
        raise ValueError(f"RGB/depth frame-ID mismatch for {source_id}")
    environment, data_motion, trajectory = source_id.split("/")
    return {
        "source_id": source_id,
        "environment": environment,
        "motion": data_motion.removeprefix("Data_"),
        "trajectory": trajectory,
        "archives": {
            "image": {
                name: pair["image"][name]
                for name in ("path", "bytes", "sha256", "git_blob_oid")
            },
            "depth": {
                name: pair["depth"][name]
                for name in ("path", "bytes", "sha256", "git_blob_oid")
            },
        },
        "paired_frame_count": len(image_ids),
        "first_frame_id": image_ids[0],
        "last_frame_id": image_ids[-1],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-git-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only-source", action="append", default=[])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 32:
        raise ValueError("--workers must be between 1 and 32")
    if args.progress_every < 1:
        raise ValueError("--progress-every must be positive")

    archives = git_pointer_inventory(args.dataset_git_dir.resolve())
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for archive in archives:
        source_id = "/".join(str(archive["path"]).split("/")[:3])
        pairs.setdefault(source_id, {})[str(archive["modality"])] = archive
    selected_ids = sorted(args.only_source) if args.only_source else sorted(pairs)
    missing = set(selected_ids) - set(pairs)
    if missing:
        raise ValueError(f"unknown --only-source values: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    if args.checkpoint and args.checkpoint.exists():
        checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        if checkpoint.get("upstream_revision") != DEFAULT_CONFIG.upstream_revision:
            raise ValueError("checkpoint revision differs from the frozen dataset")
        rows = list(checkpoint.get("rows", []))
    completed_ids = {row["source_id"] for row in rows}
    if not completed_ids <= set(selected_ids):
        raise ValueError("checkpoint contains sources outside the selected census")
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(inspect_pair, source_id, pairs[source_id]): source_id
            for source_id in selected_ids
            if source_id not in completed_ids
        }
        for future in as_completed(futures):
            source_id = futures[future]
            try:
                row = future.result()
            except Exception as error:
                print(
                    json.dumps(
                        {
                            "status": "FAILED",
                            "source": source_id,
                            "error_type": type(error).__name__,
                            "error": str(error),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
                for pending in futures:
                    pending.cancel()
                raise
            with lock:
                rows.append(row)
                if args.checkpoint:
                    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    temporary_checkpoint = args.checkpoint.with_suffix(
                        args.checkpoint.suffix + ".tmp"
                    )
                    temporary_checkpoint.write_text(
                        json.dumps(
                            {
                                "schema": "task372-census-checkpoint/1",
                                "upstream_revision": DEFAULT_CONFIG.upstream_revision,
                                "rows": rows,
                            },
                            ensure_ascii=False,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    temporary_checkpoint.replace(args.checkpoint)
                if len(rows) % args.progress_every == 0 or len(rows) == len(selected_ids):
                    print(
                        json.dumps(
                            {
                                "last_source": row["source_id"],
                                "completed": len(rows),
                                "total": len(selected_ids),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
    complete = not args.only_source
    inventory = build_inventory(rows, complete_population=complete)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "complete_population": complete,
                "trajectory_count": inventory["trajectory_count"],
                "paired_frame_count": inventory["paired_frame_count"],
                "candidate_count": inventory["candidate_count"],
                "inventory_digest": inventory["inventory_digest"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

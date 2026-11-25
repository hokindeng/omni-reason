from __future__ import annotations

import io
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Iterable

import requests
from huggingface_hub import HfApi, hf_hub_url
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import (
    FRAME_COUNT,
    FULL_DIFFICULTIES,
    FULL_WINDOW_STRIDE,
    TASK_ID,
    TASK_NAME,
    UPSTREAM_REPOSITORY,
    UPSTREAM_REVISION,
)


def _session() -> requests.Session:
    retry = Retry(
        total=8,
        connect=8,
        read=8,
        status=8,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


class HttpRangeReader(io.RawIOBase):
    """Small seekable reader used by zipfile to fetch only remote ZIP metadata."""

    def __init__(self, url: str, expected_size: int) -> None:
        self.url = url
        self.expected_size = expected_size
        self.position = 0
        self.session = _session()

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
            position = self.expected_size + offset
        else:
            raise ValueError(f"unsupported whence: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = position
        return position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.expected_size:
            return b""
        if size is None or size < 0:
            end = self.expected_size - 1
        else:
            end = min(self.expected_size - 1, self.position + size - 1)
        if end < self.position:
            return b""
        response = self.session.get(
            self.url,
            headers={"Range": f"bytes={self.position}-{end}"},
            timeout=(30, 120),
        )
        response.raise_for_status()
        payload = response.content
        expected = end - self.position + 1
        if response.status_code != 206 or len(payload) != expected:
            raise OSError(
                f"range response mismatch: status={response.status_code} "
                f"bytes={len(payload)} expected={expected}"
            )
        self.position = end + 1
        return payload

    def close(self) -> None:
        self.session.close()
        super().close()


@dataclass(frozen=True)
class ArchiveFile:
    path: str
    size: int
    sha256: str


def _with_retry(function: Any, *args: Any, **kwargs: Any) -> Any:
    for attempt in range(8):
        try:
            return function(*args, **kwargs)
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(60, 2**attempt))
    raise AssertionError("unreachable")


def _archive_file(row: Any) -> ArchiveFile:
    if row.lfs is None or not row.lfs.sha256 or row.lfs.size != row.size:
        raise ValueError(f"missing or inconsistent LFS identity for {row.path}")
    return ArchiveFile(path=row.path, size=row.size, sha256=row.lfs.sha256)


def discover_archive_pairs() -> list[tuple[ArchiveFile, ArchiveFile]]:
    api = HfApi()
    roots = list(
        _with_retry(
            api.list_repo_tree,
            UPSTREAM_REPOSITORY,
            path_in_repo="",
            recursive=False,
            expand=False,
            revision=UPSTREAM_REVISION,
            repo_type="dataset",
        )
    )
    environments = sorted(row.path for row in roots if row.__class__.__name__ == "RepoFolder")
    if not environments:
        raise ValueError("no TartanAir V2 environments discovered")

    def inspect(environment: str, difficulty: str) -> tuple[ArchiveFile, ArchiveFile]:
        path = f"{environment}/{difficulty}"
        rows = list(
            _with_retry(
                api.list_repo_tree,
                UPSTREAM_REPOSITORY,
                path_in_repo=path,
                recursive=False,
                expand=True,
                revision=UPSTREAM_REVISION,
                repo_type="dataset",
            )
        )
        by_name = {row.path.rsplit("/", 1)[-1]: row for row in rows}
        names = ("image_lcam_front.zip", "image_lcam_fish.zip")
        if any(name not in by_name for name in names):
            raise ValueError(f"missing front/fish archive pair under {path}")
        return _archive_file(by_name[names[0]]), _archive_file(by_name[names[1]])

    pairs: list[tuple[ArchiveFile, ArchiveFile]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            pool.submit(inspect, environment, difficulty): (environment, difficulty)
            for environment in environments
            for difficulty in FULL_DIFFICULTIES
        }
        for future in as_completed(futures):
            pairs.append(future.result())
    pairs.sort(key=lambda pair: pair[0].path)
    expected = len(environments) * len(FULL_DIFFICULTIES)
    if len(pairs) != expected:
        raise ValueError(f"archive pair count mismatch: {len(pairs)} != {expected}")
    return pairs


def _index_zip(archive: ArchiveFile, camera: str) -> dict[str, list[int]]:
    url = hf_hub_url(
        UPSTREAM_REPOSITORY,
        archive.path,
        repo_type="dataset",
        revision=UPSTREAM_REVISION,
    )
    environment, difficulty, _ = archive.path.split("/", 2)
    folder = f"image_lcam_{camera}"
    suffix = "_lcam_fish_image.png" if camera == "fish" else "_lcam_front.png"
    pattern = re.compile(
        rf"^{re.escape(environment)}/{re.escape(difficulty)}/"
        rf"(P\d+)/{folder}/(\d+){re.escape(suffix)}$"
    )
    result: dict[str, list[int]] = {}
    with HttpRangeReader(url, archive.size) as reader, zipfile.ZipFile(reader) as zipped:
        for info in zipped.infolist():
            match = pattern.fullmatch(info.filename)
            if match:
                result.setdefault(match.group(1), []).append(int(match.group(2)))
    if not result:
        raise ValueError(f"no {camera} frames found in {archive.path}")
    for trajectory, frame_ids in result.items():
        frame_ids.sort()
        if frame_ids != list(range(len(frame_ids))):
            raise ValueError(
                f"non-contiguous {camera} frames in {archive.path}:{trajectory}"
            )
    return result


def _pair_census(pair: tuple[ArchiveFile, ArchiveFile]) -> dict[str, Any]:
    front, fish = pair
    front_index = _index_zip(front, "front")
    fish_index = _index_zip(fish, "fish")
    if front_index != fish_index:
        raise ValueError(f"front/fish frame-set mismatch: {front.path}")
    environment, difficulty, _ = front.path.split("/", 2)
    trajectories = []
    for trajectory, frame_ids in sorted(front_index.items()):
        sample_count = max(0, (len(frame_ids) - FRAME_COUNT) // FULL_WINDOW_STRIDE + 1)
        trajectories.append(
            {
                "trajectory": trajectory,
                "frame_count": len(frame_ids),
                "sample_count": sample_count,
            }
        )
    return {
        "environment": environment,
        "difficulty": difficulty,
        "front": front.__dict__,
        "fish": fish.__dict__,
        "trajectories": trajectories,
    }


def build_remote_census(
    pairs: Iterable[tuple[ArchiveFile, ArchiveFile]] | None = None,
    workers: int = 8,
) -> dict[str, Any]:
    resolved_pairs = list(pairs) if pairs is not None else discover_archive_pairs()
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_pair_census, pair) for pair in resolved_pairs]
        for future in as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda row: (row["environment"], row["difficulty"]))

    ordinal = 0
    for pair_index, row in enumerate(rows):
        row["pair_index"] = pair_index
        row["ordinal_start"] = ordinal
        for trajectory in row["trajectories"]:
            trajectory["ordinal_start"] = ordinal
            ordinal += trajectory["sample_count"]
    return {
        "schema": "task373-source-inventory/2",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "upstream": {
            "repository": UPSTREAM_REPOSITORY,
            "revision": UPSTREAM_REVISION,
        },
        "window": {"frame_count": FRAME_COUNT, "stride": FULL_WINDOW_STRIDE},
        "archive_pair_count": len(rows),
        "candidate_count": ordinal,
        "archive_pairs": rows,
    }

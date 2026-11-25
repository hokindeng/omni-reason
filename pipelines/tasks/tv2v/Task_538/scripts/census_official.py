#!/usr/bin/env python3
"""Revision-bound stereo/frame census without downloading whole source ZIPs."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import urllib.parse
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.catalog import balanced_segment_ranges, trajectory_split  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402


REQUIRED_ARCHIVES = (
    "image_lcam_front",
    "image_rcam_front",
    "depth_lcam_front",
)
ARCHIVE_RE = re.compile(
    r"^(?P<environment>[^/]+)/Data_(?P<difficulty>easy|hard)/"
    r"(?P<modality>image_lcam_front|image_rcam_front|depth_lcam_front)\.zip$"
)
FRAME_RE = {
    "image_lcam_front": re.compile(
        r"^(?P<prefix>.+/Data_(?:easy|hard))/(?P<trajectory>P\d{3,4})/"
        r"image_lcam_front/(?P<frame>\d{6})_lcam_front\.png$"
    ),
    "image_rcam_front": re.compile(
        r"^(?P<prefix>.+/Data_(?:easy|hard))/(?P<trajectory>P\d{3,4})/"
        r"image_rcam_front/(?P<frame>\d{6})_rcam_front\.png$"
    ),
    "depth_lcam_front": re.compile(
        r"^(?P<prefix>.+/Data_(?:easy|hard))/(?P<trajectory>P\d{3,4})/"
        r"depth_lcam_front/(?P<frame>\d{6})_lcam_front_depth\.png$"
    ),
}
POSE_RE = {
    "image_lcam_front": re.compile(
        r"^.+/Data_(?:easy|hard)/(?P<trajectory>P\d{3,4})/pose_lcam_front\.txt$"
    ),
    "image_rcam_front": re.compile(
        r"^.+/Data_(?:easy|hard)/(?P<trajectory>P\d{3,4})/pose_rcam_front\.txt$"
    ),
    "depth_lcam_front": re.compile(
        r"^.+/Data_(?:easy|hard)/(?P<trajectory>P\d{3,4})/pose_lcam_front\.txt$"
    ),
}


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_session(*, pool_size: int = 4) -> requests.Session:
    retry = Retry(
        total=8,
        connect=8,
        read=8,
        status=8,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
    )
    session = requests.Session()
    session.mount(
        "https://",
        HTTPAdapter(max_retries=retry, pool_connections=pool_size, pool_maxsize=pool_size),
    )
    return session


class HttpRangeFile(io.RawIOBase):
    """Seekable immutable range reader used only for ZIP members/directories."""

    def __init__(self, session: requests.Session, url: str, size: int, block_size: int = 256 << 10):
        self.session = session
        self.url = url
        self.size = size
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
            raise ValueError("negative seek")
        self.position = position
        return position

    def _block(self, index: int) -> bytes:
        if index not in self.cache:
            start = index * self.block_size
            end = min(self.size, start + self.block_size) - 1
            response = self.session.get(
                self.url,
                headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                timeout=90,
            )
            response.raise_for_status()
            expected = end - start + 1
            if response.status_code != 206 or len(response.content) != expected:
                raise IOError(f"range response drift for {start}-{end}: {response.status_code}")
            # The immutable resolve endpoint redirects to a signed content URL.
            # Reuse it for later blocks so one ZIP does not repeatedly consume
            # Hub resolve requests and trigger anonymous rate limits.
            self.url = response.url
            self.cache[index] = response.content
        return self.cache[index]

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        if size < 0:
            size = self.size - self.position
        remaining = min(size, self.size - self.position)
        chunks: list[bytes] = []
        while remaining:
            index, offset = divmod(self.position, self.block_size)
            block = self._block(index)
            take = min(remaining, len(block) - offset)
            if take <= 0:
                raise IOError("range reader made no progress")
            chunks.append(block[offset : offset + take])
            remaining -= take
            self.position += take
        return b"".join(chunks)


def list_archives(session: requests.Session) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    revision_url = (
        "https://huggingface.co/api/datasets/theairlabcmu/tartanair2/revision/"
        f"{DEFAULT_CONFIG.upstream_revision}"
    )
    metadata_response = session.get(revision_url, timeout=90)
    metadata_response.raise_for_status()
    metadata = metadata_response.json()
    if metadata.get("sha") != DEFAULT_CONFIG.upstream_revision:
        raise ValueError(
            f"revision identity drift: expected {DEFAULT_CONFIG.upstream_revision}, got {metadata.get('sha')}"
        )
    url = (
        "https://huggingface.co/api/datasets/theairlabcmu/tartanair2/tree/"
        f"{DEFAULT_CONFIG.upstream_revision}?recursive=true&expand=true&limit=100"
    )
    files: list[dict[str, Any]] = []
    while url:
        response = session.get(url, timeout=90)
        response.raise_for_status()
        files.extend(response.json())
        url = response.links.get("next", {}).get("url", "")
    selected = []
    for item in files:
        match = ARCHIVE_RE.fullmatch(str(item.get("path", "")))
        if not match:
            continue
        lfs = item.get("lfs") or {}
        if int(item.get("size", 0)) <= 0 or not re.fullmatch(r"[0-9a-f]{64}", str(lfs.get("oid", ""))):
            raise ValueError(f"missing immutable archive identity: {item.get('path')}")
        selected.append({**match.groupdict(), "path": item["path"], "bytes": item["size"], "sha256": lfs["oid"]})
    return metadata, selected


def archive_url(path: str) -> str:
    quoted = urllib.parse.quote(path, safe="/")
    return f"{DEFAULT_CONFIG.upstream_repository}/resolve/{DEFAULT_CONFIG.upstream_revision}/{quoted}?download=true"


def inspect_archive(session: requests.Session, archive: dict[str, Any]) -> dict[str, Any]:
    modality = str(archive["modality"])
    frame_ids: dict[str, list[int]] = defaultdict(list)
    poses: dict[str, np.ndarray] = {}
    reader = HttpRangeFile(session, archive_url(str(archive["path"])), int(archive["bytes"]))
    with zipfile.ZipFile(reader) as source:
        for info in source.infolist():
            if info.is_dir():
                continue
            frame_match = FRAME_RE[modality].fullmatch(info.filename)
            if frame_match:
                frame_ids[frame_match["trajectory"]].append(int(frame_match["frame"]))
                continue
            pose_match = POSE_RE[modality].fullmatch(info.filename)
            if pose_match:
                value = np.loadtxt(io.BytesIO(source.read(info)), dtype=np.float64)
                if value.ndim == 1:
                    value = value[None, :]
                if value.ndim != 2 or value.shape[1] != 7 or not np.all(np.isfinite(value)):
                    raise ValueError(f"invalid pose file: {info.filename}")
                poses[pose_match["trajectory"]] = value
                continue
            raise ValueError(f"unexpected ZIP member: {info.filename}")
    normalized: dict[str, list[int]] = {}
    for trajectory, values in frame_ids.items():
        ordered = sorted(values)
        if len(ordered) != len(set(ordered)) or ordered != list(range(ordered[0], ordered[-1] + 1)):
            raise ValueError(f"non-contiguous/duplicate frames: {archive['path']}:{trajectory}")
        if trajectory not in poses or len(poses[trajectory]) != len(ordered):
            raise ValueError(f"pose/frame count mismatch: {archive['path']}:{trajectory}")
        normalized[trajectory] = ordered
    if set(normalized) != set(poses) or not normalized:
        raise ValueError(f"trajectory/pose set mismatch: {archive['path']}")
    return {"identity": archive, "frames": normalized, "poses": poses}


def inspect_group(session: requests.Session, group: str, archives: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    if set(archives) != set(REQUIRED_ARCHIVES):
        raise ValueError(f"missing required archives for {group}: {sorted(set(REQUIRED_ARCHIVES) - set(archives))}")
    inspected = {name: inspect_archive(session, archives[name]) for name in REQUIRED_ARCHIVES}
    trajectory_sets = [set(value["frames"]) for value in inspected.values()]
    if any(value != trajectory_sets[0] for value in trajectory_sets[1:]):
        raise ValueError(f"trajectory-set mismatch for {group}")
    environment, data_difficulty = group.split("/")
    difficulty = data_difficulty.removeprefix("Data_")
    rows = []
    for trajectory in sorted(trajectory_sets[0], key=lambda item: int(item[1:])):
        frame_sets = [inspected[name]["frames"][trajectory] for name in REQUIRED_ARCHIVES]
        if any(value != frame_sets[0] for value in frame_sets[1:]):
            raise ValueError(f"left/right/depth frame-ID mismatch for {group}/{trajectory}")
        left_pose = inspected["image_lcam_front"]["poses"][trajectory]
        right_pose = inspected["image_rcam_front"]["poses"][trajectory]
        baseline = np.linalg.norm(left_pose[:, :3] - right_pose[:, :3], axis=1)
        orientation_dot = np.abs(np.sum(left_pose[:, 3:] * right_pose[:, 3:], axis=1))
        if np.max(np.abs(baseline - DEFAULT_CONFIG.baseline_m)) > DEFAULT_CONFIG.baseline_tolerance_m:
            raise ValueError(f"stereo baseline drift for {group}/{trajectory}")
        if np.min(orientation_dot) < 1.0 - 1e-5 or np.max(orientation_dot) > 1.0 + 1e-5:
            raise ValueError(f"stereo orientation drift for {group}/{trajectory}")
        frames = frame_sets[0]
        source_id = f"{group}/{trajectory}"
        windows = balanced_segment_ranges(len(frames))
        rows.append(
            {
                "source_id": source_id,
                "environment": environment,
                "difficulty": difficulty,
                "trajectory": trajectory,
                "split": trajectory_split(source_id),
                "first_frame_id": frames[0],
                "last_frame_id": frames[-1],
                "synchronized_frame_count": len(frames),
                "provisional_window_count": len(windows),
                "baseline_m": {"minimum": float(np.min(baseline)), "maximum": float(np.max(baseline))},
                "minimum_orientation_quaternion_abs_dot": float(np.min(orientation_dot)),
                "depth_validity": "PENDING_LOCAL_PIXEL_SCAN",
            }
        )
    return rows


def inspect_group_isolated(group: str, archives: dict[str, dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    with build_session() as session:
        return group, inspect_group(session, group, archives)


def write_checkpoint(path: Path, selected: list[str], completed: dict[str, list[dict[str, Any]]]) -> None:
    value = {
        "schema": "task538-gate-a-census-checkpoint/1",
        "upstream_revision": DEFAULT_CONFIG.upstream_revision,
        "selected_groups": selected,
        "completed": completed,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_create_or_identical(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"refusing to overwrite changed census: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only-group", action="append", default=[])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("--workers must be between 1 and 16")
    with build_session(pool_size=args.workers) as session:
        metadata, records = list_archives(session)
        groups: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for record in records:
            group = f"{record['environment']}/Data_{record['difficulty']}"
            groups[group][record["modality"]] = record
        selected = sorted(args.only_group) if args.only_group else sorted(groups)
        unknown = set(selected) - set(groups)
        if unknown:
            raise ValueError(f"unknown groups: {sorted(unknown)}")
    completed: dict[str, list[dict[str, Any]]] = {}
    if args.checkpoint and args.checkpoint.exists():
        checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        if (
            checkpoint.get("schema") != "task538-gate-a-census-checkpoint/1"
            or checkpoint.get("upstream_revision") != DEFAULT_CONFIG.upstream_revision
            or checkpoint.get("selected_groups") != selected
        ):
            raise ValueError("checkpoint identity or selected population drift")
        completed = dict(checkpoint.get("completed", {}))
        if not set(completed) <= set(selected):
            raise ValueError("checkpoint contains an unselected group")
    pending = [group for group in selected if group not in completed]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(inspect_group_isolated, group, groups[group]): group
            for group in pending
        }
        for future in as_completed(futures):
            group, group_rows = future.result()
            completed[group] = group_rows
            if args.checkpoint:
                write_checkpoint(args.checkpoint, selected, completed)
            print(
                json.dumps(
                    {
                        "status": "SCANNED",
                        "group": group,
                        "completed_groups": len(completed),
                        "total_groups": len(selected),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    rows = [row for group in selected for row in completed[group]]
    source_bytes = sum(
        int(record["bytes"])
        for record in records
        if f"{record['environment']}/Data_{record['difficulty']}" in selected
    )
    result: dict[str, Any] = {
        "schema": "task538-gate-a-source-census/2",
        "task": {"id": DEFAULT_CONFIG.task_id, "name": DEFAULT_CONFIG.task_name, "modality": "v2v"},
        "upstream": {"repository": DEFAULT_CONFIG.upstream_repository, "revision": DEFAULT_CONFIG.upstream_revision},
        "complete_archive_population": not args.only_group,
        "license_observation": {
            "official_documentation": "CC-BY-4.0",
            "distribution_metadata": metadata.get("cardData", {}).get("license"),
            "status": "MISMATCH_REQUIRES_RESOLUTION",
        },
        "calibration": {
            "model": "pinhole",
            "size": [640, 640],
            "focal_px": [320.0, 320.0],
            "principal_point_px": [320.0, 320.0],
            "distortion": [0.0, 0.0, 0.0, 0.0],
            "baseline_m": 0.25,
            "disparity_numerator_px_m": 80.0,
        },
        "source_archives": sorted(
            (
                {
                    name: record[name]
                    for name in (
                        "environment",
                        "difficulty",
                        "modality",
                        "path",
                        "bytes",
                        "sha256",
                    )
                }
                for record in records
                if f"{record['environment']}/Data_{record['difficulty']}" in selected
            ),
            key=lambda row: (row["environment"], row["difficulty"], row["modality"]),
        ),
        "summary": {
            "environment_count": len({row["environment"] for row in rows}),
            "group_count": len(selected),
            "trajectory_count": len(rows),
            "synchronized_frame_count": sum(row["synchronized_frame_count"] for row in rows),
            "provisional_temporal_window_count": sum(row["provisional_window_count"] for row in rows),
            "eligible_window_count": None,
            "eligible_window_status": "PENDING_LOCAL_DEPTH_VALIDITY_SCAN",
            "required_archive_count": len(selected) * len(REQUIRED_ARCHIVES),
            "required_source_bytes": source_bytes,
            "split_trajectory_counts": {
                split: sum(row["split"] == split for row in rows)
                for split in ("train", "validation", "test")
            },
            "split_provisional_window_counts": {
                split: sum(
                    row["provisional_window_count"]
                    for row in rows
                    if row["split"] == split
                )
                for split in ("train", "validation", "test")
            },
        },
        "trajectories": rows,
        "census_digest": "",
    }
    result["census_digest"] = canonical_sha256({k: v for k, v in result.items() if k != "census_digest"})
    write_create_or_identical(args.output, result)
    print(json.dumps({"status": "PASS_PROVISIONAL", **result["summary"], "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

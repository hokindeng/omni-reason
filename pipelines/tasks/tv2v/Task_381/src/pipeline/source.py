from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from scipy.io import loadmat

from .config import (
    EXPECTED_ACTIONS,
    EXPECTED_CANDIDATES,
    EXPECTED_FRAMES,
    FPS,
    HEIGHT,
    ROUND_UP_VIDEO_IDS,
    TASK_NAME,
    WIDTH,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Candidate:
    index: int
    action: str
    video_id: str
    description: str
    video_path: Path
    mask_path: Path
    frame_count: int
    video_sha256: str
    mask_sha256: str
    minimum_subject_area_ratio: float
    maximum_subject_area_ratio: float
    temporal_rounding: str

    @property
    def sample_id(self) -> str:
        return f"Task_381_{TASK_NAME}_{self.index:09d}"

    @property
    def source_id(self) -> str:
        return f"{self.action}/{self.video_id}"


class JHMDBSource:
    def __init__(self, root: Path, allow_partial: bool = False):
        self.root = root.resolve()
        self.allow_partial = allow_partial
        self.data_root = self._data_root()
        self.annotation_path = self._annotation_path()
        self._mask_cache: dict[str, np.ndarray] = {}

    def _data_root(self) -> Path:
        for candidate in (self.root, self.root / "extracted"):
            if (candidate / "ReCompress_Videos").is_dir() and (
                candidate / "puppet_mask"
            ).is_dir():
                return candidate
        raise FileNotFoundError(
            "raw_root must contain ReCompress_Videos/ and puppet_mask/"
        )

    def _annotation_path(self) -> Path:
        for candidate in (
            self.root / "jhmdb_annotation.txt",
            self.root / "archives" / "jhmdb_annotation.txt",
            self.data_root / "jhmdb_annotation.txt",
        ):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError("missing jhmdb_annotation.txt")

    @staticmethod
    def _unique_map(paths: list[Path], identifier) -> dict[str, Path]:
        result: dict[str, Path] = {}
        for path in paths:
            key = identifier(path)
            if key in result:
                raise ValueError(f"duplicate source id: {key}")
            result[key] = path
        return result

    @staticmethod
    def _read_masks(path: Path) -> np.ndarray:
        payload = loadmat(path)
        if "part_mask" not in payload:
            raise ValueError(f"missing part_mask: {path}")
        masks = np.asarray(payload["part_mask"])
        if masks.ndim != 3 or masks.shape[:2] != (HEIGHT, WIDTH):
            raise ValueError(f"unexpected mask geometry: {path}: {masks.shape}")
        if masks.dtype != np.uint8 or not np.all((masks == 0) | (masks == 1)):
            raise ValueError(f"part_mask must be binary uint8: {path}")
        masks = masks.transpose(2, 0, 1).astype(bool, copy=False)
        if np.any(masks.sum(axis=(1, 2)) == 0):
            raise ValueError(f"empty subject mask frame: {path}")
        return masks

    def masks(self, candidate: Candidate) -> np.ndarray:
        if candidate.video_id not in self._mask_cache:
            self._mask_cache[candidate.video_id] = self._read_masks(candidate.mask_path)
        masks = self._mask_cache[candidate.video_id]
        if len(masks) != candidate.frame_count:
            raise ValueError(f"mask count changed: {candidate.video_id}")
        return masks

    def frames(self, candidate: Candidate) -> tuple[np.ndarray, ...]:
        rounding = "up" if candidate.temporal_rounding == "up" else "near"
        video_filter = f"fps={FPS}" if rounding == "near" else f"fps={FPS}:round=up"
        reader = imageio_ffmpeg.read_frames(
            str(candidate.video_path),
            pix_fmt="rgb24",
            output_params=["-vf", video_filter],
        )
        metadata = next(reader)
        if metadata.get("size") != (WIDTH, HEIGHT) or metadata.get("codec") != "mpeg4":
            raise ValueError(
                f"unexpected upstream media: {candidate.video_id}: {metadata}"
            )
        frames = tuple(
            np.frombuffer(payload, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3).copy()
            for payload in reader
        )
        if len(frames) != candidate.frame_count:
            raise ValueError(
                f"25-FPS alignment mismatch for {candidate.video_id}: "
                f"decoded={len(frames)} masks={candidate.frame_count} rounding={rounding}"
            )
        return frames

    def inventory(self) -> tuple[tuple[Candidate, ...], dict[str, Any]]:
        with self.annotation_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["video_id", "query"]:
                raise ValueError(f"unexpected annotation header: {reader.fieldnames}")
            annotation_rows = list(reader)
        if len(annotation_rows) != EXPECTED_CANDIDATES:
            raise ValueError(
                f"expected {EXPECTED_CANDIDATES} text rows, found {len(annotation_rows)}"
            )
        descriptions: dict[str, str] = {}
        for row in annotation_rows:
            video_id = row["video_id"].strip()
            description = row["query"].strip()
            if not video_id or not description or video_id in descriptions:
                raise ValueError(f"invalid or duplicate text row: {row}")
            descriptions[video_id] = description

        videos = self._unique_map(
            sorted((self.data_root / "ReCompress_Videos").glob("*/*.avi")),
            lambda path: path.stem,
        )
        masks = self._unique_map(
            sorted((self.data_root / "puppet_mask").glob("*/*/puppet_mask.mat")),
            lambda path: path.parent.name,
        )
        available = set(descriptions) & set(videos) & set(masks)
        missing = sorted(set(descriptions) - available)
        unexpected = sorted((set(videos) | set(masks)) - set(descriptions))
        if not self.allow_partial and (missing or unexpected):
            raise ValueError(
                f"source pairing mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
            )
        if not available:
            raise ValueError("source contains no complete video/mask/text pairs")

        records = []
        for video_id in sorted(available):
            video_path = videos[video_id]
            mask_path = masks[video_id]
            action = video_path.parent.name
            if mask_path.parents[1].name != action:
                raise ValueError(f"action mismatch for {video_id}")
            part_masks = self._read_masks(mask_path)
            area = part_masks.mean(axis=(1, 2))
            records.append(
                {
                    "action": action,
                    "video_id": video_id,
                    "description": descriptions[video_id],
                    "video_path": video_path,
                    "mask_path": mask_path,
                    "frame_count": len(part_masks),
                    "video_sha256": _sha256(video_path),
                    "mask_sha256": _sha256(mask_path),
                    "minimum_subject_area_ratio": float(area.min()),
                    "maximum_subject_area_ratio": float(area.max()),
                    "temporal_rounding": "up"
                    if video_id in ROUND_UP_VIDEO_IDS
                    else "near",
                }
            )
        candidates = tuple(
            Candidate(index=index, **record) for index, record in enumerate(records)
        )
        action_counts: dict[str, int] = {}
        for item in candidates:
            action_counts[item.action] = action_counts.get(item.action, 0) + 1
        total_frames = sum(item.frame_count for item in candidates)
        observed_round_up = {
            item.video_id for item in candidates if item.temporal_rounding == "up"
        }
        if not self.allow_partial:
            if len(candidates) != EXPECTED_CANDIDATES:
                raise ValueError(f"candidate count mismatch: {len(candidates)}")
            if (
                len(action_counts) != EXPECTED_ACTIONS
                or total_frames != EXPECTED_FRAMES
            ):
                raise ValueError(
                    f"source census mismatch: actions={len(action_counts)} frames={total_frames}"
                )
            if observed_round_up != ROUND_UP_VIDEO_IDS:
                raise ValueError("temporal-rounding exception roster mismatch")
        return candidates, {
            "schema": "task381-source-inventory/1",
            "dataset": "J-HMDB Sentences",
            "annotation_rows": len(annotation_rows),
            "complete_pairs": len(candidates),
            "missing_pairs": len(missing),
            "unexpected_ids": len(unexpected),
            "action_counts": dict(sorted(action_counts.items())),
            "action_count": len(action_counts),
            "frame_count": total_frames,
            "minimum_frames_per_video": min(item.frame_count for item in candidates),
            "maximum_frames_per_video": max(item.frame_count for item in candidates),
            "round_up_exception_count": len(observed_round_up),
            "allow_partial_source": self.allow_partial,
        }

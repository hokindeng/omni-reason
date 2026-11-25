"""Discover deterministic Dynamic Replica stereo candidates from Raw ZIP shards."""

from __future__ import annotations

import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.pipeline.config import TASK_ID, TASK_NAME


SPLITS = ("train", "valid", "test")
FIRST_SAMPLE_INDEX = 46
MAX_WINDOW_FRAMES = 128
FPS = 30
WIDTH = 1280
HEIGHT = 720
PIPELINE_NAME = "task_62_dynamic_replica_stereo"
PIPELINE_VERSION = "1.0.0"
PROMPT = (
    "Generate the synchronized right-eye stereo view of this video. Preserve the "
    "scene, subjects, motion, timing, lighting, and image style while applying the "
    "same camera-baseline shift shown by the paired stereo capture."
)
RAW_ROOT = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_62_video_depth_enhancement/DynamicReplica"
)
IMAGE_MEMBER_RE = re.compile(
    r"^(?P<view_root>(?P<scene>.+)_(?P<view>left|right))"
    r"/images/(?P=view_root)-(?P<frame>\d{4})\.png$"
)


@dataclass(frozen=True)
class DynamicReplicaCandidate:
    """One synchronized left/right frame window from one source scene."""

    index: int
    split: str
    archive_path: Path
    archive_uri: str
    scene: str
    left_member_root: str
    right_member_root: str
    frame_numbers: tuple[int, ...]

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def first_frame(self) -> int:
        return self.frame_numbers[0]

    @property
    def last_frame(self) -> int:
        return self.frame_numbers[-1]

    def member_name(self, view: str, frame_number: int) -> str:
        if view not in {"left", "right"}:
            raise ValueError(f"unsupported Dynamic Replica view: {view}")
        root = self.left_member_root if view == "left" else self.right_member_root
        return f"{root}/{self.scene}_{view}-{frame_number:04d}.png"


def _archive_inventory(
    archive_path: Path,
) -> dict[tuple[str, str], tuple[int, ...]]:
    """Return validated ``(scene, view) -> frame numbers`` for one ZIP shard."""

    frames: dict[tuple[str, str], list[int]] = defaultdict(list)
    seen_members: set[str] = set()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            if member.filename in seen_members:
                raise ValueError(
                    f"duplicate ZIP member in {archive_path}: {member.filename}"
                )
            seen_members.add(member.filename)
            match = IMAGE_MEMBER_RE.fullmatch(member.filename)
            if match is None:
                continue
            if member.file_size == 0:
                raise ValueError(
                    "zero-byte Dynamic Replica RGB frame: "
                    f"{archive_path}!{member.filename}"
                )
            frames[(match.group("scene"), match.group("view"))].append(
                int(match.group("frame"))
            )

    result: dict[tuple[str, str], tuple[int, ...]] = {}
    for key, values in frames.items():
        ordered = tuple(sorted(values))
        if len(ordered) != len(set(ordered)):
            scene, view = key
            raise ValueError(
                f"duplicate frame ID for {scene}/{view} in {archive_path}"
            )
        expected = tuple(range(ordered[0], ordered[-1] + 1))
        if ordered != expected:
            scene, view = key
            raise ValueError(
                f"non-contiguous frames for {scene}/{view} in {archive_path}"
            )
        result[key] = ordered
    return result


def _windows(
    frame_numbers: tuple[int, ...],
    *,
    max_window_frames: int,
) -> tuple[tuple[int, ...], ...]:
    if max_window_frames < 1:
        raise ValueError("max_window_frames must be positive")
    return tuple(
        frame_numbers[start : start + max_window_frames]
        for start in range(0, len(frame_numbers), max_window_frames)
    )


def candidates(
    source_root: Path,
    *,
    first_sample_index: int = FIRST_SAMPLE_INDEX,
    max_window_frames: int = MAX_WINDOW_FRAMES,
    raw_root: str = RAW_ROOT,
) -> list[DynamicReplicaCandidate]:
    """Discover candidates from ``<split>/archives/*.zip``."""

    if first_sample_index < 0:
        raise ValueError("first_sample_index must be non-negative")

    discovered: list[tuple[str, Path, str, tuple[int, ...]]] = []
    seen_scene_views: dict[tuple[str, str, str], Path] = {}

    for split in SPLITS:
        archive_directory = source_root / split / "archives"
        if not archive_directory.is_dir():
            raise ValueError(
                f"missing Dynamic Replica archive directory: {archive_directory}"
            )
        archive_paths = sorted(
            path
            for path in archive_directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".zip"
        )
        if not archive_paths:
            raise ValueError(
                f"no Dynamic Replica ZIP shards found in {archive_directory}"
            )

        for archive_path in archive_paths:
            inventory = _archive_inventory(archive_path)
            scenes = sorted({scene for scene, _view in inventory})
            for scene in scenes:
                left_key = (scene, "left")
                right_key = (scene, "right")
                if left_key not in inventory or right_key not in inventory:
                    raise ValueError(
                        f"unpaired Dynamic Replica scene in {archive_path}: {scene}"
                    )
                for view in ("left", "right"):
                    scene_view_key = (split, scene, view)
                    previous = seen_scene_views.get(scene_view_key)
                    if previous is not None:
                        raise ValueError(
                            f"duplicate Dynamic Replica {split}/{scene}/{view} "
                            f"across {previous} and {archive_path}"
                        )
                    seen_scene_views[scene_view_key] = archive_path
                if inventory[left_key] != inventory[right_key]:
                    raise ValueError(
                        f"left/right frame mismatch in {archive_path}: {scene}"
                    )
                discovered.append(
                    (split, archive_path, scene, inventory[left_key])
                )

    result: list[DynamicReplicaCandidate] = []
    for split, archive_path, scene, frame_numbers in discovered:
        archive_uri = (
            f"{raw_root}/{split}/archives/{archive_path.name}"
        )
        for window in _windows(
            frame_numbers,
            max_window_frames=max_window_frames,
        ):
            result.append(
                DynamicReplicaCandidate(
                    index=first_sample_index + len(result),
                    split=split,
                    archive_path=archive_path,
                    archive_uri=archive_uri,
                    scene=scene,
                    left_member_root=f"{scene}_left/images",
                    right_member_root=f"{scene}_right/images",
                    frame_numbers=window,
                )
            )
    if not result:
        raise ValueError(f"no Dynamic Replica RGB candidates found in {source_root}")
    return result

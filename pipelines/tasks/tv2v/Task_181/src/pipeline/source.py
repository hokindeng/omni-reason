"""Strict YouTube-VIS 2021 train annotation and frame access."""

from __future__ import annotations

import io
import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterator, Protocol

import numpy as np
from pycocotools import mask as mask_utils

from .config import (
    EXPECTED_CATEGORIES,
    EXPECTED_TRAIN_VIDEOS,
    OFFICIAL_FRAME_STRIDE,
    OFFICIAL_CATEGORY_NAMES,
    TASK_ID,
    TASK_NAME,
)


def _is_declared_visible(segmentation: Any | None) -> bool:
    return segmentation is not None and segmentation != [] and segmentation != {}


@dataclass(frozen=True)
class CategoryRecord:
    id: int
    name: str


@dataclass(frozen=True)
class VideoRecord:
    id: int
    width: int
    height: int
    file_names: tuple[str, ...]


@dataclass(frozen=True)
class InstanceRecord:
    id: int
    video_id: int
    category_id: int
    segmentations: tuple[Any | None, ...]

    @property
    def declared_visible_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for index, segmentation in enumerate(self.segmentations)
            if _is_declared_visible(segmentation)
        )


@dataclass(frozen=True)
class Candidate:
    index: int
    video: VideoRecord
    category: CategoryRecord
    instances: tuple[InstanceRecord, ...]
    distractor_category_ids: tuple[int, ...]

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def stable_key(self) -> str:
        return f"video-{self.video.id}:category-{self.category.id}"

    @property
    def first_declared_frame(self) -> int:
        return min(indices[0] for indices in self._visible_indices())

    @property
    def reappearing_instance_ids(self) -> tuple[int, ...]:
        values: list[int] = []
        for instance, indices in zip(self.instances, self._visible_indices()):
            if any(right - left > 1 for left, right in zip(indices, indices[1:])):
                values.append(instance.id)
        return tuple(values)

    @property
    def max_simultaneous_instances(self) -> int:
        return max(
            sum(
                _is_declared_visible(instance.segmentations[frame_index])
                for instance in self.instances
            )
            for frame_index in range(len(self.video.file_names))
        )

    @property
    def has_simultaneous_first_appearances(self) -> bool:
        first_indices = [indices[0] for indices in self._visible_indices()]
        return len(first_indices) != len(set(first_indices))

    @property
    def risk_strata(self) -> tuple[str, ...]:
        values = ["target-positive"]
        if len(self.instances) > 1:
            values.append("multiple-target-instances")
        if self.reappearing_instance_ids:
            values.append("leave-and-reenter")
        if self.distractor_category_ids:
            values.append("distractor-categories")
        if self.first_declared_frame > 0:
            values.append("pre-first-zero-count")
            values.append("late-first-appearance")
        if self.max_simultaneous_instances > 1:
            values.append("simultaneous-targets")
        if self.has_simultaneous_first_appearances:
            values.append("simultaneous-first-appearances")
        return tuple(values)

    def _visible_indices(self) -> tuple[tuple[int, ...], ...]:
        values = tuple(instance.declared_visible_indices for instance in self.instances)
        if any(not indices for indices in values):
            raise ValueError(
                f"Candidate contains an annotation with no mask: {self.stable_key}"
            )
        return values


class FrameStore(Protocol):
    def open(self, file_name: str) -> BinaryIO: ...

    def close(self) -> None: ...


class DirectoryFrameStore:
    def __init__(self, root: Path):
        self.root = root
        self._suffix_index: dict[str, tuple[Path, ...]] | None = None

    def _direct_candidates(self, file_name: str) -> tuple[Path, ...]:
        relative = Path(PurePosixPath(file_name))
        return (
            self.root / relative,
            self.root / "train" / relative,
            self.root / "JPEGImages" / relative,
            self.root / "train" / "JPEGImages" / relative,
        )

    def _build_suffix_index(self) -> dict[str, tuple[Path, ...]]:
        grouped: dict[str, list[Path]] = defaultdict(list)
        for path in self.root.rglob("*"):
            if path.is_file():
                relative = path.relative_to(self.root).as_posix()
                grouped[relative].append(path)
        return {key: tuple(value) for key, value in grouped.items()}

    def resolve(self, file_name: str) -> Path:
        direct = tuple(
            path for path in self._direct_candidates(file_name) if path.is_file()
        )
        if len(set(direct)) == 1:
            return direct[0]
        if len(set(direct)) > 1:
            raise ValueError(f"Ambiguous direct frame path: {file_name}")
        if self._suffix_index is None:
            self._suffix_index = self._build_suffix_index()
        normalized = PurePosixPath(file_name).as_posix()
        matches = [
            path
            for relative, paths in self._suffix_index.items()
            if relative == normalized or relative.endswith(f"/{normalized}")
            for path in paths
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Frame path must resolve exactly once: {file_name}: {len(matches)} matches"
            )
        return matches[0]

    def open(self, file_name: str) -> BinaryIO:
        return self.resolve(file_name).open("rb")

    def close(self) -> None:
        return None


class ZipFrameStore:
    def __init__(self, archive: Path):
        self.archive = zipfile.ZipFile(archive, "r")
        names = tuple(
            info.filename for info in self.archive.infolist() if not info.is_dir()
        )
        if not names:
            raise ValueError(f"Frame archive is empty: {archive}")
        self.names = frozenset(names)

    def resolve(self, file_name: str) -> str:
        normalized = PurePosixPath(file_name).as_posix()
        direct = (
            normalized,
            f"train/{normalized}",
            f"JPEGImages/{normalized}",
            f"train/JPEGImages/{normalized}",
        )
        matches = {name for name in direct if name in self.names}
        if not matches:
            matches = {
                name
                for name in self.names
                if name == normalized or name.endswith(f"/{normalized}")
            }
        if len(matches) != 1:
            raise ValueError(
                f"Archive frame must resolve exactly once: {file_name}: {len(matches)} matches"
            )
        return next(iter(matches))

    def open(self, file_name: str) -> BinaryIO:
        return self.archive.open(self.resolve(file_name), "r")

    def close(self) -> None:
        self.archive.close()


def decode_segmentation(
    segmentation: Any | None,
    *,
    height: int,
    width: int,
) -> np.ndarray:
    if not _is_declared_visible(segmentation):
        return np.zeros((height, width), dtype=np.bool_)
    encoded: Any
    if isinstance(segmentation, list):
        if not segmentation:
            return np.zeros((height, width), dtype=np.bool_)
        encoded = mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
    elif isinstance(segmentation, dict):
        encoded = dict(segmentation)
        counts = encoded.get("counts")
        if isinstance(counts, list):
            encoded = mask_utils.frPyObjects(encoded, height, width)
        elif isinstance(counts, str):
            encoded["counts"] = counts.encode("ascii")
        elif not isinstance(counts, bytes):
            raise ValueError("RLE counts must be a list or ASCII string")
    else:
        raise ValueError(
            f"Unsupported segmentation type: {type(segmentation).__name__}"
        )
    decoded = np.asarray(mask_utils.decode(encoded))
    if decoded.ndim == 3:
        decoded = np.any(decoded != 0, axis=2)
    else:
        decoded = decoded != 0
    if decoded.shape != (height, width):
        raise ValueError(
            f"Decoded mask geometry {decoded.shape} does not equal {(height, width)}"
        )
    return decoded.astype(np.bool_, copy=False)


class YouTubeVISSource:
    def __init__(
        self,
        *,
        annotations: Path,
        frames_root: Path | None,
        frames_archive: Path | None,
        require_official_counts: bool = True,
    ):
        if (frames_root is None) == (frames_archive is None):
            raise ValueError("Exactly one frame source is required")
        self.annotations_path = annotations
        self.require_official_counts = require_official_counts
        self.frames: FrameStore = (
            DirectoryFrameStore(frames_root)
            if frames_root is not None
            else ZipFrameStore(frames_archive)  # type: ignore[arg-type]
        )
        self.categories: dict[int, CategoryRecord] = {}
        self.videos: dict[int, VideoRecord] = {}
        self.instances: tuple[InstanceRecord, ...] = ()
        self.instances_by_video: dict[int, tuple[InstanceRecord, ...]] = {}
        self._load()

    def __enter__(self) -> YouTubeVISSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.frames.close()

    def _load(self) -> None:
        payload = json.loads(self.annotations_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("instances.json must contain an object")
        for required in ("videos", "annotations", "categories"):
            if not isinstance(payload.get(required), list):
                raise ValueError(f"instances.json.{required} must be a list")

        for value in payload["categories"]:
            category_id = int(value["id"])
            name = value["name"]
            if (
                not isinstance(name, str)
                or not name
                or name != name.lower()
                or any(
                    character not in "abcdefghijklmnopqrstuvwxyz_" for character in name
                )
            ):
                raise ValueError(
                    f"Category is not an official lowercase name: {name!r}"
                )
            if category_id in self.categories:
                raise ValueError(f"Duplicate category ID: {category_id}")
            self.categories[category_id] = CategoryRecord(category_id, name)

        for value in payload["videos"]:
            video_id = int(value["id"])
            file_names = tuple(value["file_names"])
            if video_id in self.videos or not file_names:
                raise ValueError(f"Duplicate or empty video: {video_id}")
            if not all(isinstance(name, str) and name for name in file_names):
                raise ValueError(f"Invalid frame name in video {video_id}")
            if "length" in value and int(value["length"]) != len(file_names):
                raise ValueError(f"Video length disagrees with file_names: {video_id}")
            stems: list[int] = []
            for name in file_names:
                try:
                    stems.append(int(PurePosixPath(name).stem))
                except ValueError as error:
                    raise ValueError(
                        f"YouTube-VIS frame stem is not numeric: {name}"
                    ) from error
            if any(
                right <= left or (right - left) % OFFICIAL_FRAME_STRIDE != 0
                for left, right in zip(stems, stems[1:])
            ):
                raise ValueError(
                    f"Video {video_id} is not on the official every-5-frame grid"
                )
            self.videos[video_id] = VideoRecord(
                id=video_id,
                width=int(value["width"]),
                height=int(value["height"]),
                file_names=file_names,
            )

        instances: list[InstanceRecord] = []
        seen_instance_ids: set[int] = set()
        grouped: dict[int, list[InstanceRecord]] = defaultdict(list)
        for value in payload["annotations"]:
            instance_id = int(value["id"])
            video_id = int(value["video_id"])
            category_id = int(value["category_id"])
            if instance_id in seen_instance_ids:
                raise ValueError(f"Duplicate annotation ID: {instance_id}")
            if video_id not in self.videos or category_id not in self.categories:
                raise ValueError(f"Unresolved annotation relationship: {instance_id}")
            segmentations = tuple(value["segmentations"])
            if len(segmentations) != len(self.videos[video_id].file_names):
                raise ValueError(
                    f"Segmentation/frame length mismatch for instance {instance_id}"
                )
            record = InstanceRecord(
                id=instance_id,
                video_id=video_id,
                category_id=category_id,
                segmentations=segmentations,
            )
            seen_instance_ids.add(instance_id)
            instances.append(record)
            grouped[video_id].append(record)
        self.instances = tuple(sorted(instances, key=lambda item: item.id))
        self.instances_by_video = {
            video_id: tuple(sorted(values, key=lambda item: item.id))
            for video_id, values in grouped.items()
        }

        if self.require_official_counts:
            if len(self.videos) != EXPECTED_TRAIN_VIDEOS:
                raise ValueError(
                    f"Expected {EXPECTED_TRAIN_VIDEOS} train videos, found {len(self.videos)}"
                )
            if len(self.categories) != EXPECTED_CATEGORIES:
                raise ValueError(
                    f"Expected {EXPECTED_CATEGORIES} categories, found {len(self.categories)}"
                )
            observed_names = {category.name for category in self.categories.values()}
            expected_names = set(OFFICIAL_CATEGORY_NAMES)
            if observed_names != expected_names:
                missing = sorted(expected_names - observed_names)
                extra = sorted(observed_names - expected_names)
                raise ValueError(
                    "Official category-name inventory mismatch: "
                    f"missing={missing}, extra={extra}"
                )

    def candidates(self) -> tuple[Candidate, ...]:
        unindexed: list[
            tuple[
                VideoRecord, CategoryRecord, tuple[InstanceRecord, ...], tuple[int, ...]
            ]
        ] = []
        for video_id in sorted(self.videos):
            video = self.videos[video_id]
            by_category: dict[int, list[InstanceRecord]] = defaultdict(list)
            for instance in self.instances_by_video.get(video_id, ()):
                if instance.declared_visible_indices:
                    by_category[instance.category_id].append(instance)
            present_categories = set(by_category)
            for category_id in sorted(present_categories):
                unindexed.append(
                    (
                        video,
                        self.categories[category_id],
                        tuple(
                            sorted(by_category[category_id], key=lambda item: item.id)
                        ),
                        tuple(sorted(present_categories - {category_id})),
                    )
                )
        return tuple(
            Candidate(index, video, category, instances, distractors)
            for index, (video, category, instances, distractors) in enumerate(unindexed)
        )

    def open_frame(self, file_name: str) -> BinaryIO:
        return self.frames.open(file_name)

    def iter_video_frames(self, video: VideoRecord) -> Iterator[tuple[int, BinaryIO]]:
        for frame_index, file_name in enumerate(video.file_names):
            yield frame_index, self.open_frame(file_name)

    def inventory_report(self) -> dict[str, Any]:
        candidates = self.candidates()
        risk_counts: dict[str, int] = defaultdict(int)
        source_gap_counts: dict[int, int] = defaultdict(int)
        source_gap_video_ids: set[int] = set()
        for candidate in candidates:
            for stratum in candidate.risk_strata:
                risk_counts[stratum] += 1
        for video in self.videos.values():
            stems = [int(PurePosixPath(name).stem) for name in video.file_names]
            for left, right in zip(stems, stems[1:]):
                multiple = (right - left) // OFFICIAL_FRAME_STRIDE
                if multiple > 1:
                    source_gap_counts[multiple] += 1
                    source_gap_video_ids.add(video.id)
        return {
            "schema": "task181-youtube-vis-source-inventory/1",
            "dataset": "YouTube-VIS 2021",
            "split": "train",
            "video_count": len(self.videos),
            "annotated_frame_count": sum(
                len(video.file_names) for video in self.videos.values()
            ),
            "category_count": len(self.categories),
            "category_names": [
                category.name
                for category in sorted(
                    self.categories.values(), key=lambda item: item.id
                )
            ],
            "annotation_instance_count": len(self.instances),
            "segmentation_slot_count": sum(
                len(instance.segmentations) for instance in self.instances
            ),
            "declared_visible_mask_slot_count": sum(
                _is_declared_visible(segmentation)
                for instance in self.instances
                for segmentation in instance.segmentations
            ),
            "candidate_count": len(candidates),
            "risk_stratum_candidate_counts": dict(sorted(risk_counts.items())),
            "first_candidate": candidates[0].stable_key if candidates else None,
            "last_candidate": candidates[-1].stable_key if candidates else None,
            "relationships_parseable": True,
            "official_every_five_frame_grid": True,
            "official_source_gap_video_count": len(source_gap_video_ids),
            "official_source_gap_count_by_stride_multiple": {
                str(key): value for key, value in sorted(source_gap_counts.items())
            },
        }


def read_image(stream: BinaryIO) -> np.ndarray:
    from PIL import Image

    payload = stream.read()
    with Image.open(io.BytesIO(payload)) as image:
        image.load()
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

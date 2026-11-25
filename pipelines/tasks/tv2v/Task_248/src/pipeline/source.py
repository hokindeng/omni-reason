from __future__ import annotations

import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from .config import (
    DATASET_NAME,
    EXPECTED_CANDIDATES,
    EXPECTED_TRAIN_IMAGES,
    EXPECTED_TRAIN_TRACKS,
    EXPECTED_TRAIN_VIDEOS,
    EXPECTED_VALIDATION_IMAGES,
    EXPECTED_VALIDATION_TRACKS,
    EXPECTED_VALIDATION_VIDEOS,
    RAW_S3_PREFIX,
    TASK_ID,
    TASK_NAME,
)


SPLITS = ("train", "validation")
ANNOTATION_KEYS = {
    "train": "annotations/train_with_freeform.json",
    "validation": "annotations/validation_with_freeform.json",
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


@dataclass(frozen=True)
class BoundingBox:
    x: float
    y: float
    width: float
    height: float

    def as_list(self) -> list[float]:
        return [self.x, self.y, self.width, self.height]


@dataclass(frozen=True)
class FrameRecord:
    id: int
    file_name: str
    frame_index: int
    width: int
    height: int


@dataclass(frozen=True)
class TargetInstance:
    track_id: int
    instance_number: int


@dataclass(frozen=True)
class Candidate:
    index: int
    sample_id: str
    split: str
    video_id: int
    video_name: str
    source_dataset: str
    category_id: int
    category_name: str
    category_prompt: str
    category_frequency: str
    frames: tuple[FrameRecord, ...]
    instances: tuple[TargetInstance, ...]
    boxes_by_frame: tuple[dict[int, BoundingBox], ...]
    distractor_category_ids: tuple[int, ...]
    reappearing_instance_numbers: tuple[int, ...]
    max_simultaneous_targets: int
    annotation_digest_sha256: str
    frame_names_sha256: str

    @property
    def stable_key(self) -> str:
        return f"{self.split}:video={self.video_id}:category={self.category_id}"

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def instance_count(self) -> int:
        return len(self.instances)

    def visible_instance_numbers(self, frame_index: int) -> tuple[int, ...]:
        return tuple(sorted(self.boxes_by_frame[frame_index]))


@dataclass(frozen=True)
class InventoryObject:
    key: str
    size_bytes: int
    sha256: str
    version_id: str | None


class SourceInventory:
    def __init__(self, path: Path | None):
        self.path = path
        self.objects: dict[str, InventoryObject] = {}
        self.inventory_digest: str | None = None
        if path is None:
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "task-248-source-inventory/1":
            raise ValueError("Unsupported Task 248 source inventory schema")
        if payload.get("raw_s3_prefix") != RAW_S3_PREFIX:
            raise ValueError("Source inventory Raw prefix is not canonical")
        expected_digest = payload.get("inventory_digest_sha256")
        if not isinstance(expected_digest, str) or len(expected_digest) != 64:
            raise ValueError("Source inventory digest is missing or malformed")
        digest_payload = dict(payload)
        digest_payload.pop("inventory_digest_sha256", None)
        observed_digest = hashlib.sha256(canonical_bytes(digest_payload)).hexdigest()
        if observed_digest != expected_digest:
            raise ValueError("Source inventory digest does not match its contents")
        objects = payload.get("objects")
        if not isinstance(objects, list) or not objects:
            raise ValueError("Source inventory object list is empty")
        for item in objects:
            if set(item) != {"key", "size_bytes", "sha256", "version_id"}:
                raise ValueError("Source inventory object has unexpected fields")
            key = item["key"]
            if (
                not isinstance(key, str)
                or not key
                or key.startswith("/")
                or ".." in PurePosixPath(key).parts
                or key in self.objects
            ):
                raise ValueError(f"Invalid or duplicate source inventory key: {key!r}")
            size = item["size_bytes"]
            sha256 = item["sha256"]
            version_id = item["version_id"]
            if not isinstance(size, int) or size <= 0:
                raise ValueError(f"Invalid source object size for {key}")
            if not isinstance(sha256, str) or len(sha256) != 64:
                raise ValueError(f"Invalid source object SHA-256 for {key}")
            if version_id is not None and (
                not isinstance(version_id, str) or not version_id
            ):
                raise ValueError(f"Invalid source VersionId for {key}")
            self.objects[key] = InventoryObject(
                key=key,
                size_bytes=size,
                sha256=sha256,
                version_id=version_id,
            )
        self.inventory_digest = expected_digest

    def require(self, key: str) -> InventoryObject:
        try:
            return self.objects[key]
        except KeyError as error:
            raise ValueError(f"Source inventory is missing {key}") from error


class _FrameStore:
    def read(self, relative_key: str) -> bytes:
        raise NotImplementedError


class _LocalFrameStore(_FrameStore):
    def __init__(self, root: Path, inventory: SourceInventory):
        self.root = root
        self.inventory = inventory

    def read(self, relative_key: str) -> bytes:
        path = self.root / relative_key
        if not path.is_file():
            raise FileNotFoundError(f"Raw object is missing: {path}")
        payload = path.read_bytes()
        if self.inventory.objects:
            expected = self.inventory.require(relative_key)
            if len(payload) != expected.size_bytes:
                raise ValueError(f"Source size mismatch for {relative_key}")
            if hashlib.sha256(payload).hexdigest() != expected.sha256:
                raise ValueError(f"Source SHA-256 mismatch for {relative_key}")
        return payload


class _S3FrameStore(_FrameStore):
    def __init__(
        self,
        raw_s3_prefix: str,
        aws_profile: str | None,
        inventory: SourceInventory,
    ):
        try:
            import boto3
        except ImportError as error:  # pragma: no cover - environment-specific
            raise RuntimeError("boto3 is required for S3 Raw reads") from error
        parsed = urlparse(raw_s3_prefix)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise ValueError("Raw S3 prefix is malformed")
        self.bucket = parsed.netloc
        self.prefix = parsed.path.strip("/")
        self.inventory = inventory
        session = (
            boto3.Session(profile_name=aws_profile) if aws_profile else boto3.Session()
        )
        self.client = session.client("s3", region_name="us-east-2")

    def read(self, relative_key: str) -> bytes:
        expected = self.inventory.require(relative_key)
        request: dict[str, Any] = {
            "Bucket": self.bucket,
            "Key": f"{self.prefix}/{relative_key}",
        }
        if expected.version_id is not None:
            request["VersionId"] = expected.version_id
        response = self.client.get_object(**request)
        payload = response["Body"].read()
        if len(payload) != expected.size_bytes:
            raise ValueError(f"S3 source size mismatch for {relative_key}")
        if hashlib.sha256(payload).hexdigest() != expected.sha256:
            raise ValueError(f"S3 source SHA-256 mismatch for {relative_key}")
        if (
            expected.version_id is not None
            and response.get("VersionId") != expected.version_id
        ):
            raise ValueError(f"S3 source VersionId mismatch for {relative_key}")
        return payload


class TAOSource:
    def __init__(
        self,
        *,
        raw_root: Path | None,
        raw_s3_prefix: str | None,
        aws_profile: str | None,
        source_inventory: Path | None,
        require_official_counts: bool,
    ):
        self.inventory = SourceInventory(source_inventory)
        self.require_official_counts = require_official_counts
        if raw_root is not None:
            self.store: _FrameStore = _LocalFrameStore(raw_root, self.inventory)
            self.raw_uri = RAW_S3_PREFIX
        elif raw_s3_prefix is not None:
            if not self.inventory.objects:
                raise ValueError(
                    "S3 Raw reads require a version-pinned source inventory"
                )
            self.store = _S3FrameStore(raw_s3_prefix, aws_profile, self.inventory)
            self.raw_uri = raw_s3_prefix.rstrip("/")
        else:  # pragma: no cover - guarded by PipelineConfig
            raise ValueError("Raw source is required")
        self._datasets: dict[str, dict[str, Any]] = {}
        self._candidates: tuple[Candidate, ...] | None = None
        self._report: dict[str, Any] | None = None

    def _read_json(self, relative_key: str) -> dict[str, Any]:
        try:
            payload = self.store.read(relative_key)
            value = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid UTF-8 JSON source: {relative_key}") from error
        if not isinstance(value, dict):
            raise ValueError(f"Annotation source is not a JSON object: {relative_key}")
        return value

    @staticmethod
    def _merge_map(categories: list[dict[str, Any]]) -> dict[int, int]:
        result: dict[int, int] = {}
        for category in categories:
            for merged in category.get("merged", []):
                source_id = merged.get("id")
                target_id = category.get("id")
                if (
                    not isinstance(source_id, int)
                    or not isinstance(target_id, int)
                    or source_id in result
                ):
                    raise ValueError(
                        "Malformed or duplicate TAO merged-category record"
                    )
                result[source_id] = target_id
        return result

    @staticmethod
    def _category_prompt(name: str) -> str:
        if not isinstance(name, str) or not name or name != name.lower():
            raise ValueError(f"Eligible TAO category name must be lowercase: {name!r}")
        rendered = name.replace("_", " ")
        if not rendered.strip() or any(ord(character) < 32 for character in rendered):
            raise ValueError(f"Eligible TAO category name is unsafe: {name!r}")
        return rendered

    @staticmethod
    def _bbox(value: Any, *, width: int, height: int) -> BoundingBox:
        if not isinstance(value, list) or len(value) != 4:
            raise ValueError("TAO bbox must be [x, y, width, height]")
        numbers = [float(item) for item in value]
        if not all(math.isfinite(item) for item in numbers):
            raise ValueError("TAO bbox contains a non-finite value")
        box = BoundingBox(*numbers)
        if box.width <= 0 or box.height <= 0:
            raise ValueError("TAO visible bbox has non-positive area")
        if box.x + box.width <= 0 or box.y + box.height <= 0:
            raise ValueError("TAO visible bbox does not intersect its frame")
        if box.x >= width or box.y >= height:
            raise ValueError("TAO visible bbox does not intersect its frame")
        return box

    def _parse_split(self, split: str) -> tuple[list[Candidate], dict[str, Any]]:
        data = self._read_json(ANNOTATION_KEYS[split])
        required = {"videos", "annotations", "tracks", "images", "categories"}
        if not required.issubset(data):
            raise ValueError(f"TAO {split} annotation JSON is missing shared arrays")
        if not all(isinstance(data[key], list) for key in required):
            raise ValueError(f"TAO {split} annotation arrays are malformed")
        categories = data["categories"]
        category_by_id = {item.get("id"): item for item in categories}
        if len(category_by_id) != len(categories) or None in category_by_id:
            raise ValueError(f"TAO {split} categories contain duplicate/missing IDs")
        merge_map = self._merge_map(categories)

        videos = data["videos"]
        video_by_id = {item.get("id"): item for item in videos}
        if len(video_by_id) != len(videos) or None in video_by_id:
            raise ValueError(f"TAO {split} videos contain duplicate/missing IDs")
        frames_by_video: dict[int, list[FrameRecord]] = defaultdict(list)
        image_by_id: dict[int, FrameRecord] = {}
        image_id_by_file_name: dict[str, int] = {}
        for item in data["images"]:
            image_id = item.get("id")
            video_id = item.get("video_id")
            if not isinstance(image_id, int) or image_id in image_by_id:
                raise ValueError(f"TAO {split} images contain duplicate/missing IDs")
            if video_id not in video_by_id:
                raise ValueError(f"TAO {split} image references an unknown video")
            frame = FrameRecord(
                id=image_id,
                file_name=str(item.get("file_name", "")),
                frame_index=int(item.get("frame_index", -1)),
                width=int(item.get("width", 0)),
                height=int(item.get("height", 0)),
            )
            video = video_by_id[video_id]
            file_path = PurePosixPath(frame.file_name)
            if (
                file_path.is_absolute()
                or ".." in file_path.parts
                or not frame.file_name.startswith(f"{video.get('name')}/")
                or frame.frame_index < 0
                or frame.width != int(video.get("width", 0))
                or frame.height != int(video.get("height", 0))
                or min(frame.width, frame.height) <= 0
            ):
                raise ValueError(f"TAO {split} image/video geometry or path mismatch")
            if frame.file_name in image_id_by_file_name:
                raise ValueError(f"TAO {split} images reuse a source frame path")
            image_id_by_file_name[frame.file_name] = image_id
            image_by_id[image_id] = frame
            frames_by_video[video_id].append(frame)
        for video_id in video_by_id:
            frames = frames_by_video[video_id]
            frames.sort(key=lambda frame: (frame.frame_index, frame.id))
            indices = [frame.frame_index for frame in frames]
            if len(indices) != len(set(indices)) or indices != sorted(indices):
                raise ValueError(f"TAO {split} frame indices are not unique/increasing")
            if not frames:
                raise ValueError(f"TAO {split} video {video_id} has no official frames")

        track_by_id: dict[int, dict[str, int]] = {}
        tracks_by_video_category: dict[int, dict[int, list[int]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for item in data["tracks"]:
            track_id = item.get("id")
            video_id = item.get("video_id")
            category_id = merge_map.get(
                item.get("category_id"), item.get("category_id")
            )
            if not isinstance(track_id, int) or track_id in track_by_id:
                raise ValueError(f"TAO {split} tracks contain duplicate/missing IDs")
            if video_id not in video_by_id or category_id not in category_by_id:
                raise ValueError(
                    f"TAO {split} track references an unknown video/category"
                )
            track_by_id[track_id] = {
                "video_id": video_id,
                "category_id": category_id,
            }
            tracks_by_video_category[video_id][category_id].append(track_id)

        annotations_by_track_image: dict[tuple[int, int], BoundingBox] = {}
        visible_categories_by_video: dict[int, set[int]] = defaultdict(set)
        annotation_ids: set[int] = set()
        for item in data["annotations"]:
            annotation_id = item.get("id")
            track_id = item.get("track_id")
            image_id = item.get("image_id")
            if not isinstance(annotation_id, int) or annotation_id in annotation_ids:
                raise ValueError(
                    f"TAO {split} annotations contain duplicate/missing IDs"
                )
            annotation_ids.add(annotation_id)
            if track_id not in track_by_id or image_id not in image_by_id:
                raise ValueError(f"TAO {split} annotation references unknown IDs")
            track = track_by_id[track_id]
            image = image_by_id[image_id]
            if (
                item.get("video_id") != track["video_id"]
                or video_by_id[track["video_id"]]["id"] != item.get("video_id")
                or merge_map.get(item.get("category_id"), item.get("category_id"))
                != track["category_id"]
                or image not in frames_by_video[track["video_id"]]
            ):
                raise ValueError(f"TAO {split} annotation identity mismatch")
            key = (track_id, image_id)
            if key in annotations_by_track_image:
                raise ValueError(f"TAO {split} has duplicate track/frame annotations")
            annotations_by_track_image[key] = self._bbox(
                item.get("bbox"), width=image.width, height=image.height
            )
            visible_categories_by_video[track["video_id"]].add(track["category_id"])

        candidates: list[Candidate] = []
        excluded_partial_pairs = 0
        excluded_non_lvis_positive_pairs = 0
        for video_id in sorted(video_by_id):
            video = video_by_id[video_id]
            frames = tuple(frames_by_video[video_id])
            not_exhaustive = set(video.get("not_exhaustive_category_ids", []))
            if not all(isinstance(value, int) for value in not_exhaustive):
                raise ValueError(
                    f"TAO {split} not_exhaustive_category_ids is malformed"
                )
            for category_id in sorted(tracks_by_video_category[video_id]):
                track_ids = sorted(tracks_by_video_category[video_id][category_id])
                if category_id in not_exhaustive:
                    excluded_partial_pairs += 1
                    continue
                target_category = category_by_id[category_id]
                category_frequency = target_category.get("frequency", "freeform")
                if category_frequency not in {"r", "c", "f", "freeform"}:
                    raise ValueError(
                        f"TAO {split} category frequency is malformed: "
                        f"{category_frequency!r}"
                    )
                if category_frequency == "freeform":
                    excluded_non_lvis_positive_pairs += 1
                    continue
                category_name = target_category.get("name")
                category_prompt = self._category_prompt(category_name)
                instances = tuple(
                    TargetInstance(track_id=track_id, instance_number=number)
                    for number, track_id in enumerate(track_ids, start=1)
                )
                number_by_track = {
                    item.track_id: item.instance_number for item in instances
                }
                boxes_by_frame: list[dict[int, BoundingBox]] = []
                annotation_facts: list[dict[str, Any]] = []
                for frame in frames:
                    frame_boxes: dict[int, BoundingBox] = {}
                    for track_id in track_ids:
                        box = annotations_by_track_image.get((track_id, frame.id))
                        if box is None:
                            continue
                        instance_number = number_by_track[track_id]
                        frame_boxes[instance_number] = box
                        annotation_facts.append(
                            {
                                "image_id": frame.id,
                                "frame_index": frame.frame_index,
                                "track_id": track_id,
                                "instance_number": instance_number,
                                "bbox": box.as_list(),
                            }
                        )
                    boxes_by_frame.append(frame_boxes)
                if not annotation_facts:
                    raise ValueError(
                        f"TAO {split} exhaustive positive pair has no visible bbox"
                    )
                for instance in instances:
                    if not any(
                        instance.instance_number in frame_boxes
                        for frame_boxes in boxes_by_frame
                    ):
                        raise ValueError(
                            f"TAO {split} target track has no visible bbox annotation"
                        )
                reappearing: list[int] = []
                for instance in instances:
                    visible = [
                        instance.instance_number in frame_boxes
                        for frame_boxes in boxes_by_frame
                    ]
                    visible_indices = [
                        index for index, value in enumerate(visible) if value
                    ]
                    if visible_indices and any(
                        not visible[index]
                        for index in range(visible_indices[0], visible_indices[-1] + 1)
                    ):
                        reappearing.append(instance.instance_number)
                distractors = tuple(
                    sorted(visible_categories_by_video[video_id] - {category_id})
                )
                source_dataset = video.get("metadata", {}).get("dataset")
                if not isinstance(source_dataset, str) or not source_dataset:
                    raise ValueError(
                        f"TAO {split} video has no source-dataset identity"
                    )
                candidate = Candidate(
                    index=-1,
                    sample_id="",
                    split=split,
                    video_id=video_id,
                    video_name=str(video.get("name")),
                    source_dataset=source_dataset,
                    category_id=category_id,
                    category_name=category_name,
                    category_prompt=category_prompt,
                    category_frequency=category_frequency,
                    frames=frames,
                    instances=instances,
                    boxes_by_frame=tuple(boxes_by_frame),
                    distractor_category_ids=distractors,
                    reappearing_instance_numbers=tuple(reappearing),
                    max_simultaneous_targets=max(map(len, boxes_by_frame)),
                    annotation_digest_sha256=hashlib.sha256(
                        canonical_bytes(annotation_facts)
                    ).hexdigest(),
                    frame_names_sha256=hashlib.sha256(
                        canonical_bytes([frame.file_name for frame in frames])
                    ).hexdigest(),
                )
                candidates.append(candidate)

        report = {
            "split": split,
            "video_count": len(videos),
            "image_count": len(data["images"]),
            "track_count": len(data["tracks"]),
            "annotation_count": len(data["annotations"]),
            "category_record_count": len(categories),
            "used_category_count": len(
                {track["category_id"] for track in track_by_id.values()}
            ),
            "candidate_count": len(candidates),
            "excluded_not_exhaustive_positive_pair_count": excluded_partial_pairs,
            "excluded_non_lvis_positive_pair_count": (
                excluded_non_lvis_positive_pairs
            ),
            "source_dataset_video_counts": dict(
                sorted(
                    Counter(
                        video.get("metadata", {}).get("dataset") for video in videos
                    ).items()
                )
            ),
        }
        return candidates, report

    def candidates(self) -> tuple[Candidate, ...]:
        if self._candidates is not None:
            return self._candidates
        all_candidates: list[Candidate] = []
        split_reports: list[dict[str, Any]] = []
        for split in SPLITS:
            candidates, report = self._parse_split(split)
            all_candidates.extend(candidates)
            split_reports.append(report)
        indexed = tuple(
            replace(
                candidate,
                index=index,
                sample_id=f"{TASK_ID}_{TASK_NAME}_{index:09d}",
            )
            for index, candidate in enumerate(all_candidates)
        )
        if self.require_official_counts:
            observed = {
                "train": split_reports[0],
                "validation": split_reports[1],
            }
            expected = {
                "train": (
                    EXPECTED_TRAIN_VIDEOS,
                    EXPECTED_TRAIN_IMAGES,
                    EXPECTED_TRAIN_TRACKS,
                ),
                "validation": (
                    EXPECTED_VALIDATION_VIDEOS,
                    EXPECTED_VALIDATION_IMAGES,
                    EXPECTED_VALIDATION_TRACKS,
                ),
            }
            for split, counts in expected.items():
                report = observed[split]
                if (
                    report["video_count"],
                    report["image_count"],
                    report["track_count"],
                ) != counts:
                    raise ValueError(
                        f"Formal TAO v1.2 {split} counts do not match the frozen source"
                    )
            if len(indexed) != EXPECTED_CANDIDATES:
                raise ValueError(
                    f"Expected {EXPECTED_CANDIDATES} exhaustive positive candidates, "
                    f"found {len(indexed)}"
                )
        if self.inventory.objects:
            for key in ANNOTATION_KEYS.values():
                self.inventory.require(key)
            for candidate in indexed:
                for frame in candidate.frames:
                    self.inventory.require(f"frames/{frame.file_name}")
        self._report = self._inventory_report(indexed, split_reports)
        self._candidates = indexed
        return indexed

    def _inventory_report(
        self,
        candidates: tuple[Candidate, ...],
        split_reports: list[dict[str, Any]],
    ) -> dict[str, Any]:
        instance_counts = Counter(candidate.instance_count for candidate in candidates)
        source_counts = Counter(candidate.source_dataset for candidate in candidates)
        frequency_counts = Counter(
            candidate.category_frequency for candidate in candidates
        )
        category_ids = {candidate.category_id for candidate in candidates}
        report: dict[str, Any] = {
            "schema_version": "task-248-source-audit/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "dataset": DATASET_NAME,
            "annotation_scope": (
                "TAO v1.2 train+validation with LVIS r/c/f targets and "
                "freeform distractors"
            ),
            "federated_eligibility_rule": (
                "positive LVIS r/c/f video/category pair and category_id absent "
                "from video.not_exhaustive_category_ids"
            ),
            "split_reports": split_reports,
            "candidate_count": len(candidates),
            "target_category_count": len(category_ids),
            "multi_instance_candidate_count": sum(
                candidate.instance_count > 1 for candidate in candidates
            ),
            "reentry_candidate_count": sum(
                bool(candidate.reappearing_instance_numbers) for candidate in candidates
            ),
            "distractor_candidate_count": sum(
                bool(candidate.distractor_category_ids) for candidate in candidates
            ),
            "instance_count_distribution": {
                str(key): value for key, value in sorted(instance_counts.items())
            },
            "source_dataset_candidate_counts": dict(sorted(source_counts.items())),
            "target_frequency_candidate_counts": dict(sorted(frequency_counts.items())),
            "first_candidate": candidates[0].stable_key if candidates else None,
            "last_candidate": candidates[-1].stable_key if candidates else None,
            "source_inventory_digest_sha256": self.inventory.inventory_digest,
        }
        report["structural_audit_digest_sha256"] = hashlib.sha256(
            canonical_bytes(report)
        ).hexdigest()
        return report

    def inventory_report(self) -> dict[str, Any]:
        if self._report is None:
            self.candidates()
        assert self._report is not None
        return self._report

    def read_frame_bytes(self, candidate: Candidate, frame_index: int) -> bytes:
        frame = candidate.frames[frame_index]
        return self.store.read(f"frames/{frame.file_name}")

    def open_frame(self, candidate: Candidate, frame_index: int) -> io.BytesIO:
        return io.BytesIO(self.read_frame_bytes(candidate, frame_index))

    def source_uri(self, candidate: Candidate) -> str:
        return f"{self.raw_uri}/frames/{candidate.video_name}/"

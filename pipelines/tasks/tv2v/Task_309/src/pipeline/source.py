"""Strict VidOR VERSION 1.0 annotation parser and candidate inventory."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from .config import (
    EXPECTED_CANDIDATES,
    EXPECTED_OBJECT_CATEGORIES,
    EXPECTED_PREDICATES,
    EXPECTED_SOURCE_VIDEOS,
    EXPECTED_TRAINING,
    EXPECTED_VALIDATION,
    HUMAN_OBJECT_CATEGORIES,
    MAX_CONCURRENT_RELATIONS,
    SPLIT_ORDER,
    TASK_ID,
    TASK_NAME,
)


OBJECT_CATEGORIES = frozenset(
    {
        "adult", "aircraft", "antelope", "baby", "baby_seat", "baby_walker",
        "backpack", "ball/sports_ball", "bat", "bear", "bench", "bicycle",
        "bird", "bottle", "bread", "bus/truck", "cake", "camel", "camera",
        "car", "cat", "cattle/cow", "cellphone", "chair", "chicken", "child",
        "crab", "crocodile", "cup", "dish", "dog", "duck", "electric_fan",
        "elephant", "faucet", "fish", "frisbee", "fruits", "guitar",
        "hamster/rat", "handbag", "horse", "kangaroo", "laptop", "leopard",
        "lion", "microwave", "motorcycle", "oven", "panda", "penguin", "piano",
        "pig", "rabbit", "racket", "refrigerator", "scooter", "screen/monitor",
        "sheep/goat", "sink", "skateboard", "ski", "snake", "snowboard", "sofa",
        "squirrel", "stingray", "stool", "stop_sign", "suitcase", "surfboard",
        "table", "tiger", "toilet", "toy", "traffic_light", "train", "turtle",
        "vegetables", "watercraft",
    }
)
PREDICATES = frozenset(
    {
        "above", "away", "behind", "beneath", "bite", "caress", "carry",
        "chase", "clean", "close", "cut", "drive", "feed", "get_off", "get_on",
        "grab", "hit", "hold", "hold_hand_of", "hug", "in_front_of", "inside",
        "kick", "kiss", "knock", "lean_on", "lick", "lift", "next_to", "open",
        "pat", "play(instrument)", "point_to", "press", "pull", "push", "release",
        "ride", "shake_hand_with", "shout_at", "smell", "speak_to", "squeeze",
        "throw", "touch", "towards", "use", "watch", "wave", "wave_hand_to",
    }
)
HUMAN_RELATION_PREDICATES = frozenset(
    {
        "above", "away", "behind", "beneath", "bite", "caress", "carry",
        "chase", "clean", "feed", "get_off", "get_on", "grab", "hit",
        "hold", "hold_hand_of", "hug", "in_front_of", "inside", "kick",
        "kiss", "knock", "lean_on", "lick", "lift", "next_to", "pat",
        "point_to", "press", "pull", "push", "release", "ride",
        "shake_hand_with", "shout_at", "smell", "speak_to", "squeeze",
        "throw", "touch", "towards", "watch", "wave", "wave_hand_to",
    }
)

EXPECTED_TOTAL_INSTANCES = 38_602
EXPECTED_TOTAL_BOXES = 25_557_313
EXPECTED_GENERATED_BOXES = 24_514_799
EXPECTED_TOTAL_RELATIONS = 297_352
EXPECTED_RELATION_FRAMES = 72_125_714
EXPECTED_CLIPPED_BOXES = 103
EXPECTED_RELATIONLESS_VIDEOS = 32
EXPECTED_PROJECTED_TOTALS = {
    "sources_with_humans": 7_193,
    "sources_with_at_least_two_human_tracks": 5_638,
    "sources_with_covisible_human_pair": 5_571,
    "sources_with_human_relations": 5_391,
    "covisible_human_pair_without_relations": 180,
    "instances": 21_749,
    "boxes": 14_692_498,
    "generated_boxes": 14_141_010,
    "clipped_boxes": 54,
    "relations": 121_655,
    "relation_frames": 26_035_795,
}
EXPECTED_ADMITTED_SPLITS = {"training": 4_318, "validation": 484}
EXPECTED_ADMITTED_TOTALS = {
    "instances": 14_926,
    "boxes": 9_750_117,
    "generated_boxes": 9_391_424,
    "clipped_boxes": 26,
    "relations": 65_480,
    "relation_frames": 14_088_695,
    "relationless": 180,
    "frames": 4_866_139,
}


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _strict_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


@dataclass(frozen=True)
class ObjectIdentity:
    tid: int
    category: str


@dataclass(frozen=True)
class TrajectoryBox:
    tid: int
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    generated: int
    tracker: str
    source_clipped: bool = False

    def clipped(self, width: int, height: int) -> "TrajectoryBox":
        clipped = replace(
            self,
            xmin=max(0, min(width, self.xmin)),
            ymin=max(0, min(height, self.ymin)),
            xmax=max(0, min(width, self.xmax)),
            ymax=max(0, min(height, self.ymax)),
        )
        if clipped.xmin >= clipped.xmax or clipped.ymin >= clipped.ymax:
            raise ValueError("VidOR trajectory box is empty after frame-boundary clipping")
        return clipped

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return (self.xmin, self.ymin, self.xmax, self.ymax)


@dataclass(frozen=True)
class Relation:
    subject_tid: int
    object_tid: int
    predicate: str
    begin_fid: int
    end_fid: int

    @property
    def key(self) -> tuple[int, int, str, int, int]:
        return (
            self.subject_tid,
            self.object_tid,
            self.predicate,
            self.begin_fid,
            self.end_fid,
        )


@dataclass(frozen=True)
class Annotation:
    version: str
    video_id: str
    video_hash_raw: str
    video_path: str
    frame_count: int
    fps: float
    width: int
    height: int
    objects: tuple[ObjectIdentity, ...]
    trajectories: tuple[tuple[TrajectoryBox, ...], ...]
    relations: tuple[Relation, ...]
    clipped_box_count: int
    trajectory_sha256: str
    relation_sha256: str

    @property
    def object_by_tid(self) -> dict[int, ObjectIdentity]:
        return {item.tid: item for item in self.objects}

    @property
    def maximum_concurrent_relations(self) -> int:
        events: Counter[int] = Counter()
        for relation in self.relations:
            events[relation.begin_fid] += 1
            events[relation.end_fid] -= 1
        active = 0
        maximum = 0
        for fid in sorted(events):
            active += events[fid]
            if active < 0:
                raise ValueError("VidOR relation sweep became negative")
            maximum = max(maximum, active)
        if active != 0:
            raise ValueError("VidOR relation sweep did not close")
        return maximum

    @property
    def maximum_covisible_objects(self) -> int:
        return max((len(frame) for frame in self.trajectories), default=0)


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    source_ordinal: int
    split: str
    video_id: str
    video_path_relative: str
    video_hash_raw: str
    annotation_path: Path
    annotation_member: str
    annotation_sha256: str
    frame_count: int
    fps: float
    width: int
    height: int
    object_count: int
    box_count: int
    generated_box_count: int
    clipped_box_count: int
    relation_count: int
    relation_frame_count: int
    maximum_concurrent_relations: int
    object_categories: tuple[str, ...]
    predicates: tuple[str, ...]
    trajectory_sha256: str
    relation_sha256: str
    upstream_object_count: int
    upstream_box_count: int
    upstream_generated_box_count: int
    upstream_clipped_box_count: int
    upstream_relation_count: int
    upstream_relation_frame_count: int
    upstream_maximum_concurrent_relations: int
    upstream_object_categories: tuple[str, ...]
    upstream_predicates: tuple[str, ...]
    upstream_trajectory_sha256: str
    upstream_relation_sha256: str
    maximum_covisible_humans: int
    label_layout_failure_fid: int | None
    label_layout_failure_reason: str | None
    dataset_root: Path

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"

    @property
    def source_sample_id(self) -> str:
        return f"{self.split}/{self.video_path_relative}"

    @property
    def video_path(self) -> Path:
        return self.dataset_root / "videos" / self.split / self.video_path_relative

    @property
    def video_archive_member(self) -> str:
        return f"video/{self.video_path_relative}"

    @property
    def admitted(self) -> bool:
        return (
            self.maximum_covisible_humans >= 2
            and self.maximum_concurrent_relations <= MAX_CONCURRENT_RELATIONS
            and self.label_layout_failure_fid is None
        )


def parse_annotation(raw: bytes, *, expected_member: str | None = None) -> Annotation:
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("VidOR annotation JSON is malformed") from error
    expected_keys = {
        "version", "video_id", "video_hash", "video_path", "frame_count", "fps",
        "width", "height", "subject/objects", "trajectories", "relation_instances",
    }
    if set(doc) != expected_keys:
        raise ValueError("VidOR annotation fields differ from VERSION 1.0")
    if doc["version"] != "VERSION 1.0":
        raise ValueError("Unsupported VidOR annotation version")
    video_id = str(doc["video_id"])
    video_path = str(doc["video_path"])
    pure_video_path = PurePosixPath(video_path)
    if (
        pure_video_path.is_absolute()
        or ".." in pure_video_path.parts
        or pure_video_path.suffix != ".mp4"
        or pure_video_path.stem != video_id
    ):
        raise ValueError(f"Unsafe or inconsistent VidOR video_path: {video_path}")
    if expected_member is not None:
        expected_path = str(PurePosixPath(expected_member).with_suffix(".mp4"))
        if video_path != expected_path:
            raise ValueError(
                f"Annotation video_path {video_path!r} != member-derived {expected_path!r}"
            )
    video_hash_raw = str(doc["video_hash"]).lower()
    if not 1 <= len(video_hash_raw) <= 32 or any(
        character not in "0123456789abcdef" for character in video_hash_raw
    ):
        raise ValueError("VidOR video_hash is not a hexadecimal YFCC100M index value")
    frame_count = _strict_int(doc["frame_count"], "frame_count")
    width = _strict_int(doc["width"], "width")
    height = _strict_int(doc["height"], "height")
    fps = float(doc["fps"])
    if min(frame_count, width, height, fps) <= 0:
        raise ValueError("VidOR media facts must be positive")

    raw_objects = doc["subject/objects"]
    if not isinstance(raw_objects, list) or not raw_objects:
        raise ValueError("VidOR object identity list must be non-empty")
    objects: list[ObjectIdentity] = []
    tids: set[int] = set()
    for index, item in enumerate(raw_objects):
        if set(item) != {"tid", "category"}:
            raise ValueError(f"object {index} has unexpected fields")
        tid = _strict_int(item["tid"], f"object[{index}].tid")
        category = str(item["category"])
        if tid < 0 or tid in tids:
            raise ValueError("VidOR object tids must be unique non-negative integers")
        if category not in OBJECT_CATEGORIES:
            raise ValueError(f"Unknown VidOR object category: {category}")
        tids.add(tid)
        objects.append(ObjectIdentity(tid=tid, category=category))

    raw_trajectories = doc["trajectories"]
    if not isinstance(raw_trajectories, list) or len(raw_trajectories) != frame_count:
        raise ValueError("VidOR trajectories must contain exactly frame_count rows")
    trajectories: list[tuple[TrajectoryBox, ...]] = []
    presence_frames: dict[int, list[int]] = {tid: [] for tid in tids}
    clipped_box_count = 0
    for fid, raw_frame in enumerate(raw_trajectories):
        if not isinstance(raw_frame, list):
            raise ValueError(f"trajectory frame {fid} is not a list")
        frame_tids: set[int] = set()
        frame_boxes: list[TrajectoryBox] = []
        for item in raw_frame:
            if set(item) != {"tid", "bbox", "generated", "tracker"}:
                raise ValueError(f"trajectory frame {fid} has unexpected fields")
            tid = _strict_int(item["tid"], f"trajectory[{fid}].tid")
            if tid not in tids or tid in frame_tids:
                raise ValueError(f"trajectory frame {fid} has unknown/duplicate tid {tid}")
            frame_tids.add(tid)
            presence_frames[tid].append(fid)
            bbox = item["bbox"]
            if set(bbox) != {"xmin", "ymin", "xmax", "ymax"}:
                raise ValueError(f"trajectory frame {fid} bbox fields are invalid")
            box = TrajectoryBox(
                tid=tid,
                xmin=_strict_int(bbox["xmin"], "bbox.xmin"),
                ymin=_strict_int(bbox["ymin"], "bbox.ymin"),
                xmax=_strict_int(bbox["xmax"], "bbox.xmax"),
                ymax=_strict_int(bbox["ymax"], "bbox.ymax"),
                generated=_strict_int(item["generated"], "generated"),
                tracker=str(item["tracker"]),
            )
            if box.generated not in {0, 1}:
                raise ValueError("VidOR generated flag must be 0 or 1")
            if box.tracker not in {"none", "kcf", "linear", "mosse"}:
                raise ValueError(f"Unknown VidOR tracker: {box.tracker}")
            clipped = box.clipped(width, height)
            was_clipped = clipped.xyxy != box.xyxy
            clipped = replace(clipped, source_clipped=was_clipped)
            clipped_box_count += int(was_clipped)
            frame_boxes.append(clipped)
        trajectories.append(tuple(sorted(frame_boxes, key=lambda box: box.tid)))

    raw_relations = doc["relation_instances"]
    if not isinstance(raw_relations, list):
        raise ValueError("VidOR relation_instances must be a list")
    relations: list[Relation] = []
    relation_keys: set[tuple[int, int, str, int, int]] = set()
    presence_runs: dict[int, tuple[tuple[int, int], ...]] = {}
    for tid, frames in presence_frames.items():
        runs: list[tuple[int, int]] = []
        if frames:
            start = previous = frames[0]
            for fid in frames[1:]:
                if fid != previous + 1:
                    runs.append((start, previous + 1))
                    start = fid
                previous = fid
            runs.append((start, previous + 1))
        presence_runs[tid] = tuple(runs)

    def interval_has_trajectory(tid: int, begin_fid: int, end_fid: int) -> bool:
        runs = presence_runs[tid]
        starts = [run[0] for run in runs]
        index = bisect_right(starts, begin_fid) - 1
        return index >= 0 and runs[index][0] <= begin_fid and end_fid <= runs[index][1]

    for index, item in enumerate(raw_relations):
        if set(item) != {
            "subject_tid", "object_tid", "predicate", "begin_fid", "end_fid"
        }:
            raise ValueError(f"relation {index} has unexpected fields")
        relation = Relation(
            subject_tid=_strict_int(item["subject_tid"], "subject_tid"),
            object_tid=_strict_int(item["object_tid"], "object_tid"),
            predicate=str(item["predicate"]),
            begin_fid=_strict_int(item["begin_fid"], "begin_fid"),
            end_fid=_strict_int(item["end_fid"], "end_fid"),
        )
        if relation.subject_tid == relation.object_tid:
            raise ValueError("VidOR relation cannot be self-directed")
        if relation.subject_tid not in tids or relation.object_tid not in tids:
            raise ValueError("VidOR relation references an unknown tid")
        if relation.predicate not in PREDICATES:
            raise ValueError(f"Unknown VidOR predicate: {relation.predicate}")
        if not 0 <= relation.begin_fid < relation.end_fid <= frame_count:
            raise ValueError("VidOR relation interval must satisfy 0<=begin<end<=frames")
        if relation.key in relation_keys:
            raise ValueError("Duplicate VidOR relation instance")
        relation_keys.add(relation.key)
        if not interval_has_trajectory(
            relation.subject_tid, relation.begin_fid, relation.end_fid
        ) or not interval_has_trajectory(
            relation.object_tid, relation.begin_fid, relation.end_fid
        ):
            raise ValueError(
                "VidOR relation interval contains a frame without both trajectories"
            )
        relations.append(relation)

    trajectory_payload = [
        [
            {
                "tid": box.tid,
                "bbox": [box.xmin, box.ymin, box.xmax, box.ymax],
                "generated": box.generated,
                "tracker": box.tracker,
            }
            for box in frame
        ]
        for frame in trajectories
    ]
    relation_payload = [list(relation.key) for relation in relations]
    return Annotation(
        version="VERSION 1.0",
        video_id=video_id,
        video_hash_raw=video_hash_raw,
        video_path=video_path,
        frame_count=frame_count,
        fps=fps,
        width=width,
        height=height,
        objects=tuple(sorted(objects, key=lambda item: item.tid)),
        trajectories=tuple(trajectories),
        relations=tuple(relations),
        clipped_box_count=clipped_box_count,
        trajectory_sha256=_sha256(trajectory_payload),
        relation_sha256=_sha256(relation_payload),
    )


def human_relation_annotation(annotation: Annotation) -> Annotation:
    """Return the task-visible adult/child/baby and human-human GT view.

    The complete publisher annotation is validated before this projection. The
    projection never changes tids, boxes, predicates, or interval boundaries;
    it only removes non-human identities and relations with either endpoint
    outside the frozen human category set.
    """

    human_objects = tuple(
        item for item in annotation.objects if item.category in HUMAN_OBJECT_CATEGORIES
    )
    human_tids = {item.tid for item in human_objects}
    trajectories = tuple(
        tuple(box for box in frame if box.tid in human_tids)
        for frame in annotation.trajectories
    )
    relations = tuple(
        relation
        for relation in annotation.relations
        if relation.subject_tid in human_tids and relation.object_tid in human_tids
    )
    trajectory_payload = [
        [
            {
                "tid": box.tid,
                "bbox": [box.xmin, box.ymin, box.xmax, box.ymax],
                "generated": box.generated,
                "tracker": box.tracker,
            }
            for box in frame
        ]
        for frame in trajectories
    ]
    relation_payload = [list(relation.key) for relation in relations]
    return replace(
        annotation,
        objects=human_objects,
        trajectories=trajectories,
        relations=relations,
        clipped_box_count=sum(
            box.source_clipped for frame in trajectories for box in frame
        ),
        trajectory_sha256=_sha256(trajectory_payload),
        relation_sha256=_sha256(relation_payload),
    )


class VidORSource:
    def __init__(self, root: Path, *, require_official_counts: bool = True):
        self.root = root
        self.require_official_counts = require_official_counts
        self._source_cache: tuple[Candidate, ...] | None = None
        self._candidate_cache: tuple[Candidate, ...] | None = None

    @property
    def annotation_root(self) -> Path:
        return self.root / "annotations"

    def load_annotation(self, candidate: Candidate) -> Annotation:
        raw = candidate.annotation_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != candidate.annotation_sha256:
            raise ValueError(f"Annotation bytes drifted: {candidate.annotation_path}")
        upstream_annotation = parse_annotation(
            raw,
            expected_member=str(PurePosixPath(candidate.annotation_member).relative_to(candidate.split)),
        )
        if (
            upstream_annotation.video_id != candidate.video_id
            or upstream_annotation.video_path != candidate.video_path_relative
            or upstream_annotation.trajectory_sha256
            != candidate.upstream_trajectory_sha256
            or upstream_annotation.relation_sha256
            != candidate.upstream_relation_sha256
            or upstream_annotation.maximum_concurrent_relations
            != candidate.upstream_maximum_concurrent_relations
        ):
            raise ValueError("Loaded upstream VidOR annotation differs from inventory")
        annotation = human_relation_annotation(upstream_annotation)
        if (
            annotation.trajectory_sha256 != candidate.trajectory_sha256
            or annotation.relation_sha256 != candidate.relation_sha256
            or annotation.maximum_concurrent_relations
            != candidate.maximum_concurrent_relations
            or annotation.maximum_covisible_objects
            != candidate.maximum_covisible_humans
        ):
            raise ValueError("Loaded human-only annotation differs from candidate inventory")
        return annotation

    def candidates(self) -> tuple[Candidate, ...]:
        if self._candidate_cache is not None:
            return self._candidate_cache
        from .render import first_label_layout_failure

        records: list[Candidate] = []
        split_counts: Counter[str] = Counter()
        seen_video_ids: set[str] = set()
        seen_sources: set[str] = set()
        category_set: set[str] = set()
        predicate_set: set[str] = set()
        totals: Counter[str] = Counter()
        for split in SPLIT_ORDER:
            directory = self.annotation_root / split
            if not directory.is_dir():
                raise ValueError(f"VidOR annotation split is missing: {directory}")
            paths = sorted(
                (path for path in directory.rglob("*.json") if path.is_file()),
                key=lambda path: path.relative_to(directory).as_posix().encode("utf-8"),
            )
            for path in paths:
                relative = path.relative_to(directory).as_posix()
                raw = path.read_bytes()
                upstream_annotation = parse_annotation(raw, expected_member=relative)
                annotation = human_relation_annotation(upstream_annotation)
                source_id = f"{split}/{upstream_annotation.video_path}"
                if upstream_annotation.video_id in seen_video_ids:
                    raise ValueError(
                        f"VidOR video_id is duplicated: {upstream_annotation.video_id}"
                    )
                if source_id in seen_sources:
                    raise ValueError(f"VidOR source is duplicated: {source_id}")
                seen_video_ids.add(upstream_annotation.video_id)
                seen_sources.add(source_id)
                split_counts[split] += 1
                category_set.update(
                    item.category for item in upstream_annotation.objects
                )
                predicate_set.update(
                    item.predicate for item in upstream_annotation.relations
                )
                upstream_box_count = sum(
                    len(frame) for frame in upstream_annotation.trajectories
                )
                upstream_generated = sum(
                    box.generated
                    for frame in upstream_annotation.trajectories
                    for box in frame
                )
                upstream_relation_frames = sum(
                    item.end_fid - item.begin_fid
                    for item in upstream_annotation.relations
                )
                box_count = sum(len(frame) for frame in annotation.trajectories)
                generated = sum(
                    box.generated
                    for frame in annotation.trajectories
                    for box in frame
                )
                relation_frames = sum(
                    item.end_fid - item.begin_fid for item in annotation.relations
                )
                label_layout_failure = None
                if (
                    annotation.maximum_covisible_objects >= 2
                    and annotation.maximum_concurrent_relations
                    <= MAX_CONCURRENT_RELATIONS
                ):
                    label_layout_failure = first_label_layout_failure(annotation)
                totals.update(
                    instances=len(upstream_annotation.objects),
                    boxes=upstream_box_count,
                    generated_boxes=upstream_generated,
                    clipped_boxes=upstream_annotation.clipped_box_count,
                    relations=len(upstream_annotation.relations),
                    relation_frames=upstream_relation_frames,
                    relationless=int(not upstream_annotation.relations),
                )
                records.append(
                    Candidate(
                        ordinal=-1,
                        source_ordinal=-1,
                        split=split,
                        video_id=upstream_annotation.video_id,
                        video_path_relative=upstream_annotation.video_path,
                        video_hash_raw=upstream_annotation.video_hash_raw,
                        annotation_path=path,
                        annotation_member=f"{split}/{relative}",
                        annotation_sha256=hashlib.sha256(raw).hexdigest(),
                        frame_count=annotation.frame_count,
                        fps=annotation.fps,
                        width=annotation.width,
                        height=annotation.height,
                        object_count=len(annotation.objects),
                        box_count=box_count,
                        generated_box_count=generated,
                        clipped_box_count=annotation.clipped_box_count,
                        relation_count=len(annotation.relations),
                        relation_frame_count=relation_frames,
                        maximum_concurrent_relations=(
                            annotation.maximum_concurrent_relations
                        ),
                        object_categories=tuple(
                            sorted({item.category for item in annotation.objects})
                        ),
                        predicates=tuple(
                            sorted({item.predicate for item in annotation.relations})
                        ),
                        trajectory_sha256=annotation.trajectory_sha256,
                        relation_sha256=annotation.relation_sha256,
                        upstream_object_count=len(upstream_annotation.objects),
                        upstream_box_count=upstream_box_count,
                        upstream_generated_box_count=upstream_generated,
                        upstream_clipped_box_count=(
                            upstream_annotation.clipped_box_count
                        ),
                        upstream_relation_count=len(upstream_annotation.relations),
                        upstream_relation_frame_count=upstream_relation_frames,
                        upstream_maximum_concurrent_relations=(
                            upstream_annotation.maximum_concurrent_relations
                        ),
                        upstream_object_categories=tuple(
                            sorted(
                                {
                                    item.category
                                    for item in upstream_annotation.objects
                                }
                            )
                        ),
                        upstream_predicates=tuple(
                            sorted(
                                {
                                    item.predicate
                                    for item in upstream_annotation.relations
                                }
                            )
                        ),
                        upstream_trajectory_sha256=(
                            upstream_annotation.trajectory_sha256
                        ),
                        upstream_relation_sha256=(
                            upstream_annotation.relation_sha256
                        ),
                        maximum_covisible_humans=(
                            annotation.maximum_covisible_objects
                        ),
                        label_layout_failure_fid=(
                            label_layout_failure[0]
                            if label_layout_failure is not None
                            else None
                        ),
                        label_layout_failure_reason=(
                            label_layout_failure[1]
                            if label_layout_failure is not None
                            else None
                        ),
                        dataset_root=self.root,
                    )
                )
        rank = {split: index for index, split in enumerate(SPLIT_ORDER)}
        records.sort(key=lambda item: (rank[item.split], item.video_path_relative.encode("utf-8")))
        records = [
            replace(item, source_ordinal=index)
            for index, item in enumerate(records)
        ]
        if self.require_official_counts:
            expected_split_counts = {
                "training": EXPECTED_TRAINING,
                "validation": EXPECTED_VALIDATION,
            }
            expected_totals = {
                "instances": EXPECTED_TOTAL_INSTANCES,
                "boxes": EXPECTED_TOTAL_BOXES,
                "generated_boxes": EXPECTED_GENERATED_BOXES,
                "clipped_boxes": EXPECTED_CLIPPED_BOXES,
                "relations": EXPECTED_TOTAL_RELATIONS,
                "relation_frames": EXPECTED_RELATION_FRAMES,
                "relationless": EXPECTED_RELATIONLESS_VIDEOS,
            }
            if len(records) != EXPECTED_SOURCE_VIDEOS:
                raise ValueError("VidOR video count differs from frozen source census")
            if dict(split_counts) != expected_split_counts:
                raise ValueError("VidOR split counts differ from frozen source census")
            if category_set != OBJECT_CATEGORIES or len(category_set) != EXPECTED_OBJECT_CATEGORIES:
                raise ValueError("VidOR object taxonomy differs from frozen 80-class set")
            if predicate_set != PREDICATES or len(predicate_set) != EXPECTED_PREDICATES:
                raise ValueError("VidOR predicate taxonomy differs from frozen 50-class set")
            if dict(totals) != expected_totals:
                raise ValueError(
                    f"VidOR annotation totals differ from frozen source census: {dict(totals)}"
                )
            projected_totals = {
                "sources_with_humans": sum(item.object_count > 0 for item in records),
                "sources_with_at_least_two_human_tracks": sum(
                    item.object_count >= 2 for item in records
                ),
                "sources_with_covisible_human_pair": sum(
                    item.maximum_covisible_humans >= 2 for item in records
                ),
                "sources_with_human_relations": sum(
                    item.relation_count > 0 for item in records
                ),
                "covisible_human_pair_without_relations": sum(
                    item.maximum_covisible_humans >= 2 and item.relation_count == 0
                    for item in records
                ),
                "instances": sum(item.object_count for item in records),
                "boxes": sum(item.box_count for item in records),
                "generated_boxes": sum(
                    item.generated_box_count for item in records
                ),
                "clipped_boxes": sum(item.clipped_box_count for item in records),
                "relations": sum(item.relation_count for item in records),
                "relation_frames": sum(
                    item.relation_frame_count for item in records
                ),
            }
            projected_categories = {
                category for item in records for category in item.object_categories
            }
            projected_predicates = {
                predicate for item in records for predicate in item.predicates
            }
            if (
                projected_totals != EXPECTED_PROJECTED_TOTALS
                or projected_categories != HUMAN_OBJECT_CATEGORIES
                or projected_predicates != HUMAN_RELATION_PREDICATES
            ):
                raise ValueError(
                    "VidOR human-only projection differs from frozen source census"
                )
        candidates = [
            replace(item, ordinal=ordinal)
            for ordinal, item in enumerate(
                item
                for item in records
                if item.admitted
            )
        ]
        if self.require_official_counts and len(candidates) != EXPECTED_CANDIDATES:
            raise ValueError("VidOR admitted candidate count differs from frozen census")
        if self.require_official_counts:
            candidate_categories = {
                category for item in candidates for category in item.object_categories
            }
            candidate_predicates = {
                predicate for item in candidates for predicate in item.predicates
            }
            candidate_totals = {
                "instances": sum(item.object_count for item in candidates),
                "boxes": sum(item.box_count for item in candidates),
                "generated_boxes": sum(
                    item.generated_box_count for item in candidates
                ),
                "clipped_boxes": sum(item.clipped_box_count for item in candidates),
                "relations": sum(item.relation_count for item in candidates),
                "relation_frames": sum(
                    item.relation_frame_count for item in candidates
                ),
                "relationless": sum(not item.relation_count for item in candidates),
                "frames": sum(item.frame_count for item in candidates),
            }
            if (
                dict(Counter(item.split for item in candidates))
                != EXPECTED_ADMITTED_SPLITS
                or candidate_totals != EXPECTED_ADMITTED_TOTALS
                or candidate_categories != HUMAN_OBJECT_CATEGORIES
                or candidate_predicates != HUMAN_RELATION_PREDICATES
            ):
                raise ValueError("VidOR admitted candidate census differs from frozen facts")
        self._source_cache = tuple(records)
        self._candidate_cache = tuple(candidates)
        return self._candidate_cache

    def source_records(self) -> tuple[Candidate, ...]:
        self.candidates()
        if self._source_cache is None:
            raise AssertionError("VidOR source inventory was not initialized")
        return self._source_cache

    def inventory_report(self) -> dict[str, Any]:
        candidates = self.candidates()
        sources = self.source_records()
        excluded = tuple(
            item
            for item in sources
            if not item.admitted
        )
        candidate_categories = {
            category for item in candidates for category in item.object_categories
        }
        candidate_predicates = {
            predicate for item in candidates for predicate in item.predicates
        }
        report: dict[str, Any] = {
            "schema": "task309-vidor-source-inventory/4",
            "dataset": "VidOR VERSION 1.0",
            "upstream_source_video_count": len(sources),
            "upstream_split_counts": dict(
                sorted(Counter(item.split for item in sources).items())
            ),
            "upstream_annotation_totals": {
                "frame_count": sum(item.frame_count for item in sources),
                "object_instance_count": sum(
                    item.upstream_object_count for item in sources
                ),
                "trajectory_box_count": sum(
                    item.upstream_box_count for item in sources
                ),
                "generated_trajectory_box_count": sum(
                    item.upstream_generated_box_count for item in sources
                ),
                "frame_clipped_trajectory_box_count": sum(
                    item.upstream_clipped_box_count for item in sources
                ),
                "relation_instance_count": sum(
                    item.upstream_relation_count for item in sources
                ),
                "relation_annotated_frame_count": sum(
                    item.upstream_relation_frame_count for item in sources
                ),
                "relationless_video_count": sum(
                    not item.upstream_relation_count for item in sources
                ),
            },
            "projected_human_annotation_totals": {
                "source_with_human_count": sum(
                    item.object_count > 0 for item in sources
                ),
                "source_with_at_least_two_human_tracks_count": sum(
                    item.object_count >= 2 for item in sources
                ),
                "source_with_covisible_human_pair_count": sum(
                    item.maximum_covisible_humans >= 2 for item in sources
                ),
                "source_with_human_relation_count": sum(
                    item.relation_count > 0 for item in sources
                ),
                "covisible_human_pair_without_relation_count": sum(
                    item.maximum_covisible_humans >= 2
                    and item.relation_count == 0
                    for item in sources
                ),
                "human_object_categories": sorted(
                    {
                        category
                        for item in sources
                        for category in item.object_categories
                    }
                ),
                "human_relation_predicates": sorted(
                    {
                        predicate
                        for item in sources
                        for predicate in item.predicates
                    }
                ),
                "human_object_instance_count": sum(
                    item.object_count for item in sources
                ),
                "human_trajectory_box_count": sum(
                    item.box_count for item in sources
                ),
                "publisher_generated_human_box_count": sum(
                    item.generated_box_count for item in sources
                ),
                "frame_clipped_human_box_count": sum(
                    item.clipped_box_count for item in sources
                ),
                "human_relation_instance_count": sum(
                    item.relation_count for item in sources
                ),
                "human_relation_annotated_frame_count": sum(
                    item.relation_frame_count for item in sources
                ),
            },
            "candidate_count": len(candidates),
            "candidate_order": (
                "admitted sources retain training then validation / bytewise official "
                "video_path order and are reassigned continuous zero-based ordinals"
            ),
            "group_key": "complete official video; one video produces one sample",
            "split_counts": dict(sorted(Counter(item.split for item in candidates).items())),
            "annotation_policy": {
                "human_categories": sorted(HUMAN_OBJECT_CATEGORIES),
                "object_filter": (
                    "retain only official adult, child, and baby identities and "
                    "their official trajectory boxes"
                ),
                "relation_filter": (
                    "retain only official relations whose subject and object tids "
                    "are both retained human identities"
                ),
                "negative_admission": (
                    "at least two retained humans are co-visible on one or more "
                    "frames while the complete video has zero retained relations"
                ),
            },
            "human_object_category_count": len(candidate_categories),
            "human_object_categories": sorted(candidate_categories),
            "human_relation_predicate_count": len(candidate_predicates),
            "human_relation_predicates": sorted(candidate_predicates),
            "spatial_predicate_count": 8,
            "action_predicate_count": 36,
            "object_instance_count": sum(item.object_count for item in candidates),
            "trajectory_box_count": sum(item.box_count for item in candidates),
            "generated_trajectory_box_count": sum(
                item.generated_box_count for item in candidates
            ),
            "frame_clipped_trajectory_box_count": sum(
                item.clipped_box_count for item in candidates
            ),
            "relation_instance_count": sum(item.relation_count for item in candidates),
            "relation_annotated_frame_count": sum(
                item.relation_frame_count for item in candidates
            ),
            "relationless_video_count": sum(not item.relation_count for item in candidates),
            "exclusion_policy": {
                "metrics": [
                    {
                        "name": "maximum co-visible retained human trajectories",
                        "minimum_required": 2,
                    },
                    {
                        "name": (
                            "maximum simultaneous retained human-human GT relations "
                            "under [begin_fid,end_fid)"
                        ),
                        "maximum_allowed": MAX_CONCURRENT_RELATIONS,
                    },
                    {
                        "name": "exact all-frame native-canvas label placement",
                        "required": (
                            "every 1.5x retained human-human relation tuple and "
                            "human class/ID label has a deterministic "
                            "non-overlapping rectangle"
                        ),
                    },
                ],
                "reason": (
                    "Exclude sources without a co-visible human pair, then exclude "
                    "rather than suppress retained human-human GT, shrink the "
                    "frozen 1.5x text, overlap labels, or change the native canvas"
                ),
                "excluded_count": len(excluded),
                "retained_count": len(candidates),
                "excluded": [
                    {
                        "source_ordinal": item.source_ordinal,
                        "source_sample_id": item.source_sample_id,
                        "maximum_concurrent_relations": (
                            item.maximum_concurrent_relations
                        ),
                        "reason_code": (
                            "NO_COVISIBLE_HUMAN_PAIR"
                            if item.maximum_covisible_humans < 2
                            else (
                                "HUMAN_RELATION_CONCURRENCY_GT_16"
                                if item.maximum_concurrent_relations
                                > MAX_CONCURRENT_RELATIONS
                                else "HUMAN_LABEL_LAYOUT_INFEASIBLE"
                            )
                        ),
                        "maximum_covisible_humans": item.maximum_covisible_humans,
                        "human_object_count": item.object_count,
                        "human_relation_count": item.relation_count,
                        "upstream_relation_count": item.upstream_relation_count,
                        "upstream_maximum_concurrent_relations": (
                            item.upstream_maximum_concurrent_relations
                        ),
                        "label_layout_failure_fid": (
                            item.label_layout_failure_fid
                        ),
                        "label_layout_failure_reason": (
                            item.label_layout_failure_reason
                        ),
                        "relation_count": item.relation_count,
                        "frame_count": item.frame_count,
                    }
                    for item in excluded
                ],
            },
            "frame_count": {
                "total": sum(item.frame_count for item in candidates),
                "min": min(item.frame_count for item in candidates),
                "max": max(item.frame_count for item in candidates),
            },
            "geometry_count": dict(
                sorted(
                    Counter(f"{item.width}x{item.height}" for item in candidates).items()
                )
            ),
            "fps_count": dict(
                sorted(
                    Counter(format(item.fps, ".12g") for item in candidates).items(),
                    key=lambda pair: float(pair[0]),
                )
            ),
            "candidates": [
                {
                    "ordinal": item.ordinal,
                    "source_ordinal": item.source_ordinal,
                    "sample_id": item.sample_id,
                    "source_sample_id": item.source_sample_id,
                    "annotation_member": item.annotation_member,
                    "annotation_sha256": item.annotation_sha256,
                    "official_yfcc100m_video_hash": item.video_hash_raw,
                    "frame_count": item.frame_count,
                    "fps": item.fps,
                    "width": item.width,
                    "height": item.height,
                    "object_count": item.object_count,
                    "maximum_covisible_humans": item.maximum_covisible_humans,
                    "box_count": item.box_count,
                    "generated_box_count": item.generated_box_count,
                    "clipped_box_count": item.clipped_box_count,
                    "relation_count": item.relation_count,
                    "relation_frame_count": item.relation_frame_count,
                    "maximum_concurrent_relations": (
                        item.maximum_concurrent_relations
                    ),
                    "label_layout_status": "PASS",
                    "trajectory_sha256": item.trajectory_sha256,
                    "relation_sha256": item.relation_sha256,
                    "upstream_object_count": item.upstream_object_count,
                    "upstream_box_count": item.upstream_box_count,
                    "upstream_relation_count": item.upstream_relation_count,
                    "upstream_maximum_concurrent_relations": (
                        item.upstream_maximum_concurrent_relations
                    ),
                }
                for item in candidates
            ],
        }
        report["inventory_sha256"] = _sha256(report)
        return report

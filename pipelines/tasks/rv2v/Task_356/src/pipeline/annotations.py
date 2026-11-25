"""Load and validate the exact Action Genome v1.0 annotation release."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from collections import defaultdict
from numbers import Real
from pathlib import Path
from typing import Any

from .config import (
    ANNOTATION_ROOT_RELATIVE,
    CANDIDATE_INVENTORY_SCHEMA,
    EXPECTED_ANNOTATED_FRAMES,
    EXPECTED_CANDIDATES,
)
from .models import (
    Box,
    Candidate,
    FrameAnnotation,
    ObjectObservation,
    SourceContractError,
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _as_list(value: Any, field: str) -> list[Any]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        raise SourceContractError(f"{field} must be an array")
    return value


def _finite_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise SourceContractError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise SourceContractError(f"{field} must be finite")
    return result


def _object_box(value: Any, field: str) -> Box | None:
    if value is None:
        return None
    row = _as_list(value, field)
    if len(row) != 4:
        raise SourceContractError(f"{field} must contain x, y, width, height")
    x, y, width, height = (
        _finite_float(item, f"{field}[{index}]") for index, item in enumerate(row)
    )
    if width <= 0 or height <= 0:
        raise SourceContractError(f"{field} width and height must be positive")
    return Box(x=x, y=y, width=width, height=height)


def _person_boxes(value: Any, field: str) -> tuple[Box, ...]:
    if value is None:
        return ()
    rows = _as_list(value, field)
    if not rows:
        return ()
    if len(rows) == 4 and not isinstance(rows[0], (list, tuple)):
        rows = [rows]
    boxes: list[Box] = []
    for row_index, raw_row in enumerate(rows):
        row = _as_list(raw_row, f"{field}[{row_index}]")
        if len(row) != 4:
            raise SourceContractError(f"{field}[{row_index}] must be xyxy")
        x0, y0, x1, y1 = (
            _finite_float(item, f"{field}[{row_index}][{index}]")
            for index, item in enumerate(row)
        )
        if x1 <= x0 or y1 <= y0:
            raise SourceContractError(f"{field}[{row_index}] has non-positive extent")
        boxes.append(Box(x=x0, y=y0, width=x1 - x0, height=y1 - y0))
    return tuple(boxes)


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SourceContractError(f"{field} must be non-empty text")
    return value.strip()


def _ontology_key(value: str) -> str:
    return "".join(character for character in value.lower() if character.isalnum())


def _relationships(value: Any, field: str, vocabulary: set[str]) -> tuple[str, ...]:
    if value is None:
        return ()
    values = _as_list(value, field)
    result: list[str] = []
    for index, item in enumerate(values):
        label = _text(item, f"{field}[{index}]")
        if _ontology_key(label) not in vocabulary:
            raise SourceContractError(
                f"{field} contains unknown relationship {label!r}"
            )
        if label not in result:
            result.append(label)
    return tuple(result)


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def _read_vocabulary(path: Path) -> set[str]:
    source_values = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if not source_values:
        raise SourceContractError(f"empty annotation vocabulary: {path}")
    values = {_ontology_key(value) for value in source_values}
    if len(values) != len(source_values):
        raise SourceContractError(f"ambiguous normalized ontology vocabulary: {path}")
    return values


def _frame_number(frame_path: str) -> int:
    try:
        video, frame = frame_path.split("/", 1)
        value = int(Path(frame).stem)
    except (ValueError, TypeError) as error:
        raise SourceContractError(
            f"invalid Action Genome frame path: {frame_path!r}"
        ) from error
    if not video.endswith(".mp4") or value <= 0:
        raise SourceContractError(
            f"invalid Action Genome frame identity: {frame_path!r}"
        )
    return value


def _frame_digest(frame: FrameAnnotation) -> dict[str, Any]:
    return {
        "frame_path": frame.frame_path,
        "frame_number": frame.frame_number,
        "person_boxes_xywh": [
            list(box.__dict__.values()) for box in frame.person_boxes
        ],
        "objects": [
            {
                "class": item.class_name,
                "bbox_xywh": None
                if item.bbox is None
                else list(item.bbox.__dict__.values()),
                "visible": item.visible,
                "attention": list(item.attention),
                "spatial": list(item.spatial),
                "contact": list(item.contact),
            }
            for item in frame.objects
        ],
    }


def load_candidates(raw_root: Path) -> tuple[dict[str, Any], list[Candidate]]:
    annotation_root = raw_root / ANNOTATION_ROOT_RELATIVE
    frame_list_path = annotation_root / "frame_list.txt"
    object_path = annotation_root / "object_bbox_and_relationship.pkl"
    person_path = annotation_root / "person_bbox.pkl"
    frame_paths = [
        line.strip()
        for line in frame_list_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(frame_paths) != EXPECTED_ANNOTATED_FRAMES or len(frame_paths) != len(
        set(frame_paths)
    ):
        raise SourceContractError(
            "frame_list.txt count or uniqueness differs from pinned Raw"
        )
    object_annotations = _load_pickle(object_path)
    person_annotations = _load_pickle(person_path)
    if not isinstance(object_annotations, dict) or not isinstance(
        person_annotations, dict
    ):
        raise SourceContractError("Action Genome pickle roots must be dictionaries")
    expected_keys = set(frame_paths)
    if (
        set(object_annotations) != expected_keys
        or set(person_annotations) != expected_keys
    ):
        raise SourceContractError(
            "frame_list/object/person annotation keys do not match exactly"
        )
    object_vocabulary = _read_vocabulary(annotation_root / "object_classes.txt")
    relation_vocabulary = _read_vocabulary(annotation_root / "relationship_classes.txt")

    grouped: dict[str, list[FrameAnnotation]] = defaultdict(list)
    split_by_video: dict[str, set[str]] = defaultdict(set)
    for frame_path in frame_paths:
        raw_objects = object_annotations[frame_path]
        if not isinstance(raw_objects, list):
            raise SourceContractError(f"object annotation must be a list: {frame_path}")
        objects: list[ObjectObservation] = []
        for object_index, raw_object in enumerate(raw_objects):
            field = f"{frame_path}.objects[{object_index}]"
            if not isinstance(raw_object, dict):
                raise SourceContractError(f"{field} must be an object")
            class_name = _text(raw_object.get("class"), f"{field}.class")
            if _ontology_key(class_name) not in object_vocabulary:
                raise SourceContractError(
                    f"{field} contains unknown class {class_name!r}"
                )
            metadata = raw_object.get("metadata")
            tag_class = class_name.replace("/", "_")
            expected_tag = (
                f"{frame_path.split('/', 1)[0]}/{tag_class}/{Path(frame_path).stem}"
            )
            if not isinstance(metadata, dict) or metadata.get("tag") != expected_tag:
                raise SourceContractError(
                    f"{field}.metadata.tag does not match video/class/frame"
                )
            split = _text(metadata.get("set"), f"{field}.metadata.set")
            if split not in {"train", "test"}:
                raise SourceContractError(f"unsupported Action Genome split: {split}")
            split_by_video[frame_path.split("/", 1)[0]].add(split)
            visible = raw_object.get("visible")
            if not isinstance(visible, bool) and type(visible).__name__ not in {
                "bool",
                "bool_",
            }:
                raise SourceContractError(f"{field}.visible must be boolean")
            objects.append(
                ObjectObservation(
                    class_name=class_name,
                    bbox=_object_box(raw_object.get("bbox"), f"{field}.bbox"),
                    visible=bool(visible),
                    attention=_relationships(
                        raw_object.get("attention_relationship"),
                        f"{field}.attention_relationship",
                        relation_vocabulary,
                    ),
                    spatial=_relationships(
                        raw_object.get("spatial_relationship"),
                        f"{field}.spatial_relationship",
                        relation_vocabulary,
                    ),
                    contact=_relationships(
                        raw_object.get("contacting_relationship"),
                        f"{field}.contacting_relationship",
                        relation_vocabulary,
                    ),
                )
            )
        raw_person = person_annotations[frame_path]
        if not isinstance(raw_person, dict):
            raise SourceContractError(
                f"person annotation must be an object: {frame_path}"
            )
        frame = FrameAnnotation(
            frame_path=frame_path,
            frame_number=_frame_number(frame_path),
            objects=tuple(objects),
            person_boxes=_person_boxes(
                raw_person.get("bbox"), f"{frame_path}.person_bbox"
            ),
        )
        grouped[frame_path.split("/", 1)[0]].append(frame)

    ordered_rows: list[tuple[str, str, tuple[FrameAnnotation, ...]]] = []
    for video_filename, frames in grouped.items():
        splits = split_by_video[video_filename]
        if len(splits) != 1:
            raise SourceContractError(
                f"video has missing or conflicting split: {video_filename}"
            )
        ordered = tuple(
            sorted(frames, key=lambda item: (item.frame_number, item.frame_path))
        )
        if len({item.frame_number for item in ordered}) != len(ordered):
            raise SourceContractError(
                f"video has duplicate frame numbers: {video_filename}"
            )
        ordered_rows.append((next(iter(splits)), video_filename, ordered))
    ordered_rows.sort(key=lambda item: ((0 if item[0] == "train" else 1), item[1]))
    if len(ordered_rows) != EXPECTED_CANDIDATES:
        raise SourceContractError(
            "Action Genome candidate count differs from pinned Raw"
        )

    candidates: list[Candidate] = []
    digest_rows: list[dict[str, Any]] = []
    for index, (split, video_filename, frames) in enumerate(ordered_rows):
        annotation_sha256 = hashlib.sha256(
            _canonical_json([_frame_digest(frame) for frame in frames]).encode("utf-8")
        ).hexdigest()
        candidates.append(
            Candidate(
                index=index,
                video_filename=video_filename,
                split=split,
                frames=frames,
                annotation_sha256=annotation_sha256,
            )
        )
        digest_rows.append(
            {
                "index": index,
                "video_filename": video_filename,
                "split": split,
                "frame_numbers": [frame.frame_number for frame in frames],
                "annotation_sha256": annotation_sha256,
            }
        )
    inventory_sha256 = hashlib.sha256(
        _canonical_json(digest_rows).encode("utf-8")
    ).hexdigest()
    return (
        {
            "schema_version": CANDIDATE_INVENTORY_SCHEMA,
            "candidate_count": len(candidates),
            "annotated_frame_count": len(frame_paths),
            "train_candidate_count": sum(item.split == "train" for item in candidates),
            "test_candidate_count": sum(item.split == "test" for item in candidates),
            "inventory_sha256": inventory_sha256,
        },
        candidates,
    )

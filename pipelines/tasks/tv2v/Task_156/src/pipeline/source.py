from __future__ import annotations

import io
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import boto3

from .config import SOURCE_SPLITS
from .rle import normalized_rle


def _natural_key(value: str) -> tuple[tuple[int, object], ...]:
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"([0-9]+)", value)
    )


def _parse_s3_prefix(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {uri}")
    remainder = uri[5:]
    bucket, separator, prefix = remainder.partition("/")
    if not separator or not bucket or not prefix.strip("/"):
        raise ValueError(f"S3 URI must include bucket and prefix: {uri}")
    return bucket, prefix.strip("/")


def expression_problem(value: Any) -> tuple[str, str] | None:
    if not isinstance(value, str):
        return ("invalid-expression-type", "expression is not a JSON string")
    trimmed = value.strip()
    if not trimmed:
        return ("empty-expression", "expression is empty after edge trimming")
    if "\ufffd" in trimmed or any(0xD800 <= ord(char) <= 0xDFFF for char in trimmed):
        return ("garbled-expression", "expression contains replacement/surrogate text")
    if any(
        unicodedata.category(char) == "Cc" and char not in {"\t", "\n", "\r"}
        for char in trimmed
    ):
        return ("garbled-expression", "expression contains a control character")
    return None


@dataclass(frozen=True)
class ExpressionRecord:
    split: str
    video_id: str
    expression_id: str
    expression: str
    object_ids: tuple[str, ...]
    annotation_ids: tuple[str, ...]
    frame_names: tuple[str, ...]
    instance_visible_frame_counts: tuple[int, ...]
    frames_with_any_target: int
    width: int
    height: int

    @property
    def stable_key(self) -> str:
        return f"{self.split}/{self.video_id}/expression-{self.expression_id}"

    @property
    def target_instance_count(self) -> int:
        return len(self.annotation_ids)

    @property
    def visibility_stratum(self) -> str:
        if self.frames_with_any_target == 0:
            return "no-visible-target"
        if self.frames_with_any_target == len(self.frame_names):
            return "visible-every-frame"
        return "intermittently-visible"

    @property
    def instance_stratum(self) -> str:
        return "multi-instance" if self.target_instance_count > 1 else "single-instance"


@dataclass(frozen=True)
class Exclusion:
    split: str
    video_id: str
    expression_id: str
    reason: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {
            "split": self.split,
            "video_id": self.video_id,
            "expression_id": self.expression_id,
            "reason": self.reason,
            "detail": self.detail,
        }


class MeViSSource:
    def __init__(
        self,
        *,
        raw_root: Path | None,
        raw_s3_prefix: str | None,
        aws_profile: str | None,
    ):
        if (raw_root is None) == (raw_s3_prefix is None):
            raise ValueError("Exactly one of raw_root or raw_s3_prefix is required")
        self.raw_root = self._normalize_root(raw_root) if raw_root is not None else None
        self.raw_s3_prefix = raw_s3_prefix.rstrip("/") if raw_s3_prefix else None
        self._split_masks: dict[str, dict[str, Any]] = {}
        self._split_meta: dict[str, dict[str, Any]] = {}
        self._s3 = None
        self._bucket = None
        self._prefix = None
        if self.raw_s3_prefix is not None:
            self._bucket, self._prefix = _parse_s3_prefix(self.raw_s3_prefix)
            session = (
                boto3.Session(profile_name=aws_profile)
                if aws_profile
                else boto3.Session()
            )
            self._s3 = session.client("s3")

    @staticmethod
    def _normalize_root(root: Path) -> Path:
        root = root.resolve()
        if all((root / split).is_dir() for split in SOURCE_SPLITS):
            return root
        candidates = [
            child
            for child in root.iterdir()
            if child.is_dir()
            and all((child / split).is_dir() for split in SOURCE_SPLITS)
        ]
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(f"Could not find train and valid_u below Raw root: {root}")

    def read_bytes(self, relative_path: str) -> bytes:
        relative_path = relative_path.strip("/")
        if self.raw_root is not None:
            path = self.raw_root / relative_path
            if not path.is_file():
                raise FileNotFoundError(path)
            return path.read_bytes()
        assert self._s3 is not None and self._bucket and self._prefix
        response = self._s3.get_object(
            Bucket=self._bucket,
            Key=f"{self._prefix}/{relative_path}",
        )
        return response["Body"].read()

    def open_frame(self, record: ExpressionRecord, frame_name: str) -> BinaryIO:
        payload = self.read_bytes(
            f"{record.split}/JPEGImages/{record.video_id}/{frame_name}.jpg"
        )
        return io.BytesIO(payload)

    def _json(self, split: str, filename: str) -> dict[str, Any]:
        cache = (
            self._split_meta
            if filename == "meta_expressions.json"
            else self._split_masks
        )
        if split not in cache:
            try:
                value = json.loads(self.read_bytes(f"{split}/{filename}"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"Invalid UTF-8 JSON in {split}/{filename}") from error
            if not isinstance(value, dict):
                raise ValueError(f"{split}/{filename} must contain a JSON object")
            cache[split] = value
        return cache[split]

    def mask_sequence(self, split: str, annotation_id: str) -> list[Any]:
        masks = self._json(split, "mask_dict.json")
        value = masks.get(annotation_id)
        if not isinstance(value, list):
            raise ValueError(f"mask_dict has no list for annotation id {annotation_id}")
        return value

    def union_rles_for_frame(
        self, record: ExpressionRecord, frame_index: int
    ) -> tuple[dict[str, Any], ...]:
        result: list[dict[str, Any]] = []
        for annotation_id in record.annotation_ids:
            rle = self.mask_sequence(record.split, annotation_id)[frame_index]
            if rle is not None:
                if not isinstance(rle, dict):
                    raise ValueError(
                        "Non-null mask_dict entries must be COCO RLE objects"
                    )
                result.append(rle)
        return tuple(result)

    @staticmethod
    def _id_list(value: Any, *, field: str) -> tuple[str, ...]:
        if not isinstance(value, list) or not value:
            raise ValueError(f"{field} must be a non-empty list")
        result: list[str] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, str)):
                raise ValueError(f"{field} values must be string/integer IDs")
            normalized = str(item)
            if not normalized:
                raise ValueError(f"{field} contains an empty ID")
            result.append(normalized)
        if len(result) != len(set(result)):
            raise ValueError(f"{field} contains duplicate IDs")
        return tuple(result)

    def inventory(self) -> tuple[tuple[ExpressionRecord, ...], tuple[Exclusion, ...]]:
        records: list[ExpressionRecord] = []
        exclusions: list[Exclusion] = []
        for split in SOURCE_SPLITS:
            meta = self._json(split, "meta_expressions.json")
            videos = meta.get("videos")
            if not isinstance(videos, dict):
                raise ValueError(f"{split}/meta_expressions.json lacks videos object")
            masks = self._json(split, "mask_dict.json")
            annotation_summaries: dict[
                str, tuple[int, tuple[bool, ...], set[tuple[int, int]]]
            ] = {}

            def annotation_summary(
                annotation_id: str, frame_count: int
            ) -> tuple[int, tuple[bool, ...], set[tuple[int, int]]]:
                cached = annotation_summaries.get(annotation_id)
                if cached is not None:
                    if len(cached[1]) != frame_count:
                        raise ValueError(
                            f"annotation id {annotation_id} is reused with a "
                            "different frame count"
                        )
                    return cached
                sequence = masks.get(annotation_id)
                if not isinstance(sequence, list):
                    raise ValueError(
                        f"annotation id {annotation_id} is not resolvable in mask_dict"
                    )
                if len(sequence) != frame_count:
                    raise ValueError(
                        f"annotation id {annotation_id} has {len(sequence)} masks "
                        f"for {frame_count} frames"
                    )
                sizes: set[tuple[int, int]] = set()
                visible: list[bool] = []
                for rle in sequence:
                    if rle is None:
                        visible.append(False)
                        continue
                    height, width, counts = normalized_rle(rle)
                    sizes.add((width, height))
                    visible.append(sum(counts[1::2]) > 0)
                if len(sizes) > 1:
                    raise ValueError(
                        f"annotation id {annotation_id} changes geometry: "
                        f"{sorted(sizes)}"
                    )
                summary = (sum(visible), tuple(visible), sizes)
                annotation_summaries[annotation_id] = summary
                return summary

            for video_id in sorted(videos, key=_natural_key):
                video = videos[video_id]
                if not isinstance(video, dict):
                    raise ValueError(
                        f"Video metadata is not an object: {split}/{video_id}"
                    )
                raw_frames = video.get("frames")
                expressions = video.get("expressions")
                if (
                    not isinstance(raw_frames, list)
                    or not raw_frames
                    or any(not isinstance(item, str) or not item for item in raw_frames)
                    or len(raw_frames) != len(set(raw_frames))
                ):
                    raise ValueError(f"Invalid frames list: {split}/{video_id}")
                frame_names = tuple(raw_frames)
                if not isinstance(expressions, dict):
                    raise ValueError(f"Invalid expressions object: {split}/{video_id}")
                for expression_id in sorted(expressions, key=_natural_key):
                    value = expressions[expression_id]
                    prefix = (split, video_id, str(expression_id))
                    if not isinstance(value, dict):
                        exclusions.append(
                            Exclusion(
                                *prefix,
                                "invalid-expression-record",
                                "expression record is not an object",
                            )
                        )
                        continue
                    problem = expression_problem(value.get("exp"))
                    if problem is not None:
                        exclusions.append(Exclusion(*prefix, *problem))
                        continue
                    expression = value["exp"].strip()
                    if value.get("obj_id") == [] and value.get("anno_id") == []:
                        exclusions.append(
                            Exclusion(
                                *prefix,
                                "empty-object-reference",
                                "obj_id and anno_id are empty; no GT target is resolvable",
                            )
                        )
                        continue
                    try:
                        object_ids = self._id_list(value.get("obj_id"), field="obj_id")
                        annotation_ids = self._id_list(
                            value.get("anno_id"), field="anno_id"
                        )
                        if len(object_ids) != len(annotation_ids):
                            raise ValueError("obj_id and anno_id lengths differ")
                        sizes: set[tuple[int, int]] = set()
                        visible_counts: list[int] = []
                        visible_by_frame = [False] * len(frame_names)
                        for annotation_id in annotation_ids:
                            visible_count, visible_flags, annotation_sizes = (
                                annotation_summary(annotation_id, len(frame_names))
                            )
                            sizes.update(annotation_sizes)
                            for frame_index, visible in enumerate(visible_flags):
                                visible_by_frame[frame_index] |= visible
                            visible_counts.append(visible_count)
                        if not sizes:
                            raise ValueError("all target annotations are null or empty")
                        if not any(visible_by_frame):
                            raise ValueError(
                                "target annotations contain no visible foreground"
                            )
                        if len(sizes) != 1:
                            raise ValueError(
                                f"target RLE geometry changes within video: {sorted(sizes)}"
                            )
                        width, height = next(iter(sizes))
                    except ValueError as error:
                        exclusions.append(
                            Exclusion(
                                *prefix, "invalid-object-or-mask-reference", str(error)
                            )
                        )
                        continue
                    records.append(
                        ExpressionRecord(
                            split=split,
                            video_id=video_id,
                            expression_id=str(expression_id),
                            expression=expression,
                            object_ids=object_ids,
                            annotation_ids=annotation_ids,
                            frame_names=frame_names,
                            instance_visible_frame_counts=tuple(visible_counts),
                            frames_with_any_target=sum(visible_by_frame),
                            width=width,
                            height=height,
                        )
                    )
        return tuple(records), tuple(exclusions)

    def local_frame_path(
        self, split: str, video_id: str, frame_name: str
    ) -> Path | None:
        if self.raw_root is None:
            return None
        return self.raw_root / split / "JPEGImages" / video_id / f"{frame_name}.jpg"

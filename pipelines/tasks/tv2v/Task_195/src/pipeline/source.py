from __future__ import annotations

import configparser
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from .config import (
    EXPECTED_TRAIN_SEQUENCES,
    EXPECTED_VAL_SEQUENCES,
    KNOWN_SOURCE_EXCLUSIONS,
    MAX_ABSENCE_RATIO,
    MAX_CROP_CENTER_STEP_CROP_SIDE_FRACTION,
    MAX_CROP_CENTER_STEP_SHORT_SIDE_FRACTION,
    MAX_CROP_SIDE_FRACTION,
    MAX_CROP_SIDE_STEP_CROP_SIDE_FRACTION,
    MAX_OVERSIZED_FRAME_RATIO,
    MIN_WINDOW_FRAMES,
    OVERSIZED_BBOX_LONG_SIDE_FRACTION,
    TASK_ID,
    TASK_NAME,
    WINDOW_FRAMES,
    WINDOW_STRIDE_FRAMES,
)
from .trajectory import (
    Box,
    CropWindow,
    derive_crop_trajectory,
    minimum_crop_side,
    subject_framing_metrics,
)


SAMPLE_PREFIX = f"{TASK_ID}_{TASK_NAME}_"
SEQUENCE_ID = re.compile(r"^GOT-10k_(Train|Val)_\d{6}$")


@dataclass(frozen=True)
class SequenceRecord:
    split: str
    sequence_id: str
    root: Path
    image_paths: tuple[Path, ...]
    boxes: tuple[Box, ...]
    cover: tuple[int, ...]
    absence: tuple[int, ...]
    cut_by_image: tuple[int, ...]
    width: int
    height: int
    object_class: str
    motion_class: str

    @property
    def frame_count(self) -> int:
        return len(self.image_paths)


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    sequence_id: str
    sequence_root: Path
    sequence_frame_count: int
    source_width: int
    source_height: int
    object_class: str
    motion_class: str
    window_start: int
    window_end: int
    absence_frames: int
    cut_by_image_frames: int
    oversized_frames: int
    uncontainable_frames: int
    subject_outside_crop_frames: int
    minimum_side_clamp_frames: int
    maximum_side_clamp_frames: int
    edge_constrained_frames: int
    longest_absence_run_frames: int
    max_bbox_center_step_pixels: float
    max_crop_center_step_pixels: float
    max_crop_center_step_short_side_fraction: float
    max_crop_center_step_crop_side_fraction: float
    max_crop_side_step_pixels: float
    max_crop_side_step_crop_side_fraction: float
    max_subject_center_offset_half_side: float
    crop_side_ratio: float

    @property
    def frame_count(self) -> int:
        return self.window_end - self.window_start

    @property
    def sample_id(self) -> str:
        if self.index < 0:
            raise ValueError("candidate has not received a deterministic index")
        return f"{SAMPLE_PREFIX}{self.index:09d}"

    @property
    def stable_key(self) -> str:
        return f"{self.sequence_id}:{self.window_start:06d}"


@dataclass(frozen=True)
class Exclusion:
    scope: str
    split: str
    sequence_id: str
    reason: str
    detail: str
    window_start: int | None = None
    window_end: int | None = None

    def as_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "scope": self.scope,
            "split": self.split,
            "sequence_id": self.sequence_id,
            "reason": self.reason,
            "detail": self.detail,
        }
        if self.window_start is not None:
            value["window_start"] = self.window_start
        if self.window_end is not None:
            value["window_end"] = self.window_end
        return value


def _read_nonempty_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise ValueError(f"missing required source file: {path}")
    values = [
        line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
    ]
    if not values or any(not value for value in values):
        raise ValueError(f"empty line or empty file in {path}")
    return values


def _parse_numeric_rows(path: Path, expected_columns: int) -> list[list[float]]:
    rows: list[list[float]] = []
    for line_number, line in enumerate(_read_nonempty_lines(path), start=1):
        fields = [item for item in re.split(r"[,\s]+", line) if item]
        if len(fields) != expected_columns:
            raise ValueError(
                f"{path}:{line_number} expected {expected_columns} columns, "
                f"observed {len(fields)}"
            )
        try:
            row = [float(item) for item in fields]
        except ValueError as error:
            raise ValueError(f"{path}:{line_number} contains a non-number") from error
        if not all(math.isfinite(value) for value in row):
            raise ValueError(f"{path}:{line_number} contains a non-finite value")
        rows.append(row)
    return rows


def _parse_integer_label(path: Path, minimum: int, maximum: int) -> tuple[int, ...]:
    rows = _parse_numeric_rows(path, 1)
    values: list[int] = []
    for index, row in enumerate(rows, start=1):
        value = row[0]
        if not value.is_integer() or not minimum <= int(value) <= maximum:
            raise ValueError(
                f"{path}:{index} must be an integer in [{minimum}, {maximum}]"
            )
        values.append(int(value))
    return tuple(values)


def _image_sort_key(path: Path) -> int:
    if not path.stem.isdigit():
        raise ValueError(f"frame filename is not numeric: {path.name}")
    return int(path.stem)


def _visible_box_geometry(
    box: Box, frame_width: int, frame_height: int
) -> tuple[float, float, float]:
    left = min(max(float(box.x), 0.0), float(frame_width))
    top = min(max(float(box.y), 0.0), float(frame_height))
    right = min(max(float(box.x + box.width), 0.0), float(frame_width))
    bottom = min(max(float(box.y + box.height), 0.0), float(frame_height))
    visible_width = max(0.0, right - left)
    visible_height = max(0.0, bottom - top)
    return visible_width, visible_height, max(visible_width, visible_height)


def _load_meta(path: Path) -> tuple[str, str]:
    if not path.is_file():
        raise ValueError(f"missing required source file: {path}")
    text = path.read_text(encoding="utf-8-sig")
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        parser.read_string(text)
    except configparser.MissingSectionHeaderError:
        parser.read_string("[METAINFO]\n" + text)
    values: dict[str, str] = {}
    for key, value in parser.defaults().items():
        values[key.strip().lower()] = value.strip()
    for section in parser.sections():
        for key, value in parser.items(section):
            values[key.strip().lower()] = value.strip()

    def select(candidates: Iterable[str], label: str) -> str:
        for key in candidates:
            value = values.get(key)
            if value:
                return value
        raise ValueError(f"{path} does not declare {label}")

    object_class = select(
        ("object_class", "object class", "objectclass"), "object_class"
    )
    motion_class = select(
        ("motion_class", "motion class", "motionclass"), "motion_class"
    )
    return object_class, motion_class


def load_sequence(root: Path, split: str, sequence_id: str) -> SequenceRecord:
    if split not in {"train", "val"}:
        raise ValueError(f"unsupported split: {split}")
    if not SEQUENCE_ID.fullmatch(sequence_id):
        raise ValueError(f"invalid GOT-10k sequence ID: {sequence_id}")
    expected_marker = "Train" if split == "train" else "Val"
    if f"_{expected_marker}_" not in sequence_id:
        raise ValueError(f"sequence ID/split mismatch: {split}/{sequence_id}")

    sequence_root = root / split / sequence_id
    if not sequence_root.is_dir():
        raise ValueError(f"missing sequence directory: {sequence_root}")
    image_paths = tuple(
        sorted(
            (
                *sequence_root.glob("*.jpg"),
                *sequence_root.glob("*.jpeg"),
                *sequence_root.glob("*.JPG"),
                *sequence_root.glob("*.JPEG"),
            ),
            key=_image_sort_key,
        )
    )
    if not image_paths:
        raise ValueError(f"sequence has no JPEG frames: {sequence_root}")
    frame_numbers = [_image_sort_key(path) for path in image_paths]
    if len(frame_numbers) != len(set(frame_numbers)):
        raise ValueError(f"sequence has duplicate numeric frame IDs: {sequence_root}")
    if frame_numbers != list(range(1, len(image_paths) + 1)):
        raise ValueError(
            f"sequence frame IDs must be contiguous and one-based: {sequence_root}"
        )

    box_rows = _parse_numeric_rows(sequence_root / "groundtruth.txt", 4)
    boxes = tuple(Box(*row) for row in box_rows)
    cover = _parse_integer_label(sequence_root / "cover.label", 0, 8)
    absence = _parse_integer_label(sequence_root / "absence.label", 0, 1)
    cut_by_image = _parse_integer_label(sequence_root / "cut_by_image.label", 0, 1)
    counts = {
        "images": len(image_paths),
        "groundtruth": len(boxes),
        "cover": len(cover),
        "absence": len(absence),
        "cut_by_image": len(cut_by_image),
    }
    if len(set(counts.values())) != 1:
        raise ValueError(f"unaligned source counts in {sequence_id}: {counts}")
    for index, (box, absent) in enumerate(zip(boxes, absence, strict=True)):
        if absent == 0 and (box.width <= 0 or box.height <= 0):
            raise ValueError(
                f"present frame {index} has non-positive bbox in {sequence_id}"
            )

    with Image.open(image_paths[0]) as first:
        width, height = first.size
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid source geometry in {sequence_id}")
    for image_path in image_paths:
        with Image.open(image_path) as image:
            if image.size != (width, height):
                raise ValueError(
                    f"frame geometry drift in {sequence_id}: "
                    f"{image_path.name} is {image.size}, expected {(width, height)}"
                )
            image.verify()
    for index, (box, absent) in enumerate(zip(boxes, absence, strict=True)):
        if absent == 0:
            visible_width, visible_height, _ = _visible_box_geometry(box, width, height)
            if visible_width <= 0 or visible_height <= 0:
                raise ValueError(
                    f"present frame {index} bbox does not intersect source frame "
                    f"in {sequence_id}"
                )
    object_class, motion_class = _load_meta(sequence_root / "meta_info.ini")
    return SequenceRecord(
        split=split,
        sequence_id=sequence_id,
        root=sequence_root,
        image_paths=image_paths,
        boxes=boxes,
        cover=cover,
        absence=absence,
        cut_by_image=cut_by_image,
        width=width,
        height=height,
        object_class=object_class,
        motion_class=motion_class,
    )


def source_exclusion_reason(sequence_id: str, detail: str) -> str:
    if KNOWN_SOURCE_EXCLUSIONS.get(sequence_id) == detail:
        return "known-source-exclusion"
    return "invalid-source-sequence"


def discover_sequence_ids(
    root: Path, *, allow_fixture_source: bool = False
) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for split, expected in (
        ("train", EXPECTED_TRAIN_SEQUENCES),
        ("val", EXPECTED_VAL_SEQUENCES),
    ):
        split_root = root / split
        listed = _read_nonempty_lines(split_root / "list.txt")
        if len(listed) != len(set(listed)):
            raise ValueError(f"duplicate sequence ID in {split}/list.txt")
        if not allow_fixture_source and len(listed) != expected:
            raise ValueError(
                f"{split}/list.txt expected {expected} sequences, observed {len(listed)}"
            )
        directories = {
            path.name
            for path in split_root.iterdir()
            if path.is_dir() and SEQUENCE_ID.fullmatch(path.name)
        }
        if directories != set(listed):
            missing = sorted(set(listed) - directories)
            extra = sorted(directories - set(listed))
            raise ValueError(
                f"{split} list/directory mismatch: missing={missing[:5]}, extra={extra[:5]}"
            )
        for sequence_id in listed:
            if sequence_id in seen:
                raise ValueError(f"duplicate sequence ID across splits: {sequence_id}")
            seen.add(sequence_id)
            pairs.append((split, sequence_id))
    return tuple(sorted(pairs, key=lambda item: item[1]))


def candidates_for_sequence(
    sequence: SequenceRecord,
) -> tuple[list[Candidate], list[Exclusion]]:
    candidates: list[Candidate] = []
    exclusions: list[Exclusion] = []
    short_side = min(sequence.width, sequence.height)
    for start in range(0, sequence.frame_count, WINDOW_STRIDE_FRAMES):
        end = min(start + WINDOW_FRAMES, sequence.frame_count)
        count = end - start
        if count < MIN_WINDOW_FRAMES:
            exclusions.append(
                Exclusion(
                    scope="window",
                    split=sequence.split,
                    sequence_id=sequence.sequence_id,
                    reason="short-tail-window",
                    detail=f"{count} frames is below minimum {MIN_WINDOW_FRAMES}",
                    window_start=start,
                    window_end=end,
                )
            )
            continue
        absence_frames = sum(sequence.absence[start:end])
        absence_ratio = absence_frames / count
        if absence_ratio > MAX_ABSENCE_RATIO:
            exclusions.append(
                Exclusion(
                    scope="window",
                    split=sequence.split,
                    sequence_id=sequence.sequence_id,
                    reason="absence-ratio-above-limit",
                    detail=(
                        f"{absence_frames}/{count}={absence_ratio:.9f} exceeds "
                        f"{MAX_ABSENCE_RATIO:.2f}"
                    ),
                    window_start=start,
                    window_end=end,
                )
            )
            continue
        visible_long_sides = [
            _visible_box_geometry(box, sequence.width, sequence.height)[2]
            if absent == 0
            else 0.0
            for box, absent in zip(
                sequence.boxes[start:end],
                sequence.absence[start:end],
                strict=True,
            )
        ]
        uncontainable_frames = sum(
            long_side > short_side + 1e-7 for long_side in visible_long_sides
        )
        if uncontainable_frames:
            exclusions.append(
                Exclusion(
                    scope="window",
                    split=sequence.split,
                    sequence_id=sequence.sequence_id,
                    reason="uncontainable-subject-frame",
                    detail=(
                        f"{uncontainable_frames}/{count} present frames have visible "
                        f"bbox long side above maximum square side {short_side}"
                    ),
                    window_start=start,
                    window_end=end,
                )
            )
            continue
        oversized_frames = sum(
            long_side > OVERSIZED_BBOX_LONG_SIDE_FRACTION * short_side
            for long_side in visible_long_sides
        )
        oversized_ratio = oversized_frames / count
        if oversized_ratio > MAX_OVERSIZED_FRAME_RATIO:
            exclusions.append(
                Exclusion(
                    scope="window",
                    split=sequence.split,
                    sequence_id=sequence.sequence_id,
                    reason="oversized-object-ratio-above-limit",
                    detail=(
                        f"{oversized_frames}/{count}={oversized_ratio:.9f} exceeds "
                        f"{MAX_OVERSIZED_FRAME_RATIO:.2f}"
                    ),
                    window_start=start,
                    window_end=end,
                )
            )
            continue
        candidates.append(
            Candidate(
                index=-1,
                split=sequence.split,
                sequence_id=sequence.sequence_id,
                sequence_root=sequence.root,
                sequence_frame_count=sequence.frame_count,
                source_width=sequence.width,
                source_height=sequence.height,
                object_class=sequence.object_class,
                motion_class=sequence.motion_class,
                window_start=start,
                window_end=end,
                absence_frames=absence_frames,
                cut_by_image_frames=sum(sequence.cut_by_image[start:end]),
                oversized_frames=oversized_frames,
                uncontainable_frames=uncontainable_frames,
                subject_outside_crop_frames=0,
                minimum_side_clamp_frames=0,
                maximum_side_clamp_frames=0,
                edge_constrained_frames=0,
                longest_absence_run_frames=0,
                max_bbox_center_step_pixels=0.0,
                max_crop_center_step_pixels=0.0,
                max_crop_center_step_short_side_fraction=0.0,
                max_crop_center_step_crop_side_fraction=0.0,
                max_crop_side_step_pixels=0.0,
                max_crop_side_step_crop_side_fraction=0.0,
                max_subject_center_offset_half_side=0.0,
                crop_side_ratio=1.0,
            )
        )
    if not candidates:
        return candidates, exclusions
    trajectory = derive_crop_trajectory(
        sequence.boxes,
        sequence.absence,
        frame_width=sequence.width,
        frame_height=sequence.height,
    )
    accepted: list[Candidate] = []
    for candidate in candidates:
        metrics = _candidate_risk_metrics(sequence, candidate, trajectory)
        updated = replace(candidate, **metrics)
        if updated.subject_outside_crop_frames:
            raise AssertionError("eligible candidate loses a containable visible bbox")
        if (
            updated.max_crop_center_step_short_side_fraction
            > MAX_CROP_CENTER_STEP_SHORT_SIDE_FRACTION
            or updated.max_crop_center_step_crop_side_fraction
            > MAX_CROP_CENTER_STEP_CROP_SIDE_FRACTION
            or updated.max_crop_side_step_crop_side_fraction
            > MAX_CROP_SIDE_STEP_CROP_SIDE_FRACTION
        ):
            exclusions.append(
                Exclusion(
                    scope="window",
                    split=sequence.split,
                    sequence_id=sequence.sequence_id,
                    reason="camera-motion-above-limit",
                    detail=(
                        "observed max fractions "
                        f"center/short={updated.max_crop_center_step_short_side_fraction:.9f}, "
                        f"center/crop={updated.max_crop_center_step_crop_side_fraction:.9f}, "
                        f"side/crop={updated.max_crop_side_step_crop_side_fraction:.9f}; "
                        "limits are "
                        f"{MAX_CROP_CENTER_STEP_SHORT_SIDE_FRACTION:.3f}, "
                        f"{MAX_CROP_CENTER_STEP_CROP_SIDE_FRACTION:.3f}, "
                        f"{MAX_CROP_SIDE_STEP_CROP_SIDE_FRACTION:.3f}"
                    ),
                    window_start=candidate.window_start,
                    window_end=candidate.window_end,
                )
            )
            continue
        accepted.append(updated)
    return accepted, exclusions


def _candidate_risk_metrics(
    sequence: SequenceRecord,
    candidate: Candidate,
    trajectory: tuple[CropWindow, ...],
) -> dict[str, int | float]:
    start = candidate.window_start
    end = candidate.window_end
    windows = trajectory[start:end]
    tolerance = 1e-7
    frame_short_side = float(min(sequence.width, sequence.height))
    minimum_side = minimum_crop_side(
        frame_width=sequence.width,
        frame_height=sequence.height,
    )
    maximum_side = MAX_CROP_SIDE_FRACTION * frame_short_side
    minimum_side_clamp_frames = sum(
        math.isclose(window.side, minimum_side, rel_tol=0.0, abs_tol=tolerance)
        for window in windows
    )
    maximum_side_clamp_frames = sum(
        math.isclose(window.side, maximum_side, rel_tol=0.0, abs_tol=tolerance)
        for window in windows
    )
    edge_constrained_frames = sum(
        math.isclose(window.left, 0.0, rel_tol=0.0, abs_tol=tolerance)
        or math.isclose(window.top, 0.0, rel_tol=0.0, abs_tol=tolerance)
        or math.isclose(window.right, sequence.width, rel_tol=0.0, abs_tol=tolerance)
        or math.isclose(window.bottom, sequence.height, rel_tol=0.0, abs_tol=tolerance)
        for window in windows
    )

    longest_absence_run_frames = 0
    current_absence_run = 0
    for absent in sequence.absence[start:end]:
        current_absence_run = current_absence_run + 1 if absent else 0
        longest_absence_run_frames = max(
            longest_absence_run_frames, current_absence_run
        )

    framing = subject_framing_metrics(
        sequence.boxes[start:end],
        sequence.absence[start:end],
        windows,
        frame_width=sequence.width,
        frame_height=sequence.height,
    )
    max_bbox_center_step_pixels = 0.0
    for relative_index in range(1, len(windows)):
        source_index = start + relative_index
        if (
            sequence.absence[source_index - 1] == 0
            and sequence.absence[source_index] == 0
        ):
            previous_box = sequence.boxes[source_index - 1]
            current_box = sequence.boxes[source_index]
            max_bbox_center_step_pixels = max(
                max_bbox_center_step_pixels,
                math.hypot(
                    current_box.center_x - previous_box.center_x,
                    current_box.center_y - previous_box.center_y,
                ),
            )
    sides = [window.side for window in windows]
    return {
        "minimum_side_clamp_frames": minimum_side_clamp_frames,
        "maximum_side_clamp_frames": maximum_side_clamp_frames,
        "edge_constrained_frames": edge_constrained_frames,
        "longest_absence_run_frames": longest_absence_run_frames,
        "uncontainable_frames": framing.uncontainable_frames,
        "subject_outside_crop_frames": framing.subject_outside_crop_frames,
        "max_subject_center_offset_half_side": round(
            framing.max_subject_center_offset_half_side, 9
        ),
        "max_bbox_center_step_pixels": round(max_bbox_center_step_pixels, 9),
        "max_crop_center_step_pixels": round(framing.max_crop_center_step_pixels, 9),
        "max_crop_center_step_short_side_fraction": round(
            framing.max_crop_center_step_short_side_fraction, 9
        ),
        "max_crop_center_step_crop_side_fraction": round(
            framing.max_crop_center_step_crop_side_fraction, 9
        ),
        "max_crop_side_step_pixels": round(framing.max_crop_side_step_pixels, 9),
        "max_crop_side_step_crop_side_fraction": round(
            framing.max_crop_side_step_crop_side_fraction, 9
        ),
        "crop_side_ratio": round(max(sides) / min(sides), 9),
    }


def assign_candidate_indices(candidates: Iterable[Candidate]) -> tuple[Candidate, ...]:
    ordered = sorted(
        candidates,
        key=lambda item: (item.sequence_id, item.window_start),
    )
    return tuple(
        replace(candidate, index=index) for index, candidate in enumerate(ordered)
    )

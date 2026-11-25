"""Direct ZIP readers, deterministic candidates, and fail-closed Raw audit."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from PIL import Image

from .config import (
    ANNOTATION_ARCHIVE,
    ANNOTATION_MEMBER_ROOT,
    ATTRIBUTE_ARCHIVE,
    ATTRIBUTE_NAMES,
    CATEGORY_NAMES,
    DEFAULT_GEOMETRY,
    EXPECTED_CANDIDATE_COUNT,
    EXPECTED_SPLIT_COUNTS,
    FRAME_ARCHIVE,
    FRAME_MEMBER_ROOT,
    OCCLUSION_NAMES,
    OUT_NAMES,
    SEQUENCE_GEOMETRY_OVERRIDES,
    WINDOW_FRAMES,
    WINDOW_STRIDE,
    config_dir,
)


FRAME_RE = re.compile(
    rf"^{re.escape(FRAME_MEMBER_ROOT)}/(M\d{{4}})/img(\d{{6}})\.jpg$"
)
ATTR_RE = re.compile(r"^M_attr/(train|test)/(M\d{4})\s*_attr\.txt$")


@dataclass(frozen=True)
class RawPaths:
    root: Path

    @property
    def archives(self) -> Path:
        candidate = self.root / "archives"
        return candidate if candidate.is_dir() else self.root

    @property
    def frames(self) -> Path:
        return self.archives / FRAME_ARCHIVE

    @property
    def annotations(self) -> Path:
        return self.archives / ANNOTATION_ARCHIVE

    @property
    def attributes(self) -> Path:
        return self.archives / ATTRIBUTE_ARCHIVE

    def require(self) -> None:
        missing = [
            str(path)
            for path in (self.frames, self.annotations, self.attributes)
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(f"missing Raw archive(s): {missing}")


@dataclass(frozen=True)
class SequenceAttributes:
    split: str
    values: tuple[int, ...]

    @property
    def enabled(self) -> list[str]:
        return [name for name, value in zip(ATTRIBUTE_NAMES, self.values) if value]


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    sequence_id: str
    start_frame: int
    end_frame: int
    end_aligned: bool

    @property
    def source_sample_id(self) -> str:
        return f"{self.sequence_id}:{self.start_frame:06d}-{self.end_frame:06d}"


@dataclass(frozen=True)
class Annotation:
    frame: int
    track_id: int
    left: int
    top: int
    width: int
    height: int
    out_of_view: int
    occlusion: int
    category: int

    @property
    def center(self) -> tuple[float, float]:
        return (
            self.left - 1 + (self.width - 1) / 2,
            self.top - 1 + (self.height - 1) / 2,
        )


def load_frame_counts() -> dict[str, int]:
    value = json.loads((config_dir() / "source-frame-counts.json").read_text())
    if len(value) != 50 or sum(value.values()) != 40_735:
        raise ValueError("frozen frame census is malformed")
    return {str(key): int(count) for key, count in value.items()}


def sequence_geometry(sequence_id: str) -> tuple[int, int]:
    if not re.fullmatch(r"M\d{4}", sequence_id):
        raise ValueError(f"unknown sequence geometry: {sequence_id}")
    return SEQUENCE_GEOMETRY_OVERRIDES.get(sequence_id, DEFAULT_GEOMETRY)


def eligible_window_starts(
    *,
    sequence_id: str,
    frame_count: int,
    annotation_bounds: tuple[int, int],
) -> list[int]:
    """Return windows bounded by official annotation coverage, never image tails."""
    annotation_start, annotation_end = annotation_bounds
    if annotation_start != 1:
        raise ValueError(
            f"official annotation coverage does not begin at frame 1: {sequence_id}"
        )
    if annotation_end > frame_count:
        raise ValueError(f"annotation coverage exceeds source frames: {sequence_id}")
    if annotation_end < WINDOW_FRAMES:
        raise ValueError(f"annotated sequence shorter than one window: {sequence_id}")
    last_start = annotation_end - WINDOW_FRAMES + 1
    starts = list(range(1, last_start + 1, WINDOW_STRIDE))
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def load_attributes(path: Path) -> dict[str, SequenceAttributes]:
    result: dict[str, SequenceAttributes] = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            match = ATTR_RE.fullmatch(name)
            if not match:
                continue
            split, sequence_id = match.groups()
            raw = archive.read(name).decode("utf-8-sig").strip()
            values = tuple(int(item.strip()) for item in raw.split(","))
            if len(values) != len(ATTRIBUTE_NAMES) or set(values) - {0, 1}:
                raise ValueError(f"invalid attribute vector: {name}")
            if sequence_id in result:
                raise ValueError(f"duplicate attributes: {sequence_id}")
            result[sequence_id] = SequenceAttributes(split, values)
    if len(result) != 50:
        raise ValueError(f"expected 50 attribute records, found {len(result)}")
    return result


def enumerate_candidates(
    frame_counts: dict[str, int],
    attributes: dict[str, SequenceAttributes],
    annotation_frame_bounds: dict[str, tuple[int, int]],
) -> list[Candidate]:
    if not set(frame_counts) == set(attributes) == set(annotation_frame_bounds):
        raise ValueError("frame, attribute, and annotation sequence sets differ")
    ordered = sorted(
        frame_counts,
        key=lambda sequence_id: (
            0 if attributes[sequence_id].split == "train" else 1,
            sequence_id,
        ),
    )
    candidates: list[Candidate] = []
    for sequence_id in ordered:
        frame_count = frame_counts[sequence_id]
        starts = eligible_window_starts(
            sequence_id=sequence_id,
            frame_count=frame_count,
            annotation_bounds=annotation_frame_bounds[sequence_id],
        )
        last_start = starts[-1]
        for start in starts:
            candidates.append(
                Candidate(
                    index=len(candidates),
                    split=attributes[sequence_id].split,
                    sequence_id=sequence_id,
                    start_frame=start,
                    end_frame=start + WINDOW_FRAMES - 1,
                    end_aligned=start == last_start,
                )
            )
    if len(candidates) != EXPECTED_CANDIDATE_COUNT:
        raise ValueError(
            f"expected {EXPECTED_CANDIDATE_COUNT} candidates, found {len(candidates)}"
        )
    split_counts = Counter(item.split for item in candidates)
    if dict(split_counts) != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"frozen split candidate counts changed: {dict(split_counts)}")
    return candidates


def _parse_annotation_rows(text: str, sequence_id: str) -> list[Annotation]:
    rows: list[Annotation] = []
    for line_number, values in enumerate(csv.reader(io.StringIO(text)), start=1):
        if not values:
            continue
        if len(values) != 9:
            raise ValueError(
                f"{sequence_id} annotation line {line_number}: expected 9 fields"
            )
        try:
            row = Annotation(*(int(value.strip()) for value in values))
        except ValueError as error:
            raise ValueError(
                f"{sequence_id} annotation line {line_number}: non-integer field"
            ) from error
        rows.append(row)
    return rows


def load_annotations(path: Path, sequence_id: str) -> list[Annotation]:
    member = f"{ANNOTATION_MEMBER_ROOT}/{sequence_id}_gt_whole.txt"
    with zipfile.ZipFile(path) as archive:
        try:
            text = archive.read(member).decode("utf-8-sig")
        except KeyError as error:
            raise FileNotFoundError(f"missing annotation member: {member}") from error
    return _parse_annotation_rows(text, sequence_id)


def load_annotation_frame_bounds(
    path: Path,
    sequence_ids: Iterable[str],
) -> dict[str, tuple[int, int]]:
    """Return the inclusive official GT coverage for every source sequence."""
    result: dict[str, tuple[int, int]] = {}
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        for sequence_id in sorted(sequence_ids):
            member = f"{ANNOTATION_MEMBER_ROOT}/{sequence_id}_gt_whole.txt"
            if member not in names:
                raise FileNotFoundError(f"missing annotation member: {member}")
            rows = _parse_annotation_rows(
                archive.read(member).decode("utf-8-sig"), sequence_id
            )
            if not rows:
                raise ValueError(f"empty official annotation sequence: {sequence_id}")
            frames = [row.frame for row in rows]
            result[sequence_id] = (min(frames), max(frames))
    return result


def window_annotations(rows: list[Annotation], candidate: Candidate) -> list[Annotation]:
    return [
        row
        for row in rows
        if candidate.start_frame <= row.frame <= candidate.end_frame
    ]


def annotation_stats(rows: list[Annotation]) -> dict[str, object]:
    categories = Counter(CATEGORY_NAMES[row.category] for row in rows)
    out = Counter(OUT_NAMES[row.out_of_view] for row in rows)
    occlusion = Counter(OCCLUSION_NAMES[row.occlusion] for row in rows)
    return {
        "row_count": len(rows),
        "track_count": len({row.track_id for row in rows}),
        "category_rows": {name: categories[name] for name in CATEGORY_NAMES.values()},
        "out_of_view_rows": {name: out[name] for name in OUT_NAMES.values()},
        "occlusion_rows": {
            name: occlusion[name] for name in OCCLUSION_NAMES.values()
        },
    }


class FrameArchive:
    def __init__(self, path: Path):
        self.path = path
        self.archive: zipfile.ZipFile | None = None

    def __enter__(self) -> "FrameArchive":
        self.archive = zipfile.ZipFile(self.path)
        return self

    def __exit__(self, *_: object) -> None:
        assert self.archive is not None
        self.archive.close()
        self.archive = None

    def read(self, sequence_id: str, frame: int) -> bytes:
        if self.archive is None:
            raise RuntimeError("FrameArchive must be used as a context manager")
        member = f"{FRAME_MEMBER_ROOT}/{sequence_id}/img{frame:06d}.jpg"
        try:
            return self.archive.read(member)
        except KeyError as error:
            raise FileNotFoundError(f"missing frame member: {member}") from error

    def iter_candidate(self, candidate: Candidate) -> Iterator[tuple[int, bytes]]:
        for frame in range(candidate.start_frame, candidate.end_frame + 1):
            yield frame, self.read(candidate.sequence_id, frame)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_annotation(
    row: Annotation,
    sequence_id: str,
    frame_count: int,
    geometry: tuple[int, int],
) -> None:
    width, height = geometry
    if not 1 <= row.frame <= frame_count:
        raise ValueError(f"annotation frame outside source: {sequence_id}/{row.frame}")
    if row.track_id <= 0:
        raise ValueError(f"non-positive track ID: {sequence_id}/{row.track_id}")
    if row.width <= 0 or row.height <= 0:
        raise ValueError(f"non-positive box: {sequence_id}/{row.frame}/{row.track_id}")
    if row.left > width or row.top > height:
        raise ValueError(f"box begins outside image: {sequence_id}/{row.frame}/{row.track_id}")
    if row.left + row.width <= 1 or row.top + row.height <= 1:
        raise ValueError(f"box misses image: {sequence_id}/{row.frame}/{row.track_id}")
    if row.category not in CATEGORY_NAMES:
        raise ValueError(f"invalid category: {sequence_id}/{row.category}")
    if row.out_of_view not in OUT_NAMES:
        raise ValueError(f"invalid out-of-view code: {sequence_id}/{row.out_of_view}")
    if row.occlusion not in OCCLUSION_NAMES:
        raise ValueError(f"invalid occlusion code: {sequence_id}/{row.occlusion}")


def audit_raw(raw: RawPaths, *, deep: bool = False) -> dict[str, object]:
    """Audit exact source identities; deep mode decodes and hashes every member."""
    raw.require()
    frame_counts = load_frame_counts()
    attributes = load_attributes(raw.attributes)
    annotation_frame_bounds = load_annotation_frame_bounds(
        raw.annotations, frame_counts
    )
    candidates = enumerate_candidates(
        frame_counts, attributes, annotation_frame_bounds
    )

    observed_frames: dict[str, list[int]] = defaultdict(list)
    geometry_frames: Counter[tuple[int, int]] = Counter()
    with zipfile.ZipFile(raw.frames) as archive:
        for name in archive.namelist():
            match = FRAME_RE.fullmatch(name)
            if match:
                observed_frames[match.group(1)].append(int(match.group(2)))
                if deep:
                    data = archive.read(name)
                    try:
                        with Image.open(io.BytesIO(data)) as image:
                            image.load()
                            expected_geometry = sequence_geometry(match.group(1))
                            if image.size != expected_geometry:
                                raise ValueError(
                                    "frame geometry mismatch: "
                                    f"{name}: {image.size}, expected {expected_geometry}"
                                )
                            geometry_frames[image.size] += 1
                    except Exception as error:
                        raise ValueError(f"invalid JPEG frame: {name}") from error
    if set(observed_frames) != set(frame_counts):
        raise ValueError("frame archive sequence set differs from frozen census")
    for sequence_id, count in frame_counts.items():
        if sorted(observed_frames[sequence_id]) != list(range(1, count + 1)):
            raise ValueError(f"frame numbering/count mismatch: {sequence_id}")
    expected_geometry_frames: Counter[tuple[int, int]] = Counter()
    for sequence_id, count in frame_counts.items():
        expected_geometry_frames[sequence_geometry(sequence_id)] += count
    if deep and geometry_frames != expected_geometry_frames:
        raise ValueError(f"frame geometry census differs: {dict(geometry_frames)}")

    totals = Counter()
    track_total = 0
    class_changing_tracks: list[list[object]] = []
    annotated_frames: dict[str, set[int]] = {}
    with zipfile.ZipFile(raw.annotations) as archive:
        names = set(archive.namelist())
        expected_whole = {
            f"{ANNOTATION_MEMBER_ROOT}/{sequence_id}_gt_whole.txt"
            for sequence_id in frame_counts
        }
        expected_gt = {
            f"{ANNOTATION_MEMBER_ROOT}/{sequence_id}_gt.txt"
            for sequence_id in frame_counts
        }
        expected_ignore = {
            f"{ANNOTATION_MEMBER_ROOT}/{sequence_id}_gt_ignore.txt"
            for sequence_id in frame_counts
        }
        for label, expected in (
            ("whole", expected_whole),
            ("gt", expected_gt),
            ("ignore", expected_ignore),
        ):
            missing = sorted(expected - names)
            if missing:
                raise ValueError(f"missing {label} annotation members: {missing}")
        for sequence_id in sorted(frame_counts):
            member = f"{ANNOTATION_MEMBER_ROOT}/{sequence_id}_gt_whole.txt"
            rows = _parse_annotation_rows(
                archive.read(member).decode("utf-8-sig"), sequence_id
            )
            observed_bounds = (
                min(row.frame for row in rows),
                max(row.frame for row in rows),
            )
            if observed_bounds != annotation_frame_bounds[sequence_id]:
                raise ValueError(f"annotation coverage changed: {sequence_id}")
            annotated_frames[sequence_id] = {row.frame for row in rows}
            seen: set[tuple[int, int]] = set()
            track_classes: dict[int, set[int]] = {}
            for row in rows:
                _validate_annotation(
                    row,
                    sequence_id,
                    frame_counts[sequence_id],
                    sequence_geometry(sequence_id),
                )
                key = (row.frame, row.track_id)
                if key in seen:
                    raise ValueError(f"duplicate annotation: {sequence_id}/{key}")
                seen.add(key)
                track_classes.setdefault(row.track_id, set()).add(row.category)
                totals["rows"] += 1
                totals[f"category_{row.category}"] += 1
                totals[f"out_{row.out_of_view}"] += 1
                totals[f"occlusion_{row.occlusion}"] += 1
            track_total += len(track_classes)
            class_changing_tracks.extend(
                [sequence_id, track_id, sorted(categories)]
                for track_id, categories in track_classes.items()
                if len(categories) > 1
            )
        if deep and archive.testzip() is not None:
            raise ValueError("annotation archive CRC failure")
    with zipfile.ZipFile(raw.attributes) as archive:
        if deep and archive.testzip() is not None:
            raise ValueError("attribute archive CRC failure")

    expected_totals = {
        "rows": 798_795,
        "category_1": 755_688,
        "category_2": 25_086,
        "category_3": 18_021,
        "out_1": 725_059,
        "out_2": 37_089,
        "out_3": 36_647,
        "occlusion_1": 715_470,
        "occlusion_2": 9_296,
        "occlusion_3": 10_025,
        "occlusion_4": 64_004,
    }
    if dict(totals) != expected_totals:
        raise ValueError(f"annotation census differs: {dict(totals)}")
    if track_total != 2_653:
        raise ValueError(f"expected 2653 sequence-local tracks, found {track_total}")
    changing_digest = hashlib.sha256(
        json.dumps(class_changing_tracks, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if len(class_changing_tracks) != 36 or changing_digest != (
        "fcb25745f6ff7bd6ef0f24c8837c9f9a6ea6d7f9d0fd3f7742405648f4159f2e"
    ):
        raise ValueError("class-changing track census differs from frozen source facts")
    empty_candidate_indices = [
        candidate.index
        for candidate in candidates
        if not any(
            frame in annotated_frames[candidate.sequence_id]
            for frame in range(candidate.start_frame, candidate.end_frame + 1)
        )
    ]
    if empty_candidate_indices:
        raise ValueError(f"no-annotation candidate set changed: {empty_candidate_indices}")

    partial_annotation_sequences = {
        sequence_id: {
            "source_start_frame": 1,
            "source_end_frame": frame_counts[sequence_id],
            "annotation_start_frame": bounds[0],
            "annotation_end_frame": bounds[1],
            "excluded_unannotated_tail_frames": frame_counts[sequence_id] - bounds[1],
        }
        for sequence_id, bounds in sorted(annotation_frame_bounds.items())
        if bounds != (1, frame_counts[sequence_id])
    }

    report: dict[str, object] = {
        "schema": "uavdt-raw-audit/1",
        "valid": True,
        "deep": deep,
        "archives": {
            path.name: {"bytes": path.stat().st_size}
            for path in (raw.frames, raw.annotations, raw.attributes)
        },
        "sequences": len(frame_counts),
        "frames": sum(frame_counts.values()),
        "frame_geometry_counts": {
            f"{width}x{height}": count
            for (width, height), count in sorted(expected_geometry_frames.items())
        },
        "sequence_geometry_overrides": {
            sequence_id: {"width": geometry[0], "height": geometry[1]}
            for sequence_id, geometry in sorted(SEQUENCE_GEOMETRY_OVERRIDES.items())
        },
        "annotation_rows": totals["rows"],
        "sequence_local_tracks": track_total,
        "class_changing_tracks": len(class_changing_tracks),
        "class_changing_tracks_sha256": changing_digest,
        "candidate_policy": (
            "81 frames, stride 40, plus one tail aligned to the official "
            "annotation end; source frames after annotation coverage are ineligible"
        ),
        "partial_annotation_sequences": partial_annotation_sequences,
        "excluded_unannotated_tail_frames": sum(
            item["excluded_unannotated_tail_frames"]
            for item in partial_annotation_sequences.values()
        ),
        "no_annotation_candidate_indices": empty_candidate_indices,
        "candidate_count": len(candidates),
        "split_candidate_counts": dict(Counter(item.split for item in candidates)),
    }
    if deep:
        archives = report["archives"]
        assert isinstance(archives, dict)
        for path in (raw.frames, raw.annotations, raw.attributes):
            archives[path.name]["sha256"] = sha256_file(path)
    return report

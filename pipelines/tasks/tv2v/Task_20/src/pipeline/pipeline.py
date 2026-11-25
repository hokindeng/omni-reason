"""Deterministic VSCrowd JPEG frames and tracks to canonical TV2V samples."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.base import (
    SampleExistsError,
    TaskSample,
    media_info,
    resolve_clean_commit,
    sample_fingerprint,
    temporary_directory,
    validate_sample,
    write_sample,
)
from src.pipeline.config import (
    ARROW_SCALE,
    ARROW_TIP_LENGTH,
    CANONICAL_SOURCE_SPLIT,
    DATASET_DIRECTORY,
    DOT_RADIUS,
    EXPECTED_TEST_SEQUENCES,
    EXPECTED_TOTAL_SEQUENCES,
    EXPECTED_TRAIN_SEQUENCES,
    GAUSSIAN_SIGMA,
    HEATMAP_ALPHA,
    HELD_OUT_SOURCE_SPLIT,
    OUTPUT_FPS,
    OVERLAY_ALPHA,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_URI_PREFIX,
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
    TRAIL_LENGTH,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
SOURCE_SPLITS = (CANONICAL_SOURCE_SPLIT, HELD_OUT_SOURCE_SPLIT)


class SourceFormatError(ValueError):
    """Raised when a Raw VSCrowd candidate differs from the documented layout."""


@dataclass(frozen=True)
class Candidate:
    """One deterministic source-frame directory and paired annotation."""

    sequence_id: str
    split: str
    canonical_position: int | None
    video_directory: Path
    annotation_path: Path


@dataclass(frozen=True)
class AnnotationData:
    """One annotation file, paired to natural JPEG order by row index."""

    frame_ids: tuple[int, ...]
    people: tuple[tuple[tuple[int, float, float], ...], ...]


@dataclass(frozen=True)
class CandidateFacts:
    """Stable Raw facts used for audit, stratification, and metadata."""

    sequence_id: str
    split: str
    canonical_position: int | None
    frame_count: int
    source_frame_id_start: int
    source_frame_id_end: int
    min_heads: int
    max_heads: int
    zero_head_frame_count: int
    duplicate_id_frame_count: int
    identity_gap_event_count: int
    out_of_frame_point_count: int


@dataclass
class GenerationSummary:
    expected_full_candidates: int = EXPECTED_TRAIN_SEQUENCES
    selected_candidates: int = 0
    generated: int = 0
    skipped: int = 0
    failed: int = 0


_NATURAL_NUMBER = re.compile(r"(\d+)")


def _natural_key(value: str) -> tuple[object, ...]:
    return tuple(
        int(piece) if piece.isdigit() else piece.lower()
        for piece in _NATURAL_NUMBER.split(value)
    )


def _frame_paths(video_directory: Path) -> list[Path]:
    frames = sorted(
        (
            path
            for path in video_directory.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
        ),
        key=lambda path: _natural_key(path.name),
    )
    if not frames:
        raise SourceFormatError(f"{video_directory}: no JPEG frames")
    return frames


def _source_split(sequence_id: str) -> str:
    split, separator, suffix = sequence_id.partition("_")
    if not separator or not suffix or split not in SOURCE_SPLITS:
        raise SourceFormatError(
            f"{sequence_id}: expected a train_* or test_* source sequence"
        )
    return split


def parse_annotation(annotation_path: Path) -> AnnotationData:
    """Parse FrameID plus repeated seven-field VSCrowd head-track groups."""

    frame_ids: list[int] = []
    frames: list[tuple[tuple[int, float, float], ...]] = []
    for row_index, raw_line in enumerate(
        Path(annotation_path).read_text(encoding="utf-8").splitlines()
    ):
        tokens = raw_line.split()
        if not tokens:
            raise SourceFormatError(
                f"{annotation_path}: empty annotation row at zero-based index {row_index}"
            )
        try:
            source_frame_id = int(tokens[0])
        except ValueError as exc:
            raise SourceFormatError(
                f"{annotation_path}: non-integer FrameID at row {row_index}"
            ) from exc
        if frame_ids and source_frame_id != frame_ids[-1] + 1:
            raise SourceFormatError(
                f"{annotation_path}: FrameID is not contiguous at row {row_index}"
            )
        fields = tokens[1:]
        if len(fields) % 7 != 0:
            raise SourceFormatError(
                f"{annotation_path}: row {row_index} has {len(fields)} person fields, not a multiple of seven"
            )
        people: list[tuple[int, float, float]] = []
        for offset in range(0, len(fields), 7):
            group = fields[offset : offset + 7]
            try:
                people.append((int(group[0]), float(group[5]), float(group[6])))
            except ValueError as exc:
                raise SourceFormatError(
                    f"{annotation_path}: non-numeric identity or head centre at row {row_index}"
                ) from exc
        frame_ids.append(source_frame_id)
        frames.append(tuple(people))
    if not frame_ids:
        raise SourceFormatError(f"{annotation_path}: no annotation rows")
    return AnnotationData(frame_ids=tuple(frame_ids), people=tuple(frames))


def _candidate_facts(
    candidate: Candidate,
    annotation: AnnotationData,
    *,
    width: int,
    height: int,
) -> CandidateFacts:
    head_counts = [len(people) for people in annotation.people]
    duplicate_frames = 0
    gap_events = 0
    out_of_frame = 0
    last_seen: dict[int, int] = {}
    for frame_index, people in enumerate(annotation.people):
        counts = Counter(person_id for person_id, _, _ in people)
        if any(count > 1 for count in counts.values()):
            duplicate_frames += 1
        for _, centre_x, centre_y in people:
            if not (0 <= centre_x < width and 0 <= centre_y < height):
                out_of_frame += 1
        for person_id in counts:
            previous = last_seen.get(person_id)
            if previous is not None and previous != frame_index - 1:
                gap_events += 1
            last_seen[person_id] = frame_index
    return CandidateFacts(
        sequence_id=candidate.sequence_id,
        split=candidate.split,
        canonical_position=candidate.canonical_position,
        frame_count=len(annotation.frame_ids),
        source_frame_id_start=annotation.frame_ids[0],
        source_frame_id_end=annotation.frame_ids[-1],
        min_heads=min(head_counts),
        max_heads=max(head_counts),
        zero_head_frame_count=sum(count == 0 for count in head_counts),
        duplicate_id_frame_count=duplicate_frames,
        identity_gap_event_count=gap_events,
        out_of_frame_point_count=out_of_frame,
    )


def preflight_raw(
    raw_root: Path,
    *,
    expected_split_counts: Mapping[str, int] | None = None,
) -> tuple[list[Candidate], dict[str, Any]]:
    """Fail closed on the complete Raw pairing, split, row, and frame contract."""

    root = Path(raw_root)
    videos_directory = root / "videos"
    annotations_directory = root / "annotations"
    if not videos_directory.is_dir() or not annotations_directory.is_dir():
        raise FileNotFoundError(
            f"expected VSCrowd videos/ and annotations/ under raw root: {root}"
        )
    video_ids = {path.name for path in videos_directory.iterdir() if path.is_dir()}
    annotation_ids = {
        path.stem
        for path in annotations_directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".txt"
    }
    if video_ids != annotation_ids:
        raise SourceFormatError(
            "Raw video-directory and annotation-file identities are not bijective: "
            f"missing_annotations={sorted(video_ids - annotation_ids)[:10]}, "
            f"missing_videos={sorted(annotation_ids - video_ids)[:10]}"
        )
    expected = dict(
        expected_split_counts
        or {
            CANONICAL_SOURCE_SPLIT: EXPECTED_TRAIN_SEQUENCES,
            HELD_OUT_SOURCE_SPLIT: EXPECTED_TEST_SEQUENCES,
        }
    )
    ordered_ids = sorted(video_ids, key=_natural_key)
    split_counts = Counter(_source_split(sequence_id) for sequence_id in ordered_ids)
    if dict(split_counts) != expected:
        raise SourceFormatError(
            f"Raw split counts drifted: expected {expected}, found {dict(split_counts)}"
        )
    if sum(expected.values()) != len(ordered_ids):
        raise SourceFormatError(
            "Raw total count does not equal the split-count contract"
        )

    train_position = 0
    candidates: list[Candidate] = []
    facts: list[CandidateFacts] = []
    for sequence_id in ordered_ids:
        split = _source_split(sequence_id)
        canonical_position: int | None = None
        if split == CANONICAL_SOURCE_SPLIT:
            train_position += 1
            canonical_position = train_position
        candidate = Candidate(
            sequence_id=sequence_id,
            split=split,
            canonical_position=canonical_position,
            video_directory=videos_directory / sequence_id,
            annotation_path=annotations_directory / f"{sequence_id}.txt",
        )
        frames = _frame_paths(candidate.video_directory)
        annotation = parse_annotation(candidate.annotation_path)
        if len(frames) != len(annotation.frame_ids):
            raise SourceFormatError(
                f"{sequence_id}: {len(frames)} JPEGs do not match {len(annotation.frame_ids)} annotation rows"
            )
        first_frame = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
        if first_frame is None:
            raise SourceFormatError(f"{frames[0]} is not a readable color JPEG")
        height, width = first_frame.shape[:2]
        facts.append(
            _candidate_facts(candidate, annotation, width=width, height=height)
        )
        if split == CANONICAL_SOURCE_SPLIT:
            candidates.append(candidate)

    if expected_split_counts is None and (
        len(ordered_ids) != EXPECTED_TOTAL_SEQUENCES
        or len(candidates) != EXPECTED_TRAIN_SEQUENCES
    ):
        raise SourceFormatError(
            "Raw sequence totals differ from the formal source contract"
        )
    fact_payload = [asdict(fact) for fact in facts]
    inventory_digest = hashlib.sha256(
        json.dumps(
            fact_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    report = {
        "schema_version": "task20-vscrowd-raw-preflight/1",
        "source_uri": f"{RAW_URI_PREFIX}/",
        "inventory_digest": inventory_digest,
        "total_sequences": len(ordered_ids),
        "canonical_train_sequences": len(candidates),
        "held_out_test_sequences": split_counts[HELD_OUT_SOURCE_SPLIT],
        "total_frames": sum(fact.frame_count for fact in facts),
        "zero_head_frames": sum(fact.zero_head_frame_count for fact in facts),
        "duplicate_id_frames": sum(fact.duplicate_id_frame_count for fact in facts),
        "identity_gap_events": sum(fact.identity_gap_event_count for fact in facts),
        "out_of_frame_points": sum(fact.out_of_frame_point_count for fact in facts),
        "candidates": fact_payload,
    }
    return candidates, report


def candidates_from_raw(raw_root: Path) -> list[Candidate]:
    """Return the complete, preflighted, naturally ordered train candidate set."""

    candidates, _ = preflight_raw(Path(raw_root))
    return candidates


def _speed_to_color(speed: float, maximum_speed: float = 30.0) -> tuple[int, int, int]:
    ratio = min(speed / maximum_speed, 1.0)
    return (
        0,
        int(255 * min(2 * (1 - ratio), 1.0)),
        int(255 * min(2 * ratio, 1.0)),
    )


def _visible_point(
    centre_x: float, centre_y: float, *, width: int, height: int
) -> tuple[int, int] | None:
    """Apply the task's half-open in-frame rule, then clamp only rounding."""

    if not (0 <= centre_x < width and 0 <= centre_y < height):
        return None
    return (
        min(max(round(centre_x), 0), width - 1),
        min(max(round(centre_y), 0), height - 1),
    )


def _render_overlay(
    frame: np.ndarray,
    people: Iterable[tuple[int, float, float]],
    history: dict[int, list[tuple[float, float]]],
) -> np.ndarray:
    """Render same-frame density and only unambiguous adjacent-frame tracks."""

    height, width = frame.shape[:2]
    people_list = list(people)
    identity_counts = Counter(person_id for person_id, _, _ in people_list)
    visible_people = [
        (person_id, centre_x, centre_y, point)
        for person_id, centre_x, centre_y in people_list
        if (point := _visible_point(centre_x, centre_y, width=width, height=height))
        is not None
    ]
    trackable_ids = {
        person_id
        for person_id, _, _, _ in visible_people
        if identity_counts[person_id] == 1
    }
    for person_id in tuple(history):
        if person_id not in trackable_ids:
            del history[person_id]

    overlay = frame.copy()
    if visible_people:
        density = np.zeros((height, width), dtype=np.float32)
        radius = GAUSSIAN_SIGMA * 3
        for _, _, _, (pixel_x, pixel_y) in visible_people:
            x0, x1 = max(pixel_x - radius, 0), min(pixel_x + radius + 1, width)
            y0, y1 = max(pixel_y - radius, 0), min(pixel_y + radius + 1, height)
            y_grid, x_grid = np.mgrid[y0:y1, x0:x1]
            density[y0:y1, x0:x1] += np.exp(
                -((x_grid - pixel_x) ** 2 + (y_grid - pixel_y) ** 2)
                / (2 * GAUSSIAN_SIGMA**2)
            )
        if density.max() > 0:
            heatmap = cv2.applyColorMap(
                (density / density.max() * 255).astype(np.uint8), cv2.COLORMAP_JET
            )
            overlay = cv2.addWeighted(
                overlay, 1 - HEATMAP_ALPHA, heatmap, HEATMAP_ALPHA, 0
            )

    for person_id, centre_x, centre_y, point in visible_people:
        cv2.circle(overlay, point, DOT_RADIUS, (0, 255, 0), -1)
        if person_id not in trackable_ids:
            continue
        trail = history[person_id]
        trail.append((centre_x, centre_y))
        if len(trail) > TRAIL_LENGTH:
            del trail[:-TRAIL_LENGTH]
        if len(trail) < 2:
            continue
        for position in range(len(trail) - 1):
            start = _visible_point(
                trail[position][0], trail[position][1], width=width, height=height
            )
            end = _visible_point(
                trail[position + 1][0],
                trail[position + 1][1],
                width=width,
                height=height,
            )
            if start is not None and end is not None:
                cv2.line(
                    overlay,
                    start,
                    end,
                    (0, int(200 * (position + 1) / len(trail)), 0),
                    1,
                    cv2.LINE_AA,
                )
        delta_x = centre_x - trail[-2][0]
        delta_y = centre_y - trail[-2][1]
        speed = float((delta_x**2 + delta_y**2) ** 0.5)
        if speed > 0.5:
            arrow_end = (
                round(centre_x + delta_x * ARROW_SCALE),
                round(centre_y + delta_y * ARROW_SCALE),
            )
            cv2.arrowedLine(
                overlay,
                point,
                arrow_end,
                _speed_to_color(speed),
                2,
                cv2.LINE_AA,
                tipLength=ARROW_TIP_LENGTH,
            )
    return cv2.addWeighted(frame, 1 - OVERLAY_ALPHA, overlay, OVERLAY_ALPHA, 0)


def _new_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not open temporary writer: {path}")
    return writer


def _encode_h264(source: Path, destination: Path) -> None:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-map_metadata",
        "-1",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    try:
        subprocess.run(command, check=True, text=True, capture_output=True)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg with libx264 is required on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"ffmpeg failed to encode {destination.name}: {exc.stderr.strip()}"
        ) from exc


def _file_inventory_sha256(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        file_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{path.name}\0{path.stat().st_size}\0{file_digest}\n".encode())
    return digest.hexdigest()


def _render_candidate(
    candidate: Candidate, input_destination: Path, target_destination: Path
) -> tuple[CandidateFacts, str, str]:
    frame_paths = _frame_paths(candidate.video_directory)
    annotation = parse_annotation(candidate.annotation_path)
    if len(annotation.frame_ids) != len(frame_paths):
        raise SourceFormatError(
            f"{candidate.sequence_id}: {len(annotation.frame_ids)} annotation rows do not match {len(frame_paths)} JPEG frames"
        )
    first_frame = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first_frame is None:
        raise SourceFormatError(f"{frame_paths[0]} is not readable as a color JPEG")
    height, width = first_frame.shape[:2]
    raw_input = input_destination.with_suffix(".mp4v.mp4")
    raw_target = target_destination.with_suffix(".mp4v.mp4")
    input_writer = _new_writer(raw_input, OUTPUT_FPS, width, height)
    target_writer = _new_writer(raw_target, OUTPUT_FPS, width, height)
    history: dict[int, list[tuple[float, float]]] = defaultdict(list)
    try:
        for frame_index, frame_path in enumerate(frame_paths):
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (height, width):
                raise SourceFormatError(
                    f"{candidate.sequence_id}: unreadable or mismatched JPEG frame {frame_path.name}"
                )
            input_writer.write(frame)
            target_writer.write(
                _render_overlay(frame, annotation.people[frame_index], history)
            )
    finally:
        input_writer.release()
        target_writer.release()
    _encode_h264(raw_input, input_destination)
    _encode_h264(raw_target, target_destination)
    facts = _candidate_facts(candidate, annotation, width=width, height=height)
    return (
        facts,
        _file_inventory_sha256(frame_paths),
        hashlib.sha256(candidate.annotation_path.read_bytes()).hexdigest(),
    )


def _sample_id(candidate: Candidate) -> str:
    if candidate.canonical_position is None:
        raise SourceFormatError(
            "held-out test candidates cannot receive canonical sample IDs"
        )
    return f"{DATASET_DIRECTORY}_{candidate.canonical_position:09d}"


def _media_metadata(measured: Mapping[str, Any], file_name: str) -> dict[str, Any]:
    return {
        "file": file_name,
        "width": measured["width"],
        "height": measured["height"],
        "fps": measured["fps"],
        "num_frames": measured["num_frames"],
    }


def _sample_metadata(
    candidate: Candidate,
    sample_id: str,
    facts: CandidateFacts,
    source_frame_inventory_sha256: str,
    annotation_sha256: str,
    input_media: Mapping[str, Any],
    target_media: Mapping[str, Any],
    pipeline_commit: str,
) -> dict[str, Any]:
    optional = {
        "source_frame_index_range": [0, facts.frame_count - 1],
        "source_frame_id_range": [
            facts.source_frame_id_start,
            facts.source_frame_id_end,
        ],
        "source_frame_count": facts.frame_count,
        "source_frame_inventory_sha256": source_frame_inventory_sha256,
        "annotation_sha256": annotation_sha256,
        "head_count_range": [facts.min_heads, facts.max_heads],
        "zero_head_frame_count": facts.zero_head_frame_count,
        "duplicate_id_frame_count": facts.duplicate_id_frame_count,
        "identity_gap_event_count": facts.identity_gap_event_count,
        "out_of_frame_point_count": facts.out_of_frame_point_count,
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": candidate.split,
            "sample_id": candidate.sequence_id,
            "uri": f"{RAW_URI_PREFIX}/videos/{candidate.sequence_id}/",
        },
        "media": {
            "input": _media_metadata(input_media, "input_video.mp4"),
            "target": _media_metadata(target_media, "target_video.mp4"),
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": optional,
        "identity": {},
    }
    metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
    return metadata


def validate_task_relationship(
    sample_directory: Path, *, expected_commit: str | None = None
) -> None:
    """Enforce the same-timing, same-geometry observed-overlay relationship."""

    measured = validate_sample(sample_directory, expected_commit=expected_commit)
    input_media, target_media = measured["input"], measured["target"]
    for field in ("width", "height", "num_frames"):
        if input_media[field] != target_media[field]:
            raise SourceFormatError(
                f"{sample_directory}: input and target {field} must match"
            )
    if (
        abs(float(input_media["fps"]) - OUTPUT_FPS) > 0.01
        or abs(float(target_media["fps"]) - OUTPUT_FPS) > 0.01
    ):
        raise SourceFormatError(
            f"{sample_directory}: input and target must be {OUTPUT_FPS} fps"
        )
    if (Path(sample_directory) / "prompt.txt").read_text(
        encoding="utf-8"
    ) != PROMPT + "\n":
        raise SourceFormatError(
            f"{sample_directory}: prompt bytes differ from the task prompt"
        )
    metadata = json.loads(
        (Path(sample_directory) / "metadata.json").read_text(encoding="utf-8")
    )
    if metadata["source"]["split"] != CANONICAL_SOURCE_SPLIT:
        raise SourceFormatError(
            f"{sample_directory}: held-out source split is not canonical"
        )
    optional = metadata["optional"]
    if optional["source_frame_count"] != input_media["num_frames"]:
        raise SourceFormatError(
            f"{sample_directory}: source frame count does not match decoded media"
        )
    if optional["source_frame_index_range"] != [0, input_media["num_frames"] - 1]:
        raise SourceFormatError(
            f"{sample_directory}: source frame index range does not match decoded media"
        )


def _select_candidates(
    candidates: Sequence[Candidate],
    *,
    num_samples: int | None,
    sequence_ids: Sequence[str] | None,
) -> list[Candidate]:
    if num_samples is not None and sequence_ids:
        raise ValueError(
            "--num-samples and explicit sequence IDs are mutually exclusive"
        )
    if num_samples is not None:
        if num_samples <= 0:
            raise ValueError("--num-samples must be a positive integer")
        return list(candidates[:num_samples])
    if sequence_ids:
        requested = list(sequence_ids)
        if len(requested) != len(set(requested)):
            raise ValueError("explicit sequence IDs must be unique")
        known = {candidate.sequence_id for candidate in candidates}
        unknown = sorted(set(requested) - known, key=_natural_key)
        if unknown:
            raise ValueError(
                f"explicit sequence IDs are absent or held out: {', '.join(unknown)}"
            )
        requested_set = set(requested)
        return [
            candidate
            for candidate in candidates
            if candidate.sequence_id in requested_set
        ]
    return list(candidates)


def generate(
    raw_root: Path,
    output_root: Path,
    *,
    num_samples: int | None = None,
    sequence_ids: Sequence[str] | None = None,
    fail_fast: bool = False,
    expected_split_counts: Mapping[str, int] | None = None,
) -> GenerationSummary:
    """Generate deterministic train candidates and resume without overwriting."""

    pipeline_commit = resolve_clean_commit(REPOSITORY_ROOT)
    candidates, _ = preflight_raw(
        Path(raw_root), expected_split_counts=expected_split_counts
    )
    selected = _select_candidates(
        candidates, num_samples=num_samples, sequence_ids=sequence_ids
    )
    dataset_root = Path(output_root) / DATASET_DIRECTORY
    summary = GenerationSummary(
        expected_full_candidates=len(candidates), selected_candidates=len(selected)
    )
    for candidate in selected:
        sample_id = _sample_id(candidate)
        output_directory = dataset_root / sample_id
        if output_directory.exists():
            try:
                validate_task_relationship(
                    output_directory, expected_commit=pipeline_commit
                )
            except Exception as exc:
                raise SampleExistsError(
                    f"existing sample is invalid or from another commit; refusing replacement: {output_directory} ({exc})"
                ) from exc
            summary.skipped += 1
            continue
        try:
            with temporary_directory("task20-vscrowd-") as temporary_root_string:
                temporary_root = Path(temporary_root_string)
                input_path = temporary_root / "input.mp4"
                target_path = temporary_root / "target.mp4"
                facts, frame_inventory_digest, annotation_digest = _render_candidate(
                    candidate, input_path, target_path
                )
                metadata = _sample_metadata(
                    candidate,
                    sample_id,
                    facts,
                    frame_inventory_digest,
                    annotation_digest,
                    media_info(input_path),
                    media_info(target_path),
                    pipeline_commit,
                )
                write_sample(
                    TaskSample(
                        prompt=PROMPT,
                        input_video=input_path,
                        target_video=target_path,
                        metadata=metadata,
                    ),
                    output_directory,
                )
            validate_task_relationship(
                output_directory, expected_commit=pipeline_commit
            )
            summary.generated += 1
        except Exception:
            summary.failed += 1
            if fail_fast:
                raise
    return summary

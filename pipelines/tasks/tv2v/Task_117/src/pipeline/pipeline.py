"""Workflow 2.0.0 Gate B implementation for Task 117."""
from __future__ import annotations

import csv
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List

from core import TaskSample, compute_sample_fingerprint, validate_sample, video_metadata, write_sample

from .config import (
    CAMERA, DEFAULT_PROMPT, FPS, OUTPUT_SIZE, PIPELINE_VERSION, RAW_S3_URI,
    SOURCE_DATASET,
    STRIDE, TARGET_FOCAL_LENGTH, TASK_ID, TASK_NAME, WINDOW_SIZE,
)
from .rectify import rectified_pairs, write_video_pair
from .sources import SequenceSource, discover_sequences

PRIVACY_COLUMNS = (
    "sequence", "camera", "start_index", "first_frame", "last_frame", "reviewer",
    "review_date", "disposition", "reason",
)
REASON_CODES = {"", "FACE", "PLATE", "PERSON_ID", "SCREEN_OR_DOCUMENT", "OTHER_IDENTIFIER"}


@dataclass(frozen=True)
class Candidate:
    sequence: SequenceSource
    start: int
    frame_names: tuple[str, ...]

    @property
    def key(self) -> tuple[str, str, int, str, str]:
        return (self.sequence.name, CAMERA, self.start, self.frame_names[0], self.frame_names[-1])


@dataclass
class PipelineConfig:
    dataset_root: Path
    privacy_log: Path
    output_root: Path
    num_samples: int | None = None
    candidate_indices: tuple[int, ...] | None = None
    sequence_filter: str | None = None

    def validate(self) -> None:
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.candidate_indices is not None:
            raise ValueError("num_samples and candidate_indices are mutually exclusive")
        if self.candidate_indices is not None and (
            not self.candidate_indices
            or len(set(self.candidate_indices)) != len(self.candidate_indices)
            or any(index <= 0 for index in self.candidate_indices)
        ):
            raise ValueError("candidate_indices must be positive and unique")


def build_candidates(sequences: list[SequenceSource]) -> list[Candidate]:
    candidates = []
    for sequence in sequences:
        for start in range(0, len(sequence.frame_names) - WINDOW_SIZE + 1, STRIDE):
            frames = tuple(sequence.frame_names[start : start + WINDOW_SIZE])
            candidates.append(Candidate(sequence, start, frames))
    return candidates


def load_privacy_log(path: Path, candidates: list[Candidate]) -> dict[tuple[str, str, int, str, str], dict[str, str]]:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != PRIVACY_COLUMNS:
            raise ValueError(f"privacy log columns must be {PRIVACY_COLUMNS}")
        records = {}
        for row in reader:
            key = (row["sequence"], row["camera"], int(row["start_index"]), row["first_frame"], row["last_frame"])
            if key in records:
                raise ValueError(f"duplicate privacy record: {key}")
            if row["disposition"] not in {"approved", "excluded"}:
                raise ValueError(f"invalid privacy disposition: {key}")
            if not row["reviewer"].strip() or not row["review_date"].strip():
                raise ValueError(f"privacy reviewer/date required: {key}")
            if row["reason"] not in REASON_CODES:
                raise ValueError(f"invalid privacy reason: {key}")
            if row["disposition"] == "excluded" and not row["reason"]:
                raise ValueError(f"excluded privacy row needs reason: {key}")
            if row["disposition"] == "approved" and row["reason"]:
                raise ValueError(f"approved privacy row cannot have exclusion reason: {key}")
            records[key] = row
    expected = {candidate.key for candidate in candidates}
    if set(records) != expected:
        missing, extra = expected - records.keys(), records.keys() - expected
        raise ValueError(f"privacy log does not reconcile candidates: missing={len(missing)} extra={len(extra)}")
    return records


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        config.validate()

    def run(self) -> List[Path]:
        sequences = discover_sequences(self.config.dataset_root, camera=CAMERA)
        all_candidates = build_candidates(sequences)
        if len(all_candidates) != 120:
            raise ValueError(f"approved Raw scope must yield exactly 120 candidates, got {len(all_candidates)}")
        privacy = load_privacy_log(self.config.privacy_log, all_candidates)
        approved = [candidate for candidate in all_candidates if privacy[candidate.key]["disposition"] == "approved"]
        indexed = list(enumerate(approved, start=1))
        if self.config.candidate_indices is not None:
            requested = set(self.config.candidate_indices)
            available = {index for index, _ in indexed}
            if not requested <= available:
                raise ValueError(f"candidate indices outside approved range: {sorted(requested - available)}")
            indexed = [item for item in indexed if item[0] in requested]
        if self.config.sequence_filter:
            indexed = [item for item in indexed if item[1].sequence.name == self.config.sequence_filter]
        if self.config.num_samples is not None:
            indexed = indexed[: self.config.num_samples]
        output_root = Path(self.config.output_root).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        outputs: List[Path] = []
        try:
            for sample_index, candidate in indexed:
                sample_id = f"{TASK_ID}_{TASK_NAME}_{sample_index:09d}"
                sample_dir = output_root / sample_id
                if sample_dir.exists():
                    validate_sample(sample_dir)
                    outputs.append(sample_dir)
                    print(f"skipped valid {sample_id}")
                    continue
                with tempfile.TemporaryDirectory(prefix="task117-") as temporary:
                    temporary_root = Path(temporary)
                    input_video = temporary_root / "input_video.mp4"
                    target_video = temporary_root / "target_video.mp4"
                    frames = (candidate.sequence.read_frame(name) for name in candidate.frame_names)
                    pairs = rectified_pairs(frames, candidate.sequence.calibration, OUTPUT_SIZE, TARGET_FOCAL_LENGTH)
                    frame_count = write_video_pair(pairs, input_video, target_video, FPS, OUTPUT_SIZE)
                    input_media = video_metadata(input_video)
                    target_media = video_metadata(target_video)
                    if input_media != target_media or frame_count != WINDOW_SIZE:
                        raise ValueError("decoded media violates approved one-to-one relationship")
                    source_id = f"{candidate.sequence.name}/{CAMERA}/{candidate.start:06d}"
                    metadata = {
                        "schema_version": "1.1",
                        "sample_id": sample_id,
                        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                        "source": {
                            "dataset": SOURCE_DATASET,
                            "split": candidate.sequence.name,
                            "sample_id": source_id,
                            "uri": (
                                f"{RAW_S3_URI}{candidate.sequence.raw_archive_key}"
                                f"#{CAMERA}/{candidate.frame_names[0]}-"
                                f"{candidate.frame_names[-1]}"
                            ),
                        },
                        "media": {
                            "input": {"file": "input_video.mp4", **input_media},
                            "target": {"file": "target_video.mp4", **target_media},
                        },
                        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION},
                        "optional": {
                            "window": {
                                "camera": CAMERA,
                                "start_frame": candidate.start,
                                "first_frame_id": candidate.frame_names[0],
                                "last_frame_id": candidate.frame_names[-1],
                                "num_frames": WINDOW_SIZE,
                                "stride": STRIDE,
                            },
                            "transform": {
                                "operation": "fisheye_to_rectilinear_rectification",
                                "intensity_conversion": "uint16_value_right_shift_8",
                                "output_canvas": list(OUTPUT_SIZE),
                            },
                            "calibration": {
                                "source_camera_model": "pinhole_with_equidistant_distortion",
                                "source_intrinsics": candidate.sequence.calibration.intrinsics,
                                "source_distortion_coeffs": candidate.sequence.calibration.distortion_coeffs,
                                "target_camera_model": "rectilinear_pinhole",
                                "target_focal_length_px": TARGET_FOCAL_LENGTH,
                            },
                            "privacy": {
                                "disposition": "approved",
                                "reconciliation": "eval/2026-07-22_privacy_reconciliation.csv",
                            },
                        },
                        "identity": {"sample_fingerprint": ""},
                    }
                    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
                    written = write_sample(
                        TaskSample(sample_id, input_video, target_video, DEFAULT_PROMPT, metadata), output_root
                    )
                validate_sample(written)
                outputs.append(written)
                print(f"generated {sample_id} from {source_id}")
        finally:
            for sequence in sequences:
                sequence.close()
        return outputs

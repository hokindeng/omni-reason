"""Deterministic MARS recording inventory and non-overlapping window census."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from .annotations import annotation_frame_count, choose_annotation
from .config import (
    ARCHIVE_BYTES,
    ARCHIVE_MD5,
    DEFAULT_CONFIG,
    GROSS_ALIGNMENT_EXCLUSIONS,
    SOURCE_DOI,
    SOURCE_LICENSE,
    SOURCE_RECORD,
    SPLIT_ORDER,
    PipelineConfig,
)
from .seq import probe_seq

POSE_VERSION = re.compile(r"_pose_top_v(\d+_\d+)\.json$")


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    recording_id: str
    recording_key: str
    start_frame: int
    stop_frame: int
    seq_relative_path: str
    pose_relative_path: str
    annotation_relative_path: str
    pose_version: str
    source_seq_frames: int
    source_annotation_frames: int
    source_header_fps: float

    def sample_id(self, config: PipelineConfig = DEFAULT_CONFIG) -> str:
        return f"{config.sample_prefix}_{self.index:09d}"

    def source_sample_id(self) -> str:
        return f"{self.recording_key}:{self.start_frame:09d}-{self.stop_frame:09d}"


def _one(directory: Path, suffix: str) -> Path:
    matches = sorted(
        path for path in directory.iterdir() if path.name.lower().endswith(suffix)
    )
    if len(matches) != 1:
        raise ValueError(f"{directory} must contain exactly one {suffix} file")
    return matches[0]


def discover_recordings(
    raw_root: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
    enforce_counts: bool = True,
) -> tuple[list[Candidate], dict[str, Any]]:
    config.validate(frozen_geometry=enforce_counts)
    root = Path(raw_root)
    candidates: list[Candidate] = []
    recordings: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {}
    source_frames = 0
    for split in SPLIT_ORDER:
        split_root = root / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"missing extracted MARS split: {split_root}")
        directories = sorted(path for path in split_root.iterdir() if path.is_dir())
        split_counts[split] = len(directories)
        for directory in directories:
            recording_key = f"{split}/{directory.name}"
            seq_path = _one(directory, ".seq")
            pose_path = _one(directory, ".json")
            annotation_path = choose_annotation(directory)
            header = probe_seq(seq_path)
            annotation_frames = annotation_frame_count(annotation_path)
            source_frames += header.allocated_frames
            match = POSE_VERSION.search(pose_path.name)
            if match is None:
                raise ValueError(f"pose filename has no MARS version: {pose_path.name}")
            frame_delta = annotation_frames - header.allocated_frames
            exclusion_reason = None
            if recording_key in GROSS_ALIGNMENT_EXCLUSIONS:
                exclusion_reason = (
                    "publisher annotation timeline is not aligned to bundled SEQ"
                )
            elif abs(frame_delta) > 6:
                raise ValueError(
                    "unreviewed annotation/SEQ mismatch for "
                    f"{recording_key}: {frame_delta}"
                )
            aligned_frames = min(header.allocated_frames, annotation_frames)
            row = {
                "split": split,
                "recording_id": directory.name,
                "recording_key": recording_key,
                "seq_relative_path": seq_path.relative_to(root).as_posix(),
                "pose_relative_path": pose_path.relative_to(root).as_posix(),
                "annotation_relative_path": annotation_path.relative_to(
                    root
                ).as_posix(),
                "pose_version": match.group(1),
                "seq_frames": header.allocated_frames,
                "annotation_frames": annotation_frames,
                "frame_delta": frame_delta,
                "width": header.width,
                "height": header.height,
                "header_fps": header.frame_rate,
                "timestamp_bytes": header.timestamp_bytes,
                "excluded": exclusion_reason is not None,
                "exclusion_reason": exclusion_reason,
            }
            recordings.append(row)
            if exclusion_reason is not None:
                continue
            if (header.width, header.height) != (config.width, config.height):
                raise ValueError(f"unexpected MARS geometry for {recording_key}")
            for start in range(
                0, aligned_frames - config.window_frames + 1, config.stride_frames
            ):
                candidates.append(
                    Candidate(
                        index=len(candidates),
                        split=split,
                        recording_id=directory.name,
                        recording_key=recording_key,
                        start_frame=start,
                        stop_frame=start + config.window_frames,
                        seq_relative_path=row["seq_relative_path"],
                        pose_relative_path=row["pose_relative_path"],
                        annotation_relative_path=row["annotation_relative_path"],
                        pose_version=match.group(1),
                        source_seq_frames=header.allocated_frames,
                        source_annotation_frames=annotation_frames,
                        source_header_fps=header.frame_rate,
                    )
                )
    inventory: dict[str, Any] = {
        "schema_version": "task-380-mars-raw-inventory/1",
        "task": {"id": config.task_id, "name": config.task_name},
        "source": {
            "dataset": config.source_dataset,
            "release": config.source_release,
            "doi": SOURCE_DOI,
            "record_url": SOURCE_RECORD,
            "license": SOURCE_LICENSE,
            "archive_bytes": ARCHIVE_BYTES,
            "archive_md5": ARCHIVE_MD5,
        },
        "split_recording_counts": split_counts,
        "recording_count": len(recordings),
        "source_seq_frames": source_frames,
        "excluded_recording_count": sum(row["excluded"] for row in recordings),
        "candidate_count_before_pose_qc": len(candidates),
        "window_frames": config.window_frames,
        "stride_frames": config.stride_frames,
        "recordings": recordings,
        "candidates_sha256": canonical_sha256([asdict(item) for item in candidates]),
    }
    inventory["inventory_sha256"] = canonical_sha256(inventory)
    if enforce_counts:
        expected_splits = {"train": 63, "validation": 39, "test_1": 10, "test_2": 20}
        observed = (
            split_counts,
            len(recordings),
            source_frames,
            len(candidates),
            inventory["excluded_recording_count"],
        )
        expected = (
            expected_splits,
            config.expected_recordings,
            config.expected_source_frames,
            config.expected_candidates_before_pose_qc,
            len(GROSS_ALIGNMENT_EXCLUSIONS),
        )
        if observed != expected:
            raise ValueError(
                f"MARS census drift: observed={observed!r} expected={expected!r}"
            )
    return candidates, inventory


def load_raw_inventory(
    path: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
    enforce_counts: bool = True,
) -> tuple[list[Candidate], dict[str, Any]]:
    """Load a digest-valid census and reconstruct its canonical candidates."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = payload.get("inventory_sha256")
    digest_input = dict(payload)
    digest_input.pop("inventory_sha256", None)
    if not isinstance(digest, str) or digest != canonical_sha256(digest_input):
        raise ValueError("Raw inventory digest is invalid")
    if payload.get("schema_version") != "task-380-mars-raw-inventory/1":
        raise ValueError("Raw inventory schema is invalid")
    if payload.get("task") != {"id": config.task_id, "name": config.task_name}:
        raise ValueError("Raw inventory task identity is invalid")
    if (
        payload.get("window_frames") != config.window_frames
        or payload.get("stride_frames") != config.stride_frames
    ):
        raise ValueError("Raw inventory window contract drifted")
    rows = payload.get("recordings")
    if not isinstance(rows, list):
        raise TypeError("Raw inventory recordings must be a list")
    candidates: list[Candidate] = []
    previous_order = (-1, "")
    source_frames = 0
    split_counts = {split: 0 for split in SPLIT_ORDER}
    for row in rows:
        split = row["split"]
        if split not in SPLIT_ORDER:
            raise ValueError("Raw inventory contains an unknown split")
        order = (SPLIT_ORDER.index(split), row["recording_id"])
        if order <= previous_order:
            raise ValueError("Raw inventory recording order is not canonical")
        previous_order = order
        split_counts[split] += 1
        source_frames += row["seq_frames"]
        if row["excluded"]:
            continue
        if (row["width"], row["height"]) != (config.width, config.height):
            raise ValueError("Raw inventory geometry differs from the contract")
        aligned_frames = min(row["seq_frames"], row["annotation_frames"])
        for start in range(
            0, aligned_frames - config.window_frames + 1, config.stride_frames
        ):
            candidates.append(
                Candidate(
                    index=len(candidates),
                    split=split,
                    recording_id=row["recording_id"],
                    recording_key=row["recording_key"],
                    start_frame=start,
                    stop_frame=start + config.window_frames,
                    seq_relative_path=row["seq_relative_path"],
                    pose_relative_path=row["pose_relative_path"],
                    annotation_relative_path=row["annotation_relative_path"],
                    pose_version=row["pose_version"],
                    source_seq_frames=row["seq_frames"],
                    source_annotation_frames=row["annotation_frames"],
                    source_header_fps=row["header_fps"],
                )
            )
    if (
        split_counts != payload.get("split_recording_counts")
        or len(rows) != payload.get("recording_count")
        or source_frames != payload.get("source_seq_frames")
        or len(candidates) != payload.get("candidate_count_before_pose_qc")
        or canonical_sha256([asdict(item) for item in candidates])
        != payload.get("candidates_sha256")
    ):
        raise ValueError("Raw inventory census or candidate roster is invalid")
    if enforce_counts and (len(rows), source_frames, len(candidates)) != (
        config.expected_recordings,
        config.expected_source_frames,
        config.expected_candidates_before_pose_qc,
    ):
        raise ValueError("Raw inventory census differs from the frozen contract")
    return candidates, payload


def select_candidates(
    candidates: Iterable[Candidate], indexes: Iterable[int]
) -> list[Candidate]:
    rows = list(candidates)
    requested = list(indexes)
    if len(set(requested)) != len(requested) or any(
        index < 0 or index >= len(rows) for index in requested
    ):
        raise ValueError("candidate selection contains duplicate/out-of-range indexes")
    return [rows[index] for index in requested]


def qualify_candidates(
    candidates: Iterable[Candidate],
    raw_root: str | Path,
    *,
    raw_inventory_sha256: str,
    config: PipelineConfig = DEFAULT_CONFIG,
    enforce_minimum: bool = True,
) -> tuple[list[Candidate], dict[str, Any]]:
    """Apply the frozen pose threshold once and assign contiguous eligible IDs."""
    from .pose import load_pose, pose_window

    root = Path(raw_root)
    eligible: list[Candidate] = []
    exclusions: list[dict[str, Any]] = []
    current_recording = None
    payload: dict[str, Any] | None = None
    for candidate in candidates:
        if candidate.recording_key != current_recording:
            payload = load_pose(root / candidate.pose_relative_path)
            if len(payload["keypoints"]) != candidate.source_seq_frames:
                raise ValueError(
                    f"pose/SEQ frame mismatch for {candidate.recording_key}"
                )
            current_recording = candidate.recording_key
        assert payload is not None
        try:
            pose_window(
                payload,
                candidate.start_frame,
                candidate.stop_frame,
                config=config,
            )
        except ValueError as exc:
            if "invalid-frame threshold" not in str(exc):
                raise
            exclusions.append(
                {
                    "pre_qc_index": candidate.index,
                    "recording_key": candidate.recording_key,
                    "start_frame": candidate.start_frame,
                    "stop_frame": candidate.stop_frame,
                    "reason": str(exc),
                }
            )
            continue
        eligible.append(replace(candidate, index=len(eligible)))
    if enforce_minimum and len(eligible) < 1_000:
        raise ValueError(
            f"post-QC MARS population is too small: {len(eligible)} < 1000"
        )
    inventory: dict[str, Any] = {
        "schema_version": "task-380-candidate-inventory/1",
        "task": {"id": config.task_id, "name": config.task_name},
        "raw_inventory_sha256": raw_inventory_sha256,
        "quality_contract": {
            "minimum_keypoint_score": config.min_keypoint_score,
            "minimum_valid_points_per_mouse": config.minimum_valid_points_per_mouse,
            "maximum_invalid_frame_fraction": config.maximum_invalid_frame_fraction,
        },
        "pre_qc_candidate_count": len(eligible) + len(exclusions),
        "eligible_candidate_count": len(eligible),
        "pose_qc_exclusion_count": len(exclusions),
        "candidates": [asdict(item) for item in eligible],
        "exclusions": exclusions,
    }
    inventory["candidate_inventory_sha256"] = canonical_sha256(inventory)
    return eligible, inventory


def load_candidate_inventory(
    path: str | Path,
    *,
    expected_raw_inventory_sha256: str,
    config: PipelineConfig = DEFAULT_CONFIG,
    enforce_minimum: bool = True,
) -> tuple[list[Candidate], dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = payload.get("candidate_inventory_sha256")
    digest_input = dict(payload)
    digest_input.pop("candidate_inventory_sha256", None)
    if not isinstance(digest, str) or digest != canonical_sha256(digest_input):
        raise ValueError("candidate inventory digest is invalid")
    if payload.get("schema_version") != "task-380-candidate-inventory/1":
        raise ValueError("candidate inventory schema is invalid")
    if payload.get("task") != {"id": config.task_id, "name": config.task_name}:
        raise ValueError("candidate inventory task identity is invalid")
    if payload.get("raw_inventory_sha256") != expected_raw_inventory_sha256:
        raise ValueError("candidate inventory does not bind the current Raw census")
    expected_quality = {
        "minimum_keypoint_score": config.min_keypoint_score,
        "minimum_valid_points_per_mouse": config.minimum_valid_points_per_mouse,
        "maximum_invalid_frame_fraction": config.maximum_invalid_frame_fraction,
    }
    if payload.get("quality_contract") != expected_quality:
        raise ValueError("candidate inventory quality contract drifted")
    rows = payload.get("candidates")
    if not isinstance(rows, list):
        raise ValueError("candidate inventory candidates must be a list")
    candidates = [Candidate(**row) for row in rows]
    if [candidate.index for candidate in candidates] != list(range(len(candidates))):
        raise ValueError("eligible candidate indexes are not contiguous and zero-based")
    if payload.get("eligible_candidate_count") != len(candidates):
        raise ValueError("candidate inventory eligible count is invalid")
    if enforce_minimum and len(candidates) < 1_000:
        raise ValueError("candidate inventory does not meet the 1,000-sample floor")
    return candidates, payload

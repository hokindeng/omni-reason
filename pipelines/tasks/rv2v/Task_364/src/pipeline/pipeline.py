"""Deterministic Task_364 candidate selection and sample generation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from core.base import (
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)

from .config import (
    DATASET,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    REFERENCE_FILENAME,
    TASK_ID,
    TASK_NAME,
)
from .media import encode_rgb_frames, validate_media
from .renderer import (
    decode_frame,
    first_observation_frames,
    render_overlay,
    render_query_reference,
    track_color,
)
from .source import (
    Annotation,
    Candidate,
    FrameArchive,
    RawPaths,
    annotation_stats,
    enumerate_candidates,
    load_annotation_frame_bounds,
    load_annotations,
    load_attributes,
    load_frame_counts,
    sequence_geometry,
    window_annotations,
    sha256_file,
)


CANONICAL_ROOT_ENTRIES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference",
}
REFERENCE_FILES = {REFERENCE_FILENAME}
PAYLOAD_RELATIVE_PATHS = (
    "input_video.mp4",
    "metadata.json",
    "prompt.txt",
    f"reference/{REFERENCE_FILENAME}",
    "target_video.mp4",
)


class UAVDTTrajectoryPipeline:
    def __init__(
        self,
        *,
        raw_root: Path,
        output_root: Path,
        pipeline_commit: str,
        frame_archive_uri: str,
        annotation_archive_uri: str,
        attribute_archive_uri: str,
    ):
        self.raw = RawPaths(raw_root)
        self.output_root = output_root
        self.pipeline_commit = pipeline_commit
        self.frame_archive_uri = frame_archive_uri
        self.annotation_archive_uri = annotation_archive_uri
        self.attribute_archive_uri = attribute_archive_uri
        self.raw.require()
        self.frame_counts = load_frame_counts()
        self.attributes = load_attributes(self.raw.attributes)
        self.annotation_frame_bounds = load_annotation_frame_bounds(
            self.raw.annotations, self.frame_counts
        )
        self.candidates = enumerate_candidates(
            self.frame_counts, self.attributes, self.annotation_frame_bounds
        )
        self._annotation_cache: dict[str, list[Annotation]] = {}

    @staticmethod
    def sample_id(index: int) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{index:09d}"

    def raw_uri(self, candidate: Candidate) -> str:
        return (
            f"{self.frame_archive_uri}#UAV-benchmark-M/{candidate.sequence_id}/"
            f"img{candidate.start_frame:06d}.jpg..img{candidate.end_frame:06d}.jpg"
        )

    def source_record(self, candidate: Candidate) -> dict[str, str]:
        return {
            "dataset": DATASET,
            "split": candidate.split,
            "sample_id": candidate.source_sample_id,
            "uri": self.raw_uri(candidate),
        }

    def _rows(self, sequence_id: str) -> list[Annotation]:
        if sequence_id not in self._annotation_cache:
            self._annotation_cache[sequence_id] = load_annotations(
                self.raw.annotations, sequence_id
            )
        return self._annotation_cache[sequence_id]

    @staticmethod
    def _frame_row_map(rows: list[Annotation]) -> dict[int, dict[int, Annotation]]:
        result: dict[int, dict[int, Annotation]] = {}
        for row in rows:
            frame = result.setdefault(row.frame, {})
            if row.track_id in frame:
                raise ValueError(
                    f"duplicate frame/track annotation: {row.frame}/{row.track_id}"
                )
            frame[row.track_id] = row
        return result

    def inventory(self) -> dict[str, object]:
        split_counts = {
            split: sum(item.split == split for item in self.candidates)
            for split in ("train", "test")
        }
        return {
            "schema": "uavdt-candidate-inventory/1",
            "candidate_count": len(self.candidates),
            "split_counts": split_counts,
            "window_frames": 81,
            "stride": 40,
            "eligibility": "window_end_must_not_exceed_official_annotation_end",
            "tail_policy": (
                "append_one_window_aligned_to_official_annotation_end_if_grid_misses"
            ),
            "partial_annotation_sequences": {
                sequence_id: {
                    "source_end_frame": self.frame_counts[sequence_id],
                    "annotation_end_frame": bounds[1],
                }
                for sequence_id, bounds in sorted(self.annotation_frame_bounds.items())
                if bounds != (1, self.frame_counts[sequence_id])
            },
            "first": self.candidates[0].__dict__,
            "last": self.candidates[-1].__dict__,
        }

    def _optional(
        self,
        candidate: Candidate,
        rows: list[Annotation],
        file_sha256: dict[str, str],
    ) -> dict[str, object]:
        return {
            "window": {
                "sequence_id": candidate.sequence_id,
                "start_frame": candidate.start_frame,
                "end_frame": candidate.end_frame,
                "end_aligned": candidate.end_aligned,
                "source_end_frame": self.frame_counts[candidate.sequence_id],
                "annotation_start_frame": self.annotation_frame_bounds[
                    candidate.sequence_id
                ][0],
                "annotation_end_frame": self.annotation_frame_bounds[
                    candidate.sequence_id
                ][1],
            },
            "attributes": self.attributes[candidate.sequence_id].enabled,
            "annotations": annotation_stats(rows),
            "query": {
                "reference_file": f"reference/{REFERENCE_FILENAME}",
                "marker_policy": "one_ring_at_first_in_clip_annotation_per_track",
                "track_count": len({row.track_id for row in rows}),
                "tracks": [
                    {
                        "track_id": track_id,
                        "marker_frame": marker_frame,
                        "color_rgb": list(track_color(candidate.sequence_id, track_id)),
                    }
                    for track_id, marker_frame in sorted(
                        first_observation_frames(self._frame_row_map(rows)).items()
                    )
                ],
                "withheld_from_reference": [
                    "bounding_box_extent",
                    "post_marker_trajectory",
                ],
            },
            "annotation_uri": (
                f"{self.annotation_archive_uri}#UAV-benchmark-MOTD_v1.0/GT/"
                f"{candidate.sequence_id}_gt_whole.txt"
            ),
            "attribute_uri": (
                f"{self.attribute_archive_uri}#M_attr/{candidate.split}/"
                f"{candidate.sequence_id}_attr.txt"
            ),
            "file_sha256": file_sha256,
        }

    @staticmethod
    def _reference_asset(
        reference_path: Path,
        media: dict[str, int | float],
    ) -> dict[str, object]:
        return {
            "path": f"reference/{REFERENCE_FILENAME}",
            "mime_type": "video/mp4",
            "bytes": reference_path.stat().st_size,
            "sha256": sha256_file(reference_path),
            "properties": media,
        }

    def _metadata(
        self,
        candidate: Candidate,
        sample_id: str,
        rows: list[Annotation],
        media: dict[str, int | float],
        reference_asset: dict[str, object],
        file_sha256: dict[str, str],
    ) -> dict[str, object]:
        metadata: dict[str, object] = {
            "schema_version": "1.0",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
            "source": self.source_record(candidate),
            "media": {
                "input": {"file": "input_video.mp4", **media},
                "target": {"file": "target_video.mp4", **media},
            },
            "reference": {
                "directory": "reference",
                "assets": [reference_asset],
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.pipeline_commit,
            },
            "optional": self._optional(candidate, rows, file_sha256),
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=sample_id,
            expected_commit=self.pipeline_commit,
        )
        return metadata

    def _validate_existing(self, destination: Path, candidate: Candidate) -> None:
        if {path.name for path in destination.iterdir()} != CANONICAL_ROOT_ENTRIES:
            raise RuntimeError(f"existing sample is not canonical: {destination}")
        reference_root = destination / "reference"
        if (
            not reference_root.is_dir()
            or {path.name for path in reference_root.iterdir()} != REFERENCE_FILES
        ):
            raise RuntimeError(f"existing sample Reference is not canonical: {destination}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise RuntimeError(f"existing sample prompt collision: {destination.name}")
        width, height = sequence_geometry(candidate.sequence_id)
        input_media = validate_media(
            destination / "input_video.mp4",
            expected_width=width,
            expected_height=height,
        )
        target_media = validate_media(
            destination / "target_video.mp4",
            expected_width=width,
            expected_height=height,
        )
        reference_path = reference_root / REFERENCE_FILENAME
        reference_media = validate_media(
            reference_path,
            expected_width=width,
            expected_height=height,
        )
        if input_media != target_media or input_media != reference_media:
            raise RuntimeError(
                f"existing Input/Reference/Target media mismatch: {destination.name}"
            )
        rows = window_annotations(self._rows(candidate.sequence_id), candidate)
        if not rows:
            raise RuntimeError(
                f"eligible candidate has no official annotations: {candidate.source_sample_id}"
            )
        file_sha256 = {
            "input_video.mp4": sha256_file(destination / "input_video.mp4"),
            f"reference/{REFERENCE_FILENAME}": sha256_file(reference_path),
            "target_video.mp4": sha256_file(destination / "target_video.mp4"),
        }
        expected = self._metadata(
            candidate,
            destination.name,
            rows,
            input_media,
            self._reference_asset(reference_path, reference_media),
            file_sha256,
        )
        observed = json.loads(
            (destination / "metadata.json").read_text(encoding="utf-8")
        )
        if observed != expected:
            raise RuntimeError(f"existing sample metadata collision: {destination.name}")
        validate_sample_directory(destination, expected_commit=self.pipeline_commit)

    def generate_one(self, candidate: Candidate, archive: FrameArchive) -> Path:
        sample_id = self.sample_id(candidate.index)
        destination = self.output_root / sample_id
        if destination.exists():
            self._validate_existing(destination, candidate)
            return destination

        rows = window_annotations(self._rows(candidate.sequence_id), candidate)
        if not rows:
            raise RuntimeError(
                f"eligible candidate has no official annotations: {candidate.source_sample_id}"
            )
        frame_rows = self._frame_row_map(rows)
        first_frames = first_observation_frames(frame_rows)
        width, height = sequence_geometry(candidate.sequence_id)
        self.output_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{sample_id}-", dir=self.output_root
        ) as staging_name:
            temporary = Path(staging_name) / sample_id
            temporary.mkdir()

            def input_frames():
                for number, data in archive.iter_candidate(candidate):
                    yield decode_frame(
                        data,
                        identity=f"{candidate.sequence_id}/{number}",
                        expected_size=(width, height),
                    )

            input_path = temporary / "input_video.mp4"
            reference_root = temporary / "reference"
            reference_root.mkdir()
            reference_path = reference_root / REFERENCE_FILENAME
            target_path = temporary / "target_video.mp4"
            media = encode_rgb_frames(
                input_frames(), input_path, width=width, height=height
            )

            def reference_frames():
                for number, data in archive.iter_candidate(candidate):
                    frame = decode_frame(
                        data,
                        identity=f"{candidate.sequence_id}/{number}",
                        expected_size=(width, height),
                    )
                    yield render_query_reference(
                        frame,
                        sequence_id=candidate.sequence_id,
                        frame_number=number,
                        frame_rows=frame_rows,
                        first_frames=first_frames,
                    )

            reference_media = encode_rgb_frames(
                reference_frames(), reference_path, width=width, height=height
            )

            def target_frames():
                for number, data in archive.iter_candidate(candidate):
                    frame = decode_frame(
                        data,
                        identity=f"{candidate.sequence_id}/{number}",
                        expected_size=(width, height),
                    )
                    yield render_overlay(
                        frame,
                        sequence_id=candidate.sequence_id,
                        frame_number=number,
                        clip_start=candidate.start_frame,
                        frame_rows=frame_rows,
                    )

            target_media = encode_rgb_frames(
                target_frames(), target_path, width=width, height=height
            )
            if media != target_media or media != reference_media:
                raise RuntimeError(f"Input/Reference/Target media mismatch: {sample_id}")

            (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            file_sha256 = {
                "input_video.mp4": sha256_file(input_path),
                f"reference/{REFERENCE_FILENAME}": sha256_file(reference_path),
                "target_video.mp4": sha256_file(target_path),
            }
            metadata = self._metadata(
                candidate,
                sample_id,
                rows,
                media,
                self._reference_asset(reference_path, reference_media),
                file_sha256,
            )
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            if {path.name for path in temporary.iterdir()} != CANONICAL_ROOT_ENTRIES:
                raise RuntimeError(f"temporary sample is not canonical: {sample_id}")
            if {path.name for path in reference_root.iterdir()} != REFERENCE_FILES:
                raise RuntimeError(f"temporary Reference is not canonical: {sample_id}")
            validate_sample_directory(temporary, expected_commit=self.pipeline_commit)
            os.rename(temporary, destination)
        return destination

    def run(
        self,
        *,
        num_samples: int | None = None,
        candidate_indices: list[int] | None = None,
    ) -> dict[str, object]:
        if num_samples is not None and candidate_indices is not None:
            raise ValueError("--num-samples and --candidate-indices are mutually exclusive")
        selected = self.candidates
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("--num-samples must be positive")
            selected = selected[:num_samples]
        elif candidate_indices is not None:
            if len(candidate_indices) != len(set(candidate_indices)):
                raise ValueError("candidate indices must not contain duplicates")
            if any(index < 0 or index >= len(self.candidates) for index in candidate_indices):
                raise ValueError(
                    f"candidate index outside 0..{len(self.candidates) - 1}"
                )
            selected = [self.candidates[index] for index in candidate_indices]

        result: dict[str, object] = {
            "schema": "task364-rv2v-generation-result/1",
            "selected": len(selected),
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "sample_ids": [],
        }
        with FrameArchive(self.raw.frames) as archive:
            for candidate in selected:
                destination = self.output_root / self.sample_id(candidate.index)
                existed = destination.exists()
                try:
                    produced = self.generate_one(candidate, archive)
                except Exception:
                    result["failed"] += 1
                    raise
                result["skipped" if existed else "processed"] += 1
                result["sample_ids"].append(produced.name)
        return result

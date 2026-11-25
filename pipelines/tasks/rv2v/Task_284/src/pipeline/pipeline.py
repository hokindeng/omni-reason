"""Formal Raw-to-four-file pipeline for Task 284."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
from typing import Iterator

import h5py
import imageio.v2 as imageio
import numpy as np

from core import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_sample_directory,
)

from . import config
from .carry_forward import REUSABLE_FILES, load_manifest, sample_map
from .contracts import file_sha256, publish_sample, validate_sample, video_metadata
from .geometry import (
    eef_axis_points_base,
    overlay_eef_on_rgb,
    project_base_points,
    render_eef_frame,
)
from .source import Candidate, SourceSpec, discover_candidates, load_roster, validate_cached_object


class TaskPipeline:
    def __init__(self, values: dict | None = None):
        values = values or {}
        self.roster_path = Path(values.get("roster", config.DEFAULT_ROSTER_PATH))
        self.cache_root = Path(values.get("cache_root", config.DEFAULT_CACHE_ROOT))
        self.output_root = Path(values.get("output_root", config.DEFAULT_OUTPUT_ROOT))
        self.num_samples = values.get("num_samples")
        self.publish_uri = values.get("publish_uri")
        self.generation_run_id = values.get("generation_run_id")
        self.allow_final = bool(values.get("allow_final_after_gate_b", False))
        self.approved_merge_sha = values.get("approved_merge_sha")
        self.dry_run = bool(values.get("dry_run", False))
        self.workers = values.get("workers", 1)
        carry_forward_root = values.get("carry_forward_root")
        carry_forward_manifest = values.get("carry_forward_manifest")
        if self.num_samples is not None and (
            isinstance(self.num_samples, bool) or not isinstance(self.num_samples, int)
            or self.num_samples < 1
        ):
            raise ValueError("--num-samples must be a positive integer")
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) \
                or self.workers < 1:
            raise ValueError("--workers must be a positive integer")
        if bool(carry_forward_root) != bool(carry_forward_manifest):
            raise ValueError(
                "--carry-forward-root and --carry-forward-manifest must be supplied together"
            )
        self.carry_forward_root = (
            Path(carry_forward_root) if carry_forward_root else None
        )
        self.carry_forward_manifest = (
            load_manifest(Path(carry_forward_manifest))
            if carry_forward_manifest else None
        )
        self.carry_forward_samples = (
            sample_map(self.carry_forward_manifest)
            if self.carry_forward_manifest else {}
        )
        if self.carry_forward_root is not None:
            if not self.carry_forward_root.is_dir():
                raise ValueError("carry-forward root does not exist")
            if self.carry_forward_root.resolve() == self.output_root.resolve():
                raise ValueError("carry-forward root and output root must differ")
        self.sources = load_roster(self.roster_path)
        self._s3 = None
        self.pipeline_root = Path(__file__).resolve().parents[2]

    def _repository_root(self) -> Path:
        """Resolve Git only when a producing commit is actually required."""
        return Path(subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], cwd=self.pipeline_root,
            check=True, capture_output=True, text=True, encoding="utf-8",
        ).stdout.strip())

    @property
    def s3(self):
        if self._s3 is None:
            import boto3

            self._s3 = boto3.client("s3", region_name="us-east-2")
        return self._s3

    def _cache_object(self, source, destination: Path) -> Path:
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(prefix=f".{destination.name}.",
                                             dir=destination.parent, delete=False) as handle:
                staged = Path(handle.name)
            try:
                self.s3.download_file(source.bucket, source.key, str(staged),
                                      ExtraArgs={"VersionId": source.version_id})
                validate_cached_object(staged, source)
                staged.replace(destination)
            finally:
                staged.unlink(missing_ok=True)
        validate_cached_object(destination, source)
        return destination

    def _paths(self, source: SourceSpec) -> tuple[Path, Path]:
        root = self.cache_root / source.source_id
        return (
            self._cache_object(source.video, root / f"{source.camera_serial}.mp4"),
            self._cache_object(source.trajectory, root / "trajectory.h5"),
        )

    @staticmethod
    def _sample_id(index: int) -> str:
        return f"{config.TASK_ID}_{config.TASK_NAME}_{index:09d}"

    def _metadata(
        self,
        sample_id: str,
        candidate: Candidate,
        commit: str,
        reference_asset: dict,
        carry_forward: dict | None = None,
        pipeline_version: str | None = None,
    ) -> dict:
        source = candidate.source
        optional = {
            "lab": source.lab,
            "episode": source.episode,
            "camera": {
                "serial": source.camera_serial, "role": source.camera_role,
                "width": source.video_width, "height": source.video_height,
                "intrinsic_matrix": [list(row) for row in source.intrinsic_matrix],
                "intrinsic_source": source.intrinsic_source,
                "camera_to_base_xyz_euler": list(source.camera_to_base_xyz_euler),
                "extrinsic_source": source.extrinsic_source,
                "extrinsic_representation": "camera-to-base XYZ metres plus XYZ Euler radians",
            },
            "source_pair": {
                "video_uri": source.video.uri, "video_version_id": source.video.version_id,
                "video_bytes": source.video.bytes, "video_sha256": source.video.sha256,
                "trajectory_uri": source.trajectory.uri,
                "trajectory_version_id": source.trajectory.version_id,
                "trajectory_bytes": source.trajectory.bytes,
                "trajectory_sha256": source.trajectory.sha256,
            },
            "window": {
                "row_start": candidate.row_indices[0], "row_end": candidate.row_indices[-1],
                "row_indices": list(candidate.row_indices),
                "pairing": "same-index decoded MP4 frame and HDF5 observation row",
                "source_container_fps_ignored": True,
            },
            "eef_visualization": {
                "representation": "paper-style white-background EEF coordinate-frame Reference",
                "construction": "render Reference, then composite its non-white marks on Input",
                "pose_source": "observation/robot_state/cartesian_position",
                "pose_representation": "base-frame XYZ metres plus XYZ Euler radians",
                "projection": "invert official camera-to-base pose, then calibrated pinhole projection",
                "axis_length_m": config.AXIS_LENGTH_M,
                "axis_rgb": [list(colour) for colour in config.AXIS_RGB],
                "background_rgb": list(config.BACKGROUND_RGB),
                "origin_rgb": list(config.ORIGIN_RGB),
                "line_width_at_720p": config.LINE_WIDTH_AT_720P,
                "origin_radius_at_720p": config.ORIGIN_RADIUS_AT_720P,
                "minimum_visible_axes_per_frame": config.MIN_VISIBLE_AXES_PER_FRAME,
                "minimum_visible_frame_fraction": config.MIN_VISIBLE_FRAME_FRACTION,
                "minimum_projected_axis_length_px_at_720p": config.MIN_PROJECTED_AXIS_LENGTH_PX_AT_720P,
                "visible_frame_fraction": candidate.visible_frame_fraction,
                "minimum_visible_axes": candidate.minimum_visible_axes,
                "minimum_projected_axis_length_px": candidate.minimum_projected_axis_length_px,
                "mean_projected_axis_length_px": candidate.mean_projected_axis_length_px,
            },
        }
        if carry_forward is not None:
            optional["carry_forward"] = carry_forward
        metadata = {
            "schema_version": "1.0", "sample_id": sample_id,
            "task": {"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "rv2v"},
            "source": {"dataset": "DROID 1.0.1", "split": "success",
                       "sample_id": f"{source.source_id}@rows-{candidate.row_indices[0]:06d}-{candidate.row_indices[-1]:06d}",
                       "uri": source.video.uri},
            "media": {
                "input": {"file": "input_video.mp4", "width": source.video_width,
                          "height": source.video_height, "fps": config.FPS,
                          "num_frames": config.FRAMES_PER_WINDOW},
                "target": {"file": "target_video.mp4", "width": source.video_width,
                           "height": source.video_height, "fps": config.FPS,
                           "num_frames": config.FRAMES_PER_WINDOW},
            },
            "reference": {"directory": "reference", "assets": [reference_asset]},
            "pipeline": {"name": config.TASK_NAME,
                         "version": pipeline_version or config.PIPELINE_VERSION,
                         "commit": commit},
            "optional": optional, "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        return metadata

    @staticmethod
    def _read_rows(video_path: Path, rows: tuple[int, ...]) -> list[np.ndarray]:
        wanted = set(rows)
        frames = {}
        reader = imageio.get_reader(video_path)
        try:
            for index, frame in enumerate(reader):
                if index in wanted:
                    frames[index] = np.asarray(frame, dtype=np.uint8)
                if index > rows[-1]:
                    break
        finally:
            reader.close()
        if set(frames) != wanted:
            raise ValueError("could not decode every selected source frame")
        return [frames[index] for index in rows]

    @staticmethod
    def _render(
        candidate: Candidate,
        h5_path: Path,
        input_frames: list[np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        with h5py.File(h5_path, "r") as handle:
            eef = np.asarray(handle["observation/robot_state/cartesian_position"])
        return TaskPipeline._render_preloaded(candidate, eef, input_frames)

    @staticmethod
    def _render_preloaded(
        candidate: Candidate,
        eef: np.ndarray,
        input_frames: list[np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        intrinsic = np.asarray(candidate.source.intrinsic_matrix, dtype=np.float64)
        camera_to_base = np.asarray(
            candidate.source.camera_to_base_xyz_euler, dtype=np.float64
        )
        references, targets = [], []
        for frame, row in zip(input_frames, candidate.row_indices):
            projection = project_base_points(
                eef_axis_points_base(eef[row]), camera_to_base, intrinsic
            )
            reference, _ = render_eef_frame(
                projection, width=frame.shape[1], height=frame.shape[0]
            )
            target, _ = overlay_eef_on_rgb(frame, projection)
            references.append(reference)
            targets.append(target)
        return references, targets

    @staticmethod
    def _prepare_source_candidates(
        video_path: Path,
        h5_path: Path,
        indexed_candidates: list[tuple[int, Candidate]],
    ) -> Iterator[
        tuple[int, Candidate, list[np.ndarray], list[np.ndarray], list[np.ndarray]]
    ]:
        """Decode each source once and load its EEF array once for all selected windows."""
        if not indexed_candidates:
            return
        buffers: list[dict[int, np.ndarray] | None] = [
            {} for _ in indexed_candidates
        ]
        consumers: dict[int, list[int]] = {}
        for position, (_index, candidate) in enumerate(indexed_candidates):
            for row in candidate.row_indices:
                consumers.setdefault(row, []).append(position)
        final_row = max(consumers)
        with h5py.File(h5_path, "r") as handle:
            eef = np.asarray(handle["observation/robot_state/cartesian_position"])
        reader = imageio.get_reader(video_path)
        next_candidate = 0
        try:
            for row, frame in enumerate(reader):
                for position in consumers.get(row, ()):
                    buffer = buffers[position]
                    if buffer is None:
                        raise AssertionError("released candidate buffer was reused")
                    buffer[row] = np.asarray(frame, dtype=np.uint8)
                while next_candidate < len(indexed_candidates):
                    index, candidate = indexed_candidates[next_candidate]
                    buffer = buffers[next_candidate]
                    if buffer is None or len(buffer) != len(candidate.row_indices):
                        break
                    inputs = [buffer[selected_row] for selected_row in candidate.row_indices]
                    references, targets = TaskPipeline._render_preloaded(
                        candidate, eef, inputs
                    )
                    buffers[next_candidate] = None
                    next_candidate += 1
                    yield index, candidate, inputs, references, targets
                if row >= final_row:
                    break
        finally:
            reader.close()
        if next_candidate != len(indexed_candidates):
            raise ValueError("could not decode every selected source frame")

    @staticmethod
    def _write_video(path: Path, frames: list[np.ndarray]) -> None:
        writer = imageio.get_writer(path, fps=config.FPS, codec="libx264",
                                    pixelformat="yuv420p", quality=8,
                                    macro_block_size=None)
        try:
            for frame in frames:
                writer.append_data(frame)
        finally:
            writer.close()

    @staticmethod
    def _overlay_checkpoint_facts(
        observed_input: np.ndarray,
        observed_target: np.ndarray,
        intended_input: np.ndarray,
        intended_target: np.ndarray,
    ) -> dict[str, float | int]:
        """Measure encoded visibility only where the deterministic renderer drew marks."""
        observed_input_i16 = observed_input.astype(np.int16)
        observed_target_i16 = observed_target.astype(np.int16)
        intended_input_i16 = intended_input.astype(np.int16)
        intended_target_i16 = intended_target.astype(np.int16)
        expected_mask = np.max(
            np.abs(intended_target_i16 - intended_input_i16), axis=2
        ) >= 16
        expected_pixels = int(expected_mask.sum())
        if expected_pixels == 0:
            return {
                "expected_pixels": 0,
                "observed_changed_fraction": 0.0,
                "decoded_target_error": float("inf"),
                "target_error_advantage": float("-inf"),
            }
        observed_delta = np.max(
            np.abs(observed_target_i16 - observed_input_i16), axis=2
        )
        decoded_target_error = float(np.mean(
            np.abs(observed_target_i16[expected_mask] - intended_target_i16[expected_mask])
        ))
        decoded_input_error = float(np.mean(
            np.abs(observed_input_i16[expected_mask] - intended_target_i16[expected_mask])
        ))
        return {
            "expected_pixels": expected_pixels,
            "observed_changed_fraction": float(np.mean(observed_delta[expected_mask] >= 12)),
            "decoded_target_error": decoded_target_error,
            "target_error_advantage": decoded_input_error - decoded_target_error,
        }

    @staticmethod
    def _intended_mark_mask(reference: np.ndarray) -> np.ndarray:
        return np.max(
            np.abs(
                reference.astype(np.int16)
                - np.asarray(config.BACKGROUND_RGB, dtype=np.int16)
            ),
            axis=2,
        ) >= 16

    @staticmethod
    def _semantic_checkpoint_plan(
        references: list[np.ndarray],
    ) -> tuple[tuple[int, ...], frozenset[int]]:
        """Select contract-aware semantic checks without assuming fixed visible frames."""
        if len(references) != config.FRAMES_PER_WINDOW:
            raise ValueError("semantic validation requires the complete reference window")
        visible = tuple(
            index
            for index, reference in enumerate(references)
            if int(TaskPipeline._intended_mark_mask(reference).sum()) >= 20
        )
        minimum_visible = math.ceil(
            config.FRAMES_PER_WINDOW * config.MIN_VISIBLE_FRAME_FRACTION
        )
        if len(visible) < minimum_visible:
            raise ValueError(
                "deterministic Reference violates the minimum visible-frame fraction"
            )
        visible_checkpoints = (visible[0], visible[len(visible) // 2], visible[-1])
        fixed_decode_checkpoints = (
            0,
            config.FRAMES_PER_WINDOW // 2,
            config.FRAMES_PER_WINDOW - 1,
        )
        visible_set = frozenset(visible)
        invisible = tuple(
            index
            for index in range(config.FRAMES_PER_WINDOW)
            if index not in visible_set
        )
        checkpoints = tuple(sorted(set(
            fixed_decode_checkpoints + visible_checkpoints + invisible
        )))
        return checkpoints, visible_set

    @staticmethod
    def _validate_semantics(
        sample_dir: Path,
        inputs: list[np.ndarray],
        references: list[np.ndarray],
        targets: list[np.ndarray],
    ) -> None:
        if not (
            len(inputs) == len(references) == len(targets) == config.FRAMES_PER_WINDOW
        ):
            raise ValueError("semantic validation requires complete deterministic media")
        checkpoints, visible_frames = TaskPipeline._semantic_checkpoint_plan(references)
        input_reader = imageio.get_reader(sample_dir / "input_video.mp4")
        reference_reader = imageio.get_reader(sample_dir / config.REFERENCE_PATH)
        target_reader = imageio.get_reader(sample_dir / "target_video.mp4")
        try:
            for index in checkpoints:
                observed_input = np.asarray(input_reader.get_data(index))
                observed_reference = np.asarray(reference_reader.get_data(index))
                observed_target = np.asarray(target_reader.get_data(index))
                input_mae = float(np.mean(np.abs(observed_input.astype(np.int16) - inputs[index].astype(np.int16))))
                target_mae = float(np.mean(np.abs(observed_target.astype(np.int16) - targets[index].astype(np.int16))))
                reference_mae = float(np.mean(np.abs(
                    observed_reference.astype(np.int16) - references[index].astype(np.int16)
                )))
                if input_mae > 12.0 or target_mae > 12.0 or reference_mae > 12.0:
                    raise ValueError("decoded media differs excessively from deterministic render")
                intended_marks = TaskPipeline._intended_mark_mask(references[index])
                background_pixels = ~intended_marks
                observed_white_error = float(np.mean(np.abs(
                    observed_reference[background_pixels].astype(np.int16)
                    - np.asarray(config.BACKGROUND_RGB, dtype=np.int16)
                ))) if np.any(background_pixels) else 0.0
                if observed_white_error > 12.0:
                    raise ValueError("Reference background is not encoded as white")
                if index not in visible_frames:
                    reference_artifacts = np.max(np.abs(
                        observed_reference.astype(np.int16)
                        - references[index].astype(np.int16)
                    ), axis=2) >= 48
                    target_artifacts = np.max(np.abs(
                        observed_target.astype(np.int16)
                        - targets[index].astype(np.int16)
                    ), axis=2) >= 48
                    if int(reference_artifacts.sum()) >= 20 \
                            or int(target_artifacts.sum()) >= 20:
                        raise ValueError(
                            "decoded media invents EEF marks on an invisible frame"
                        )
                    continue
                facts = TaskPipeline._overlay_checkpoint_facts(
                    observed_input, observed_target, inputs[index], targets[index]
                )
                if facts["expected_pixels"] < 20:
                    raise ValueError("deterministic EEF render is too sparse to validate")
                if facts["observed_changed_fraction"] < 0.5:
                    raise ValueError("decoded target checkpoint lacks a visible EEF visualization")
                if facts["decoded_target_error"] > 48.0 \
                        or facts["target_error_advantage"] < 12.0:
                    raise ValueError("decoded EEF visualization differs from deterministic render")
        finally:
            input_reader.close()
            reference_reader.close()
            target_reader.close()

    @staticmethod
    def _reference_asset(path: Path) -> dict:
        properties = video_metadata(path)
        return {
            "path": config.REFERENCE_PATH,
            "mime_type": "video/mp4",
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
            "properties": properties,
        }

    def _write_candidate(self, sample_id: str, candidate: Candidate, video_path: Path,
                         h5_path: Path, commit: str) -> tuple[Path, bool, dict]:
        inputs = self._read_rows(video_path, candidate.row_indices)
        references, targets = self._render(candidate, h5_path, inputs)
        return self._write_prepared_candidate(
            sample_id, candidate, inputs, references, targets, commit
        )

    def _write_prepared_candidate(
        self,
        sample_id: str,
        candidate: Candidate,
        inputs: list[np.ndarray],
        references: list[np.ndarray],
        targets: list[np.ndarray],
        commit: str,
    ) -> tuple[Path, bool, dict]:
        destination = self.output_root / sample_id
        if destination.exists():
            validation = validate_sample(destination, expected_commit=commit)
            metadata = self._metadata(
                sample_id,
                candidate,
                commit,
                self._reference_asset(destination / config.REFERENCE_PATH),
            )
            if json.loads((destination / "metadata.json").read_text(encoding="utf-8")) != metadata:
                raise ValueError(f"existing sample identity collision: {sample_id}")
            if (destination / "prompt.txt").read_text(encoding="utf-8") != config.PROMPT + "\n":
                raise ValueError(f"existing prompt collision: {sample_id}")
            self._validate_semantics(destination, inputs, references, targets)
            return destination, True, validation
        self.output_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{sample_id}.", dir=self.output_root) as temp:
            staged = Path(temp) / sample_id
            staged.mkdir()
            (staged / "reference").mkdir()
            self._write_video(staged / "input_video.mp4", inputs)
            self._write_video(staged / config.REFERENCE_PATH, references)
            self._write_video(staged / "target_video.mp4", targets)
            (staged / "prompt.txt").write_text(config.PROMPT + "\n", encoding="utf-8")
            metadata = self._metadata(
                sample_id,
                candidate,
                commit,
                self._reference_asset(staged / config.REFERENCE_PATH),
            )
            (staged / "metadata.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            validation = validate_sample(
                staged, expected_commit=commit, expected_sample_id=sample_id
            )
            self._validate_semantics(staged, inputs, references, targets)
            staged.replace(destination)
        return destination, False, validation

    def _carry_forward_provenance(self, sample_record: dict) -> dict:
        if self.carry_forward_manifest is None:
            raise AssertionError("carry-forward provenance requested without a manifest")
        reusable = {
            relative: sample_record["files"][relative]
            for relative in sorted(REUSABLE_FILES)
        }
        return {
            "schema_version": "task284-audited-carry-forward/1",
            "source_pipeline_commit": self.carry_forward_manifest[
                "source_pipeline_commit"
            ],
            "source_metadata_sha256": sample_record["files"]["metadata.json"][
                "sha256"
            ],
            "repair_audit": self.carry_forward_manifest["repair_audit"],
            "manifest_digest": self.carry_forward_manifest["manifest_digest"],
            "reused_files": reusable,
        }

    @staticmethod
    def _validate_manifest_files(validation: dict, sample_record: dict) -> None:
        if validation["files"] != {
            relative: {
                "bytes": record["bytes"],
                "sha256": record["sha256"],
            }
            for relative, record in sample_record["files"].items()
        }:
            raise ValueError(
                f"carry-forward payload differs from manifest: {validation['sample_id']}"
            )

    @staticmethod
    def _validate_carried_destination(
        destination: Path,
        source: Path,
        source_validation: dict,
        commit: str,
    ) -> dict:
        """Validate new metadata while reusing facts for identical hard-linked media."""
        for relative in REUSABLE_FILES:
            if not os.path.samefile(source / relative, destination / relative):
                raise ValueError(
                    f"carry-forward file is not the audited immutable inode: {relative}"
                )
        canonical = validate_sample_directory(destination, expected_commit=commit)
        metadata = json.loads(
            (destination / "metadata.json").read_text(encoding="utf-8")
        )
        prompt = (destination / "prompt.txt").read_text(encoding="utf-8")
        if prompt != config.PROMPT + "\n":
            raise ValueError("carry-forward prompt differs")
        for role in ("input", "target"):
            declared = metadata["media"][role]
            observed = source_validation[role]
            for field in ("width", "height", "num_frames"):
                if declared[field] != observed[field]:
                    raise ValueError(f"carried {role} {field} disagrees with metadata")
            if abs(float(declared["fps"]) - float(observed["fps"])) > 1e-3:
                raise ValueError(f"carried {role} fps disagrees with metadata")
        if metadata["reference"]["assets"][0]["properties"] \
                != source_validation["reference"]:
            raise ValueError("carried Reference properties disagree with metadata")
        files = {
            relative: source_validation["files"][relative]
            for relative in REUSABLE_FILES
        }
        metadata_path = destination / "metadata.json"
        files["metadata.json"] = {
            "bytes": metadata_path.stat().st_size,
            "sha256": file_sha256(metadata_path),
        }
        return {
            **canonical,
            "fingerprint": metadata["identity"]["sample_fingerprint"],
            "input": source_validation["input"],
            "target": source_validation["target"],
            "reference": source_validation["reference"],
            "files": dict(sorted(files.items())),
        }

    def _write_carry_forward_candidate(
        self,
        sample_id: str,
        candidate: Candidate,
        inputs: list[np.ndarray],
        references: list[np.ndarray],
        targets: list[np.ndarray],
        commit: str,
        sample_record: dict,
    ) -> tuple[Path, bool, dict]:
        if self.carry_forward_root is None or self.carry_forward_manifest is None:
            raise AssertionError("carry-forward candidate requested without configuration")
        source = self.carry_forward_root / sample_id
        source_commit = self.carry_forward_manifest["source_pipeline_commit"]
        source_validation = validate_sample(
            source, expected_commit=source_commit, expected_sample_id=sample_id
        )
        self._validate_manifest_files(source_validation, sample_record)
        source_metadata = json.loads(
            (source / "metadata.json").read_text(encoding="utf-8")
        )
        reference_asset = source_metadata["reference"]["assets"][0]
        expected_source_metadata = self._metadata(
            sample_id,
            candidate,
            source_commit,
            reference_asset,
            pipeline_version=self.carry_forward_manifest["source_pipeline_version"],
        )
        if source_metadata != expected_source_metadata:
            raise ValueError(f"carry-forward source identity collision: {sample_id}")
        if (source / "prompt.txt").read_text(encoding="utf-8") != config.PROMPT + "\n":
            raise ValueError(f"carry-forward source prompt collision: {sample_id}")
        self._validate_semantics(source, inputs, references, targets)

        provenance = self._carry_forward_provenance(sample_record)
        destination = self.output_root / sample_id
        expected_metadata = self._metadata(
            sample_id,
            candidate,
            commit,
            reference_asset,
            carry_forward=provenance,
        )
        if destination.exists():
            if json.loads((destination / "metadata.json").read_text(encoding="utf-8")) \
                    != expected_metadata:
                raise ValueError(f"existing carry-forward identity collision: {sample_id}")
            validation = self._validate_carried_destination(
                destination, source, source_validation, commit
            )
            return destination, True, validation

        self.output_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{sample_id}.", dir=self.output_root) as temp:
            staged = Path(temp) / sample_id
            staged.mkdir()
            (staged / "reference").mkdir()
            for relative in REUSABLE_FILES:
                try:
                    os.link(source / relative, staged / relative)
                except OSError as exc:
                    raise ValueError(
                        "carry-forward requires old and new roots on one filesystem "
                        "for zero-copy immutable hard links"
                    ) from exc
            (staged / "metadata.json").write_text(
                json.dumps(expected_metadata, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            validation = self._validate_carried_destination(
                staged, source, source_validation, commit
            )
            staged.replace(destination)
        return destination, False, validation

    def _validate_publish_uri(self, commit: str, repository_root: Path) -> None:
        if not self.publish_uri:
            return
        validation = re.fullmatch(re.escape(config.VALIDATION_PREFIX) + r"/([0-9a-f]{64})/gate-b/?",
                                  str(self.publish_uri))
        if validation and self.generation_run_id == validation.group(1):
            return
        if str(self.publish_uri).rstrip("/") == config.FINAL_S3_URI and self.allow_final \
                and self.approved_merge_sha == commit:
            ancestry = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "origin/dev"],
                                      cwd=repository_root, check=False)
            if ancestry.returncode == 0:
                return
            raise ValueError("Final generation commit must be retained by origin/dev")
        raise ValueError("publish URI must be the exact run-bound Gate B prefix or authorized Final")

    def run(self) -> dict:
        source_paths, candidates, audits = {}, [], []
        for source in self.sources:
            video_path, h5_path = self._paths(source)
            source_paths[source.source_id] = (video_path, h5_path)
            found, audit = discover_candidates(source, video_path, h5_path)
            candidates.extend(found)
            audits.append(audit)
            if self.num_samples is not None and len(candidates) >= self.num_samples:
                break
        if self.num_samples is not None and len(candidates) < self.num_samples:
            raise ValueError(
                f"requested {self.num_samples} samples but only "
                f"{len(candidates)} canonical candidates exist"
            )
        selected = candidates[:self.num_samples] if self.num_samples is not None else candidates
        discovery_complete = len(audits) == len(self.sources)
        roster = [{"sample_id": self._sample_id(index), "source_id": item.source.source_id,
                   "camera_role": item.source.camera_role, "row_start": item.row_indices[0],
                   "row_end": item.row_indices[-1],
                   "visible_frame_fraction": item.visible_frame_fraction}
                  for index, item in enumerate(selected, start=1)]
        if self.dry_run:
            return {"status": "DRY_RUN", "source_count": len(self.sources),
                    "scanned_source_count": len(audits),
                    "candidate_discovery_complete": discovery_complete,
                    "source_audit": audits, "candidate_count": len(candidates),
                    "selected_count": len(selected), "roster": roster}
        repository_root = self._repository_root()
        commit = resolve_clean_commit(repository_root)
        self._validate_publish_uri(commit, repository_root)
        generated = resumed = carried_forward = carried_forward_resumed = 0
        validations, publish, seen_fingerprints = [], [], set()

        indexed = list(enumerate(selected, start=1))

        def prepared_items():
            for source_id, grouped in groupby(
                indexed, key=lambda item: item[1].source.source_id
            ):
                yield from self._prepare_source_candidates(
                    *source_paths[source_id], list(grouped)
                )

        def write_prepared(
            index: int,
            candidate: Candidate,
            inputs: list[np.ndarray],
            references: list[np.ndarray],
            targets: list[np.ndarray],
        ) -> tuple[Path, bool, bool, dict]:
            sample_id = self._sample_id(index)
            if sample_id in self.carry_forward_samples:
                path, skipped, validation = self._write_carry_forward_candidate(
                    sample_id,
                    candidate,
                    inputs,
                    references,
                    targets,
                    commit,
                    self.carry_forward_samples[sample_id],
                )
                return path, skipped, True, validation
            path, skipped, validation = self._write_prepared_candidate(
                sample_id, candidate, inputs, references, targets, commit
            )
            return path, skipped, False, validation

        def consume(result: tuple[Path, bool, bool, dict]) -> None:
            nonlocal generated, resumed, carried_forward, carried_forward_resumed
            path, skipped, carried, validation = result
            resumed += int(skipped)
            generated += int(not skipped)
            carried_forward += int(carried and not skipped)
            carried_forward_resumed += int(carried and skipped)
            fingerprint = validation["fingerprint"]
            if fingerprint in seen_fingerprints:
                raise ValueError("duplicate sample fingerprint detected")
            seen_fingerprints.add(fingerprint)
            validations.append(validation)
            if self.publish_uri:
                publish.append(publish_sample(path, self.publish_uri, s3_client=self.s3))

        if self.workers == 1:
            for index, candidate, inputs, references, targets in prepared_items():
                consume(write_prepared(index, candidate, inputs, references, targets))
        else:
            pending: deque[Future[tuple[Path, bool, bool, dict]]] = deque()
            with ThreadPoolExecutor(max_workers=self.workers) as executor:
                for index, candidate, inputs, references, targets in prepared_items():
                    pending.append(executor.submit(
                        write_prepared,
                        index, candidate, inputs, references, targets,
                    ))
                    if len(pending) >= self.workers:
                        consume(pending.popleft().result())
                while pending:
                    consume(pending.popleft().result())
        return {"status": "PASS", "commit": commit,
                "pipeline_version": config.PIPELINE_VERSION,
                "source_count": len(self.sources),
                "scanned_source_count": len(audits),
                "candidate_discovery_complete": discovery_complete,
                "source_audit": audits, "candidate_count": len(candidates),
                "selected_count": len(selected), "generated_count": generated,
                "resumed_count": resumed, "workers": self.workers, "roster": roster,
                "carried_forward_count": carried_forward,
                "carried_forward_resumed_count": carried_forward_resumed,
                "samples": validations, "publish": publish}

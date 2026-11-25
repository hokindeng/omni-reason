"""Formal Raw-to-four-file pipeline for Task 100."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import uuid
from pathlib import Path

import boto3
import imageio.v2 as imageio
import numpy as np

from core import (
    compute_sample_fingerprint,
    file_sha256,
    publish_sample,
    resolve_clean_commit,
    validate_sample,
)

from . import config
from .generate import (
    Candidate,
    discover_candidates,
    discover_droid_candidates,
    droid_input_geometry,
    read_candidate_rgb_frames,
    read_droid_candidate_rgb_frames,
    render_facts,
    render_target_frames,
)


RUN_ID = re.compile(r"^[0-9a-f]{64}$")


class TaskPipeline:
    def __init__(self, values: dict | None = None):
        values = values or {}
        self.raw_root = Path(values.get("raw_root", config.DEFAULT_RAW_ROOT))
        self.output_root = Path(values.get("output_root", config.DEFAULT_OUTPUT_ROOT))
        self.num_samples = values.get("num_samples")
        self.publish_uri = values.get("publish_uri")
        self.generation_run_id = values.get("generation_run_id")
        self.allow_final = bool(values.get("allow_final_after_gate_b", False))
        self.approved_merge_sha = values.get("approved_merge_sha")
        self.dry_run = bool(values.get("dry_run", False))
        self._s3 = None
        self.droid_manifest, self.droid_sources = config.load_droid_roster()
        self.droid_by_id = {
            source.source_id: source for source in self.droid_sources
        }
        self.pipeline_root = Path(__file__).resolve().parents[2]
        self.repository_root = Path(
            subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=self.pipeline_root,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.strip()
        )
        if self.num_samples is not None and (
            isinstance(self.num_samples, bool)
            or not isinstance(self.num_samples, int)
            or self.num_samples < 1
        ):
            raise ValueError("--num-samples must be a positive integer")

    @property
    def s3(self):
        if self._s3 is None:
            self._s3 = boto3.client("s3", region_name="us-east-2")
        return self._s3

    def _source_archive_paths(self) -> dict[str, Path]:
        if self.raw_root.is_file():
            raise ValueError(
                "multi-source Task 100 requires --raw-root to be a directory "
                "containing both exact source archives"
            )
        paths = {}
        for source in config.SOURCES:
            path = self.raw_root / source.archive
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    prefix=f".{source.archive}.",
                    dir=path.parent,
                    delete=False,
                ) as handle:
                    staged = Path(handle.name)
                try:
                    self.s3.download_file(
                        source.bucket,
                        source.key,
                        str(staged),
                        ExtraArgs={"VersionId": source.version_id},
                    )
                    self._validate_source_archive(staged, source)
                    staged.replace(path)
                finally:
                    staged.unlink(missing_ok=True)
            self._validate_source_archive(path, source)
            paths[source.sequence] = path
        return paths

    def _cache_s3_object(
        self,
        source: config.S3ObjectSpec,
        destination: Path,
    ) -> Path:
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                prefix=f".{destination.name}.",
                dir=destination.parent,
                delete=False,
            ) as handle:
                staged = Path(handle.name)
            try:
                self.s3.download_file(
                    source.bucket,
                    source.key,
                    str(staged),
                    ExtraArgs={"VersionId": source.version_id},
                )
                self._validate_s3_object(staged, source)
                staged.replace(destination)
            finally:
                staged.unlink(missing_ok=True)
        self._validate_s3_object(destination, source)
        return destination

    def _droid_h5_paths(self) -> dict[str, Path]:
        return {
            source.source_id: self._cache_s3_object(
                source.h5,
                self.raw_root / "droid" / source.source_id / "trajectory.h5",
            )
            for source in self.droid_sources
        }

    def _droid_video_path(self, source: config.DroidSourceSpec) -> Path:
        return self._cache_s3_object(
            source.video,
            self.raw_root
            / "droid"
            / source.source_id
            / f"{source.camera_serial}.mp4",
        )

    @staticmethod
    def _validate_source_archive(path: Path, source: config.SourceSpec) -> None:
        if path.name != source.archive and not path.name.startswith(f".{source.archive}."):
            raise ValueError(
                f"unexpected source archive name for {source.sequence}: {path.name}"
            )
        if path.stat().st_size != source.bytes:
            raise ValueError(
                f"{source.sequence} archive byte count differs from the exact Raw object"
            )
        if file_sha256(path) != source.sha256:
            raise ValueError(
                f"{source.sequence} archive SHA-256 differs from the exact Raw object"
            )

    @staticmethod
    def _validate_s3_object(path: Path, source: config.S3ObjectSpec) -> None:
        if path.stat().st_size != source.bytes:
            raise ValueError(f"cached object byte count differs from {source.uri}")
        if file_sha256(path) != source.sha256:
            raise ValueError(f"cached object SHA-256 differs from {source.uri}")

    @staticmethod
    def _sample_id(index: int) -> str:
        return f"{config.TASK_ID}_{config.TASK_NAME}_{index:09d}"

    def _candidate_optional(self, candidate: Candidate) -> dict:
        points = candidate.points
        maximum_grid_delta = max(point.grid_rgb_delta_s for point in points)
        maximum_pose_delta = max(point.rgb_pose_delta_s for point in points)
        common = {
            "source_family": candidate.source_kind,
            "source_sequence": candidate.sequence,
            "window": {
                "run_index": candidate.run_index,
                "offset": candidate.offset,
                "grid_tick_start": points[0].grid_tick,
                "grid_tick_end": points[-1].grid_tick,
                "grid_time_start_s": round(points[0].grid_time, 6),
                "grid_time_end_s": round(points[-1].grid_time, 6),
                "rgb_time_start_s": round(points[0].rgb.timestamp, 6),
                "rgb_time_end_s": round(points[-1].rgb.timestamp, 6),
                "pose_time_start_s": round(points[0].pose.timestamp, 6),
                "pose_time_end_s": round(points[-1].pose.timestamp, 6),
                "max_grid_to_rgb_delta_ms": round(maximum_grid_delta * 1000, 6),
                "max_rgb_to_pose_delta_ms": round(maximum_pose_delta * 1000, 6),
            },
            "trajectory": {
                "right_span_m": round(candidate.right_span_m, 7),
                "forward_span_m": round(candidate.forward_span_m, 7),
                "planar_path_m": round(candidate.planar_path_m, 7),
                **render_facts(candidate),
            },
        }
        if candidate.source_kind == "tum-rgbd":
            common["input_transform"] = {
                "crop_top_px": config.INPUT_CROP_TOP_PX,
                "content_height_px": config.INPUT_CONTENT_HEIGHT,
                "letterbox_top_px": config.INPUT_LETTERBOX_TOP_PX,
                "resized": False,
            }
            return common
        source = self.droid_by_id[candidate.sequence]
        source_row_indices = [
            int(point.rgb.path.rsplit("/", 1)[1])
            for point in candidate.points
        ]
        common["window"].update(
            {
                "source_row_indices": source_row_indices,
                "h5_row_start": source_row_indices[0],
                "h5_row_end": source_row_indices[-1],
                "video_frame_start": source_row_indices[0],
                "video_frame_end": source_row_indices[-1],
                "temporal_sampling": "nearest source row on deterministic 10 Hz grid",
            }
        )
        common["input_transform"] = {
            **droid_input_geometry(source.video_width, source.video_height),
            "crop": False,
            "preserve_aspect_ratio": True,
        }
        common["droid_pair"] = {
            "lab": source.lab,
            "episode": source.episode,
            "camera_role": "hand_camera_left",
            "camera_serial": source.camera_serial,
            "video_uri": source.video.uri,
            "video_version_id": source.video.version_id,
            "video_sha256": source.video.sha256,
            "trajectory_uri": source.h5.uri,
            "trajectory_version_id": source.h5.version_id,
            "trajectory_sha256": source.h5.sha256,
            "pose_representation": "camera-to-base XYZ translation metres plus XYZ Euler radians",
        }
        return common

    def _metadata(
        self,
        *,
        sample_id: str,
        candidate: Candidate,
        commit: str,
    ) -> dict:
        optional = self._candidate_optional(candidate)
        if candidate.source_kind == "tum-rgbd":
            source = config.SOURCES_BY_SEQUENCE[candidate.sequence]
            dataset = config.TUM_DATASET_NAME
            split = "all"
            source_sample_id = (
                f"{candidate.sequence}@{candidate.points[0].rgb.timestamp:.6f}"
            )
            source_uri = source.uri
        else:
            source = self.droid_by_id[candidate.sequence]
            dataset = config.DROID_DATASET_NAME
            split = "success"
            source_row_start = int(
                candidate.points[0].rgb.path.rsplit("/", 1)[1]
            )
            source_row_end = int(
                candidate.points[-1].rgb.path.rsplit("/", 1)[1]
            )
            source_sample_id = (
                f"{source.episode}#hand-camera-{source.camera_serial}"
                f"@source-rows-{source_row_start:06d}-{source_row_end:06d}"
                "-on-10hz-grid"
            )
            source_uri = source.video.uri
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {
                "id": config.TASK_ID,
                "name": config.TASK_NAME,
                "modality": "v2v",
            },
            "source": {
                "dataset": dataset,
                "split": split,
                "sample_id": source_sample_id,
                "uri": source_uri,
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": config.WIDTH,
                    "height": config.HEIGHT,
                    "fps": config.FPS,
                    "num_frames": config.FRAMES_PER_WINDOW,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": config.WIDTH,
                    "height": config.HEIGHT,
                    "fps": config.FPS,
                    "num_frames": config.FRAMES_PER_WINDOW,
                },
            },
            "pipeline": {
                "name": config.TASK_NAME,
                "version": config.PIPELINE_VERSION,
                "commit": commit,
            },
            "optional": optional,
            "identity": {
                "sample_fingerprint": "",
            },
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        return metadata

    @staticmethod
    def _write_video(path: Path, frames) -> None:
        writer = imageio.get_writer(
            path,
            fps=config.FPS,
            codec="libx264",
            pixelformat="yuv420p",
            quality=8,
            macro_block_size=None,
        )
        try:
            for frame in frames:
                writer.append_data(frame)
        finally:
            writer.close()

    @staticmethod
    def _colour_mask(rgb: np.ndarray, colour: tuple[int, int, int], tolerance: int):
        reference = np.asarray(colour, dtype=np.int16)
        difference = np.abs(rgb.astype(np.int16) - reference)
        return np.max(difference, axis=2) <= tolerance

    def _validate_task_semantics(
        self,
        sample_dir: Path,
        candidate: Candidate,
        input_frames: list[np.ndarray],
        target_frames: list[np.ndarray],
    ) -> None:
        input_reader = imageio.get_reader(sample_dir / "input_video.mp4")
        target_reader = imageio.get_reader(sample_dir / "target_video.mp4")
        checkpoints = (0, config.FRAMES_PER_WINDOW // 2 - 1, config.FRAMES_PER_WINDOW - 1)
        cyan_counts = []
        try:
            for index in checkpoints:
                observed_input = np.asarray(input_reader.get_data(index))
                observed_target = np.asarray(target_reader.get_data(index))
                input_mae = float(
                    np.mean(
                        np.abs(
                            observed_input.astype(np.int16)
                            - input_frames[index].astype(np.int16)
                        )
                    )
                )
                target_mae = float(
                    np.mean(
                        np.abs(
                            observed_target.astype(np.int16)
                            - target_frames[index].astype(np.int16)
                        )
                    )
                )
                if input_mae > 12.0:
                    raise ValueError(
                        f"decoded input frame {index} differs from retained RGB ({input_mae:.3f})"
                    )
                if target_mae > 8.0:
                    raise ValueError(
                        f"decoded target frame {index} differs from trajectory render ({target_mae:.3f})"
                    )
                marker_count = int(
                    np.count_nonzero(
                        self._colour_mask(observed_target, config.MARKER_RGB, 65)
                    )
                )
                if marker_count < 20:
                    raise ValueError(f"target frame {index} loses the yellow current marker")
                cyan_counts.append(
                    int(
                        np.count_nonzero(
                            self._colour_mask(observed_target, config.PATH_RGB, 70)
                        )
                    )
                )
                background_count = int(
                    np.count_nonzero(
                        self._colour_mask(observed_target, config.CANVAS_RGB, 35)
                    )
                )
                if background_count < config.WIDTH * config.HEIGHT * 0.85:
                    raise ValueError(
                        f"target frame {index} is not a standalone dark trajectory canvas"
                    )
                if float(
                    np.mean(
                        np.abs(
                            observed_input.astype(np.int16)
                            - observed_target.astype(np.int16)
                        )
                    )
                ) < 20.0:
                    raise ValueError("input and target are unexpectedly near-identical")
        finally:
            input_reader.close()
            target_reader.close()
        if cyan_counts != sorted(cyan_counts):
            raise ValueError("decoded cyan trajectory does not grow monotonically")
        if cyan_counts[-1] < 100:
            raise ValueError("decoded final trajectory is too small to inspect")
        if (
            len(input_frames) != config.FRAMES_PER_WINDOW
            or len(target_frames) != config.FRAMES_PER_WINDOW
        ):
            raise ValueError("internal render frame count mismatch")
        if candidate.planar_path_m < config.MIN_PLANAR_PATH_M:
            raise ValueError("candidate violates the minimum local-planar path contract")

    def _write_candidate(
        self,
        *,
        sample_id: str,
        candidate: Candidate,
        frames: dict[tuple[str, str], np.ndarray],
        commit: str,
    ) -> tuple[Path, bool]:
        destination = self.output_root / sample_id
        metadata = self._metadata(
            sample_id=sample_id,
            candidate=candidate,
            commit=commit,
        )
        if destination.exists():
            existing = validate_sample(destination, expected_commit=commit)
            existing_metadata = json.loads(
                (destination / "metadata.json").read_text(encoding="utf-8")
            )
            existing_prompt = (destination / "prompt.txt").read_text(encoding="utf-8")
            if existing_metadata != metadata or existing_prompt != config.PROMPT + "\n":
                raise ValueError(f"existing sample identity collision: {sample_id}")
            input_frames = [
                frames[(candidate.sequence, point.rgb.path)]
                for point in candidate.points
            ]
            target_frames = list(render_target_frames(candidate))
            self._validate_task_semantics(
                destination,
                candidate,
                input_frames,
                target_frames,
            )
            return destination, True
        self.output_root.mkdir(parents=True, exist_ok=True)
        staged = self.output_root / f".{sample_id}.tmp-{uuid.uuid4().hex}"
        staged.mkdir()
        try:
            input_frames = [
                frames[(candidate.sequence, point.rgb.path)]
                for point in candidate.points
            ]
            target_frames = list(render_target_frames(candidate))
            self._write_video(staged / "input_video.mp4", input_frames)
            self._write_video(staged / "target_video.mp4", target_frames)
            (staged / "prompt.txt").write_text(config.PROMPT + "\n", encoding="utf-8")
            (staged / "metadata.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            validate_sample(
                staged,
                expected_commit=commit,
                expected_sample_id=sample_id,
            )
            self._validate_task_semantics(
                staged,
                candidate,
                input_frames,
                target_frames,
            )
            staged.replace(destination)
        finally:
            if staged.exists():
                for path in sorted(staged.iterdir(), reverse=True):
                    path.unlink()
                staged.rmdir()
        return destination, False

    def _validate_publish_uri(self, commit: str) -> None:
        if not self.publish_uri:
            return
        validation = re.fullmatch(
            re.escape(config.VALIDATION_PREFIX)
            + r"/([0-9a-f]{64})/gate-(b|c)/?",
            str(self.publish_uri),
        )
        if validation:
            run_id = validation.group(1)
            if self.generation_run_id != run_id:
                raise ValueError(
                    "Validation publish URI must bind --generation-run-id"
                )
            return
        if (
            str(self.publish_uri).rstrip("/") == config.FINAL_S3_URI
            and self.allow_final
            and self.approved_merge_sha == commit
        ):
            ancestry = subprocess.run(
                [
                    "git",
                    "merge-base",
                    "--is-ancestor",
                    commit,
                    "origin/dev",
                ],
                cwd=self.repository_root,
                check=False,
            )
            if ancestry.returncode != 0:
                raise ValueError(
                    "Final generation commit must be retained by origin/dev"
                )
            return
        raise ValueError(
            "publish URI must be a versioned Task 100 Validation run or the "
            "authorized canonical Final prefix"
        )

    def _source_records(self) -> list[dict]:
        records = [
            {
                "source_family": "tum-rgbd",
                "sequence": source.sequence,
                "uri": source.uri,
                "version_id": source.version_id,
                "bytes": source.bytes,
                "sha256": source.sha256,
            }
            for source in config.SOURCES
        ]
        records.extend(
            {
                "source_family": "droid-wrist-camera",
                "source_id": source.source_id,
                "lab": source.lab,
                "episode": source.episode,
                "camera_serial": source.camera_serial,
                "video": {
                    "uri": source.video.uri,
                    "version_id": source.video.version_id,
                    "bytes": source.video.bytes,
                    "sha256": source.video.sha256,
                },
                "trajectory": {
                    "uri": source.h5.uri,
                    "version_id": source.h5.version_id,
                    "bytes": source.h5.bytes,
                    "sha256": source.h5.sha256,
                },
            }
            for source in self.droid_sources
        )
        return records

    @staticmethod
    def _round_robin(groups: list[list[Candidate]]) -> list[Candidate]:
        result = []
        for ordinal in range(max((len(group) for group in groups), default=0)):
            for group in groups:
                if ordinal < len(group):
                    result.append(group[ordinal])
        return result

    def run(self) -> dict:
        archive_paths = self._source_archive_paths()
        droid_h5_paths = self._droid_h5_paths()
        candidates_by_source = {}
        source_audit = {}
        for source in config.SOURCES:
            source_candidates, audit = discover_candidates(
                archive_paths[source.sequence],
                source,
            )
            candidates_by_source[source.sequence] = source_candidates
            source_audit[source.sequence] = audit
        for source in self.droid_sources:
            source_candidates, audit = discover_droid_candidates(
                droid_h5_paths[source.source_id],
                source,
            )
            if len(source_candidates) != 1:
                raise ValueError(
                    f"frozen DROID source {source.source_id} no longer yields one candidate"
                )
            candidates_by_source[source.source_id] = source_candidates
            source_audit[source.source_id] = audit

        tum_groups = [
            candidates_by_source[source.sequence] for source in config.SOURCES
        ]
        droid_groups_by_lab = [
            [
                candidates_by_source[source.source_id][0]
                for source in self.droid_sources
                if source.lab == lab
            ]
            for lab in config.DROID_LABS
        ]
        coverage_frontier = [group[0] for group in tum_groups]
        coverage_frontier.extend(group[0] for group in droid_groups_by_lab)
        remaining_tum = self._round_robin([group[1:] for group in tum_groups])
        remaining_droid = self._round_robin(
            [group[1:] for group in droid_groups_by_lab]
        )
        candidates = coverage_frontier + remaining_tum + remaining_droid
        selected = (
            candidates[: self.num_samples]
            if self.num_samples is not None
            else candidates
        )
        roster = [
            {
                "sample_id": self._sample_id(index),
                "source_family": candidate.source_kind,
                "sequence": candidate.sequence,
                "lab": (
                    self.droid_by_id[candidate.sequence].lab
                    if candidate.source_kind == "droid-wrist-camera"
                    else None
                ),
                "run_index": candidate.run_index,
                "offset": candidate.offset,
                "start_timestamp": round(candidate.start_timestamp, 6),
                "end_timestamp": round(candidate.end_timestamp, 6),
                "planar_path_m": round(candidate.planar_path_m, 7),
                "right_span_m": round(candidate.right_span_m, 7),
                "forward_span_m": round(candidate.forward_span_m, 7),
            }
            for index, candidate in enumerate(selected, start=1)
        ]
        if self.dry_run:
            return {
                "status": "DRY_RUN",
                "source_manifest": {
                    "uri": self.droid_manifest.uri,
                    "version_id": self.droid_manifest.version_id,
                    "bytes": self.droid_manifest.bytes,
                    "sha256": self.droid_manifest.sha256,
                },
                "sources": self._source_records(),
                "source_audit": source_audit,
                "candidate_count": len(candidates),
                "selected_count": len(selected),
                "roster": roster,
            }

        commit = resolve_clean_commit(self.repository_root)
        self._validate_publish_uri(commit)
        frames = {}
        for source in config.SOURCES:
            source_selected = [
                candidate
                for candidate in selected
                if candidate.sequence == source.sequence
            ]
            frames.update(
                read_candidate_rgb_frames(
                    archive_paths[source.sequence],
                    source_selected,
                )
            )
        for candidate in selected:
            if candidate.source_kind != "droid-wrist-camera":
                continue
            source = self.droid_by_id[candidate.sequence]
            frames.update(
                read_droid_candidate_rgb_frames(
                    self._droid_video_path(source),
                    candidate,
                )
            )
        sample_dirs = []
        publish_results = []
        generated_count = 0
        resumed_count = 0
        for index, candidate in enumerate(selected, start=1):
            sample_dir, resumed = self._write_candidate(
                sample_id=self._sample_id(index),
                candidate=candidate,
                frames=frames,
                commit=commit,
            )
            sample_dirs.append(sample_dir)
            if resumed:
                resumed_count += 1
            else:
                generated_count += 1
            if self.publish_uri:
                publish_results.append(
                    publish_sample(sample_dir, self.publish_uri, s3_client=self.s3)
                )
        validations = [
            validate_sample(path, expected_commit=commit)
            for path in sample_dirs
        ]
        fingerprints = [item["fingerprint"] for item in validations]
        if len(set(fingerprints)) != len(fingerprints):
            raise ValueError("duplicate sample fingerprints detected")
        return {
            "status": "PASS",
            "commit": commit,
            "pipeline_version": config.PIPELINE_VERSION,
            "source_manifest": {
                "uri": self.droid_manifest.uri,
                "version_id": self.droid_manifest.version_id,
                "bytes": self.droid_manifest.bytes,
                "sha256": self.droid_manifest.sha256,
            },
            "sources": self._source_records(),
            "source_audit": source_audit,
            "candidate_count": len(candidates),
            "selected_count": len(selected),
            "generated_count": generated_count,
            "resumed_count": resumed_count,
            "roster": roster,
            "samples": validations,
            "publish": publish_results,
        }

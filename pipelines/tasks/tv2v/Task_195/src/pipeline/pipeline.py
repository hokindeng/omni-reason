from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from core import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)

from .config import (
    BBOX_TO_CROP_SIDE_MULTIPLIER,
    CLAMP_RULE,
    CROP_STYLE_VERSION,
    DATASET_NAME,
    EXPECTED_SAMPLE_FILES,
    GAUSSIAN_BOUNDARY_MODE,
    GAUSSIAN_TRUNCATE_SIGMA,
    INPUT_FILENAME,
    KNOWN_SOURCE_EXCLUSIONS,
    MAX_CROP_CENTER_STEP_CROP_SIDE_FRACTION,
    MAX_CROP_CENTER_STEP_SHORT_SIDE_FRACTION,
    MAX_CROP_SIDE_STEP_CROP_SIDE_FRACTION,
    MAX_ROUNDTRIP_RGB_ERROR,
    METADATA_FILENAME,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_BYTES,
    PROMPT_FILENAME,
    RAW_S3_PREFIX,
    RESIZE_FILTER,
    SMOOTH_SIGMA_FRAMES,
    SOURCE_FPS,
    TARGET_FILENAME,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    PipelineConfig,
    canonical_generation_config,
)
from .media import (
    RawVideoDecoder,
    RawVideoEncoder,
    VideoFacts,
    ffmpeg_version,
    probe_video,
    require_video_facts,
)
from .source import (
    Candidate,
    Exclusion,
    SequenceRecord,
    assign_candidate_indices,
    candidates_for_sequence,
    discover_sequence_ids,
    load_sequence,
    source_exclusion_reason,
)
from .trajectory import (
    CropWindow,
    add_crop_guide,
    crop_and_resize,
    derive_crop_trajectory,
    scale_factor_summary,
    subject_framing_metrics,
    trajectory_sha256,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _git_head(repository_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    value = result.stdout.strip()
    if len(value) != 40:
        raise ValueError("repository HEAD is not a full commit SHA")
    return value


def _git_dirty(repository_root: Path) -> bool:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repository_root),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return bool(result.stdout)


class TaskPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.local_worktree_dirty = _git_dirty(config.repository_root)
        self.generation_commit = (
            resolve_clean_commit(config.repository_root)
            if config.formal
            else _git_head(config.repository_root)
        )
        self._inventory_summary: dict[str, Any] | None = None

    def inventory(self) -> tuple[tuple[Candidate, ...], tuple[Exclusion, ...]]:
        pairs = discover_sequence_ids(
            self.config.raw_root,
            allow_fixture_source=self.config.allow_fixture_source,
        )
        candidates: list[Candidate] = []
        exclusions: list[Exclusion] = []
        sequence_counts: Counter[str] = Counter()
        frame_counts: Counter[str] = Counter()
        object_classes: Counter[str] = Counter()
        motion_classes: Counter[str] = Counter()
        source_failures = 0
        observed_known_source_exclusions: dict[str, str] = {}
        for split, sequence_id in pairs:
            try:
                sequence = load_sequence(self.config.raw_root, split, sequence_id)
            except (OSError, ValueError) as error:
                detail = str(error)
                reason = source_exclusion_reason(sequence_id, detail)
                if reason == "known-source-exclusion":
                    observed_known_source_exclusions[sequence_id] = detail
                else:
                    source_failures += 1
                exclusions.append(
                    Exclusion(
                        scope="sequence",
                        split=split,
                        sequence_id=sequence_id,
                        reason=reason,
                        detail=detail,
                    )
                )
                continue
            sequence_counts[split] += 1
            frame_counts[split] += sequence.frame_count
            object_classes[sequence.object_class] += 1
            motion_classes[sequence.motion_class] += 1
            sequence_candidates, sequence_exclusions = candidates_for_sequence(sequence)
            candidates.extend(sequence_candidates)
            exclusions.extend(sequence_exclusions)
        indexed = assign_candidate_indices(candidates)
        missing_known_source_exclusions = sorted(
            set(KNOWN_SOURCE_EXCLUSIONS) - set(observed_known_source_exclusions)
        )
        if self.config.formal and (source_failures or missing_known_source_exclusions):
            raise ValueError(
                "formal source audit rejects source drift: "
                f"unexpected_failures={source_failures}, "
                "missing_known_exclusions="
                f"{missing_known_source_exclusions}"
            )
        if not indexed:
            raise ValueError("source audit produced zero eligible candidates")

        candidate_split_counts = Counter(item.split for item in indexed)
        candidate_length_counts = Counter(item.frame_count for item in indexed)
        exclusion_reasons = Counter(item.reason for item in exclusions)
        self._inventory_summary = {
            "schema_version": "task195-source-census/1",
            "dataset": DATASET_NAME,
            "raw_root_is_local_execution_state": True,
            "source_s3_prefix": RAW_S3_PREFIX,
            "listed_sequence_count": len(pairs),
            "valid_sequence_count": sum(sequence_counts.values()),
            "source_failure_count": source_failures,
            "known_source_exclusion_count": len(observed_known_source_exclusions),
            "known_source_exclusions": dict(
                sorted(observed_known_source_exclusions.items())
            ),
            "missing_known_source_exclusion_count": len(
                missing_known_source_exclusions
            ),
            "missing_known_source_exclusions": missing_known_source_exclusions,
            "sequence_counts_by_split": dict(sorted(sequence_counts.items())),
            "frame_counts_by_split": dict(sorted(frame_counts.items())),
            "eligible_candidate_count": len(indexed),
            "candidate_counts_by_split": dict(sorted(candidate_split_counts.items())),
            "candidate_length_counts": {
                str(key): value
                for key, value in sorted(candidate_length_counts.items())
            },
            "object_class_count": len(object_classes),
            "motion_class_count": len(motion_classes),
            "sequence_counts_by_object_class": dict(sorted(object_classes.items())),
            "sequence_counts_by_motion_class": dict(sorted(motion_classes.items())),
            "exclusion_count": len(exclusions),
            "exclusion_counts_by_reason": dict(sorted(exclusion_reasons.items())),
            "ordering": ["sequence_id lexical", "window_start ascending"],
            "generation_config": canonical_generation_config(),
            "generation_config_sha256": hashlib.sha256(
                _canonical_json_bytes(canonical_generation_config())
            ).hexdigest(),
        }
        return indexed, tuple(exclusions)

    def inventory_report(
        self,
        candidates: Iterable[Candidate],
        exclusions: Iterable[Exclusion],
    ) -> dict[str, Any]:
        if self._inventory_summary is None:
            raise RuntimeError("inventory() must run before inventory_report()")
        candidate_list = list(candidates)
        exclusion_list = list(exclusions)
        return {
            **self._inventory_summary,
            "candidates": [
                {
                    "index": item.index,
                    "sample_id": item.sample_id,
                    "stable_key": item.stable_key,
                    "split": item.split,
                    "sequence_id": item.sequence_id,
                    "window_start": item.window_start,
                    "window_end_exclusive": item.window_end,
                    "num_source_frames": item.frame_count,
                    "absence_frames": item.absence_frames,
                    "cut_by_image_frames": item.cut_by_image_frames,
                    "oversized_frames": item.oversized_frames,
                    "uncontainable_frames": item.uncontainable_frames,
                    "subject_outside_crop_frames": (item.subject_outside_crop_frames),
                    "minimum_side_clamp_frames": item.minimum_side_clamp_frames,
                    "maximum_side_clamp_frames": item.maximum_side_clamp_frames,
                    "edge_constrained_frames": item.edge_constrained_frames,
                    "longest_absence_run_frames": item.longest_absence_run_frames,
                    "max_bbox_center_step_pixels": item.max_bbox_center_step_pixels,
                    "max_crop_center_step_pixels": item.max_crop_center_step_pixels,
                    "max_crop_center_step_short_side_fraction": (
                        item.max_crop_center_step_short_side_fraction
                    ),
                    "max_crop_center_step_crop_side_fraction": (
                        item.max_crop_center_step_crop_side_fraction
                    ),
                    "max_crop_side_step_pixels": item.max_crop_side_step_pixels,
                    "max_crop_side_step_crop_side_fraction": (
                        item.max_crop_side_step_crop_side_fraction
                    ),
                    "max_subject_center_offset_half_side": (
                        item.max_subject_center_offset_half_side
                    ),
                    "crop_side_ratio": item.crop_side_ratio,
                    "source_width": item.source_width,
                    "source_height": item.source_height,
                    "object_class": item.object_class,
                    "motion_class": item.motion_class,
                }
                for item in candidate_list
            ],
            "exclusions": [item.as_dict() for item in exclusion_list],
        }

    @staticmethod
    def select(
        candidates: tuple[Candidate, ...],
        *,
        num_samples: int | None = None,
        sample_indices: tuple[int, ...] | None = None,
        all_samples: bool = False,
    ) -> tuple[Candidate, ...]:
        selected_modes = sum(
            value is not None and value is not False
            for value in (num_samples, sample_indices, all_samples)
        )
        if selected_modes != 1:
            raise ValueError("select exactly one candidate selection mode")
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("num_samples must be positive")
            if num_samples > len(candidates):
                raise ValueError(
                    f"num_samples={num_samples} exceeds {len(candidates)} candidates"
                )
            return candidates[:num_samples]
        if sample_indices is not None:
            if (
                not sample_indices
                or len(sample_indices) != len(set(sample_indices))
                or min(sample_indices) < 0
                or max(sample_indices) >= len(candidates)
            ):
                raise ValueError("sample_indices are empty, duplicate, or out of range")
            return tuple(candidates[index] for index in sorted(sample_indices))
        return candidates

    def _reload_sequence(self, candidate: Candidate) -> SequenceRecord:
        sequence = load_sequence(
            self.config.raw_root, candidate.split, candidate.sequence_id
        )
        expected = (
            candidate.sequence_frame_count,
            candidate.source_width,
            candidate.source_height,
            candidate.object_class,
            candidate.motion_class,
        )
        observed = (
            sequence.frame_count,
            sequence.width,
            sequence.height,
            sequence.object_class,
            sequence.motion_class,
        )
        if observed != expected:
            raise ValueError(
                f"source drift for {candidate.sequence_id}: "
                f"expected={expected}, observed={observed}"
            )
        return sequence

    def _metadata(
        self,
        candidate: Candidate,
        windows: tuple[CropWindow, ...],
    ) -> dict[str, Any]:
        crop_digest = trajectory_sha256(windows)
        optional = {
            "source_window": {
                "sequence_id": candidate.sequence_id,
                "frame_start": candidate.window_start,
                "num_source_frames": candidate.frame_count,
            },
            "object_class": candidate.object_class,
            "motion_class": candidate.motion_class,
            "absence_frames": candidate.absence_frames,
            "cut_by_image_frames": candidate.cut_by_image_frames,
            "crop": {
                "scale_factor": scale_factor_summary(windows),
                "smooth_sigma_frames": SMOOTH_SIGMA_FRAMES,
                "clamp_rule": CLAMP_RULE,
                "style_version": CROP_STYLE_VERSION,
                "trajectory_sha256": crop_digest,
                "bbox_to_crop_side_multiplier": BBOX_TO_CROP_SIDE_MULTIPLIER,
                "gaussian_truncate_sigma": GAUSSIAN_TRUNCATE_SIGMA,
                "gaussian_boundary_mode": GAUSSIAN_BOUNDARY_MODE,
                "resize_filter": RESIZE_FILTER,
                "risk_metrics": {
                    "uncontainable_frames": candidate.uncontainable_frames,
                    "subject_outside_crop_frames": (
                        candidate.subject_outside_crop_frames
                    ),
                    "minimum_side_clamp_frames": (candidate.minimum_side_clamp_frames),
                    "maximum_side_clamp_frames": (candidate.maximum_side_clamp_frames),
                    "edge_constrained_frames": candidate.edge_constrained_frames,
                    "longest_absence_run_frames": (
                        candidate.longest_absence_run_frames
                    ),
                    "max_bbox_center_step_pixels": (
                        candidate.max_bbox_center_step_pixels
                    ),
                    "max_crop_center_step_pixels": (
                        candidate.max_crop_center_step_pixels
                    ),
                    "max_crop_center_step_short_side_fraction": (
                        candidate.max_crop_center_step_short_side_fraction
                    ),
                    "max_crop_center_step_crop_side_fraction": (
                        candidate.max_crop_center_step_crop_side_fraction
                    ),
                    "max_crop_side_step_pixels": (candidate.max_crop_side_step_pixels),
                    "max_crop_side_step_crop_side_fraction": (
                        candidate.max_crop_side_step_crop_side_fraction
                    ),
                    "max_subject_center_offset_half_side": (
                        candidate.max_subject_center_offset_half_side
                    ),
                    "crop_side_ratio": candidate.crop_side_ratio,
                },
            },
            "input_resolution": {
                "width": candidate.source_width,
                "height": candidate.source_height,
            },
            "target_resolution": {
                "width": TARGET_WIDTH,
                "height": TARGET_HEIGHT,
            },
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {
                "id": TASK_ID,
                "name": TASK_NAME,
                "modality": TASK_MODALITY,
            },
            "source": {
                "dataset": DATASET_NAME,
                "split": candidate.split,
                "sample_id": candidate.sequence_id,
                "uri": f"{RAW_S3_PREFIX}/{candidate.split}/{candidate.sequence_id}/",
            },
            "media": {
                "input": {
                    "file": INPUT_FILENAME,
                    "width": candidate.source_width,
                    "height": candidate.source_height,
                    "fps": SOURCE_FPS,
                    "num_frames": candidate.frame_count,
                },
                "target": {
                    "file": TARGET_FILENAME,
                    "width": TARGET_WIDTH,
                    "height": TARGET_HEIGHT,
                    "fps": SOURCE_FPS,
                    "num_frames": candidate.frame_count,
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        return metadata

    def _probe_pair(
        self, sample_root: Path, candidate: Candidate
    ) -> tuple[VideoFacts, VideoFacts]:
        input_facts = probe_video(sample_root / INPUT_FILENAME, self.config.ffprobe)
        target_facts = probe_video(sample_root / TARGET_FILENAME, self.config.ffprobe)
        require_video_facts(
            input_facts,
            width=candidate.source_width,
            height=candidate.source_height,
            fps=SOURCE_FPS,
            num_frames=candidate.frame_count,
        )
        require_video_facts(
            target_facts,
            width=TARGET_WIDTH,
            height=TARGET_HEIGHT,
            fps=SOURCE_FPS,
            num_frames=candidate.frame_count,
        )
        return input_facts, target_facts

    def _decoded_pixel_audit(
        self,
        sample_root: Path,
        candidate: Candidate,
        sequence: SequenceRecord,
        windows: tuple[CropWindow, ...],
    ) -> dict[str, Any]:
        input_decoder = RawVideoDecoder(
            sample_root / INPUT_FILENAME,
            width=candidate.source_width,
            height=candidate.source_height,
            ffmpeg=self.config.ffmpeg,
        )
        target_decoder = RawVideoDecoder(
            sample_root / TARGET_FILENAME,
            width=TARGET_WIDTH,
            height=TARGET_HEIGHT,
            ffmpeg=self.config.ffmpeg,
        )
        input_max_error = 0
        target_max_error = 0
        decoded_count = 0
        try:
            for relative_index, (input_rgb, target_rgb) in enumerate(
                zip(input_decoder, target_decoder, strict=True)
            ):
                source_index = candidate.window_start + relative_index
                if source_index >= candidate.window_end:
                    raise ValueError("decoded media has more frames than source window")
                with Image.open(sequence.image_paths[source_index]) as opened:
                    source_image = opened.convert("RGB")
                if source_image.size != (
                    candidate.source_width,
                    candidate.source_height,
                ):
                    raise ValueError(
                        f"source geometry changed at frame {source_index} of "
                        f"{candidate.sequence_id}"
                    )
                expected_input_image = add_crop_guide(
                    source_image, windows[relative_index]
                )
                expected_input = np.asarray(
                    expected_input_image, dtype=np.uint8
                ).reshape(-1)
                observed_input = np.frombuffer(input_rgb, dtype=np.uint8)
                input_error = int(
                    np.max(
                        np.abs(
                            observed_input.astype(np.int16)
                            - expected_input.astype(np.int16)
                        )
                    )
                )
                expected_target_image = crop_and_resize(
                    source_image, windows[relative_index]
                )
                expected_target = np.asarray(
                    expected_target_image, dtype=np.uint8
                ).reshape(-1)
                observed_target = np.frombuffer(target_rgb, dtype=np.uint8)
                target_error = int(
                    np.max(
                        np.abs(
                            observed_target.astype(np.int16)
                            - expected_target.astype(np.int16)
                        )
                    )
                )
                input_max_error = max(input_max_error, input_error)
                target_max_error = max(target_max_error, target_error)
                decoded_count += 1
        finally:
            if input_decoder.process.poll() is None:
                input_decoder.abort()
            if target_decoder.process.poll() is None:
                target_decoder.abort()
        if decoded_count != candidate.frame_count:
            raise ValueError(
                f"decoded frame count {decoded_count} != {candidate.frame_count}"
            )
        if input_max_error > MAX_ROUNDTRIP_RGB_ERROR:
            raise ValueError(
                f"decoded Input/crop-guide RGB error {input_max_error} exceeds "
                f"{MAX_ROUNDTRIP_RGB_ERROR}"
            )
        if target_max_error > MAX_ROUNDTRIP_RGB_ERROR:
            raise ValueError(
                f"decoded Target/crop RGB error {target_max_error} exceeds "
                f"{MAX_ROUNDTRIP_RGB_ERROR}"
            )
        return {
            "decoded_frames": decoded_count,
            "input_expected_crop_guide_max_abs_rgb_error": input_max_error,
            "target_expected_crop_max_abs_rgb_error": target_max_error,
            "maximum_allowed_abs_rgb_error": MAX_ROUNDTRIP_RGB_ERROR,
        }

    def validate_sample(
        self,
        sample_root: Path,
        candidate: Candidate,
        sequence: SequenceRecord,
        windows: tuple[CropWindow, ...],
        expected_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        if not sample_root.is_dir():
            raise ValueError(f"sample directory is missing: {sample_root}")
        observed_files = {path.name for path in sample_root.iterdir() if path.is_file()}
        if observed_files != EXPECTED_SAMPLE_FILES:
            raise ValueError(
                f"sample must contain exact four-file set: {observed_files}"
            )
        for filename in EXPECTED_SAMPLE_FILES:
            path = sample_root / filename
            if path.stat().st_size <= 0:
                raise ValueError(f"sample file is empty: {path}")
        if (sample_root / PROMPT_FILENAME).read_bytes() != PROMPT_BYTES:
            raise ValueError("prompt.txt bytes differ from the frozen task Prompt")
        observed_metadata = json.loads(
            (sample_root / METADATA_FILENAME).read_text(encoding="utf-8")
        )
        if observed_metadata != expected_metadata:
            raise ValueError("metadata differs from the deterministic expected record")
        validate_metadata(
            observed_metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        framing = subject_framing_metrics(
            sequence.boxes[candidate.window_start : candidate.window_end],
            sequence.absence[candidate.window_start : candidate.window_end],
            windows,
            frame_width=sequence.width,
            frame_height=sequence.height,
        )
        if framing.uncontainable_frames or framing.subject_outside_crop_frames:
            raise ValueError(
                "subject framing audit failed: "
                f"uncontainable={framing.uncontainable_frames}, "
                f"outside_crop={framing.subject_outside_crop_frames}"
            )
        observed_motion = {
            "center_step_short_side_fraction": (
                framing.max_crop_center_step_short_side_fraction
            ),
            "center_step_crop_side_fraction": (
                framing.max_crop_center_step_crop_side_fraction
            ),
            "side_step_crop_side_fraction": (
                framing.max_crop_side_step_crop_side_fraction
            ),
        }
        motion_limits = {
            "center_step_short_side_fraction": (
                MAX_CROP_CENTER_STEP_SHORT_SIDE_FRACTION
            ),
            "center_step_crop_side_fraction": (MAX_CROP_CENTER_STEP_CROP_SIDE_FRACTION),
            "side_step_crop_side_fraction": (MAX_CROP_SIDE_STEP_CROP_SIDE_FRACTION),
        }
        violations = {
            key: {"observed": observed_motion[key], "limit": limit}
            for key, limit in motion_limits.items()
            if round(observed_motion[key], 9) > limit
        }
        if violations:
            raise ValueError(f"camera motion audit failed: {violations}")
        input_facts, target_facts = self._probe_pair(sample_root, candidate)
        pixel_audit = self._decoded_pixel_audit(
            sample_root, candidate, sequence, windows
        )
        return {
            "valid": True,
            "input_facts": input_facts.__dict__,
            "target_facts": target_facts.__dict__,
            "pixel_audit": pixel_audit,
            "framing_audit": {
                "present_frames": framing.present_frames,
                "uncontainable_frames": framing.uncontainable_frames,
                "subject_outside_crop_frames": (framing.subject_outside_crop_frames),
                "max_subject_center_offset_half_side": (
                    framing.max_subject_center_offset_half_side
                ),
                "observed_motion": observed_motion,
                "motion_limits": motion_limits,
            },
            "trajectory_sha256": trajectory_sha256(windows),
            "file_sha256": {
                filename: _sha256(sample_root / filename)
                for filename in sorted(EXPECTED_SAMPLE_FILES)
            },
            "payload_bytes": sum(
                (sample_root / filename).stat().st_size
                for filename in EXPECTED_SAMPLE_FILES
            ),
        }

    def _encode_sample(
        self,
        sample_root: Path,
        candidate: Candidate,
        sequence: SequenceRecord,
        windows: tuple[CropWindow, ...],
        metadata: dict[str, Any],
    ) -> None:
        input_encoder = RawVideoEncoder(
            sample_root / INPUT_FILENAME,
            width=candidate.source_width,
            height=candidate.source_height,
            fps=SOURCE_FPS,
            ffmpeg=self.config.ffmpeg,
        )
        target_encoder = RawVideoEncoder(
            sample_root / TARGET_FILENAME,
            width=TARGET_WIDTH,
            height=TARGET_HEIGHT,
            fps=SOURCE_FPS,
            ffmpeg=self.config.ffmpeg,
        )
        input_finished = False
        target_finished = False
        try:
            for relative_index, source_index in enumerate(
                range(candidate.window_start, candidate.window_end)
            ):
                with Image.open(sequence.image_paths[source_index]) as opened:
                    source_image = opened.convert("RGB")
                if source_image.size != (
                    candidate.source_width,
                    candidate.source_height,
                ):
                    raise ValueError(
                        f"source geometry changed at frame {source_index} of "
                        f"{candidate.sequence_id}"
                    )
                input_encoder.write(
                    add_crop_guide(source_image, windows[relative_index])
                )
                target_encoder.write(
                    crop_and_resize(source_image, windows[relative_index])
                )
            input_encoder.finish()
            input_finished = True
            target_encoder.finish()
            target_finished = True
        finally:
            if not input_finished:
                input_encoder.abort()
            if not target_finished:
                target_encoder.abort()
        (sample_root / PROMPT_FILENAME).write_bytes(PROMPT_BYTES)
        (sample_root / METADATA_FILENAME).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def generate(self, selected: tuple[Candidate, ...]) -> list[dict[str, Any]]:
        if not selected:
            raise ValueError("no candidates selected")
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        results: list[dict[str, Any]] = []
        cached_sequence_id: str | None = None
        cached_sequence: SequenceRecord | None = None
        cached_trajectory: tuple[CropWindow, ...] | None = None
        for candidate in selected:
            if candidate.sequence_id != cached_sequence_id:
                cached_sequence = self._reload_sequence(candidate)
                cached_trajectory = derive_crop_trajectory(
                    cached_sequence.boxes,
                    cached_sequence.absence,
                    frame_width=cached_sequence.width,
                    frame_height=cached_sequence.height,
                )
                cached_sequence_id = candidate.sequence_id
            if cached_sequence is None or cached_trajectory is None:
                raise AssertionError("sequence cache was not initialized")
            windows = cached_trajectory[candidate.window_start : candidate.window_end]
            if len(windows) != candidate.frame_count:
                raise ValueError("crop trajectory/window length mismatch")
            metadata = self._metadata(candidate, windows)
            output = self.config.output_root / candidate.sample_id
            if output.exists():
                audit = self.validate_sample(
                    output, candidate, cached_sequence, windows, metadata
                )
                results.append(
                    {
                        "status": "skipped-valid-existing",
                        "sample_id": candidate.sample_id,
                        "candidate_index": candidate.index,
                        "stable_key": candidate.stable_key,
                        "output": str(output),
                        "audit": audit,
                    }
                )
                continue
            with tempfile.TemporaryDirectory(
                dir=self.config.output_root,
                prefix=f".{candidate.sample_id}-",
            ) as temporary:
                temporary_root = Path(temporary)
                self._encode_sample(
                    temporary_root,
                    candidate,
                    cached_sequence,
                    windows,
                    metadata,
                )
                audit = self.validate_sample(
                    temporary_root,
                    candidate,
                    cached_sequence,
                    windows,
                    metadata,
                )
                temporary_root.rename(output)
            results.append(
                {
                    "status": "generated",
                    "sample_id": candidate.sample_id,
                    "candidate_index": candidate.index,
                    "stable_key": candidate.stable_key,
                    "output": str(output),
                    "audit": audit,
                }
            )
        return results

    def run_report(
        self,
        *,
        inventory: dict[str, Any],
        selected: tuple[Candidate, ...],
        results: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        return {
            "schema_version": "task195-generation-report/1",
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "formal": self.config.formal,
            "local_worktree_dirty": self.local_worktree_dirty,
            "ffmpeg_version": ffmpeg_version(self.config.ffmpeg),
            "generation_config": canonical_generation_config(),
            "generation_config_sha256": hashlib.sha256(
                _canonical_json_bytes(canonical_generation_config())
            ).hexdigest(),
            "source_census_summary": {
                key: value
                for key, value in inventory.items()
                if key not in {"candidates", "exclusions"}
            },
            "selected_candidate_indices": [item.index for item in selected],
            "selected_sample_ids": [item.sample_id for item in selected],
            "results": (
                None
                if results is None
                else [
                    {key: value for key, value in result.items() if key != "output"}
                    for result in results
                ]
            ),
        }

    @staticmethod
    def write_report(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        if path.exists():
            existing = path.read_text(encoding="utf-8")
            if existing == encoded:
                return
            raise FileExistsError(f"refusing to overwrite differing report: {path}")
        path.write_text(encoded, encoding="utf-8")

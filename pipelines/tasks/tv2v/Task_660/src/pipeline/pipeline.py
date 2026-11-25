from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import (
    DATASET_NAME,
    EXPECTED_RGB_FRAME_MAE_MAX,
    EXPECTED_RGB_WHOLE_MAE_MAX,
    EXPECTED_SAMPLE_FILES,
    FPS,
    FULL_SAMPLE_COUNT,
    HEIGHT,
    INPUT_CRF,
    INSTANCE_TORRENT_INFOHASH,
    LICENSE,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PRESERVED_BACKGROUND_MAE_MAX,
    PROMPT,
    RAW_S3_PREFIX,
    RGB_TORRENT_INFOHASH,
    TARGET_CRF,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    TRAIL_HISTORY_FRAMES,
    WIDTH,
    PipelineConfig,
)
from .mask import human_mask, load_instance, load_rgb, render_motion_trail
from .media import PairAudit, RawVideoDecoder, RawVideoEncoder, audit_pair
from .source import Candidate, FrameSet, PHAVSource, canonical_json_bytes, file_sha256

SAMPLE_ID = re.compile(rf"^{TASK_ID}_{TASK_NAME}_[0-9]{{9}}$")


def _git_head(repository_root: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _source_frame_set_sha256(frame_set: FrameSet, source_root: Path) -> str:
    digest = hashlib.sha256()
    for role, paths in (("rgb", frame_set.rgb), ("instance", frame_set.instance)):
        for path in paths:
            relative = path.relative_to(source_root).as_posix()
            digest.update(role.encode("ascii"))
            digest.update(b"\0")
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def _finalize_render_summary(
    *,
    num_frames: int,
    total_pixels: int,
    human_pixels: int,
    trail_pixels: int,
    outline_pixels: int,
    frames_with_trail: int,
    max_trail_age: int,
    first_frame_trail_pixels: int,
) -> dict[str, Any]:
    if human_pixels <= 0:
        raise ValueError("Source clip contains no PHAV human-label pixels")
    if outline_pixels <= 0:
        raise ValueError("Source clip produces no current-human outline pixels")
    if num_frames > 1 and trail_pixels <= 0:
        raise ValueError("Source clip produces no visible causal trail pixels")
    if first_frame_trail_pixels != 0:
        raise ValueError("First frame must not contain a historical trail")
    return {
        "num_frames": num_frames,
        "human_pixel_fraction": round(human_pixels / total_pixels, 12),
        "trail_pixel_fraction": round(trail_pixels / total_pixels, 12),
        "outline_pixel_fraction": round(outline_pixels / total_pixels, 12),
        "frames_with_visible_trail": frames_with_trail,
        "max_visible_trail_age_frames": max_trail_age,
        "first_frame_trail_pixels": first_frame_trail_pixels,
    }


class TaskPipeline:
    def __init__(self, config: PipelineConfig, source: PHAVSource):
        config.validate()
        self.config = config
        self.source = source
        status = subprocess.run(
            [
                "git",
                "-C",
                str(config.repository_root),
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
        self.local_dirty = bool(status)
        self.generation_commit = (
            resolve_clean_commit(config.repository_root)
            if config.formal
            else _git_head(config.repository_root)
        )

    def inventory(self) -> tuple[Candidate, ...]:
        return self.source.inventory()

    def inventory_report(self, candidates: tuple[Candidate, ...]) -> dict[str, Any]:
        action_counts = Counter(candidate.action_label for candidate in candidates)
        split_counts = Counter(candidate.split for candidate in candidates)
        return {
            "schema": "task660-phav-motion-trail-candidate-inventory/3",
            "candidate_count": len(candidates),
            "candidate_count_by_split": dict(sorted(split_counts.items())),
            "candidate_count_by_action": dict(sorted(action_counts.items())),
            "ordering": (
                "ascending sha256(source_id), then source_id; source_id and source "
                "inventory are immutable"
            ),
            "full_selection": "first 3000 candidates in canonical order",
            "source_inventory_sha256": self.source.inventory_sha256,
            "first_sample_id": candidates[0].sample_id if candidates else None,
            "last_sample_id": candidates[-1].sample_id if candidates else None,
        }

    @staticmethod
    def select(
        candidates: tuple[Candidate, ...],
        *,
        num_samples: int | None,
        sample_indices: tuple[int, ...] | None,
        all_samples: bool,
    ) -> tuple[Candidate, ...]:
        chosen = sum((num_samples is not None, sample_indices is not None, all_samples))
        if chosen > 1:
            raise ValueError(
                "Select at most one of --num-samples, --sample-indices, or --all-samples"
            )
        if chosen == 0:
            return candidates[: min(FULL_SAMPLE_COUNT, len(candidates))]
        if num_samples is not None:
            if num_samples <= 0 or num_samples > len(candidates):
                raise ValueError(
                    f"num_samples must be in [1, {len(candidates)}], got {num_samples}"
                )
            return candidates[:num_samples]
        if sample_indices is not None:
            by_index = {candidate.index: candidate for candidate in candidates}
            missing = [index for index in sample_indices if index not in by_index]
            if missing:
                raise ValueError(f"Unknown canonical sample indices: {missing}")
            return tuple(by_index[index] for index in sample_indices)
        return candidates

    def _render(
        self,
        frame_set: FrameSet,
        input_path: Path,
        target_path: Path,
    ) -> dict[str, Any]:
        input_encoder = RawVideoEncoder(
            input_path,
            ffmpeg=self.config.ffmpeg,
            crf=INPUT_CRF,
            num_frames=frame_set.num_frames,
        )
        target_encoder = RawVideoEncoder(
            target_path,
            ffmpeg=self.config.ffmpeg,
            crf=TARGET_CRF,
            num_frames=frame_set.num_frames,
        )
        previous_humans: deque[np.ndarray] = deque(maxlen=TRAIL_HISTORY_FRAMES)
        total_pixels = 0
        human_pixels = 0
        trail_pixels = 0
        outline_pixels = 0
        frames_with_trail = 0
        max_trail_age = 0
        first_frame_trail_pixels = -1
        try:
            for frame_index, (rgb_path, instance_path) in enumerate(
                zip(frame_set.rgb, frame_set.instance, strict=True)
            ):
                rgb = load_rgb(rgb_path)
                current_human = human_mask(load_instance(instance_path))
                target_rgb, stats = render_motion_trail(
                    rgb, current_human, tuple(previous_humans)
                )
                input_encoder.write(rgb)
                target_encoder.write(target_rgb)
                previous_humans.append(current_human)
                total_pixels += stats.total_pixels
                human_pixels += stats.human_pixels
                trail_pixels += stats.trail_pixels
                outline_pixels += stats.outline_pixels
                frames_with_trail += int(stats.trail_pixels > 0)
                max_trail_age = max(max_trail_age, stats.oldest_visible_age)
                if frame_index == 0:
                    first_frame_trail_pixels = stats.trail_pixels
            input_encoder.close()
            target_encoder.close()
        except BaseException:
            input_encoder.abort()
            target_encoder.abort()
            raise

        return _finalize_render_summary(
            num_frames=frame_set.num_frames,
            total_pixels=total_pixels,
            human_pixels=human_pixels,
            trail_pixels=trail_pixels,
            outline_pixels=outline_pixels,
            frames_with_trail=frames_with_trail,
            max_trail_age=max_trail_age,
            first_frame_trail_pixels=first_frame_trail_pixels,
        )

    def _decoded_render_audit(
        self,
        frame_set: FrameSet,
        input_path: Path,
        target_path: Path,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        input_decoder = RawVideoDecoder(
            input_path, ffmpeg=self.config.ffmpeg, num_frames=frame_set.num_frames
        )
        target_decoder = RawVideoDecoder(
            target_path, ffmpeg=self.config.ffmpeg, num_frames=frame_set.num_frames
        )
        previous_humans: deque[np.ndarray] = deque(maxlen=TRAIL_HISTORY_FRAMES)
        input_abs_sum = 0
        target_abs_sum = 0
        background_abs_sum = 0
        background_channel_count = 0
        max_input_frame_mae = 0.0
        max_target_frame_mae = 0.0
        total_pixels = 0
        human_pixels = 0
        trail_pixels = 0
        outline_pixels = 0
        overlay_pixels = 0
        frames_with_trail = 0
        max_trail_age = 0
        first_frame_trail_pixels = -1
        try:
            for frame_index, (rgb_path, instance_path) in enumerate(
                zip(frame_set.rgb, frame_set.instance, strict=True)
            ):
                source_rgb = load_rgb(rgb_path)
                current_human = human_mask(load_instance(instance_path))
                expected_target, stats = render_motion_trail(
                    source_rgb, current_human, tuple(previous_humans)
                )
                decoded_input = input_decoder.read()
                decoded_target = target_decoder.read()
                previous_humans.append(current_human)

                input_difference = np.abs(
                    decoded_input.astype(np.int16) - source_rgb.astype(np.int16)
                )
                target_difference = np.abs(
                    decoded_target.astype(np.int16) - expected_target.astype(np.int16)
                )
                input_abs_sum += int(input_difference.sum(dtype=np.uint64))
                target_abs_sum += int(target_difference.sum(dtype=np.uint64))
                max_input_frame_mae = max(
                    max_input_frame_mae, float(input_difference.mean())
                )
                max_target_frame_mae = max(
                    max_target_frame_mae, float(target_difference.mean())
                )

                overlay = np.any(expected_target != source_rgb, axis=2)
                preserved = ~overlay
                if np.any(preserved):
                    preserved_difference = np.abs(
                        decoded_target[preserved].astype(np.int16)
                        - decoded_input[preserved].astype(np.int16)
                    )
                    background_abs_sum += int(
                        preserved_difference.sum(dtype=np.uint64)
                    )
                    background_channel_count += int(preserved_difference.size)
                overlay_pixels += int(np.count_nonzero(overlay))
                total_pixels += stats.total_pixels
                human_pixels += stats.human_pixels
                trail_pixels += stats.trail_pixels
                outline_pixels += stats.outline_pixels
                frames_with_trail += int(stats.trail_pixels > 0)
                max_trail_age = max(max_trail_age, stats.oldest_visible_age)
                if frame_index == 0:
                    first_frame_trail_pixels = stats.trail_pixels
            input_decoder.close()
            target_decoder.close()
        except BaseException:
            input_decoder.abort()
            target_decoder.abort()
            raise

        channel_count = frame_set.num_frames * WIDTH * HEIGHT * 3
        input_whole_mae = input_abs_sum / channel_count
        target_whole_mae = target_abs_sum / channel_count
        background_mae = background_abs_sum / max(background_channel_count, 1)
        if input_whole_mae > EXPECTED_RGB_WHOLE_MAE_MAX:
            raise ValueError(
                f"Decoded Input whole-video MAE {input_whole_mae:.8f} exceeds "
                f"{EXPECTED_RGB_WHOLE_MAE_MAX}"
            )
        if target_whole_mae > EXPECTED_RGB_WHOLE_MAE_MAX:
            raise ValueError(
                f"Decoded Target whole-video MAE {target_whole_mae:.8f} exceeds "
                f"{EXPECTED_RGB_WHOLE_MAE_MAX}"
            )
        if max_input_frame_mae > EXPECTED_RGB_FRAME_MAE_MAX:
            raise ValueError(
                f"Decoded Input frame MAE {max_input_frame_mae:.8f} exceeds "
                f"{EXPECTED_RGB_FRAME_MAE_MAX}"
            )
        if max_target_frame_mae > EXPECTED_RGB_FRAME_MAE_MAX:
            raise ValueError(
                f"Decoded Target frame MAE {max_target_frame_mae:.8f} exceeds "
                f"{EXPECTED_RGB_FRAME_MAE_MAX}"
            )
        if background_mae > PRESERVED_BACKGROUND_MAE_MAX:
            raise ValueError(
                f"Preserved-background MAE {background_mae:.8f} exceeds "
                f"{PRESERVED_BACKGROUND_MAE_MAX}"
            )
        if overlay_pixels <= 0:
            raise ValueError("Target contains no expected outline or trail overlay")

        render_summary = _finalize_render_summary(
            num_frames=frame_set.num_frames,
            total_pixels=total_pixels,
            human_pixels=human_pixels,
            trail_pixels=trail_pixels,
            outline_pixels=outline_pixels,
            frames_with_trail=frames_with_trail,
            max_trail_age=max_trail_age,
            first_frame_trail_pixels=first_frame_trail_pixels,
        )
        decoded_audit = {
            "input_expected_rgb_mae": round(input_whole_mae, 8),
            "input_max_frame_expected_rgb_mae": round(max_input_frame_mae, 8),
            "target_expected_rgb_mae": round(target_whole_mae, 8),
            "target_max_frame_expected_rgb_mae": round(max_target_frame_mae, 8),
            "preserved_background_input_target_mae": round(background_mae, 8),
            "expected_overlay_pixel_fraction": round(
                overlay_pixels / total_pixels, 12
            ),
            "causal_history_frames": TRAIL_HISTORY_FRAMES,
            "future_frames_used": False,
        }
        return decoded_audit, render_summary

    def _metadata(
        self,
        candidate: Candidate,
        frame_set: FrameSet,
        audit: PairAudit,
        render: dict[str, Any],
        decoded_audit: dict[str, Any],
        source_frame_set_sha256: str,
        input_sha256: str,
        target_sha256: str,
    ) -> dict[str, Any]:
        optional: dict[str, Any] = {
            "source_release": {
                "relative_directory": candidate.relative_directory,
                "source_group": candidate.source_group,
                "action_label": candidate.action_label,
                "frame_id_first": frame_set.frame_ids[0],
                "frame_id_last": frame_set.frame_ids[-1],
                "source_inventory_sha256": self.source.inventory_sha256,
                "source_frame_set_sha256": source_frame_set_sha256,
                "rgb_torrent_infohash": RGB_TORRENT_INFOHASH,
                "instance_torrent_infohash": INSTANCE_TORRENT_INFOHASH,
            },
            "visible_motion_summary": render,
            "output_integrity": {
                "input_sha256": input_sha256,
                "target_sha256": target_sha256,
                "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
                "decoded_render_audit": decoded_audit,
                "input_media": audit.input.as_dict(),
                "target_media": audit.target.as_dict(),
            },
            "license_and_attribution": {
                "source_license": LICENSE,
                "commercial_use_allowed": False,
                "share_alike_required": True,
                "attribution": (
                    "C. R. de Souza, A. Gaidon, Y. Cabon, and A. M. Lopez, PHAV, 2017"
                ),
            },
        }
        metadata: dict[str, Any] = {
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
                "sample_id": candidate.source_id,
                "uri": RAW_S3_PREFIX + candidate.relative_directory,
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "fps": FPS,
                    "num_frames": frame_set.num_frames,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "fps": FPS,
                    "num_frames": frame_set.num_frames,
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        return metadata

    @staticmethod
    def _exact_four_files(destination: Path) -> None:
        if not destination.is_dir():
            raise FileExistsError(f"Sample output path is not a directory: {destination}")
        entries = list(destination.iterdir())
        files = {entry.name for entry in entries if entry.is_file()}
        if files != EXPECTED_SAMPLE_FILES or any(entry.is_dir() for entry in entries):
            raise FileExistsError(
                f"Sample is not an exact four-file directory: {destination}"
            )

    def audit_candidate_output(
        self,
        destination: Path,
        candidate: Candidate,
    ) -> dict[str, Any]:
        self._exact_four_files(destination)
        if (destination / "prompt.txt").read_bytes() != PROMPT.encode("utf-8"):
            raise FileExistsError(f"Prompt differs from canonical text: {destination}")
        observed = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            observed,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        if observed["source"]["sample_id"] != candidate.source_id:
            raise FileExistsError(f"Metadata source identity differs: {destination}")
        frame_set = self.source.frame_set(candidate)
        source_frame_set_sha256 = _source_frame_set_sha256(
            frame_set, self.config.source_root
        )
        input_path = destination / "input_video.mp4"
        target_path = destination / "target_video.mp4"
        input_sha256 = file_sha256(input_path)
        target_sha256 = file_sha256(target_path)
        audit = audit_pair(
            input_path,
            target_path,
            ffprobe=self.config.ffprobe,
            expected_frames=frame_set.num_frames,
        )
        decoded_audit, render = self._decoded_render_audit(
            frame_set, input_path, target_path
        )
        expected = self._metadata(
            candidate,
            frame_set,
            audit,
            render,
            decoded_audit,
            source_frame_set_sha256,
            input_sha256,
            target_sha256,
        )
        if observed != expected:
            raise FileExistsError(f"Existing Metadata differs: {destination}")
        return {
            "sample_id": candidate.sample_id,
            "stable_key": candidate.stable_key,
            "source_frame_set_sha256": source_frame_set_sha256,
            "input_sha256": input_sha256,
            "target_sha256": target_sha256,
            "media_audit": audit.as_dict(),
            "decoded_render_audit": decoded_audit,
            "render": render,
        }

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        if not SAMPLE_ID.fullmatch(candidate.sample_id):
            raise ValueError(f"Invalid canonical sample ID: {candidate.sample_id}")
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            result = self.audit_candidate_output(destination, candidate)
            return {"status": "resumed", "output": str(destination), **result}

        temporary = self.config.output_root / f".{candidate.sample_id}.tmp"
        if temporary.exists():
            raise FileExistsError(f"Temporary output collision: {temporary}")
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        temporary.mkdir()
        try:
            frame_set = self.source.frame_set(candidate)
            source_frame_set_sha256 = _source_frame_set_sha256(
                frame_set, self.config.source_root
            )
            input_path = temporary / "input_video.mp4"
            target_path = temporary / "target_video.mp4"
            render = self._render(frame_set, input_path, target_path)
            input_sha256 = file_sha256(input_path)
            target_sha256 = file_sha256(target_path)
            audit = audit_pair(
                input_path,
                target_path,
                ffprobe=self.config.ffprobe,
                expected_frames=frame_set.num_frames,
            )
            decoded_audit, audited_render = self._decoded_render_audit(
                frame_set, input_path, target_path
            )
            if render != audited_render:
                raise ValueError("Independent decoded audit changed render summary")
            (temporary / "prompt.txt").write_bytes(PROMPT.encode("utf-8"))
            metadata = self._metadata(
                candidate,
                frame_set,
                audit,
                render,
                decoded_audit,
                source_frame_set_sha256,
                input_sha256,
                target_sha256,
            )
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            self._exact_four_files(temporary)
            temporary.rename(destination)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return {
            "status": "generated",
            "sample_id": candidate.sample_id,
            "stable_key": candidate.stable_key,
            "output": str(destination),
            "source_frame_set_sha256": source_frame_set_sha256,
            "input_sha256": input_sha256,
            "target_sha256": target_sha256,
            "media_audit": audit.as_dict(),
            "decoded_render_audit": decoded_audit,
            "render": render,
        }

    def generate(
        self, candidates: tuple[Candidate, ...]
    ) -> tuple[dict[str, Any], ...]:
        return tuple(self.generate_one(candidate) for candidate in candidates)

    def audit_output_root(
        self,
        candidates: tuple[Candidate, ...],
        *,
        expect_count: int | None = None,
    ) -> dict[str, Any]:
        if not self.config.output_root.is_dir():
            raise FileNotFoundError(f"Output root not found: {self.config.output_root}")
        by_id = {candidate.sample_id: candidate for candidate in candidates}
        entries = sorted(self.config.output_root.iterdir(), key=lambda path: path.name)
        if any(not entry.is_dir() for entry in entries):
            raise ValueError("Output root must contain sample directories only")
        if expect_count is not None and len(entries) != expect_count:
            raise ValueError(f"Expected {expect_count} sample directories, got {len(entries)}")
        unknown = [entry.name for entry in entries if entry.name not in by_id]
        if unknown:
            raise ValueError(f"Unknown sample directories: {unknown[:10]}")
        results = [
            self.audit_candidate_output(entry, by_id[entry.name]) for entry in entries
        ]
        commits = {
            json.loads((entry / "metadata.json").read_text(encoding="utf-8"))[
                "pipeline"
            ]["commit"]
            for entry in entries
        }
        if entries and commits != {self.generation_commit}:
            raise ValueError(f"Mixed or false generation commits: {sorted(commits)}")
        return {
            "schema": "task660-motion-trail-output-audit/3",
            "valid": True,
            "sample_count": len(results),
            "generation_commit": self.generation_commit,
            "source_inventory_sha256": self.source.inventory_sha256,
            "sample_ids": [result["sample_id"] for result in results],
        }

    @staticmethod
    def write_report(path: Path, report: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = canonical_json_bytes(report)
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        if not path.exists():
            path.write_bytes(payload)

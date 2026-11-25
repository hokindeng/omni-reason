"""Task 311 selection, grouped rendering, packaging, and task-specific audit."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .composite_raw import load_inventory
from .config import (
    BANNER_HEIGHT,
    BANNER_RGB,
    BANNER_TOP,
    DATASET_NAME,
    ENCODER_PRESET,
    EXPECTED_SAMPLE_FILES,
    INPUT_ENCODER_CRF,
    MAX_ANSWER_WORDS,
    MAX_BANNER_RENDER_P99_RGB_ERROR,
    MAX_OUTSIDE_BANNER_MEAN_RGB_ERROR,
    MAX_OUTSIDE_BANNER_P999_RGB_ERROR,
    MAX_OUTSIDE_BANNER_P99_RGB_ERROR,
    MAX_QUESTIONS_PER_VIDEO,
    MIN_CHANGED_BANNER_PIXELS_PER_FRAME,
    OUTPUT_FPS,
    OUTPUT_HEIGHT,
    OUTPUT_PIXEL_FORMAT,
    OUTPUT_WIDTH,
    OVERLAY_SPEC_VERSION,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE_SHA256,
    QUESTION_TYPE_LABELS,
    TARGET_ENCODER_CRF,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    TEXT_FONT,
    TEXT_FONT_SIZE,
    TEXT_MARGIN_X,
    prompt_for_question,
    PipelineConfig,
)
from .render import (
    NativeFrameDecoder,
    RawVideoEncoder,
    SourceMediaFacts,
    answer_text_box,
    banner_mask,
    draw_answer_banner,
    encode_targets_from_model_input,
    normalize_frame,
    output_frame_count,
    probe_output,
    probe_source,
    selected_source_indices,
)
from .source import Candidate, NExTQASource, sha256_file
from .source_screening import ELIGIBLE_DECISION, load_source_screening


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _write_new(path: Path, value: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())


def _percentile_from_histogram(histogram: np.ndarray, quantile: float) -> int:
    if histogram.shape != (256,) or histogram.sum() <= 0:
        raise ValueError("RGB error histogram must contain observations")
    target = int(np.ceil(float(histogram.sum()) * quantile))
    cumulative = np.cumsum(histogram)
    return int(np.searchsorted(cumulative, max(1, target), side="left"))


class Task311Pipeline:
    def __init__(self, config: PipelineConfig, source: NExTQASource):
        config.validate()
        self.config = config
        self.source = source
        if config.formal:
            self.generation_commit = resolve_clean_commit(config.repository_root)
            self.local_dirty = False
        else:
            self.generation_commit = subprocess.run(
                ["git", "-C", str(config.repository_root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.strip()
            self.local_dirty = bool(
                subprocess.run(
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
            )
        self._raw_manifest, self._raw_inventory = self._load_raw_inventory(
            config.raw_inventory_path
        )
        if config.source_screening_path is not None:
            loaded_screening = load_source_screening(
                config.source_screening_path,
                raw_inventory=self._raw_manifest,
            )
            if (
                source.source_screening is None
                or source.source_screening.screening_sha256
                != loaded_screening.screening_sha256
            ):
                raise ValueError(
                    "Pipeline source and source-screening report binding differ"
                )
        if config.formal and source.source_screening is None:
            raise ValueError("Formal generation requires source-screened candidates")

    @staticmethod
    def _load_raw_inventory(
        path: Path | None,
    ) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
        if path is None:
            return None, {}
        value = load_inventory(path)
        objects = value.get("videos")
        if not isinstance(objects, list):
            raise ValueError("Raw inventory videos must be a list")
        result: dict[str, dict[str, Any]] = {}
        for item in objects:
            if not isinstance(item, dict) or not isinstance(
                item.get("logical_member"), str
            ):
                raise ValueError("Malformed Raw video inventory record")
            key = item["logical_member"]
            if key in result:
                raise ValueError(f"Duplicate Raw logical member: {key}")
            result[key] = item
        return value, result

    def candidates(self) -> tuple[Candidate, ...]:
        return self.source.candidates()

    @staticmethod
    def select(
        candidates: tuple[Candidate, ...],
        *,
        num_samples: int | None = None,
        sample_indices: tuple[int, ...] | None = None,
        all_samples: bool = False,
    ) -> tuple[Candidate, ...]:
        choices = sum(
            value is not None and value is not False
            for value in (num_samples, sample_indices, all_samples)
        )
        if choices != 1:
            raise ValueError(
                "Select exactly one of num_samples, sample_indices, or all_samples"
            )
        if num_samples is not None:
            if not 0 < num_samples <= len(candidates):
                raise ValueError("num_samples is outside the candidate inventory")
            return candidates[:num_samples]
        if sample_indices is not None:
            if (
                not sample_indices
                or min(sample_indices) < 0
                or len(sample_indices) != len(set(sample_indices))
            ):
                raise ValueError("sample_indices must be unique and non-negative")
            by_ordinal = {candidate.ordinal: candidate for candidate in candidates}
            missing = sorted(set(sample_indices) - set(by_ordinal))
            if missing:
                raise ValueError(f"Unknown sample indices: {missing}")
            return tuple(by_ordinal[index] for index in sorted(sample_indices))
        return candidates

    def inventory_report(self) -> dict[str, Any]:
        report = self.source.inventory_report()
        report["prompt_template_sha256"] = PROMPT_TEMPLATE_SHA256
        report["normalization"] = {
            "width": OUTPUT_WIDTH,
            "height": OUTPUT_HEIGHT,
            "fps": OUTPUT_FPS,
            "crop": False,
            "padding": "symmetric black",
            "audio": "removed from Input and Target",
            "source_frame_sampling": "floor(j * source_num_frames / output_num_frames)",
        }
        report["overlay"] = {
            "spec_version": OVERLAY_SPEC_VERSION,
            "rectangle_xyxy": [0, BANNER_TOP, OUTPUT_WIDTH, OUTPUT_HEIGHT],
            "height": BANNER_HEIGHT,
            "background_rgb": list(BANNER_RGB),
            "font": TEXT_FONT,
            "font_size": TEXT_FONT_SIZE,
            "text_alignment": "single-line centered",
            "answer_visible_frames": "all",
        }
        report["encoder"] = {
            "codec": "libx264",
            "preset": ENCODER_PRESET,
            "input_crf": INPUT_ENCODER_CRF,
            "target_crf": TARGET_ENCODER_CRF,
            "pixel_format": OUTPUT_PIXEL_FORMAT,
            "threads": 1,
            "b_frames": 0,
            "target_canvas": "decoded final input_video.mp4",
        }
        report["report_sha256"] = hashlib.sha256(_canonical_bytes(report)).hexdigest()
        return report

    @staticmethod
    def write_report(path: Path, report: dict[str, Any]) -> None:
        payload = json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ).encode("utf-8") + b"\n"
        if path.exists():
            if path.read_bytes() != payload:
                raise FileExistsError(f"Refusing to overwrite different report: {path}")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_new(path, payload)

    def _raw_record(self, candidate: Candidate) -> dict[str, Any]:
        record = self._raw_inventory.get(candidate.source_member)
        local_sha256 = sha256_file(candidate.video_path)
        if record is None:
            if self.config.formal:
                raise ValueError(
                    f"Formal Raw inventory lacks {candidate.source_member}"
                )
            return {
                "logical_member": candidate.source_member,
                "backend": "local_unstaged_engineering_source",
                "bytes": candidate.video_path.stat().st_size,
                "sha256": local_sha256,
                "version_id": None,
                "uri": f"{self.config.raw_s3_prefix}/{candidate.source_member}",
            }
        required = {
            "logical_member",
            "backend",
            "bytes",
            "sha256",
            "uri",
            "version_id",
        }
        if not required.issubset(record):
            raise ValueError(f"Incomplete Raw inventory record: {candidate.source_member}")
        if int(record["bytes"]) != candidate.video_path.stat().st_size:
            raise ValueError(f"Raw byte count mismatch: {candidate.source_member}")
        if record["sha256"] != local_sha256:
            raise ValueError(f"Raw SHA-256 mismatch: {candidate.source_member}")
        if self.config.formal and not record["version_id"]:
            raise ValueError(f"Raw VersionId is missing: {candidate.source_member}")
        screening = self.source.screening_record(candidate.video_id)
        if screening is not None and (
            screening["decision"] != ELIGIBLE_DECISION
            or screening["logical_member"] != candidate.source_member
            or screening["raw_sha256"] != local_sha256
            or screening["raw_backend"] != record["backend"]
        ):
            raise ValueError(
                f"Source-screening decision/Raw binding differs: {candidate.source_member}"
            )
        return record

    def _facts(
        self,
        candidate: Candidate,
    ) -> tuple[SourceMediaFacts, int, tuple[int, ...]]:
        source_media = probe_source(self.config.ffprobe, candidate.video_path)
        annotation = candidate.annotation
        if (
            source_media.width != annotation.width
            or source_media.height != annotation.height
            or source_media.num_frames != annotation.frame_count
        ):
            raise ValueError(
                f"Official media facts disagree for {candidate.source_member}: "
                f"decoded={(source_media.width, source_media.height, source_media.num_frames)} "
                f"annotation={(annotation.width, annotation.height, annotation.frame_count)}"
            )
        frames = output_frame_count(source_media)
        indices = selected_source_indices(source_media.num_frames, frames)
        return source_media, frames, indices

    def _metadata(
        self,
        candidate: Candidate,
        source_media: SourceMediaFacts,
        output_frames: int,
        source_indices: tuple[int, ...],
        raw_record: dict[str, Any],
    ) -> dict[str, Any]:
        annotation = candidate.annotation
        prompt = prompt_for_question(annotation.question)
        text_box = answer_text_box(annotation.answer)
        screening = self.source.screening_record(candidate.video_id)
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
                "split": annotation.split,
                "sample_id": annotation.source_annotation_id,
                "uri": raw_record["uri"],
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": OUTPUT_WIDTH,
                    "height": OUTPUT_HEIGHT,
                    "fps": OUTPUT_FPS,
                    "num_frames": output_frames,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": OUTPUT_WIDTH,
                    "height": OUTPUT_HEIGHT,
                    "fps": OUTPUT_FPS,
                    "num_frames": output_frames,
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "optional": {
                "video_id": annotation.video_id,
                "vidor_relative_id": candidate.vidor_relative_id,
                "question": annotation.question,
                "answer": annotation.answer,
                "question_id": annotation.qid,
                "question_type": annotation.question_type,
                "question_type_label": QUESTION_TYPE_LABELS[annotation.question_type],
                "question_family": annotation.question_family,
                "official_csv_source_line": annotation.source_line,
                "answer_word_count": len(annotation.answer.split()),
                "annotation_authority": (
                    "official human-authored NExT-QA Open-Ended answer; no VLM answer"
                ),
                "selection": {
                    "max_questions_per_video": MAX_QUESTIONS_PER_VIDEO,
                    "max_answer_words": MAX_ANSWER_WORDS,
                    "question_duplicate_policy": (
                        "exclude every row in an exact normalized-question duplicate group"
                    ),
                },
                "raw": {
                    "logical_member": raw_record["logical_member"],
                    "backend": raw_record["backend"],
                    "bytes": int(raw_record["bytes"]),
                    "sha256": raw_record["sha256"],
                    "version_id": raw_record.get("version_id"),
                    "archive_member": raw_record.get("archive_member"),
                },
                "source_text_screening": (
                    {
                        "status": "NOT_APPLIED_ENGINEERING_ONLY",
                    }
                    if screening is None
                    else {
                        "status": "PASS",
                        "decision": screening["decision"],
                        "reason_codes": screening["reason_codes"],
                        "raw_sha256": screening["raw_sha256"],
                        "decoded_frames": screening["decoded_frames"],
                        "sampled_frames": screening["sampled_frames"],
                        "recorded_detection_count": screening[
                            "recorded_detection_count"
                        ],
                        "screening_generation_commit": (
                            self.source.source_screening.generation_commit
                        ),
                        "screening_config_sha256": (
                            self.source.source_screening.screening_config_sha256
                        ),
                        "screening_sha256": (
                            self.source.source_screening.screening_sha256
                        ),
                    }
                ),
                "source_media": {
                    "width": source_media.width,
                    "height": source_media.height,
                    "fps": source_media.fps,
                    "fps_fraction": source_media.fps_fraction,
                    "num_frames": source_media.num_frames,
                },
                "normalization": {
                    "width": OUTPUT_WIDTH,
                    "height": OUTPUT_HEIGHT,
                    "fps": OUTPUT_FPS,
                    "crop": False,
                    "padding_rgb": [0, 0, 0],
                    "audio_removed": True,
                    "selected_source_indices_sha256": hashlib.sha256(
                        _canonical_bytes(source_indices)
                    ).hexdigest(),
                },
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "overlay": {
                    "spec_version": OVERLAY_SPEC_VERSION,
                    "position": "bottom",
                    "allowed_rectangle_xyxy": [
                        0,
                        BANNER_TOP,
                        OUTPUT_WIDTH,
                        OUTPUT_HEIGHT,
                    ],
                    "background_rgb": list(BANNER_RGB),
                    "font": TEXT_FONT,
                    "font_size": TEXT_FONT_SIZE,
                    "text_margin_x": TEXT_MARGIN_X,
                    "text_bbox_unpositioned_xyxy": list(text_box),
                    "answer_visible_start_frame": 0,
                    "answer_visible_end_frame_inclusive": output_frames - 1,
                },
                "model_visible_assets": ["input_video.mp4", "prompt.txt"],
                "audit_only_answer_metadata": True,
            },
            "identity": {"sample_fingerprint": ""},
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
    def _error_metrics(histogram: np.ndarray, total: int, total_error: int) -> dict[str, Any]:
        return {
            "mean": total_error / total,
            "p99": _percentile_from_histogram(histogram, 0.99),
            "p999": _percentile_from_histogram(histogram, 0.999),
            "max": int(np.flatnonzero(histogram)[-1]),
        }

    def _validate_media(
        self,
        input_path: Path,
        target_path: Path,
        *,
        answer: str,
        expected_frames: int,
    ) -> dict[str, Any]:
        input_probe = probe_output(self.config.ffprobe, input_path)
        target_probe = probe_output(self.config.ffprobe, target_path)
        expected_probe = {
            "codec_name": "h264",
            "pixel_format": OUTPUT_PIXEL_FORMAT,
            "width": OUTPUT_WIDTH,
            "height": OUTPUT_HEIGHT,
            "fps": OUTPUT_FPS,
            "num_frames": expected_frames,
        }
        for role, probe in (("input", input_probe), ("target", target_probe)):
            for key, expected in expected_probe.items():
                if probe.get(key) != expected:
                    raise ValueError(f"{role} {key} {probe.get(key)!r} != {expected!r}")

        facts = SourceMediaFacts(
            width=OUTPUT_WIDTH,
            height=OUTPUT_HEIGHT,
            fps_fraction=f"{int(OUTPUT_FPS)}/1",
            fps=OUTPUT_FPS,
            num_frames=expected_frames,
        )
        mask = banner_mask()
        outside_hist = np.zeros(256, dtype=np.int64)
        banner_render_hist = np.zeros(256, dtype=np.int64)
        outside_total = 0
        outside_sum = 0
        banner_total = 0
        banner_sum = 0
        minimum_changed_banner_pixels = OUTPUT_WIDTH * BANNER_HEIGHT
        decoded = 0
        input_frames = NativeFrameDecoder(self.config.ffmpeg, input_path, facts)
        target_frames = NativeFrameDecoder(self.config.ffmpeg, target_path, facts)
        for input_frame, target_frame in itertools.zip_longest(input_frames, target_frames):
            if input_frame is None or target_frame is None:
                raise ValueError("Input/Target decoded frame counts differ")
            expected_target = draw_answer_banner(input_frame, answer)
            pair_error = np.abs(
                target_frame.astype(np.int16) - input_frame.astype(np.int16)
            ).astype(np.uint8)
            render_error = np.abs(
                target_frame.astype(np.int16) - expected_target.astype(np.int16)
            ).astype(np.uint8)
            outside_values = pair_error[~mask].reshape(-1)
            banner_values = render_error[mask].reshape(-1)
            outside_hist += np.bincount(outside_values, minlength=256)
            banner_render_hist += np.bincount(banner_values, minlength=256)
            outside_total += int(outside_values.size)
            outside_sum += int(outside_values.sum(dtype=np.int64))
            banner_total += int(banner_values.size)
            banner_sum += int(banner_values.sum(dtype=np.int64))
            changed_banner_pixels = int(np.any(pair_error[mask] > 0, axis=1).sum())
            minimum_changed_banner_pixels = min(
                minimum_changed_banner_pixels,
                changed_banner_pixels,
            )
            decoded += 1
        if decoded != expected_frames:
            raise ValueError(f"Decoded {decoded} frames; expected {expected_frames}")
        outside = self._error_metrics(outside_hist, outside_total, outside_sum)
        banner_render = self._error_metrics(
            banner_render_hist, banner_total, banner_sum
        )
        blockers: list[str] = []
        if outside["mean"] > MAX_OUTSIDE_BANNER_MEAN_RGB_ERROR:
            blockers.append("OUTSIDE_BANNER_MEAN_RGB_ERROR")
        if outside["p99"] > MAX_OUTSIDE_BANNER_P99_RGB_ERROR:
            blockers.append("OUTSIDE_BANNER_P99_RGB_ERROR")
        if outside["p999"] > MAX_OUTSIDE_BANNER_P999_RGB_ERROR:
            blockers.append("OUTSIDE_BANNER_P999_RGB_ERROR")
        if banner_render["p99"] > MAX_BANNER_RENDER_P99_RGB_ERROR:
            blockers.append("BANNER_RENDER_P99_RGB_ERROR")
        if minimum_changed_banner_pixels < MIN_CHANGED_BANNER_PIXELS_PER_FRAME:
            blockers.append("ANSWER_NOT_VISIBLE_EVERY_FRAME")
        if blockers:
            raise ValueError(
                f"Task 311 media audit blockers {blockers}: "
                f"outside={outside}, banner_render={banner_render}, "
                f"min_changed_banner_pixels={minimum_changed_banner_pixels}"
            )
        return {
            "status": "PASS",
            "decoded_frames": decoded,
            "answer_visible_frames": decoded,
            "minimum_changed_banner_pixels_per_frame": minimum_changed_banner_pixels,
            "outside_banner_rgb_error": outside,
            "banner_render_rgb_error": banner_render,
            "input_probe": input_probe,
            "target_probe": target_probe,
        }

    @staticmethod
    def _validate_package_identity(
        destination: Path,
        *,
        metadata: dict[str, Any],
        prompt: str,
    ) -> None:
        if not destination.is_dir():
            raise FileExistsError(f"Existing sample path is not a directory: {destination}")
        actual = {path.name for path in destination.iterdir()}
        if actual != EXPECTED_SAMPLE_FILES:
            raise FileExistsError(
                f"Existing sample has unexpected package files: {destination}"
            )
        if (destination / "prompt.txt").read_bytes() != prompt.encode("utf-8"):
            raise FileExistsError(f"Existing prompt differs: {destination}")
        current = json.loads((destination / "metadata.json").read_text("utf-8"))
        if current != metadata:
            raise FileExistsError(f"Existing metadata differs: {destination}")

    def _validate_existing(
        self,
        destination: Path,
        *,
        metadata: dict[str, Any],
        prompt: str,
        answer: str,
        expected_frames: int,
    ) -> dict[str, Any]:
        self._validate_package_identity(
            destination,
            metadata=metadata,
            prompt=prompt,
        )
        media = self._validate_media(
            destination / "input_video.mp4",
            destination / "target_video.mp4",
            answer=answer,
            expected_frames=expected_frames,
        )
        return {"status": "SKIPPED_EXACT", "media": media}

    def _prepare(
        self,
        candidate: Candidate,
    ) -> tuple[SourceMediaFacts, int, tuple[int, ...], dict[str, Any], str]:
        source_media, frames, indices = self._facts(candidate)
        raw_record = self._raw_record(candidate)
        metadata = self._metadata(candidate, source_media, frames, indices, raw_record)
        prompt = prompt_for_question(candidate.annotation.question)
        return source_media, frames, indices, metadata, prompt

    def _generate_video_group(self, candidates: tuple[Candidate, ...]) -> list[dict[str, Any]]:
        if not candidates:
            return []
        first = candidates[0]
        if any(
            (candidate.split, candidate.video_id) != (first.split, first.video_id)
            for candidate in candidates
        ):
            raise ValueError("Grouped generation requires one official video")
        prepared = [(candidate, *self._prepare(candidate)) for candidate in candidates]
        source_media, frames, indices = prepared[0][1:4]
        for item in prepared[1:]:
            if item[1:4] != (source_media, frames, indices):
                raise ValueError("Candidates from one video produced different media facts")

        results: list[dict[str, Any]] = []
        missing: list[tuple[Any, ...]] = []
        for item in prepared:
            candidate, _, candidate_frames, _, metadata, prompt = item
            destination = self.config.output_root / candidate.sample_id
            if destination.exists():
                existing = self._validate_existing(
                    destination,
                    metadata=metadata,
                    prompt=prompt,
                    answer=candidate.annotation.answer,
                    expected_frames=candidate_frames,
                )
                results.append(
                    {
                        "status": existing["status"],
                        "sample_id": candidate.sample_id,
                        "source_sample_id": candidate.source_sample_id,
                        "output": str(destination),
                        "media": existing["media"],
                    }
                )
            else:
                missing.append(item)
        if not missing:
            return sorted(results, key=lambda row: row["sample_id"])

        self.config.output_root.mkdir(parents=True, exist_ok=True)
        group_temp = Path(
            tempfile.mkdtemp(
                prefix=f".{TASK_ID}-{first.video_id}-",
                dir=self.config.output_root,
            )
        )
        shared_input = group_temp / "shared-input.mp4"
        target_paths = {
            item[0].sample_id: group_temp / f"{item[0].sample_id}-target.mp4"
            for item in missing
        }
        input_encoder = RawVideoEncoder(
            self.config.ffmpeg,
            shared_input,
            role="input",
        )
        positions: dict[int, list[int]] = {}
        for output_index, source_index in enumerate(indices):
            positions.setdefault(source_index, []).append(output_index)
        written = 0
        try:
            for source_index, frame in enumerate(
                NativeFrameDecoder(self.config.ffmpeg, first.video_path, source_media)
            ):
                output_positions = positions.get(source_index, [])
                if not output_positions:
                    continue
                normalized = normalize_frame(frame)
                for _ in output_positions:
                    input_encoder.write(normalized)
                    written += 1
            if written != len(indices):
                raise ValueError(f"Encoded {written} frames; expected {len(indices)}")
            input_encoder.finish()
            model_input_facts = SourceMediaFacts(
                width=OUTPUT_WIDTH,
                height=OUTPUT_HEIGHT,
                fps_fraction=f"{int(OUTPUT_FPS)}/1",
                fps=OUTPUT_FPS,
                num_frames=frames,
            )
            encode_targets_from_model_input(
                self.config.ffmpeg,
                shared_input,
                model_input_facts,
                {
                    item[0].sample_id: (
                        item[0].annotation.answer,
                        target_paths[item[0].sample_id],
                    )
                    for item in missing
                },
            )

            for item in missing:
                candidate, _, candidate_frames, _, metadata, prompt = item
                sample_temp = group_temp / candidate.sample_id
                sample_temp.mkdir()
                os.link(shared_input, sample_temp / "input_video.mp4")
                os.replace(
                    target_paths[candidate.sample_id],
                    sample_temp / "target_video.mp4",
                )
                _write_new(sample_temp / "prompt.txt", prompt.encode("utf-8"))
                _write_new(
                    sample_temp / "metadata.json",
                    json.dumps(
                        metadata,
                        ensure_ascii=False,
                        indent=2,
                        separators=(",", ": "),
                    ).encode("utf-8")
                    + b"\n",
                )
                media = self._validate_media(
                    sample_temp / "input_video.mp4",
                    sample_temp / "target_video.mp4",
                    answer=candidate.annotation.answer,
                    expected_frames=candidate_frames,
                )
                destination = self.config.output_root / candidate.sample_id
                os.rename(sample_temp, destination)
                results.append(
                    {
                        "status": "CREATED",
                        "sample_id": candidate.sample_id,
                        "source_sample_id": candidate.source_sample_id,
                        "output": str(destination),
                        "media": media,
                    }
                )
        except BaseException:
            input_encoder.terminate()
            raise
        finally:
            shutil.rmtree(group_temp, ignore_errors=True)
        return sorted(results, key=lambda row: row["sample_id"])

    def generate(self, candidates: Iterable[Candidate]) -> tuple[dict[str, Any], ...]:
        ordered = tuple(sorted(candidates, key=lambda candidate: candidate.ordinal))
        if len({candidate.ordinal for candidate in ordered}) != len(ordered):
            raise ValueError("Duplicate candidate ordinal")
        results: list[dict[str, Any]] = []
        for _, iterator in itertools.groupby(
            ordered,
            key=lambda candidate: (candidate.split, candidate.video_id),
        ):
            results.extend(self._generate_video_group(tuple(iterator)))
        return tuple(sorted(results, key=lambda row: row["sample_id"]))

    def audit_outputs(
        self,
        candidates: Iterable[Candidate],
        *,
        validated_results: Iterable[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        result_by_sample: dict[str, dict[str, Any]] | None = None
        if validated_results is not None:
            results = tuple(validated_results)
            result_by_sample = {result["sample_id"]: result for result in results}
            if len(result_by_sample) != len(results):
                raise ValueError("Prevalidated generation results repeat a sample ID")
        rows: list[dict[str, Any]] = []
        fingerprints: set[str] = set()
        annotation_ids: set[str] = set()
        for candidate in sorted(candidates, key=lambda item: item.ordinal):
            _, frames, _, metadata, prompt = self._prepare(candidate)
            destination = self.config.output_root / candidate.sample_id
            if result_by_sample is None:
                result = self._validate_existing(
                    destination,
                    metadata=metadata,
                    prompt=prompt,
                    answer=candidate.annotation.answer,
                    expected_frames=frames,
                )
                media = result["media"]
            else:
                generated = result_by_sample.get(candidate.sample_id)
                if (
                    generated is None
                    or generated.get("source_sample_id") != candidate.source_sample_id
                    or generated.get("media", {}).get("status") != "PASS"
                    or generated["media"].get("decoded_frames") != frames
                ):
                    raise ValueError(
                        f"Prevalidated result differs: {candidate.sample_id}"
                    )
                self._validate_package_identity(
                    destination,
                    metadata=metadata,
                    prompt=prompt,
                )
                media = generated["media"]
            fingerprint = metadata["identity"]["sample_fingerprint"]
            if fingerprint in fingerprints:
                raise ValueError(f"Duplicate logical fingerprint: {fingerprint}")
            if candidate.source_sample_id in annotation_ids:
                raise ValueError(
                    f"Duplicate source annotation identity: {candidate.source_sample_id}"
                )
            fingerprints.add(fingerprint)
            annotation_ids.add(candidate.source_sample_id)
            files = {
                name: {
                    "bytes": (self.config.output_root / candidate.sample_id / name).stat().st_size,
                    "sha256": sha256_file(
                        self.config.output_root / candidate.sample_id / name
                    ),
                }
                for name in sorted(EXPECTED_SAMPLE_FILES)
            }
            rows.append(
                {
                    "sample_id": candidate.sample_id,
                    "ordinal": candidate.ordinal,
                    "source_sample_id": candidate.source_sample_id,
                    "video_id": candidate.video_id,
                    "split": candidate.split,
                    "question_family": candidate.annotation.question_family,
                    "question_type": candidate.annotation.question_type,
                    "answer_word_count": len(candidate.annotation.answer.split()),
                    "logical_fingerprint": fingerprint,
                    "media": media,
                    "files": files,
                }
            )
        inventory = [
            {"path": f"{row['sample_id']}/{name}", **facts}
            for row in rows
            for name, facts in sorted(row["files"].items())
        ]
        if result_by_sample is not None and set(result_by_sample) != {
            row["sample_id"] for row in rows
        }:
            raise ValueError("Prevalidated results contain an unexpected sample")
        report: dict[str, Any] = {
            "schema": "task311-output-audit/1",
            "status": "PASS",
            "formal": self.config.formal,
            "generation_commit": self.generation_commit,
            "source_inventory_sha256": self.inventory_report()["inventory_sha256"],
            "sample_count": len(rows),
            "object_count": len(inventory),
            "byte_count": sum(item["bytes"] for item in inventory),
            "split_counts": dict(sorted(Counter(row["split"] for row in rows).items())),
            "question_family_counts": dict(
                sorted(Counter(row["question_family"] for row in rows).items())
            ),
            "question_type_counts": dict(
                sorted(Counter(row["question_type"] for row in rows).items())
            ),
            "rows": rows,
            "inventory": inventory,
            "inventory_sha256": hashlib.sha256(_canonical_bytes(inventory)).hexdigest(),
        }
        report["audit_sha256"] = hashlib.sha256(_canonical_bytes(report)).hexdigest()
        return report

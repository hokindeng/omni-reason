"""Deterministic SA-V segmentation-mask correction sample generation."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

import cv2
import numpy as np
import pycocotools.mask as mask_util
from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import (
    ANNOTATION_STRIDE,
    MAX_RGB_COLOR_CONVERSION_ERROR,
    NOISE_MODES,
    OVERLAY_ALPHA_DENOMINATOR,
    OVERLAY_ALPHA_NUMERATOR,
    OVERLAY_COLOR_RGB,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PRESENTATION_FPS,
    PROMPT,
    SOURCE_DATASET,
    SOURCE_REVISION,
    SOURCE_SNAPSHOT_URI,
    SOURCE_SPLIT,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    PipelineConfig,
)
from .source import Candidate, Exclusion, canonical_digest, load_candidates, sha256_file

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    blocks: list[bytes] = []
    remaining = size
    while remaining:
        block = stream.read(remaining)
        if not block:
            break
        blocks.append(block)
        remaining -= len(block)
    return b"".join(blocks)


def _stable_integer(value: str) -> int:
    import hashlib

    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


class _RawVideoEncoder:
    def __init__(
        self, *, ffmpeg: str, destination: Path, width: int, height: int
    ) -> None:
        command = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            f"{PRESENTATION_FPS:g}",
            "-i",
            "pipe:0",
            "-map_metadata",
            "-1",
            "-an",
            "-vf",
            (
                "scale=in_range=full:out_range=tv:out_color_matrix=bt709:"
                "flags=accurate_rnd+full_chroma_int,format=yuv444p"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv444p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-threads",
            "1",
            "-x264-params",
            "keyint=24:min-keyint=24:scenecut=0:colorprim=bt709:transfer=bt709:colormatrix=bt709",
            "-movflags",
            "+faststart",
            "-video_track_timescale",
            "90000",
            str(destination),
        ]
        self.destination = destination
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if self.process.stdin is None:
            raise RuntimeError("FFmpeg encoder stdin is unavailable")
        self.process.stdin.write(frame.tobytes())

    def finish(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        return_code = self.process.wait()
        error = (
            self.process.stderr.read().decode("utf-8", errors="replace")
            if self.process.stderr is not None
            else ""
        )
        if self.process.stderr is not None:
            self.process.stderr.close()
        if return_code != 0:
            raise RuntimeError(f"FFmpeg encode failed for {self.destination}: {error}")

    def terminate(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.stderr is not None and not self.process.stderr.closed:
            self.process.stderr.close()


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        config.validate()
        self.config = config
        if config.formal:
            self.generation_commit = resolve_clean_commit(config.repository_root)
            self.local_dirty = False
        else:
            self.generation_commit = subprocess.check_output(
                ["git", "-C", str(config.repository_root), "rev-parse", "HEAD"],
                text=True,
            ).strip()
            self.local_dirty = bool(
                subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(config.repository_root),
                        "status",
                        "--porcelain=v1",
                        "--untracked-files=all",
                    ],
                    text=True,
                )
            )

    @staticmethod
    def prompt_bytes() -> bytes:
        return PROMPT.encode("utf-8")

    @staticmethod
    def select(
        candidates: Sequence[Candidate],
        *,
        num_samples: int | None,
        sample_indices: tuple[int, ...] | None,
    ) -> tuple[Candidate, ...]:
        if num_samples is not None and sample_indices is not None:
            raise ValueError("num_samples and sample_indices are mutually exclusive")
        if sample_indices is not None:
            lookup = {item.index: item for item in candidates}
            missing = sorted(set(sample_indices) - set(lookup))
            if missing:
                raise ValueError(f"Unknown sample indices: {missing}")
            return tuple(lookup[index] for index in sample_indices)
        if num_samples is None:
            return tuple(candidates)
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        return tuple(candidates[:num_samples])

    @staticmethod
    def overlay(source: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if source.ndim != 3 or source.shape[2] != 3 or mask.shape != source.shape[:2]:
            raise ValueError("overlay requires aligned RGB source and 2D mask")
        result = source.copy()
        denominator = OVERLAY_ALPHA_DENOMINATOR
        numerator = OVERLAY_ALPHA_NUMERATOR
        color = np.asarray(OVERLAY_COLOR_RGB, dtype=np.uint16)
        pixels = source[mask].astype(np.uint16)
        result[mask] = (
            (
                pixels * (denominator - numerator)
                + color * numerator
                + denominator // 2
            )
            // denominator
        ).astype(np.uint8)
        return result

    @staticmethod
    def _annotation(candidate: Candidate) -> dict[str, Any]:
        record = json.loads(candidate.annotation_path.read_text(encoding="utf-8"))
        if record.get("video_id") != candidate.video_id:
            raise ValueError(f"source identity changed: {candidate.annotation_path}")
        return record

    @staticmethod
    def _decode_rle(rle: dict[str, Any], candidate: Candidate) -> np.ndarray:
        decoded = mask_util.decode(rle)
        if decoded.ndim == 3 and decoded.shape[2] == 1:
            decoded = decoded[:, :, 0]
        if decoded.shape != (candidate.height, candidate.width):
            raise ValueError(f"decoded RLE geometry mismatch: {candidate.video_id}")
        return np.asarray(decoded > 0, dtype=np.bool_)

    def _target_masks(
        self, candidate: Candidate, record: dict[str, Any]
    ) -> tuple[np.ndarray, ...]:
        return tuple(
            self._decode_rle(frame[candidate.target_position], candidate)
            for frame in record["masklet"]
        )

    @staticmethod
    def _work_frames(target_masks: Sequence[np.ndarray]) -> tuple[int, ...]:
        visible = tuple(
            index for index, mask in enumerate(target_masks) if bool(np.any(mask))
        )
        if len(visible) >= 3:
            return visible[1:-1]
        return visible

    @staticmethod
    def _central_segment(indices: Sequence[int]) -> tuple[int, ...]:
        if not indices:
            return ()
        length = max(1, math.ceil(len(indices) * 0.6))
        start = (len(indices) - length) // 2
        return tuple(indices[start : start + length])

    @staticmethod
    def _shift(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
        shifted = cv2.warpAffine(
            mask.astype(np.uint8),
            np.asarray([[1, 0, dx], [0, 1, dy]], dtype=np.float32),
            (mask.shape[1], mask.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return shifted.astype(bool)

    def _boundary_proposal(
        self,
        candidate: Candidate,
        target_masks: Sequence[np.ndarray],
        *,
        erode: bool,
    ) -> tuple[tuple[np.ndarray, ...], dict[str, Any]] | None:
        selected = self._central_segment(self._work_frames(target_masks))
        noisy = list(target_masks)
        changed: list[int] = []
        radii: list[int] = []
        for frame_index in selected:
            target = target_masks[frame_index]
            area = int(np.count_nonzero(target))
            radius = max(1, min(12, int(round(math.sqrt(area) / 24))))
            proposal = target
            for candidate_radius in range(radius, 0, -1):
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (2 * candidate_radius + 1, 2 * candidate_radius + 1),
                )
                operation = cv2.erode if erode else cv2.dilate
                trial = operation(
                    target.astype(np.uint8),
                    kernel,
                    iterations=1,
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0,
                ).astype(bool)
                if (
                    not np.array_equal(trial, target)
                    and (not erode or bool(np.any(trial)))
                ):
                    proposal = trial
                    radius = candidate_radius
                    break
            if not np.array_equal(proposal, target):
                noisy[frame_index] = proposal
                changed.append(frame_index)
                radii.append(radius)
        if not changed:
            return None
        return tuple(noisy), {
            "corrupted_frame_indices": changed,
            "morphology_radius_min": min(radii),
            "morphology_radius_max": max(radii),
        }

    def _jitter_proposal(
        self, candidate: Candidate, target_masks: Sequence[np.ndarray]
    ) -> tuple[tuple[np.ndarray, ...], dict[str, Any]] | None:
        selected = self._central_segment(self._work_frames(target_masks))
        noisy = list(target_masks)
        changed: list[int] = []
        offsets: list[list[int]] = []
        directions = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
        for frame_index in selected:
            target = target_masks[frame_index]
            area = int(np.count_nonzero(target))
            magnitude = max(1, min(12, int(round(math.sqrt(area) / 20))))
            direction = directions[
                _stable_integer(f"{candidate.stable_key}:jitter:{frame_index}")
                % len(directions)
            ]
            dx, dy = direction[0] * magnitude, direction[1] * magnitude
            proposal = self._shift(target, dx, dy)
            if not np.array_equal(proposal, target):
                noisy[frame_index] = proposal
                changed.append(frame_index)
                offsets.append([frame_index, dx, dy])
        if not changed:
            return None
        return tuple(noisy), {
            "corrupted_frame_indices": changed,
            "frame_offsets_xy": offsets,
        }

    def _dropout_proposal(
        self, candidate: Candidate, target_masks: Sequence[np.ndarray]
    ) -> tuple[tuple[np.ndarray, ...], dict[str, Any]] | None:
        work = self._work_frames(target_masks)
        if not work:
            return None
        count = max(1, math.ceil(len(work) * 0.25))
        selected = tuple(
            sorted(
                sorted(
                    work,
                    key=lambda index: _stable_integer(
                        f"{candidate.stable_key}:dropout:{index}"
                    ),
                )[:count]
            )
        )
        noisy = list(target_masks)
        for frame_index in selected:
            noisy[frame_index] = np.zeros_like(target_masks[frame_index])
        return tuple(noisy), {"corrupted_frame_indices": list(selected)}

    def _drift_proposal(
        self,
        candidate: Candidate,
        record: dict[str, Any],
        target_masks: Sequence[np.ndarray],
    ) -> tuple[tuple[np.ndarray, ...], dict[str, Any]] | None:
        work = set(self._work_frames(target_masks))
        if not work or len(candidate.masklet_ids) < 2:
            return None
        diagonal = math.hypot(candidate.width, candidate.height)
        choices: list[tuple[float, int, int, tuple[int, ...]]] = []
        for position, masklet_id in enumerate(candidate.masklet_ids):
            if position == candidate.target_position:
                continue
            overlap: list[int] = []
            distances: list[float] = []
            for frame_index in sorted(work):
                target = target_masks[frame_index]
                distractor = self._decode_rle(
                    record["masklet"][frame_index][position], candidate
                )
                if not np.any(distractor) or np.array_equal(distractor, target):
                    continue
                target_y, target_x = np.nonzero(target)
                other_y, other_x = np.nonzero(distractor)
                distance = math.hypot(
                    float(target_x.mean() - other_x.mean()),
                    float(target_y.mean() - other_y.mean()),
                ) / diagonal
                overlap.append(frame_index)
                distances.append(distance)
            if overlap:
                choices.append(
                    (
                        float(sum(distances) / len(distances)),
                        masklet_id,
                        position,
                        tuple(overlap),
                    )
                )
        if not choices:
            return None
        mean_distance, distractor_id, distractor_position, overlap = min(
            choices, key=lambda item: (item[0], item[1])
        )
        runs: list[list[int]] = []
        for frame_index in overlap:
            if not runs or frame_index != runs[-1][-1] + 1:
                runs.append([frame_index])
            else:
                runs[-1].append(frame_index)
        longest = min(runs, key=lambda run: (-len(run), run[0]))
        length = max(1, math.ceil(len(longest) * 0.5))
        start = (len(longest) - length) // 2
        selected = tuple(longest[start : start + length])
        noisy = list(target_masks)
        for frame_index in selected:
            noisy[frame_index] = self._decode_rle(
                record["masklet"][frame_index][distractor_position], candidate
            )
        return tuple(noisy), {
            "corrupted_frame_indices": list(selected),
            "distractor_masklet_id": distractor_id,
            "mean_centroid_distance_fraction": round(mean_distance, 8),
        }

    def _noise_masks(
        self,
        candidate: Candidate,
        record: dict[str, Any],
        target_masks: Sequence[np.ndarray],
    ) -> tuple[tuple[np.ndarray, ...], dict[str, Any]]:
        preferred_index = NOISE_MODES.index(candidate.preferred_noise_mode)
        ordered_modes = NOISE_MODES[preferred_index:] + NOISE_MODES[:preferred_index]
        for mode in ordered_modes:
            if mode == "boundary_erosion":
                proposal = self._boundary_proposal(
                    candidate, target_masks, erode=True
                )
            elif mode == "boundary_dilation":
                proposal = self._boundary_proposal(
                    candidate, target_masks, erode=False
                )
            elif mode == "temporal_jitter":
                proposal = self._jitter_proposal(candidate, target_masks)
            elif mode == "wrong_object_drift":
                proposal = self._drift_proposal(candidate, record, target_masks)
            elif mode == "random_dropout":
                proposal = self._dropout_proposal(candidate, target_masks)
            else:
                raise AssertionError(mode)
            if proposal is not None:
                noisy, parameters = proposal
                changed_pixels = sum(
                    int(np.count_nonzero(before != after))
                    for before, after in zip(target_masks, noisy)
                )
                if changed_pixels <= 0:
                    continue
                return noisy, {
                    "preferred_mode": candidate.preferred_noise_mode,
                    "actual_mode": mode,
                    "fallback_used": mode != candidate.preferred_noise_mode,
                    "changed_pixels": changed_pixels,
                    **parameters,
                }
        raise ValueError(f"could not inject a non-empty defect: {candidate.video_id}")

    def _source_frames(self, candidate: Candidate) -> Iterator[np.ndarray]:
        if not candidate.video_path.is_file():
            raise FileNotFoundError(
                f"selected candidate is missing its paired source video: "
                f"{candidate.video_path}"
            )
        command = [
            self.config.ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(candidate.video_path),
            "-vf",
            f"select=not(mod(n\\,{ANNOTATION_STRIDE}))",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("FFmpeg source decoder pipes are unavailable")
        frame_bytes = candidate.width * candidate.height * 3
        decoded = 0
        try:
            while True:
                payload = _read_exact(process.stdout, frame_bytes)
                if not payload:
                    break
                if len(payload) != frame_bytes:
                    raise ValueError(f"short source frame: {candidate.video_path}")
                decoded += 1
                yield np.frombuffer(payload, dtype=np.uint8).reshape(
                    candidate.height, candidate.width, 3
                )
            return_code = process.wait()
            error = process.stderr.read().decode("utf-8", errors="replace")
            if return_code != 0:
                raise ValueError(f"source decode failed: {error}")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
            process.stderr.close()
        if decoded != candidate.annotated_frame_count:
            raise ValueError(
                f"source/manual frame mismatch for {candidate.video_id}: "
                f"{decoded} != {candidate.annotated_frame_count}"
            )

    def _encode_pair(
        self,
        candidate: Candidate,
        target_masks: Sequence[np.ndarray],
        noisy_masks: Sequence[np.ndarray],
        input_path: Path,
        target_path: Path,
        source_cache_path: Path | None = None,
    ) -> None:
        if (
            len(target_masks) != candidate.annotated_frame_count
            or len(noisy_masks) != candidate.annotated_frame_count
        ):
            raise ValueError("mask sequence length differs from manual frame count")
        input_encoder = _RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=input_path,
            width=candidate.width,
            height=candidate.height,
        )
        target_encoder = _RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=target_path,
            width=candidate.width,
            height=candidate.height,
        )
        frame_count = 0
        source_cache = (
            source_cache_path.open("wb") if source_cache_path is not None else None
        )
        try:
            for source, target_mask, noisy_mask in zip(
                self._source_frames(candidate),
                target_masks,
                noisy_masks,
            ):
                if source_cache is not None:
                    source_cache.write(source.tobytes())
                input_encoder.write(self.overlay(source, noisy_mask))
                target_encoder.write(self.overlay(source, target_mask))
                frame_count += 1
            if frame_count != candidate.annotated_frame_count:
                raise ValueError("incomplete aligned source sequence")
            input_encoder.finish()
            target_encoder.finish()
        except Exception:
            input_encoder.terminate()
            target_encoder.terminate()
            raise
        finally:
            if source_cache is not None:
                source_cache.close()

    def _probe_video(self, path: Path) -> dict[str, Any]:
        payload = json.loads(
            subprocess.check_output(
                [
                    self.config.ffprobe,
                    "-v",
                    "error",
                    "-show_streams",
                    "-of",
                    "json",
                    str(path),
                ],
                text=True,
            )
        )
        streams = payload.get("streams", [])
        videos = [item for item in streams if item.get("codec_type") == "video"]
        audios = [item for item in streams if item.get("codec_type") == "audio"]
        if len(videos) != 1 or audios:
            raise ValueError(f"expected one video stream and no audio: {path}")
        stream = videos[0]
        # MP4 stores the encoder-written sample count in nb_frames. The exact
        # pixel audit below independently exhausts both decoded streams, so
        # -count_frames would only perform a redundant full video decode.
        frames = stream.get("nb_frames")
        if not frames or frames == "N/A":
            raise ValueError(f"could not count decoded frames: {path}")
        return {
            "file": path.name,
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "fps": float(Fraction(stream["avg_frame_rate"])),
            "num_frames": int(frames),
            "codec_name": stream.get("codec_name"),
            "profile": stream.get("profile"),
            "pixel_format": stream.get("pix_fmt"),
            "color_range": stream.get("color_range"),
            "color_space": stream.get("color_space"),
            "color_transfer": stream.get("color_transfer"),
            "color_primaries": stream.get("color_primaries"),
        }

    def _decoder(self, path: Path) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            [
                self.config.ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def _decoded_frames(self, path: Path, candidate: Candidate) -> Iterator[np.ndarray]:
        process = self._decoder(path)
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("FFmpeg decoder pipes are unavailable")
        frame_bytes = candidate.width * candidate.height * 3
        return_code: int | None = None
        error = ""
        try:
            while True:
                payload = _read_exact(process.stdout, frame_bytes)
                if not payload:
                    break
                if len(payload) != frame_bytes:
                    raise ValueError(f"short decoded frame: {path}")
                yield np.frombuffer(payload, dtype=np.uint8).reshape(
                    candidate.height, candidate.width, 3
                )
            return_code = process.wait()
            if return_code != 0:
                error = process.stderr.read().decode("utf-8", errors="replace")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
            process.stderr.close()
        if return_code != 0:
            raise ValueError(error)

    @staticmethod
    def _cached_source_frames(
        path: Path, candidate: Candidate
    ) -> Iterator[np.ndarray]:
        frame_bytes = candidate.width * candidate.height * 3
        decoded = 0
        with path.open("rb") as source:
            while True:
                payload = _read_exact(source, frame_bytes)
                if not payload:
                    break
                if len(payload) != frame_bytes:
                    raise ValueError(f"short cached source frame: {path}")
                decoded += 1
                yield np.frombuffer(payload, dtype=np.uint8).reshape(
                    candidate.height, candidate.width, 3
                )
        if decoded != candidate.annotated_frame_count:
            raise ValueError(
                f"cached source/manual frame mismatch for {candidate.video_id}: "
                f"{decoded} != {candidate.annotated_frame_count}"
            )

    @staticmethod
    def _max_error(observed: np.ndarray, expected: np.ndarray) -> int:
        return int(
            np.max(
                np.abs(observed.astype(np.int16) - expected.astype(np.int16)),
                initial=0,
            )
        )

    def _verify_pixels(
        self,
        candidate: Candidate,
        input_path: Path,
        target_path: Path,
        target_masks: Sequence[np.ndarray],
        noisy_masks: Sequence[np.ndarray],
        source_cache_path: Path | None = None,
    ) -> dict[str, Any]:
        if (
            len(target_masks) != candidate.annotated_frame_count
            or len(noisy_masks) != candidate.annotated_frame_count
        ):
            raise ValueError("audit mask sequence length mismatch")
        source_frames = (
            self._cached_source_frames(source_cache_path, candidate)
            if source_cache_path is not None
            else self._source_frames(candidate)
        )
        input_frames = self._decoded_frames(input_path, candidate)
        target_frames = self._decoded_frames(target_path, candidate)
        input_expected_error_max = 0
        target_expected_error_max = 0
        outside_pair_difference_pixels = 0
        unchanged_mask_frames_exact = 0
        decoded_frames = 0
        try:
            for source, observed_input, observed_target, target_mask, noisy_mask in zip(
                source_frames,
                input_frames,
                target_frames,
                target_masks,
                noisy_masks,
            ):
                expected_input = self.overlay(source, noisy_mask)
                expected_target = self.overlay(source, target_mask)
                input_expected_error_max = max(
                    input_expected_error_max,
                    self._max_error(observed_input, expected_input),
                )
                target_expected_error_max = max(
                    target_expected_error_max,
                    self._max_error(observed_target, expected_target),
                )
                allowed_change = target_mask | noisy_mask
                different = np.any(observed_input != observed_target, axis=2)
                outside_pair_difference_pixels += int(
                    np.count_nonzero(different & ~allowed_change)
                )
                if np.array_equal(target_mask, noisy_mask):
                    if not np.array_equal(observed_input, observed_target):
                        raise ValueError("equal-mask Input/Target frame differs")
                    unchanged_mask_frames_exact += 1
                decoded_frames += 1

            if (
                next(source_frames, None) is not None
                or next(input_frames, None) is not None
                or next(target_frames, None) is not None
            ):
                raise ValueError("source or decoded output contains extra frames")
        finally:
            source_frames.close()
            input_frames.close()
            target_frames.close()
        if decoded_frames != candidate.annotated_frame_count:
            raise ValueError("decoded frame count differs from manual annotations")
        if input_expected_error_max > MAX_RGB_COLOR_CONVERSION_ERROR:
            raise ValueError(
                f"decoded Input differs from exact raster by {input_expected_error_max}"
            )
        if target_expected_error_max > MAX_RGB_COLOR_CONVERSION_ERROR:
            raise ValueError(
                f"decoded Target differs from exact raster by {target_expected_error_max}"
            )
        if outside_pair_difference_pixels:
            raise ValueError(
                "decoded Input/Target differ outside noisy/GT mask union: "
                f"{outside_pair_difference_pixels} pixels"
            )
        return {
            "decoded_frames": decoded_frames,
            "input_expected_rgb_error_max": input_expected_error_max,
            "target_expected_rgb_error_max": target_expected_error_max,
            "outside_allowed_pair_difference_pixels": outside_pair_difference_pixels,
            "equal_mask_frames_exact": unchanged_mask_frames_exact,
        }

    @staticmethod
    def _mask_facts(
        target_masks: Sequence[np.ndarray], noisy_masks: Sequence[np.ndarray]
    ) -> dict[str, int]:
        return {
            "target_visible_frames": sum(bool(np.any(mask)) for mask in target_masks),
            "target_pixels_total": sum(
                int(np.count_nonzero(mask)) for mask in target_masks
            ),
            "noisy_visible_frames": sum(bool(np.any(mask)) for mask in noisy_masks),
            "noisy_pixels_total": sum(
                int(np.count_nonzero(mask)) for mask in noisy_masks
            ),
        }

    def gate_b_salience(self, candidate: Candidate) -> dict[str, Any]:
        """Measure mask-space visibility without decoding or rendering source video.

        This is a Gate B review-selection aid only. Full eligibility and generated
        sample identity remain the complete deterministic candidate inventory.
        """
        record = self._annotation(candidate)
        target_masks = self._target_masks(candidate, record)
        noisy_masks, noise_plan = self._noise_masks(candidate, record, target_masks)
        changed_frames = tuple(
            index
            for index, (target, noisy) in enumerate(zip(target_masks, noisy_masks))
            if not np.array_equal(target, noisy)
        )
        if tuple(noise_plan["corrupted_frame_indices"]) != changed_frames:
            raise ValueError(
                f"noise plan/change-frame disagreement: {candidate.video_id}"
            )
        mask_facts = self._mask_facts(target_masks, noisy_masks)
        frame_pixels = candidate.width * candidate.height
        target_visible_frames = mask_facts["target_visible_frames"]
        changed_frame_count = len(changed_frames)
        changed_pixels = int(noise_plan["changed_pixels"])
        target_pixels = mask_facts["target_pixels_total"]
        target_mean_visible_area_fraction = (
            target_pixels / (target_visible_frames * frame_pixels)
            if target_visible_frames
            else 0.0
        )
        changed_area_per_corrupted_frame_fraction = (
            changed_pixels / (changed_frame_count * frame_pixels)
            if changed_frame_count
            else 0.0
        )
        changed_to_target_pixel_ratio = (
            changed_pixels / target_pixels if target_pixels else 0.0
        )
        return {
            "candidate_index": candidate.index,
            "sample_id": candidate.sample_id,
            "video_id": candidate.video_id,
            "target_masklet_id": candidate.target_masklet_id,
            "preferred_mode": candidate.preferred_noise_mode,
            "actual_mode": noise_plan["actual_mode"],
            "fallback_used": noise_plan["fallback_used"],
            "width": candidate.width,
            "height": candidate.height,
            "annotated_frame_count": candidate.annotated_frame_count,
            "target_visible_frames": target_visible_frames,
            "corrupted_frame_count": changed_frame_count,
            "corrupted_frame_indices": list(changed_frames),
            "corrupted_timeline_fraction": round(
                changed_frame_count / candidate.annotated_frame_count, 10
            ),
            "target_mean_visible_area_fraction": round(
                target_mean_visible_area_fraction, 10
            ),
            "changed_pixels": changed_pixels,
            "changed_area_per_corrupted_frame_fraction": round(
                changed_area_per_corrupted_frame_fraction, 10
            ),
            "changed_to_target_pixel_ratio": round(
                changed_to_target_pixel_ratio, 10
            ),
            "mean_centroid_distance_fraction": noise_plan.get(
                "mean_centroid_distance_fraction"
            ),
            "target_first_appeared_frame": candidate.target_first_appeared_frame,
            "target_visibility_changes": candidate.target_visibility_changes,
            "manual_masklet_count": len(candidate.masklet_ids),
            "video_environment": candidate.environment,
            "source_shard": candidate.source_shard,
        }

    def _optional(
        self,
        candidate: Candidate,
        noise_plan: dict[str, Any],
        target_masks: Sequence[np.ndarray],
        noisy_masks: Sequence[np.ndarray],
    ) -> dict[str, Any]:
        return {
            "source_revision": SOURCE_REVISION,
            "candidate_index": candidate.index,
            "video_id": candidate.video_id,
            "source_shard": candidate.source_shard,
            "selected_manual_masklet_id": candidate.target_masklet_id,
            "manual_masklet_count": len(candidate.masklet_ids),
            "target_selection_rule": "stable hash among masklets at the earliest first-appearance frame; pool ordered by masklet ID",
            "target_selection_pool": list(candidate.target_selection_pool),
            "target_first_appeared_frame": candidate.target_first_appeared_frame,
            "target_visibility_changes": candidate.target_visibility_changes,
            "target_edited_frame_count": candidate.target_edited_frame_count,
            "target_size_rel": candidate.target_size_rel,
            "source_frame_count_24fps": candidate.source_frame_count,
            "annotation_stride": ANNOTATION_STRIDE,
            "annotated_frame_count_6fps": candidate.annotated_frame_count,
            "video_environment": candidate.environment,
            "noise": noise_plan,
            "mask_facts": self._mask_facts(target_masks, noisy_masks),
        }

    def _metadata(
        self,
        candidate: Candidate,
        input_probe: dict[str, Any],
        target_probe: dict[str, Any],
        noise_plan: dict[str, Any],
        target_masks: Sequence[np.ndarray],
        noisy_masks: Sequence[np.ndarray],
    ) -> dict[str, Any]:
        media_keys = ("file", "width", "height", "fps", "num_frames")
        metadata = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": TASK_MODALITY},
            "source": {
                "dataset": SOURCE_DATASET,
                "split": SOURCE_SPLIT,
                "sample_id": f"{candidate.video_id}:masklet-{candidate.target_masklet_id}",
                "uri": SOURCE_SNAPSHOT_URI,
            },
            "media": {
                "input": {key: input_probe[key] for key in media_keys},
                "target": {key: target_probe[key] for key in media_keys},
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "optional": self._optional(
                candidate, noise_plan, target_masks, noisy_masks
            ),
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        return metadata

    @staticmethod
    def _validate_probe(
        probe: dict[str, Any], candidate: Candidate, role: str
    ) -> None:
        if (
            probe["width"] != candidate.width
            or probe["height"] != candidate.height
            or probe["num_frames"] != candidate.annotated_frame_count
            or abs(probe["fps"] - PRESENTATION_FPS) > 1e-9
            or probe["codec_name"] != "h264"
            or probe["profile"] != "High 4:4:4 Predictive"
            or probe["pixel_format"] != "yuv444p"
            or probe["color_range"] != "tv"
            or probe["color_space"] != "bt709"
            or probe["color_transfer"] != "bt709"
            or probe["color_primaries"] != "bt709"
        ):
            raise ValueError(f"{role} media contract mismatch: {probe}")

    def validate_sample(
        self,
        directory: Path,
        candidate: Candidate,
        *,
        source_cache_path: Path | None = None,
        prepared_masks: tuple[
            Sequence[np.ndarray], Sequence[np.ndarray], dict[str, Any]
        ]
        | None = None,
    ) -> dict[str, Any]:
        names = {path.name for path in directory.iterdir() if path.is_file()}
        if names != FILES:
            raise ValueError(f"four-file contract mismatch: {sorted(names)}")
        if any((directory / name).stat().st_size <= 0 for name in FILES):
            raise ValueError("a required sample file is empty")
        if (directory / "prompt.txt").read_bytes() != self.prompt_bytes():
            raise ValueError("prompt.txt differs from frozen exact bytes")

        record = self._annotation(candidate)
        if prepared_masks is None:
            target_masks = self._target_masks(candidate, record)
            noisy_masks, noise_plan = self._noise_masks(
                candidate, record, target_masks
            )
        else:
            target_masks, noisy_masks, noise_plan = prepared_masks
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        if metadata["task"] != {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": TASK_MODALITY,
        }:
            raise ValueError("task identity mismatch")
        if metadata["source"] != {
            "dataset": SOURCE_DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": f"{candidate.video_id}:masklet-{candidate.target_masklet_id}",
            "uri": SOURCE_SNAPSHOT_URI,
        }:
            raise ValueError("source identity mismatch")
        if metadata["optional"] != self._optional(
            candidate, noise_plan, target_masks, noisy_masks
        ):
            raise ValueError("sample-varying metadata differs from source/noise plan")

        probes = {
            role: self._probe_video(directory / f"{role}_video.mp4")
            for role in ("input", "target")
        }
        for role in ("input", "target"):
            self._validate_probe(probes[role], candidate, role)
            declared = metadata["media"][role]
            if any(probes[role][key] != declared[key] for key in declared):
                raise ValueError(f"{role} media differs from metadata")
        metrics = self._verify_pixels(
            candidate,
            directory / "input_video.mp4",
            directory / "target_video.mp4",
            target_masks,
            noisy_masks,
            source_cache_path,
        )
        return {
            "metadata": metadata,
            "probes": probes,
            "metrics": metrics,
            "noise_plan": noise_plan,
        }

    def _write_candidate(self, candidate: Candidate) -> dict[str, Any]:
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            validation = self.validate_sample(destination, candidate)
            status = "skipped"
        else:
            self.config.output_root.mkdir(parents=True, exist_ok=True)
            temporary = Path(
                tempfile.mkdtemp(
                    prefix=f".{candidate.sample_id}.", dir=self.config.output_root
                )
            )
            source_cache_path: Path | None = None
            try:
                record = self._annotation(candidate)
                target_masks = self._target_masks(candidate, record)
                noisy_masks, noise_plan = self._noise_masks(
                    candidate, record, target_masks
                )
                input_path = temporary / "input_video.mp4"
                target_path = temporary / "target_video.mp4"
                source_cache_fd, source_cache_name = tempfile.mkstemp(
                    prefix=f".{candidate.sample_id}.source.",
                    suffix=".rgb",
                    dir=self.config.output_root,
                )
                os.close(source_cache_fd)
                source_cache_path = Path(source_cache_name)
                self._encode_pair(
                    candidate,
                    target_masks,
                    noisy_masks,
                    input_path,
                    target_path,
                    source_cache_path,
                )
                input_probe = self._probe_video(input_path)
                target_probe = self._probe_video(target_path)
                metadata = self._metadata(
                    candidate,
                    input_probe,
                    target_probe,
                    noise_plan,
                    target_masks,
                    noisy_masks,
                )
                (temporary / "prompt.txt").write_bytes(self.prompt_bytes())
                (temporary / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                validation = self.validate_sample(
                    temporary,
                    candidate,
                    source_cache_path=source_cache_path,
                    prepared_masks=(target_masks, noisy_masks, noise_plan),
                )
                os.rename(temporary, destination)
                status = "written"
            except Exception:
                shutil.rmtree(temporary, ignore_errors=True)
                raise
            finally:
                if source_cache_path is not None:
                    source_cache_path.unlink(missing_ok=True)
        return {
            "status": status,
            "candidate_index": candidate.index,
            "sample_id": candidate.sample_id,
            "stable_key": candidate.stable_key,
            "video_id": candidate.video_id,
            "target_masklet_id": candidate.target_masklet_id,
            "noise_mode": validation["noise_plan"]["actual_mode"],
            "metrics": validation["metrics"],
            "artifacts": {
                name: {
                    "bytes": (destination / name).stat().st_size,
                    "sha256": sha256_file(destination / name),
                }
                for name in sorted(FILES)
            },
            "output": str(destination),
        }

    def inventory(
        self, *, require_full_source: bool, index_offset: int = 0
    ) -> tuple[tuple[Candidate, ...], tuple[Exclusion, ...], dict[str, Any]]:
        return load_candidates(
            self.config.raw_root,
            require_full_source=require_full_source,
            index_offset=index_offset,
        )

    def generate(self, candidates: Sequence[Candidate]) -> tuple[dict[str, Any], ...]:
        return tuple(self._write_candidate(candidate) for candidate in candidates)

    @staticmethod
    def write_exclusions(path: Path, exclusions: Sequence[Exclusion]) -> None:
        payload = b"".join(
            json.dumps(item.as_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
            + b"\n"
            for item in exclusions
        )
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite differing exclusions: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(payload)

    @staticmethod
    def report(
        inventory: dict[str, Any],
        results: Sequence[dict[str, Any]],
        generation_commit: str,
    ) -> dict[str, Any]:
        summary = {key: value for key, value in inventory.items() if key != "candidates"}
        return {
            "schema": "task285-generation-report/1",
            "status": "PASS",
            "generation_commit": generation_commit,
            "source_inventory": summary,
            "selected_indices": [item["candidate_index"] for item in results],
            "selected_sample_ids": [item["sample_id"] for item in results],
            "noise_modes": [item["noise_mode"] for item in results],
            "result_count": len(results),
            "results_sha256": canonical_digest(
                [
                    {
                        "sample_id": item["sample_id"],
                        "stable_key": item["stable_key"],
                        "noise_mode": item["noise_mode"],
                        "artifacts": item["artifacts"],
                    }
                    for item in results
                ]
            ),
            "results": list(results),
        }

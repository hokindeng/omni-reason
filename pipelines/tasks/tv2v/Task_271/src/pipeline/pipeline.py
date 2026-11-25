"""Deterministic MOSEv2 point-prompted single-instance mask propagation."""

from __future__ import annotations

import json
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
from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)
from PIL import Image

from .config import (
    ENCODE_CRF,
    ENCODE_KEYINT,
    ENCODE_PIXEL_FORMAT,
    ENCODE_PROFILE,
    MINIMUM_SEQUENCE_FRAMES,
    OVERLAY_ALPHA_DENOMINATOR,
    OVERLAY_ALPHA_NUMERATOR,
    OVERLAY_COLOR_RGB,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    POINT_COLOR_RGB,
    POINT_OUTLINE_RGB,
    POINT_OUTLINE_WIDTH,
    POINT_RADIUS,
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


class _RawVideoEncoder:
    def __init__(
        self,
        *,
        ffmpeg: str,
        destination: Path,
        width: int,
        height: int,
    ):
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
                f"flags=accurate_rnd+full_chroma_int,format={ENCODE_PIXEL_FORMAT}"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(ENCODE_CRF),
            "-profile:v",
            ENCODE_PROFILE,
            "-pix_fmt",
            ENCODE_PIXEL_FORMAT,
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
            (
                f"keyint={ENCODE_KEYINT}:min-keyint={ENCODE_KEYINT}:scenecut=0:"
                "colorprim=bt709:transfer=bt709:colormatrix=bt709"
            ),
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
    def encoded_geometry(width: int, height: int) -> tuple[int, int]:
        if width <= 0 or height <= 0:
            raise ValueError("media geometry must be positive")
        return width + width % 2, height + height % 2

    @classmethod
    def pad_to_encoded_geometry(cls, frame: np.ndarray) -> np.ndarray:
        if frame.ndim not in (2, 3):
            raise ValueError("media frames must be 2D masks or 3D images")
        height, width = frame.shape[:2]
        encoded_width, encoded_height = cls.encoded_geometry(width, height)
        if (encoded_width, encoded_height) == (width, height):
            return frame
        padding = [(0, encoded_height - height), (0, encoded_width - width)]
        if frame.ndim == 3:
            padding.append((0, 0))
        return np.pad(frame, padding, mode="edge")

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
    def _mask_path(candidate: Candidate, frame_name: str) -> Path:
        return candidate.mask_dir / Path(frame_name).with_suffix(".png").name

    @classmethod
    def _load_frame(
        cls, candidate: Candidate, frame_name: str
    ) -> tuple[np.ndarray, np.ndarray]:
        rgb_path = candidate.rgb_dir / frame_name
        mask_path = cls._mask_path(candidate, frame_name)
        if not rgb_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(
                f"missing aligned source pair: {rgb_path} / {mask_path}"
            )
        with Image.open(rgb_path) as image:
            rgb = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        with Image.open(mask_path) as image:
            indexed = np.array(image, copy=True)
        if rgb.shape != (candidate.height, candidate.width, 3):
            raise ValueError(
                f"RGB geometry mismatch: {candidate.video_id}/{frame_name}"
            )
        if indexed.shape != (candidate.height, candidate.width):
            raise ValueError(
                f"mask geometry mismatch: {candidate.video_id}/{frame_name}"
            )
        return rgb, indexed

    @staticmethod
    def _point_masks(
        width: int, height: int, x: int, y: int
    ) -> tuple[np.ndarray, np.ndarray]:
        outer = np.zeros((height, width), dtype=np.uint8)
        inner = np.zeros((height, width), dtype=np.uint8)
        cv2.circle(
            outer,
            (x, y),
            POINT_RADIUS + POINT_OUTLINE_WIDTH,
            1,
            thickness=-1,
            lineType=cv2.LINE_8,
        )
        cv2.circle(
            inner,
            (x, y),
            POINT_RADIUS,
            1,
            thickness=-1,
            lineType=cv2.LINE_8,
        )
        return outer.astype(bool), inner.astype(bool)

    @classmethod
    def marked_first_frame(
        cls, source: np.ndarray, *, x: int, y: int
    ) -> tuple[np.ndarray, np.ndarray]:
        outer, inner = cls._point_masks(source.shape[1], source.shape[0], x, y)
        result = source.copy()
        result[outer] = np.asarray(POINT_OUTLINE_RGB, dtype=np.uint8)
        result[inner] = np.asarray(POINT_COLOR_RGB, dtype=np.uint8)
        return result, outer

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
            (pixels * (denominator - numerator) + color * numerator + denominator // 2)
            // denominator
        ).astype(np.uint8)
        return result

    def _encode_pair(
        self, candidate: Candidate, input_path: Path, target_path: Path
    ) -> None:
        encoded_width, encoded_height = self.encoded_geometry(
            candidate.width, candidate.height
        )
        input_encoder = _RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=input_path,
            width=encoded_width,
            height=encoded_height,
        )
        target_encoder = _RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=target_path,
            width=encoded_width,
            height=encoded_height,
        )
        try:
            for frame_index, frame_name in enumerate(candidate.frame_names):
                source, indexed = self._load_frame(candidate, frame_name)
                selected = indexed == candidate.object_id
                input_frame = source
                if frame_index == 0:
                    input_frame, _ = self.marked_first_frame(
                        source, x=candidate.prompt_x, y=candidate.prompt_y
                    )
                input_encoder.write(self.pad_to_encoded_geometry(input_frame))
                target_encoder.write(
                    self.pad_to_encoded_geometry(self.overlay(source, selected))
                )
            input_encoder.finish()
            target_encoder.finish()
        except Exception:
            input_encoder.terminate()
            target_encoder.terminate()
            raise

    def _probe_video(self, path: Path) -> dict[str, Any]:
        payload = json.loads(
            subprocess.check_output(
                [
                    self.config.ffprobe,
                    "-v",
                    "error",
                    "-count_frames",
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
        frames = stream.get("nb_read_frames") or stream.get("nb_frames")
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
            "codec_tag": stream.get("codec_tag_string"),
            "pixel_format": stream.get("pix_fmt"),
            "color_range": stream.get("color_range"),
            "color_space": stream.get("color_space"),
            "color_transfer": stream.get("color_transfer"),
            "color_primaries": stream.get("color_primaries"),
            "fast_start": self._is_fast_start(path),
        }

    @staticmethod
    def _is_fast_start(path: Path) -> bool:
        file_size = path.stat().st_size
        offsets: dict[bytes, int] = {}
        with path.open("rb") as stream:
            offset = 0
            while offset + 8 <= file_size:
                stream.seek(offset)
                header = stream.read(8)
                atom_size = int.from_bytes(header[:4], "big")
                atom_type = header[4:]
                header_size = 8
                if atom_size == 1:
                    extended = stream.read(8)
                    if len(extended) != 8:
                        raise ValueError(f"truncated extended MP4 atom: {path}")
                    atom_size = int.from_bytes(extended, "big")
                    header_size = 16
                elif atom_size == 0:
                    atom_size = file_size - offset
                if atom_size < header_size or offset + atom_size > file_size:
                    raise ValueError(f"invalid top-level MP4 atom: {path}")
                offsets.setdefault(atom_type, offset)
                offset += atom_size
        return b"moov" in offsets and b"mdat" in offsets and offsets[b"moov"] < offsets[b"mdat"]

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
        encoded_width, encoded_height = self.encoded_geometry(
            candidate.width, candidate.height
        )
        frame_bytes = encoded_width * encoded_height * 3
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
                    encoded_height, encoded_width, 3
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

    def _verify_pixels(
        self, candidate: Candidate, input_path: Path, target_path: Path
    ) -> dict[str, Any]:
        input_frames = self._decoded_frames(input_path, candidate)
        target_frames = self._decoded_frames(target_path, candidate)
        input_expected_error_max = 0
        target_expected_error_max = 0
        input_expected_error_sum = 0
        target_expected_error_sum = 0
        expected_error_values = 0
        outside_pair_difference_pixels = 0
        outside_pair_difference_max = 0
        outside_pair_difference_sum = 0
        outside_pair_difference_values = 0
        invisible_pair_difference_max = 0
        invisible_pair_difference_sum = 0
        invisible_pair_difference_values = 0
        absent_frames_exact = 0
        selected_pixels = 0
        marker_pixels = 0
        decoded_frames = 0
        for frame_index, (frame_name, observed_input, observed_target) in enumerate(
            zip(candidate.frame_names, input_frames, target_frames, strict=True)
        ):
            source, indexed = self._load_frame(candidate, frame_name)
            selected = indexed == candidate.object_id
            marker = np.zeros(selected.shape, dtype=bool)
            expected_input = source
            if frame_index == 0:
                expected_input, marker = self.marked_first_frame(
                    source, x=candidate.prompt_x, y=candidate.prompt_y
                )
            expected_target = self.overlay(source, selected)
            expected_input = self.pad_to_encoded_geometry(expected_input)
            expected_target = self.pad_to_encoded_geometry(expected_target)
            selected = self.pad_to_encoded_geometry(selected)
            marker = self.pad_to_encoded_geometry(marker)
            input_error = np.abs(
                observed_input.astype(np.int16) - expected_input.astype(np.int16)
            )
            target_error = np.abs(
                observed_target.astype(np.int16) - expected_target.astype(np.int16)
            )
            input_expected_error_max = max(
                input_expected_error_max,
                int(input_error.max(initial=0)),
            )
            target_expected_error_max = max(
                target_expected_error_max,
                int(target_error.max(initial=0)),
            )
            input_expected_error_sum += int(input_error.sum())
            target_expected_error_sum += int(target_error.sum())
            expected_error_values += input_error.size
            allowed_change = selected | marker
            pair_error = np.abs(
                observed_input.astype(np.int16) - observed_target.astype(np.int16)
            )
            different = np.any(pair_error != 0, axis=2)
            outside_pair_difference_pixels += int(
                np.count_nonzero(different & ~allowed_change)
            )
            if np.any(~allowed_change):
                outside_error = pair_error[~allowed_change]
                outside_pair_difference_max = max(
                    outside_pair_difference_max, int(outside_error.max(initial=0))
                )
                outside_pair_difference_sum += int(outside_error.sum())
                outside_pair_difference_values += outside_error.size
            if frame_index > 0 and not np.any(selected):
                if np.array_equal(observed_input, observed_target):
                    absent_frames_exact += 1
                invisible_pair_difference_max = max(
                    invisible_pair_difference_max, int(pair_error.max(initial=0))
                )
                invisible_pair_difference_sum += int(pair_error.sum())
                invisible_pair_difference_values += pair_error.size
            selected_pixels += int(np.count_nonzero(selected))
            marker_pixels += int(np.count_nonzero(marker))
            decoded_frames += 1
        if decoded_frames != len(candidate.frame_names):
            raise ValueError(
                "decoded frame count differs from the complete source sequence"
            )
        if not selected_pixels or not marker_pixels:
            raise ValueError("decoded semantic audit lacks a required target or marker region")
        return {
            "acceptance_basis": "contract-and-structure-only/v1",
            "codec_error_metrics_are_report_only": True,
            "decoded_frames": decoded_frames,
            "input_expected_rgb_error_max": input_expected_error_max,
            "target_expected_rgb_error_max": target_expected_error_max,
            "input_expected_rgb_error_mean": (
                input_expected_error_sum / expected_error_values
            ),
            "target_expected_rgb_error_mean": (
                target_expected_error_sum / expected_error_values
            ),
            "outside_allowed_pair_difference_pixels": outside_pair_difference_pixels,
            "outside_allowed_pair_difference_max": outside_pair_difference_max,
            "outside_allowed_pair_difference_mean": (
                outside_pair_difference_sum / outside_pair_difference_values
                if outside_pair_difference_values
                else 0.0
            ),
            "invisible_nonfirst_frames_exact": absent_frames_exact,
            "invisible_pair_difference_max": invisible_pair_difference_max,
            "invisible_pair_difference_mean": (
                invisible_pair_difference_sum / invisible_pair_difference_values
                if invisible_pair_difference_values
                else 0.0
            ),
        }

    @classmethod
    def _optional(cls, candidate: Candidate) -> dict[str, Any]:
        encoded_width, encoded_height = cls.encoded_geometry(
            candidate.width, candidate.height
        )
        return {
            "source_revision": SOURCE_REVISION,
            "candidate_index": candidate.index,
            "source_order_index": candidate.source_order_index,
            "video_id": candidate.video_id,
            "selected_object_id": candidate.object_id,
            "selection_rule": "maximum absent frames among first-frame-visible instances; tie minimum instance ID; require at least four complete source frames; then exclude the lowest 8.5% of temporally eligible video/object pairs by exact complete-video selected-mask pixel-time fraction",
            "frame_names_sha256": candidate.frame_names_sha256,
            "frame_count": len(candidate.frame_names),
            "minimum_sequence_frames": MINIMUM_SEQUENCE_FRAMES,
            "native_width": candidate.width,
            "native_height": candidate.height,
            "encoded_width": encoded_width,
            "encoded_height": encoded_height,
            "padding_right": encoded_width - candidate.width,
            "padding_bottom": encoded_height - candidate.height,
            "encoded_geometry_policy": "edge-replicate-right-bottom-to-even/v1",
            "media_encoding_policy": "h264-high-avc1-yuv420p-crf18-keyint10/v1",
            "decoded_validation_policy": "contract-and-structure-with-report-only-codec-metrics/v1",
            "declared_object_count": candidate.declared_object_count,
            "first_frame_visible_object_count": candidate.first_frame_visible_object_count,
            "absent_frame_tied_object_ids": list(
                candidate.absent_frame_tied_object_ids
            ),
            "selection_tie": len(candidate.absent_frame_tied_object_ids) > 1,
            "first_frame_pixels": candidate.first_frame_pixels,
            "visual_signal": {
                "rank_zero_is_weakest": candidate.visual_signal_rank,
                "total_mask_pixels": candidate.total_mask_pixels,
                "pixel_time_denominator": candidate.pixel_time_denominator,
                "pixel_time_fraction": round(
                    float(candidate.visual_signal_fraction), 12
                ),
                "maximum_visible_mask_pixels": candidate.maximum_visible_mask_pixels,
            },
            "visible_frames": candidate.visible_frames,
            "absent_frames": candidate.absent_frames,
            "longest_absent_run": candidate.longest_absent_run,
            "reappearance_count": candidate.reappearance_count,
            "first_absent_frame": candidate.first_absent_frame,
            "first_reappearance_frame": candidate.first_reappearance_frame,
            "visibility_stratum": candidate.visibility_stratum,
            "visual_prompt": {
                "center_x": candidate.prompt_x,
                "center_y": candidate.prompt_y,
                "maximum_inscribed_radius_pixels": round(
                    candidate.max_inscribed_radius_pixels, 6
                ),
            },
        }

    def _metadata(
        self,
        candidate: Candidate,
        input_probe: dict[str, Any],
        target_probe: dict[str, Any],
    ) -> dict[str, Any]:
        media_keys = ("file", "width", "height", "fps", "num_frames")
        metadata = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": TASK_MODALITY},
            "source": {
                "dataset": SOURCE_DATASET,
                "split": SOURCE_SPLIT,
                "sample_id": f"{candidate.video_id}:{candidate.object_id}",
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
            "optional": self._optional(candidate),
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        return metadata

    @staticmethod
    def _validate_probe(probe: dict[str, Any], candidate: Candidate, role: str) -> None:
        encoded_width, encoded_height = TaskPipeline.encoded_geometry(
            candidate.width, candidate.height
        )
        if (
            probe["width"] != encoded_width
            or probe["height"] != encoded_height
            or probe["num_frames"] != len(candidate.frame_names)
            or abs(probe["fps"] - PRESENTATION_FPS) > 1e-9
            or probe["codec_name"] != "h264"
            or probe["profile"] != "High"
            or probe["codec_tag"] != "avc1"
            or probe["pixel_format"] != ENCODE_PIXEL_FORMAT
            or probe["color_range"] != "tv"
            or probe["color_space"] != "bt709"
            or probe["color_transfer"] != "bt709"
            or probe["color_primaries"] != "bt709"
            or probe["fast_start"] is not True
        ):
            raise ValueError(f"{role} media contract mismatch: {probe}")

    def validate_sample(self, directory: Path, candidate: Candidate) -> dict[str, Any]:
        names = {path.name for path in directory.iterdir() if path.is_file()}
        if names != FILES:
            raise ValueError(f"four-file contract mismatch: {sorted(names)}")
        if any((directory / name).stat().st_size <= 0 for name in FILES):
            raise ValueError("a required sample file is empty")
        if (directory / "prompt.txt").read_bytes() != self.prompt_bytes():
            raise ValueError("prompt.txt differs from the frozen exact bytes")
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        expected_source = {
            "dataset": SOURCE_DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": f"{candidate.video_id}:{candidate.object_id}",
            "uri": SOURCE_SNAPSHOT_URI,
        }
        if metadata["task"] != {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": TASK_MODALITY,
        }:
            raise ValueError("task identity mismatch")
        if metadata["source"] != expected_source:
            raise ValueError("source identity mismatch")
        if metadata["optional"] != self._optional(candidate):
            raise ValueError(
                "sample-varying metadata differs from the source candidate"
            )
        probes = {
            role: self._probe_video(directory / f"{role}_video.mp4")
            for role in ("input", "target")
        }
        for role in ("input", "target"):
            self._validate_probe(probes[role], candidate, role)
            declared = metadata["media"][role]
            if any(probes[role][key] != declared[key] for key in declared):
                raise ValueError(f"{role} media differs from metadata")
        if sha256_file(directory / "input_video.mp4") == sha256_file(
            directory / "target_video.mp4"
        ):
            raise ValueError("Input and Target media must differ")
        metrics = self._verify_pixels(
            candidate,
            directory / "input_video.mp4",
            directory / "target_video.mp4",
        )
        return {"metadata": metadata, "probes": probes, "metrics": metrics}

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
            try:
                input_path = temporary / "input_video.mp4"
                target_path = temporary / "target_video.mp4"
                self._encode_pair(candidate, input_path, target_path)
                input_probe = self._probe_video(input_path)
                target_probe = self._probe_video(target_path)
                metadata = self._metadata(candidate, input_probe, target_probe)
                (temporary / "prompt.txt").write_bytes(self.prompt_bytes())
                (temporary / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                validation = self.validate_sample(temporary, candidate)
                os.rename(temporary, destination)
                status = "written"
            except Exception:
                shutil.rmtree(temporary, ignore_errors=True)
                raise
        return {
            "status": status,
            "candidate_index": candidate.index,
            "sample_id": candidate.sample_id,
            "stable_key": candidate.stable_key,
            "video_id": candidate.video_id,
            "object_id": candidate.object_id,
            "visibility_stratum": candidate.visibility_stratum,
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
        self, *, require_full_source: bool
    ) -> tuple[tuple[Candidate, ...], tuple[Exclusion, ...], dict[str, Any]]:
        return load_candidates(
            self.config.raw_root, require_full_source=require_full_source
        )

    def generate(self, candidates: Sequence[Candidate]) -> tuple[dict[str, Any], ...]:
        return tuple(self._write_candidate(candidate) for candidate in candidates)

    @staticmethod
    def write_exclusions(path: Path, exclusions: Sequence[Exclusion]) -> None:
        payload = b"".join(
            json.dumps(item.as_dict(), ensure_ascii=False, sort_keys=True).encode(
                "utf-8"
            )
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
        summary = {
            key: value for key, value in inventory.items() if key != "candidates"
        }
        return {
            "schema": "task271-generation-report/1",
            "status": "PASS",
            "generation_commit": generation_commit,
            "source_inventory": summary,
            "selected_indices": [item["candidate_index"] for item in results],
            "selected_sample_ids": [item["sample_id"] for item in results],
            "result_count": len(results),
            "results_sha256": canonical_digest(
                [
                    {
                        "sample_id": item["sample_id"],
                        "stable_key": item["stable_key"],
                        "artifacts": item["artifacts"],
                    }
                    for item in results
                ]
            ),
            "results": list(results),
        }

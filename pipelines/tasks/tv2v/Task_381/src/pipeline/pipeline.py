from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)
from PIL import Image, ImageFilter

from .config import (
    BLUR_RADIUS,
    DATASET,
    ENCODE_CRF,
    ENCODE_KEYINT,
    ENCODE_PIXEL_FORMAT,
    FPS,
    HEIGHT,
    MASK_DILATION_KERNEL,
    MASK_FEATHER_RADIUS,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
    WIDTH,
    PipelineConfig,
)
from .source import Candidate, JHMDBSource

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


class TaskPipeline:
    def __init__(self, config: PipelineConfig, source: JHMDBSource):
        config.validate()
        self.config = config
        self.source = source
        status = subprocess.check_output(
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
        self.dirty = bool(status)
        if config.formal:
            self.commit = resolve_clean_commit(config.repository_root)
        else:
            self.commit = subprocess.check_output(
                ["git", "-C", str(config.repository_root), "rev-parse", "HEAD"],
                text=True,
            ).strip()
        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    @staticmethod
    def prompt(candidate: Candidate) -> str:
        return PROMPT_TEMPLATE.format(description=candidate.description)

    @staticmethod
    def _subject_alpha(mask: np.ndarray) -> Image.Image:
        binary = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
        return binary.filter(ImageFilter.MaxFilter(MASK_DILATION_KERNEL)).filter(
            ImageFilter.GaussianBlur(MASK_FEATHER_RADIUS)
        )

    @classmethod
    def target_frame(cls, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        source = Image.fromarray(frame, mode="RGB")
        blurred = source.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
        target = Image.composite(source, blurred, cls._subject_alpha(mask))
        return np.asarray(target, dtype=np.uint8)

    def inventory(self):
        return self.source.inventory()

    def _encode(self, frames: Sequence[np.ndarray], destination: Path) -> None:
        command = [
            self.ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{WIDTH}x{HEIGHT}",
            "-framerate",
            str(FPS),
            "-i",
            "-",
            "-map",
            "0:v:0",
            "-an",
            "-map_metadata",
            "-1",
            "-vf",
            f"scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd,format={ENCODE_PIXEL_FORMAT}",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(ENCODE_CRF),
            "-profile:v",
            "high",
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
            f"keyint={ENCODE_KEYINT}:min-keyint={ENCODE_KEYINT}:scenecut=0",
            "-movflags",
            "+faststart",
            str(destination),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        assert process.stdin is not None
        try:
            for frame in frames:
                if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != np.uint8:
                    raise ValueError("encoder received an invalid RGB frame")
                process.stdin.write(frame.tobytes())
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"FFmpeg encode failed: {destination}")
        except Exception:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            process.kill()
            process.wait()
            raise

    def _render(self, candidate: Candidate, directory: Path) -> None:
        frames = self.source.frames(candidate)
        masks = self.source.masks(candidate)
        targets = tuple(
            self.target_frame(frame, mask)
            for frame, mask in zip(frames, masks, strict=True)
        )
        self._encode(frames, directory / "input_video.mp4")
        self._encode(targets, directory / "target_video.mp4")

    def _metadata(self, candidate: Candidate) -> dict[str, Any]:
        optional = {
            "action": candidate.action,
            "subject_description": candidate.description,
            "upstream_video_sha256": candidate.video_sha256,
            "upstream_mask_sha256": candidate.mask_sha256,
            "minimum_subject_area_ratio": candidate.minimum_subject_area_ratio,
            "maximum_subject_area_ratio": candidate.maximum_subject_area_ratio,
            "temporal_alignment_rounding": candidate.temporal_rounding,
        }
        media = {
            "file": "input_video.mp4",
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "num_frames": candidate.frame_count,
        }
        value = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": DATASET,
                "split": "all",
                "sample_id": candidate.source_id,
                "uri": (
                    f"{RAW_PREFIX}/archives/JHMDB_video.zip#"
                    f"ReCompress_Videos/{candidate.action}/{candidate.video_id}.avi"
                ),
            },
            "media": {
                "input": dict(media),
                "target": dict(media, file="target_video.mp4"),
            },
            "pipeline": {
                "name": TASK_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
        return value

    @staticmethod
    def _decode(path: Path) -> tuple[dict[str, Any], tuple[np.ndarray, ...]]:
        reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
        metadata = next(reader)
        width, height = metadata["size"]
        frames = tuple(
            np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3).copy()
            for payload in reader
        )
        return metadata, frames

    def validate(self, directory: Path, candidate: Candidate) -> dict[str, Any]:
        if {path.name for path in directory.iterdir()} != FILES:
            raise ValueError("sample must contain exactly the canonical four files")
        if any((directory / name).stat().st_size <= 0 for name in FILES):
            raise ValueError("sample contains an empty file")
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.commit,
            require_1_2=True,
        )
        if metadata != self._metadata(candidate):
            raise ValueError("metadata does not match the exact source candidate")
        if (directory / "prompt.txt").read_text(encoding="utf-8") != self.prompt(
            candidate
        ):
            raise ValueError("Prompt mismatch")

        source_frames = self.source.frames(candidate)
        masks = self.source.masks(candidate)
        expected_targets = tuple(
            self.target_frame(frame, mask)
            for frame, mask in zip(source_frames, masks, strict=True)
        )
        input_meta, input_frames = self._decode(directory / "input_video.mp4")
        target_meta, target_frames = self._decode(directory / "target_video.mp4")
        for role, probe, frames in (
            ("input", input_meta, input_frames),
            ("target", target_meta, target_frames),
        ):
            if probe.get("size") != (WIDTH, HEIGHT) or probe.get("codec") != "h264":
                raise ValueError(f"{role} codec or geometry mismatch: {probe}")
            if (
                abs(float(probe.get("fps", 0)) - FPS) > 1e-6
                or len(frames) != candidate.frame_count
            ):
                raise ValueError(
                    f"{role} timing mismatch: {probe}, frames={len(frames)}"
                )

        input_error = np.abs(
            np.stack(input_frames).astype(np.int16)
            - np.stack(source_frames).astype(np.int16)
        )
        target_error = np.abs(
            np.stack(target_frames).astype(np.int16)
            - np.stack(expected_targets).astype(np.int16)
        )
        pair_error = np.abs(
            np.stack(input_frames).astype(np.int16)
            - np.stack(target_frames).astype(np.int16)
        )
        subject = masks[..., None]
        background = ~subject
        input_mae = float(input_error.mean())
        target_mae = float(target_error.mean())
        subject_pair_mae = float(pair_error[subject.repeat(3, axis=3)].mean())
        background_pair_mae = float(pair_error[background.repeat(3, axis=3)].mean())
        if input_mae > 8.0 or target_mae > 8.0:
            raise ValueError(
                f"encoded media deviates from intended pixels: input={input_mae} target={target_mae}"
            )
        if subject_pair_mae > 8.0:
            raise ValueError(
                f"subject is not preserved sharply enough: mae={subject_pair_mae}"
            )
        if background_pair_mae < 1.0:
            raise ValueError(
                f"background blur is not visibly effective: mae={background_pair_mae}"
            )
        return {
            "status": "PASS",
            "frames": candidate.frame_count,
            "input_reference_mae": input_mae,
            "target_reference_mae": target_mae,
            "subject_input_target_mae": subject_pair_mae,
            "background_input_target_mae": background_pair_mae,
            "minimum_subject_area_ratio": candidate.minimum_subject_area_ratio,
            "maximum_subject_area_ratio": candidate.maximum_subject_area_ratio,
        }

    def generate(self, candidates: Iterable[Candidate]) -> list[dict[str, Any]]:
        results = []
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        for candidate in candidates:
            destination = self.config.output_root / candidate.sample_id
            if destination.exists():
                evidence = self.validate(destination, candidate)
                results.append(
                    {
                        "status": "SKIP_VALID",
                        "sample_id": candidate.sample_id,
                        "evidence": evidence,
                    }
                )
                continue
            temporary = self.config.output_root / f".{candidate.sample_id}.tmp"
            if temporary.exists():
                raise FileExistsError(temporary)
            temporary.mkdir()
            try:
                self._render(candidate, temporary)
                (temporary / "prompt.txt").write_text(
                    self.prompt(candidate), encoding="utf-8"
                )
                metadata_bytes = (
                    json.dumps(
                        self._metadata(candidate),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                ).encode("utf-8")
                (temporary / "metadata.json").write_bytes(metadata_bytes)
                evidence = self.validate(temporary, candidate)
                temporary.rename(destination)
            except Exception:
                shutil.rmtree(temporary, ignore_errors=True)
                raise
            results.append(
                {
                    "status": "GENERATED",
                    "sample_id": candidate.sample_id,
                    "evidence": evidence,
                }
            )
        return results

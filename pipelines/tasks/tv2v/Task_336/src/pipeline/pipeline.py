from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import (
    DATASET_NAME,
    EXPECTED_FILES,
    OVERLAY_ALPHA_DENOMINATOR,
    OVERLAY_ALPHA_NUMERATOR,
    OVERLAY_COLOR,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PRESENTATION_FPS,
    PROMPT,
    RAW_S3_PREFIX,
    TASK_ID,
    TASK_NAME,
    WINDOW_FRAMES,
    WINDOW_STRIDE,
    PipelineConfig,
)
from .source import Candidate, MOSESource


def _overlay(rgb: Image.Image, annotation: Image.Image, object_id: int) -> Image.Image:
    source = rgb.load()
    labels = annotation.load()
    result = rgb.copy()
    output = result.load()
    numerator = OVERLAY_ALPHA_NUMERATOR
    denominator = OVERLAY_ALPHA_DENOMINATOR
    for y in range(rgb.height):
        for x in range(rgb.width):
            if int(labels[x, y]) == object_id:
                output[x, y] = tuple(
                    (source[x, y][channel] * (denominator - numerator) + OVERLAY_COLOR[channel] * numerator + denominator // 2) // denominator
                    for channel in range(3)
                )
    return result


def _binary_mask(annotation: Image.Image, object_id: int) -> Image.Image:
    if not 0 <= object_id < 256:
        raise ValueError(f"unsupported object ID {object_id}")
    lookup = [255 if value == object_id else 0 for value in range(256)]
    if annotation.mode in {"P", "L"}:
        return annotation.point(lookup, mode="L").convert("RGB")
    result = Image.new("L", annotation.size)
    result.putdata([lookup[int(value)] for value in annotation.getdata()])
    return result.convert("RGB")


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        config.validate()
        self.config = config
        self.source = MOSESource(config.raw_root, config.meta_json)
        self.commit = resolve_clean_commit(config.repository_root) if config.formal else "0" * 40

    def inventory(self) -> tuple[Candidate, ...]:
        return self.source.inventory()

    @staticmethod
    def select(candidates: tuple[Candidate, ...], *, num_samples: int | None, sample_indices: tuple[int, ...] | None) -> tuple[Candidate, ...]:
        if num_samples is not None:
            return candidates[:num_samples]
        if sample_indices is not None:
            if any(i >= len(candidates) for i in sample_indices):
                raise ValueError("sample index out of range")
            return tuple(candidates[i] for i in sample_indices)
        return candidates

    def _encode(self, frames: Path, output: Path) -> None:
        subprocess.run([
            self.config.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(PRESENTATION_FPS),
            "-i", str(frames / "%06d.png"), "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "0",
            "-pix_fmt", "yuv444p", "-movflags", "+faststart", str(output),
        ], check=True)

    def _probe(self, path: Path) -> dict[str, Any]:
        result = subprocess.run([
            self.config.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(path),
        ], check=True, capture_output=True, text=True)
        stream = json.loads(result.stdout)["streams"][0]
        num, den = stream["avg_frame_rate"].split("/")
        return {"width": int(stream["width"]), "height": int(stream["height"]), "fps": float(num) / float(den), "num_frames": int(stream["nb_frames"])}

    def _metadata(
        self,
        candidate: Candidate,
        input_info: dict[str, Any],
        target_info: dict[str, Any],
        visible_frames: int,
    ) -> dict[str, Any]:
        source_sample_id = candidate.stable_key
        optional = {
            "video_id": candidate.video_id,
            "object_id": candidate.object_id,
            "temporal_window": {"start_frame_index": candidate.start, "end_frame_index": candidate.start + WINDOW_FRAMES - 1, "frame_names": list(candidate.frame_names)},
            "window_frames": WINDOW_FRAMES,
            "sampling_stride": WINDOW_STRIDE,
            "visible_frame_count": visible_frames,
            "first_frame_mask_pixels": candidate.first_frame_pixels,
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {"dataset": DATASET_NAME, "split": "train", "sample_id": source_sample_id, "uri": f"{RAW_S3_PREFIX}#video={candidate.video_id}&object={candidate.object_id}&start={candidate.start}"},
            "media": {
                "input": {"file": "input_video.mp4", **input_info},
                "target": {"file": "target_video.mp4", **target_info},
            },
            "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": self.commit},
            "optional": optional,
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=self.commit)
        return metadata

    def validate_sample(self, directory: Path, candidate: Candidate) -> None:
        if {p.name for p in directory.iterdir()} != EXPECTED_FILES:
            raise ValueError(f"four-file contract failed: {directory}")
        if directory.joinpath("prompt.txt").read_text(encoding="utf-8") != PROMPT:
            raise ValueError("Prompt mismatch")
        metadata = json.loads(directory.joinpath("metadata.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=self.commit)
        for role in ("input", "target"):
            observed = self._probe(directory / f"{role}_video.mp4")
            declared = metadata["media"][role]
            if any(observed[k] != declared[k] for k in ("width", "height", "fps", "num_frames")):
                raise ValueError(f"{role} media metadata mismatch")
        if metadata["media"]["input"]["num_frames"] != WINDOW_FRAMES or metadata["media"]["target"]["num_frames"] != WINDOW_FRAMES:
            raise ValueError("sample must contain exactly 81 aligned frames")

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            self.validate_sample(destination, candidate)
            return {"status": "skipped", "sample_id": candidate.sample_id, "stable_key": candidate.stable_key}
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=self.config.output_root))
        try:
            input_frames = temp / "input_frames"
            target_frames = temp / "target_frames"
            input_frames.mkdir()
            target_frames.mkdir()
            visible_frames = 0
            for offset, (rgb, annotation) in enumerate(self.source.frames(candidate)):
                input_image = _overlay(rgb, annotation, candidate.object_id) if offset == 0 else rgb
                input_image.save(input_frames / f"{offset:06d}.png", compress_level=1)
                target_image = _binary_mask(annotation, candidate.object_id)
                if target_image.getbbox() is not None:
                    visible_frames += 1
                target_image.save(target_frames / f"{offset:06d}.png", compress_level=1)
            self._encode(input_frames, temp / "input_video.mp4")
            self._encode(target_frames, temp / "target_video.mp4")
            shutil.rmtree(input_frames)
            shutil.rmtree(target_frames)
            with (temp / "prompt.txt").open("w", encoding="utf-8", newline="") as prompt_file:
                prompt_file.write(PROMPT)
            input_info = self._probe(temp / "input_video.mp4")
            target_info = self._probe(temp / "target_video.mp4")
            (temp / "metadata.json").write_text(
                json.dumps(
                    self._metadata(candidate, input_info, target_info, visible_frames),
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            self.validate_sample(temp, candidate)
            os.replace(temp, destination)
            return {"status": "generated", "sample_id": candidate.sample_id, "stable_key": candidate.stable_key}
        except Exception:
            shutil.rmtree(temp, ignore_errors=True)
            raise

    def generate(self, candidates: Iterable[Candidate]) -> list[dict[str, Any]]:
        return [self.generate_one(candidate) for candidate in candidates]

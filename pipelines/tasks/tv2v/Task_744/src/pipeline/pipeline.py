from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.base import clean_commit, sample_fingerprint, validate_metadata
from .config import CONTEXT_FRAMES, DATASET, FPS, PANEL_HEIGHT, PIPELINE_NAME, PIPELINE_VERSION, RAW_S3_URI, TASK_ID, TASK_NAME, PipelineConfig, prompt_for
from .nifti import read_nifti

SOURCE_ID = re.compile(r"^patient(?P<patient>\d+)-(?P<mode>2D|LVO|MCE)-(?P<view>A[234]C)$")
FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Candidate:
    index: int
    source_id: str
    image_path: Path
    label_path: Path

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"


def boundary(mask: np.ndarray) -> np.ndarray:
    eroded = mask.copy()
    eroded[1:] &= mask[:-1]
    eroded[:-1] &= mask[1:]
    eroded[:, 1:] &= mask[:, :-1]
    eroded[:, :-1] &= mask[:, 1:]
    return mask & ~eroded


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        config.validate()
        self.config = config
        self.commit = clean_commit(config.repository_root) if config.formal else subprocess.run(
            ["git", "-C", str(config.repository_root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()

    def inventory(self) -> tuple[Candidate, ...]:
        images = sorted(self.config.source_root.rglob("*_image.nii.gz"), key=lambda p: p.name)
        records: list[tuple[str, Path, Path]] = []
        seen: set[str] = set()
        for image in images:
            source_id = image.name.removesuffix("_image.nii.gz")
            if not SOURCE_ID.fullmatch(source_id) or source_id in seen:
                raise ValueError(f"invalid or duplicate source identity: {source_id}")
            label = image.with_name(source_id + "_label.nii.gz")
            if not label.is_file():
                raise FileNotFoundError(f"missing paired label: {label}")
            seen.add(source_id)
            records.append((source_id, image, label))
        if not records:
            raise ValueError("source inventory is empty")
        return tuple(Candidate(index, *record) for index, record in enumerate(records))

    @staticmethod
    def select(candidates: tuple[Candidate, ...], indices: tuple[int, ...] | None) -> tuple[Candidate, ...]:
        if indices is None:
            return candidates
        by_index = {item.index: item for item in candidates}
        if any(index not in by_index for index in indices):
            raise ValueError("unknown candidate index")
        return tuple(by_index[index] for index in indices)

    @staticmethod
    def _writer(path: Path, width: int, height: int) -> subprocess.Popen[bytes]:
        return subprocess.Popen([
            "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ], stdin=subprocess.PIPE)

    def _render(self, candidate: Candidate, destination: Path) -> dict[str, Any]:
        image = read_nifti(candidate.image_path)
        label = read_nifti(candidate.label_path)
        if image.shape != label.shape or image.ndim != 3 or image.dtype != np.uint8:
            raise ValueError(f"invalid paired volumes for {candidate.source_id}: {image.shape}, {label.shape}")
        width, height, source_frame_count = image.shape
        source_annotated = np.flatnonzero(np.count_nonzero(label, axis=(0, 1))).tolist()
        if not 6 <= len(source_annotated) <= 8:
            raise ValueError(f"expected 6-8 released expert-mask slices, got {source_annotated}")
        clip_start = max(0, source_annotated[0] - CONTEXT_FRAMES)
        clip_end = min(source_frame_count, source_annotated[-1] + CONTEXT_FRAMES + 1)
        image = image[:, :, clip_start:clip_end]
        label = label[:, :, clip_start:clip_end]
        frame_count = image.shape[2]
        if frame_count < 10:
            raise ValueError(f"specified-frame clip is shorter than 10 frames: {frame_count}")
        annotated = [index - clip_start for index in source_annotated]
        canvas_height = height + PANEL_HEIGHT
        input_path, target_path = destination / "input_video.mp4", destination / "target_video.mp4"
        input_writer, target_writer = self._writer(input_path, width, canvas_height), self._writer(target_path, width, canvas_height)
        font, marks = ImageFont.load_default(), set(annotated)
        try:
            for index in range(frame_count):
                gray = image[:, :, index].T
                rgb = np.repeat(gray[:, :, None], 3, axis=2)
                input_frame = np.zeros((canvas_height, width, 3), dtype=np.uint8)
                input_frame[:height] = rgb
                target_frame = input_frame.copy()
                mask = label[:, :, index].T > 0
                if mask.any():
                    target_frame[:height][mask] = (0.55 * target_frame[:height][mask] + 0.45 * np.array([255, 45, 45])).astype(np.uint8)
                    edge = boundary(mask)
                    thick = edge.copy()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        thick |= np.roll(np.roll(edge, dy, axis=0), dx, axis=1)
                    target_frame[:height][thick] = (255, 235, 40)
                canvas = Image.fromarray(target_frame)
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((0, height, width, canvas_height), fill=(12, 18, 28))
                draw.text((12, height + 8), f"SegRWMA expert wall annotation | {candidate.source_id}", fill=(235, 240, 248), font=font)
                status = "SPECIFIED EXPERT MASK" if index in marks else "CONTEXT FRAME — NO MASK REQUESTED"
                draw.text((12, height + 26), f"frame {index + 1}/{frame_count} | {status}", fill=(255, 205, 70) if index in marks else (160, 174, 190), font=font)
                x0, x1, y = 12, width - 12, height + 58
                draw.line((x0, y, x1, y), fill=(100, 112, 128), width=2)
                for mark in annotated:
                    x = x0 + round((x1 - x0) * mark / max(frame_count - 1, 1))
                    draw.line((x, y - 7, x, y + 7), fill=(255, 205, 70), width=2)
                current = x0 + round((x1 - x0) * index / max(frame_count - 1, 1))
                draw.ellipse((current - 4, y - 4, current + 4, y + 4), fill=(80, 210, 255))
                assert input_writer.stdin is not None and target_writer.stdin is not None
                input_writer.stdin.write(input_frame.tobytes())
                target_writer.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())
        finally:
            if input_writer.stdin: input_writer.stdin.close()
            if target_writer.stdin: target_writer.stdin.close()
            input_rc, target_rc = input_writer.wait(), target_writer.wait()
        if input_rc or target_rc:
            raise RuntimeError(f"ffmpeg failed: input={input_rc}, target={target_rc}")
        return {
            "width": width, "height": canvas_height, "num_frames": frame_count,
            "annotated": annotated, "source_annotated": source_annotated,
            "source_frame_count": source_frame_count, "clip_start": clip_start, "clip_end": clip_end,
        }

    def _metadata(self, candidate: Candidate, media: dict[str, Any], input_hash: str, target_hash: str) -> dict[str, Any]:
        match = SOURCE_ID.fullmatch(candidate.source_id)
        assert match
        optional = {
            "source_image_sha256": sha256(candidate.image_path), "source_label_sha256": sha256(candidate.label_path),
            "input_sha256": input_hash, "target_sha256": target_hash,
            "patient_id": f"patient{match.group('patient')}", "acquisition_mode": match.group("mode"), "cardiac_view": match.group("view"),
            "specified_clip_frame_indices_zero_based": media["annotated"],
            "specified_clip_frame_indices_one_based": [index + 1 for index in media["annotated"]],
            "source_annotated_frame_indices_zero_based": media["source_annotated"],
            "source_frame_count": media["source_frame_count"],
            "source_clip_start_inclusive_zero_based": media["clip_start"],
            "source_clip_end_exclusive_zero_based": media["clip_end"],
            "released_annotated_frame_count": len(media["annotated"]),
            "context_frames_are_not_negative_masks": True,
        }
        item = {"file": "input_video.mp4", "width": media["width"], "height": media["height"], "fps": FPS, "num_frames": media["num_frames"]}
        metadata = {
            "schema_version": "1.2", "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {"dataset": DATASET, "split": "public-release", "sample_id": candidate.source_id, "uri": RAW_S3_URI + candidate.image_path.name},
            "media": {"input": item, "target": {**item, "file": "target_video.mp4"}},
            "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": self.commit},
            "optional": optional, "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
        validate_metadata(metadata, candidate.sample_id, self.commit)
        return metadata

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite: {destination}")
        temporary = self.config.output_root / ("." + candidate.sample_id + ".tmp")
        temporary.mkdir(parents=True)
        try:
            media = self._render(candidate, temporary)
            input_hash, target_hash = sha256(temporary / "input_video.mp4"), sha256(temporary / "target_video.mp4")
            prompt = prompt_for([index + 1 for index in media["annotated"]])
            (temporary / "prompt.txt").write_text(prompt, encoding="utf-8")
            metadata = self._metadata(candidate, media, input_hash, target_hash)
            (temporary / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if {path.name for path in temporary.iterdir()} != FILES:
                raise ValueError("sample is not an exact four-file directory")
            temporary.rename(destination)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return {"sample_id": candidate.sample_id, "source_id": candidate.source_id, "annotated_frames": media["annotated"], "input_sha256": input_hash, "target_sha256": target_hash}

    def generate(self, candidates: tuple[Candidate, ...]) -> list[dict[str, Any]]:
        return [self.generate_one(candidate) for candidate in candidates]

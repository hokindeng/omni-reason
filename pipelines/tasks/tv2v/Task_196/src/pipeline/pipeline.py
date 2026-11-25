from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core import compute_sample_fingerprint, validate_metadata
from .config import FPS, FRAME_COUNT, OUTPUT_SIZE, PIPELINE_VERSION, PROMPT, RAW_URI, TASK_ID, TASK_NAME


@dataclass(frozen=True)
class Candidate:
    source_dir: Path
    source_id: str
    frame_start: int
    field_order: str
    temporal_gap: int


class TaskPipeline:
    def __init__(self, source_root: Path, output_root: Path, commit: str) -> None:
        self.source_root = source_root
        self.output_root = output_root
        self.commit = commit

    def inventory(self) -> list[Candidate]:
        sequences = sorted(
            path for path in self.source_root.rglob("*")
            if path.is_dir() and len(list(path.glob("*.png"))) >= FRAME_COUNT + 2
        )
        candidates: list[Candidate] = []
        for sequence in sequences:
            rel = sequence.relative_to(self.source_root).as_posix()
            frame_count = len(list(sequence.glob("*.png")))
            for start in range(0, frame_count - FRAME_COUNT - 1, 8):
                for field_order, gap in (("top_field_first", 1), ("bottom_field_first", 1), ("top_field_first", 2)):
                    candidates.append(Candidate(sequence, rel, start, field_order, gap))
        return candidates

    def generate(self, indices: list[int]) -> list[Path]:
        candidates = self.inventory()
        if not candidates:
            raise ValueError(f"no X4K validation sequences found below {self.source_root}")
        if len(indices) != len(set(indices)) or min(indices, default=0) < 0 or max(indices, default=0) >= len(candidates):
            raise ValueError("sample indices must be unique and inside the deterministic inventory")
        return [self._generate_one(index, candidates[index]) for index in indices]

    def _generate_one(self, index: int, candidate: Candidate) -> Path:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        destination = self.output_root / sample_id
        if destination.exists():
            self._validate_sample(destination)
            return destination
        frames = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in sorted(candidate.source_dir.glob("*.png"))]
        if len(frames) < FRAME_COUNT + candidate.temporal_gap or any(frame is None for frame in frames):
            raise ValueError(f"insufficient or unreadable frames: {candidate.source_dir}")
        start = candidate.frame_start
        target = [self._center_crop(frame) for frame in frames[start:start + FRAME_COUNT]]
        future = [self._center_crop(frame) for frame in frames[start + candidate.temporal_gap:start + FRAME_COUNT + candidate.temporal_gap]]
        parity = 0 if candidate.field_order == "top_field_first" else 1
        inputs = []
        for current, displaced in zip(target, future, strict=True):
            interlaced = current.copy()
            interlaced[parity::2] = displaced[parity::2]
            inputs.append(interlaced)
        temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}-", dir=self.output_root.parent if self.output_root.parent.exists() else None))
        sample_tmp = temporary / sample_id
        sample_tmp.mkdir(parents=True)
        try:
            self._encode(inputs, sample_tmp / "input_video.mp4")
            self._encode(target, sample_tmp / "target_video.mp4")
            (sample_tmp / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            metadata = self._metadata(sample_id, candidate)
            metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
            (sample_tmp / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            self._validate_sample(sample_tmp)
            self.output_root.mkdir(parents=True, exist_ok=True)
            sample_tmp.rename(destination)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        return destination

    @staticmethod
    def _center_crop(frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        scale = OUTPUT_SIZE / min(height, width)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        y = (resized.shape[0] - OUTPUT_SIZE) // 2
        x = (resized.shape[1] - OUTPUT_SIZE) // 2
        return resized[y:y + OUTPUT_SIZE, x:x + OUTPUT_SIZE]

    @staticmethod
    def _encode(frames: list[np.ndarray], path: Path) -> None:
        work = path.parent / f".{path.stem}-frames"
        work.mkdir()
        for index, frame in enumerate(frames):
            if not cv2.imwrite(str(work / f"{index:06d}.png"), frame):
                raise RuntimeError("failed to write temporary frame")
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(work / "%06d.png"),
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ], check=True)
        shutil.rmtree(work)

    def _metadata(self, sample_id: str, candidate: Candidate) -> dict:
        media = {"width": OUTPUT_SIZE, "height": OUTPUT_SIZE, "fps": FPS, "num_frames": FRAME_COUNT}
        return {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {"dataset": "X4K1000FPS", "split": candidate.source_id.split("/", 1)[0], "sample_id": f"{candidate.source_id}:frame-{candidate.frame_start:06d}", "uri": RAW_URI},
            "media": {
                "input": {"file": "input_video.mp4", **media},
                "target": {"file": "target_video.mp4", **media},
            },
            "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": self.commit},
            "optional": {
                "source_sequence": candidate.source_id,
                "source_frame_start": candidate.frame_start,
                "source_frame_count": FRAME_COUNT + candidate.temporal_gap,
                "field_order": candidate.field_order,
                "field_temporal_gap_frames": candidate.temporal_gap,
                "audio_policy": "discarded_not_used",
            },
            "identity": {"sample_fingerprint": "0" * 64},
        }

    def _validate_sample(self, sample: Path) -> None:
        expected = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
        if {path.name for path in sample.iterdir()} != expected:
            raise ValueError(f"invalid four-file sample: {sample}")
        metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=sample.name, expected_commit=self.commit, require_1_2=True)
        for role in ("input", "target"):
            capture = cv2.VideoCapture(str(sample / f"{role}_video.mp4"))
            observed = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
            fps = capture.get(cv2.CAP_PROP_FPS); capture.release()
            if observed != (OUTPUT_SIZE, OUTPUT_SIZE, FRAME_COUNT) or abs(fps - FPS) > 0.01:
                raise ValueError(f"invalid {role} media")

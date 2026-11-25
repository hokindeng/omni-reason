"""Deterministic REVIDE Indoor Task 121 Gate B pipeline."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from core import TaskSample, compute_sample_fingerprint, validate_sample, video_metadata, write_sample

from .config import (
    FPS,
    PIPELINE_VERSION,
    PROMPT,
    RAW_S3_URI,
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
    PipelineConfig,
)
from .sources import DatasetArchive, SequenceSource
from .video import EncodingResult, FramePair, validate_existing_video_pair, write_and_validate_video_pair


def _media(filename: str, observed: dict[str, int | float]) -> dict[str, str | int | float]:
    return {
        "file": filename,
        "width": int(observed["width"]),
        "height": int(observed["height"]),
        "fps": float(observed["fps"]),
        "num_frames": int(observed["num_frames"]),
    }


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        config.validate()

    def inventory(self, archive: DatasetArchive) -> list[SequenceSource]:
        sequences = archive.sequences
        frame_pairs = sum(len(sequence.frame_names) for sequence in sequences)
        if len(sequences) != self.config.expected_sequences:
            raise ValueError(
                f"expected {self.config.expected_sequences} sequence pairs, found {len(sequences)}"
            )
        if frame_pairs != self.config.expected_frame_pairs:
            raise ValueError(
                f"expected {self.config.expected_frame_pairs} frame pairs, found {frame_pairs}"
            )
        if len({sequence.stable_key for sequence in sequences}) != len(sequences):
            raise ValueError("duplicate stable sequence identity")
        return sequences

    def selected(self, archive: DatasetArchive) -> list[tuple[int, SequenceSource]]:
        indexed = list(enumerate(self.inventory(archive)))
        if self.config.candidate_indices is not None:
            requested = set(self.config.candidate_indices)
            selected = [(index, sequence) for index, sequence in indexed if index in requested]
            missing = requested - {index for index, _ in selected}
            if missing:
                raise ValueError(f"candidate indices are outside the frozen inventory: {sorted(missing)}")
            return selected
        if self.config.num_samples is not None:
            return indexed[:self.config.num_samples]
        return indexed

    def _frames(self, archive: DatasetArchive, sequence: SequenceSource) -> list[FramePair]:
        frames: list[FramePair] = []
        for index, name in enumerate(sequence.frame_names):
            input_raw = archive.read_input(sequence, index)
            target_raw = archive.read_target(sequence, index)
            frames.append(FramePair(
                name=name,
                input_raw=input_raw,
                target_raw=target_raw,
                input_sha256=hashlib.sha256(input_raw).hexdigest(),
                target_sha256=hashlib.sha256(target_raw).hexdigest(),
            ))
        return frames

    def _metadata(
        self,
        sample_id: str,
        sequence: SequenceSource,
        frames: list[FramePair],
        encoding: EncodingResult,
        input_video: Path,
        target_video: Path,
    ) -> dict:
        input_media = video_metadata(input_video)
        target_media = video_metadata(target_video)
        expected_media = (
            encoding.output_width,
            encoding.output_height,
            FPS,
            encoding.frame_count,
        )
        for role, observed in (("input", input_media), ("target", target_media)):
            actual = (
                int(observed["width"]),
                int(observed["height"]),
                float(observed["fps"]),
                int(observed["num_frames"]),
            )
            if (
                actual[:2] != expected_media[:2]
                or abs(actual[2] - expected_media[2]) > 0.01
                or actual[3] != expected_media[3]
            ):
                raise ValueError(f"{role} media violates Task 121 contract: {observed}")
        metadata = {
            "schema_version": "1.1",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": SOURCE_DATASET,
                "split": sequence.split,
                "sample_id": sequence.stable_key,
                "uri": f"{RAW_S3_URI}#{sequence.stable_key}",
            },
            "media": {
                "input": _media("input_video.mp4", input_media),
                "target": _media("target_video.mp4", target_media),
            },
            "pipeline": {
                "name": f"{TASK_ID}_{TASK_NAME}_data-pipeline",
                "version": PIPELINE_VERSION,
            },
            "optional": {
                "target_origin": "source_ground_truth",
                "source_window": {
                    "archive_sha256": self.config.archive_sha256,
                    "sequence": sequence.sequence,
                    "first_frame_name": frames[0].name,
                    "last_frame_name": frames[-1].name,
                    "num_frames": len(frames),
                    "source_width": encoding.source_width,
                    "source_height": encoding.source_height,
                    "right_padding_pixels": encoding.right_padding_pixels,
                    "ordered_frame_names": [frame.name for frame in frames],
                    "hazy_frame_sha256": [frame.input_sha256 for frame in frames],
                    "gt_frame_sha256": [frame.target_sha256 for frame in frames],
                },
            },
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        return metadata

    def validate_existing(
        self,
        archive: DatasetArchive,
        sequence: SequenceSource,
        sample_id: str,
        destination: Path,
    ) -> Path:
        validate_sample(destination)
        if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"existing sample has non-exact prompt: {destination}")
        frames = self._frames(archive, sequence)
        encoding = validate_existing_video_pair(
            frames,
            destination / "input_video.mp4",
            destination / "target_video.mp4",
            FPS,
        )
        expected = self._metadata(
            sample_id,
            sequence,
            frames,
            encoding,
            destination / "input_video.mp4",
            destination / "target_video.mp4",
        )
        observed = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        if observed != expected:
            raise FileExistsError(
                f"existing sample contract or fingerprint differs and will not be overwritten: {destination}"
            )
        return destination

    def render_candidate(
        self,
        archive: DatasetArchive,
        candidate_index: int,
        sequence: SequenceSource,
        output_root: Path,
    ) -> Path:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"
        destination = Path(output_root) / sample_id
        if destination.exists():
            return self.validate_existing(archive, sequence, sample_id, destination)
        frames = self._frames(archive, sequence)
        with tempfile.TemporaryDirectory(prefix="task121-render-") as temporary:
            temporary_root = Path(temporary)
            input_video = temporary_root / "input_video.mp4"
            target_video = temporary_root / "target_video.mp4"
            encoding = write_and_validate_video_pair(frames, input_video, target_video, FPS)
            metadata = self._metadata(
                sample_id, sequence, frames, encoding, input_video, target_video
            )
            destination = write_sample(
                TaskSample(sample_id, input_video, target_video, PROMPT, metadata),
                Path(output_root),
            )
        self.validate_existing(archive, sequence, sample_id, destination)
        return destination

    def generate(self, archive: DatasetArchive) -> list[Path]:
        outputs: list[Path] = []
        for candidate_index, sequence in self.selected(archive):
            sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"
            existed = (Path(self.config.output_root) / sample_id).exists()
            output = self.render_candidate(
                archive, candidate_index, sequence, self.config.output_root
            )
            outputs.append(output)
            action = "skipped valid existing" if existed else "generated"
            print(f"{action} {sample_id} from {sequence.stable_key}")
        if not outputs:
            raise RuntimeError("no samples were selected")
        return outputs

"""Deterministic complete-sequence Task 130 Gate B pipeline."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from core import (
    TaskSample,
    compute_sample_fingerprint,
    validate_sample,
    video_metadata,
    write_sample,
)

from .config import (
    FPS,
    PIPELINE_VERSION,
    PROMPT,
    RAW_S3_URI,
    TASK_ID,
    TASK_NAME,
    PipelineConfig,
)
from .sources import Candidate, DatasetArchives
from .video import (
    FramePair,
    validate_existing_video_pair,
    write_and_validate_video_pair,
)


def _canonical_digest(items: list[str] | list[tuple[str, str]]) -> str:
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _media(filename: str, observed: dict[str, int | float]) -> dict[str, str | int | float]:
    return {
        "file": filename,
        "width": int(observed["width"]),
        "height": int(observed["height"]),
        "fps": float(observed["fps"]),
        "num_frames": int(observed["num_frames"]),
    }


class TaskPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        config.validate()
        self._inventory: list[Candidate] | None = None

    def inventory(self, archives: DatasetArchives) -> list[Candidate]:
        if self._inventory is None:
            candidates = archives.inventory()
            frame_pairs = sum(len(candidate.frame_names) for candidate in candidates)
            if len(candidates) != self.config.expected_sequences:
                raise ValueError(
                    f"expected {self.config.expected_sequences} sequences, found {len(candidates)}"
                )
            if frame_pairs != self.config.expected_frame_pairs:
                raise ValueError(
                    f"expected {self.config.expected_frame_pairs} frame pairs, found {frame_pairs}"
                )
            if [candidate.index for candidate in candidates] != list(range(len(candidates))):
                raise ValueError("candidate IDs are not continuous")
            if len({candidate.stable_key for candidate in candidates}) != len(candidates):
                raise ValueError("duplicate stable source identity")
            self._inventory = candidates
        return self._inventory

    def selected(self, archives: DatasetArchives) -> list[Candidate]:
        candidates = self.inventory(archives)
        if self.config.sample_indices is not None:
            return [candidates[index] for index in self.config.sample_indices]
        if self.config.num_samples is not None:
            return candidates[:self.config.num_samples]
        return candidates

    def _frames(self, archives: DatasetArchives, candidate: Candidate) -> list[FramePair]:
        return [
            FramePair(
                name=name,
                input_raw=input_raw,
                target_raw=target_raw,
                input_sha256=hashlib.sha256(input_raw).hexdigest(),
                target_sha256=hashlib.sha256(target_raw).hexdigest(),
            )
            for name, input_raw, target_raw in archives.read_candidate(candidate)
        ]

    def _metadata(
        self,
        candidate: Candidate,
        frames: list[FramePair],
        input_video: Path,
        target_video: Path,
    ) -> dict:
        input_media = video_metadata(input_video)
        target_media = video_metadata(target_video)
        expected = {
            "width": candidate.source_width,
            "height": candidate.source_height,
            "fps": FPS,
            "num_frames": len(frames),
        }
        for role, observed in (("input", input_media), ("target", target_media)):
            for key in ("width", "height", "num_frames"):
                if int(observed[key]) != int(expected[key]):
                    raise ValueError(f"{role} {key} violates Task 130 contract: {observed}")
            if abs(float(observed["fps"]) - FPS) > 0.01:
                raise ValueError(f"{role} FPS violates Task 130 contract: {observed}")
        optional = {
            "blur_capture": (
                "publisher_synthesized" if candidate.archive.family == "gopro"
                else "beam_splitter_real"
            ),
            "pairing": {
                "archive_sha256": candidate.archive.sha256,
                "input_member_prefix": candidate.input_prefix,
                "target_member_prefix": candidate.target_prefix,
                "first_frame_name": frames[0].name,
                "last_frame_name": frames[-1].name,
                "num_frames": len(frames),
                "frame_names_sha256": _canonical_digest([frame.name for frame in frames]),
                "input_frames_sha256": _canonical_digest(
                    [(frame.name, frame.input_sha256) for frame in frames]
                ),
                "target_frames_sha256": _canonical_digest(
                    [(frame.name, frame.target_sha256) for frame in frames]
                ),
                "target_uri": (
                    f"{RAW_S3_URI}/{candidate.archive.relative_key}"
                    f"#{candidate.target_prefix}/"
                ),
            },
        }
        if candidate.archive.intensity is not None:
            optional["bsd_intensity"] = candidate.archive.intensity
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
        metadata = {
            "schema_version": "1.1",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": candidate.dataset,
                "split": candidate.split,
                "sample_id": candidate.stable_key,
                "uri": (
                    f"{RAW_S3_URI}/{candidate.archive.relative_key}"
                    f"#{candidate.input_prefix}/"
                ),
            },
            "media": {
                "input": _media("input_video.mp4", input_media),
                "target": _media("target_video.mp4", target_media),
            },
            "pipeline": {
                "name": f"{TASK_ID}_{TASK_NAME}_data-pipeline",
                "version": PIPELINE_VERSION,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        return metadata

    def validate_existing(
        self,
        archives: DatasetArchives,
        candidate: Candidate,
        destination: Path,
    ) -> Path:
        validate_sample(destination)
        if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"existing sample has a non-exact prompt: {destination}")
        frames = self._frames(archives, candidate)
        validate_existing_video_pair(
            frames,
            destination / "input_video.mp4",
            destination / "target_video.mp4",
            fps=FPS,
            width=candidate.source_width,
            height=candidate.source_height,
        )
        expected = self._metadata(
            candidate,
            frames,
            destination / "input_video.mp4",
            destination / "target_video.mp4",
        )
        observed = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        if observed != expected:
            raise FileExistsError(
                f"existing sample differs and will not be overwritten: {destination}"
            )
        return destination

    def render_candidate(
        self,
        archives: DatasetArchives,
        candidate: Candidate,
        output_root: Path,
    ) -> Path:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
        destination = Path(output_root) / sample_id
        if destination.exists():
            return self.validate_existing(archives, candidate, destination)
        frames = self._frames(archives, candidate)
        with tempfile.TemporaryDirectory(prefix="task130-render-") as temporary:
            temporary_root = Path(temporary)
            input_video = temporary_root / "input_video.mp4"
            target_video = temporary_root / "target_video.mp4"
            write_and_validate_video_pair(
                frames,
                input_video,
                target_video,
                fps=FPS,
                width=candidate.source_width,
                height=candidate.source_height,
            )
            metadata = self._metadata(candidate, frames, input_video, target_video)
            destination = write_sample(
                TaskSample(sample_id, input_video, target_video, PROMPT, metadata),
                Path(output_root),
            )
        return self.validate_existing(archives, candidate, destination)

    def generate(self, archives: DatasetArchives) -> list[Path]:
        outputs: list[Path] = []
        for candidate in self.selected(archives):
            sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
            existed = (Path(self.config.output_root) / sample_id).exists()
            output = self.render_candidate(
                archives, candidate, self.config.output_root
            )
            outputs.append(output)
            action = "skipped valid existing" if existed else "generated"
            print(f"{action} {sample_id} from {candidate.stable_key}", flush=True)
        if not outputs:
            raise RuntimeError("no samples were selected")
        return outputs

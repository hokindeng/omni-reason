"""Deterministic Task 318 four-file TV2V generation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from core.base import FULL_COMMIT, compute_sample_fingerprint

from .config import (
    FLARE7K_CODE_REVISION,
    FPS,
    MODALITY,
    OUTPUT_FRAME_COUNT,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    REDS_REVISION,
    SOURCE_FRAME_COUNT,
    SOURCE_CLIP_END,
    SOURCE_CLIP_START,
    TASK_ID,
    TASK_NAME,
)
from .artifacts import publish_atomic_sample, validate_sample
from .media import encode_rgb, read_rgb
from .source import Candidate, load_candidates, sequence_digest, sha256_file
from .synthesis import composite_frame, load_flare, parameters_from_seed, render_flare


class Task318Pipeline:
    def __init__(
        self,
        candidate_manifest: Path,
        reds_root: Path,
        flare_root: Path,
        output: Path,
        *,
        commit: str,
    ):
        (
            self.candidates,
            self.candidate_manifest_sha256,
            self.raw_manifest_sha256,
        ) = load_candidates(candidate_manifest)
        self.reds_root = reds_root
        self.flare_root = flare_root
        self.output = output
        if not FULL_COMMIT.fullmatch(commit):
            raise ValueError("commit must be a full lowercase Git SHA")
        self.commit = commit

    def _source_frames(self, candidate: Candidate) -> list[Path]:
        directory = self.reds_root / candidate.sequence_directory
        frames = sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.casefold() in {".png", ".jpg", ".jpeg"}
        )
        if len(frames) != SOURCE_FRAME_COUNT:
            raise ValueError(f"source sequence must contain exactly 100 frames: {directory}")
        if sequence_digest(frames, self.reds_root) != candidate.sequence_sha256:
            raise ValueError(f"source sequence digest mismatch: {candidate.sequence_id}")
        return frames

    def _flare(self, candidate: Candidate) -> Path:
        path = self.flare_root / candidate.flare_path
        if sha256_file(path) != candidate.flare_sha256:
            raise ValueError(f"flare asset digest mismatch: {candidate.flare_path}")
        return path

    def validate_task_sample(
        self,
        directory: Path,
        expected_candidate: Candidate | None = None,
    ) -> None:
        validate_sample(directory, self.commit)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": MODALITY}:
            raise ValueError("sample task identity mismatch")
        optional = metadata["optional"]
        expected_ranges = {
            "source_frame_range": [SOURCE_CLIP_START, SOURCE_CLIP_END],
            "input_frame_range": [SOURCE_CLIP_START, SOURCE_CLIP_END],
            "flare_affected_frame_range": [SOURCE_CLIP_START, SOURCE_CLIP_END],
            "target_frame_range": [SOURCE_CLIP_START, SOURCE_CLIP_END],
        }
        for key, value in expected_ranges.items():
            if optional.get(key) != value:
                raise ValueError(f"{key} mismatch")
        if optional.get("candidate_manifest_sha256") != self.candidate_manifest_sha256:
            raise ValueError("candidate manifest identity mismatch")
        if optional.get("raw_source_manifest_sha256") != self.raw_manifest_sha256:
            raise ValueError("Raw manifest identity mismatch")
        if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT:
            raise ValueError("Prompt differs from frozen Task 318 instruction")
        if expected_candidate is not None:
            expected_sample_id = f"{TASK_ID}_{TASK_NAME}_{expected_candidate.index:09d}"
            if directory.name != expected_sample_id or metadata["sample_id"] != expected_sample_id:
                raise ValueError("sample directory does not match the expected candidate index")
            expected_source = {
                "dataset": "REDS+Flare7K++",
                "split": expected_candidate.split,
                "sample_id": expected_candidate.candidate_id,
                "uri": f"{expected_candidate.source_archive_uri}#{expected_candidate.sequence_directory}",
            }
            if metadata["source"] != expected_source:
                raise ValueError("sample source does not match the expected candidate")
            expected_optional = {
                "candidate_id": expected_candidate.candidate_id,
                "source_sequence_sha256": expected_candidate.sequence_sha256,
                "source_archive_uri": expected_candidate.source_archive_uri,
                "source_archive_version_id": expected_candidate.source_archive_version_id,
                "flare_asset_path": expected_candidate.flare_path,
                "flare_asset_sha256": expected_candidate.flare_sha256,
                "flare_archive_uri": expected_candidate.flare_archive_uri,
                "flare_archive_version_id": expected_candidate.flare_archive_version_id,
                "variant": expected_candidate.variant,
                "seed": expected_candidate.seed,
            }
            for key, value in expected_optional.items():
                if optional.get(key) != value:
                    raise ValueError(f"sample {key} does not match the expected candidate")

    def generate_one(self, candidate: Candidate) -> tuple[Path, bool]:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
        destination = self.output / sample_id
        if destination.exists():
            self.validate_task_sample(destination, candidate)
            return destination, True

        frame_paths = self._source_frames(candidate)
        clean_frames = [read_rgb(path) for path in frame_paths]
        first_shape = clean_frames[0].shape
        if any(frame.shape != first_shape for frame in clean_frames):
            raise ValueError("REDS sequence contains mixed frame geometry")
        height, width = first_shape[:2]

        flare_linear, flare_alpha = load_flare(str(self._flare(candidate)))
        parameters = parameters_from_seed(candidate.seed)
        target_frames = clean_frames[SOURCE_CLIP_START : SOURCE_CLIP_END + 1]
        input_frames = []
        frame_deltas: list[float] = []
        for index, clean in enumerate(target_frames):
            energy = render_flare(
                flare_linear,
                flare_alpha,
                width,
                height,
                index,
                len(target_frames),
                parameters,
            )
            corrupted = composite_frame(clean, energy)
            input_frames.append(corrupted)
            frame_deltas.append(
                float(np.mean(np.abs(corrupted.astype(np.int16) - clean.astype(np.int16))))
            )
        if len(input_frames) != OUTPUT_FRAME_COUNT or len(target_frames) != OUTPUT_FRAME_COUNT:
            raise ValueError("TV2V Input and Target must cover source frames 19-99")
        if float(np.mean(frame_deltas)) < 0.5:
            raise ValueError("synthetic flare is not materially visible")
        if float(np.std(frame_deltas)) < 0.01:
            raise ValueError("synthetic flare energy is temporally degenerate")

        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_name:
            stage = Path(temporary_name) / sample_id
            stage.mkdir(parents=True)
            input_media = encode_rgb(input_frames, stage / "input_video.mp4", FPS)
            target_media = encode_rgb(target_frames, stage / "target_video.mp4", FPS)
            (stage / "prompt.txt").write_text(PROMPT, encoding="utf-8")
            metadata: dict[str, Any] = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": MODALITY},
                "source": {
                    "dataset": "REDS+Flare7K++",
                    "split": candidate.split,
                    "sample_id": candidate.candidate_id,
                    "uri": f"{candidate.source_archive_uri}#{candidate.sequence_directory}",
                },
                "media": {
                    "input": {"file": "input_video.mp4", **input_media},
                    "target": {"file": "target_video.mp4", **target_media},
                },
                "pipeline": {
                    "name": PIPELINE_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": self.commit,
                },
                "optional": {
                    "candidate_manifest_sha256": self.candidate_manifest_sha256,
                    "raw_source_manifest_sha256": self.raw_manifest_sha256,
                    "candidate_id": candidate.candidate_id,
                    "reds_revision": REDS_REVISION,
                    "source_sequence_sha256": candidate.sequence_sha256,
                    "source_archive_uri": candidate.source_archive_uri,
                    "source_archive_version_id": candidate.source_archive_version_id,
                    "flare7k_code_revision": FLARE7K_CODE_REVISION,
                    "flare_asset_path": candidate.flare_path,
                    "flare_asset_sha256": candidate.flare_sha256,
                    "flare_archive_uri": candidate.flare_archive_uri,
                    "flare_archive_version_id": candidate.flare_archive_version_id,
                    "variant": candidate.variant,
                    "seed": candidate.seed,
                    "source_frame_range": [SOURCE_CLIP_START, SOURCE_CLIP_END],
                    "input_frame_range": [SOURCE_CLIP_START, SOURCE_CLIP_END],
                    "flare_affected_frame_range": [SOURCE_CLIP_START, SOURCE_CLIP_END],
                    "target_frame_range": [SOURCE_CLIP_START, SOURCE_CLIP_END],
                    "synthesis": parameters.as_metadata(),
                    "mean_affected_input_target_delta": float(np.mean(frame_deltas)),
                    "std_affected_input_target_delta": float(np.std(frame_deltas)),
                },
                "identity": {"sample_fingerprint": "0" * 64},
            }
            metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
            (stage / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            destination, skipped = publish_atomic_sample(stage, self.output, self.commit)
        self.validate_task_sample(destination, candidate)
        return destination, skipped

    def run(
        self,
        *,
        num_samples: int | None = None,
        candidate_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        selected = self.candidates
        if candidate_indices is not None:
            requested = set(candidate_indices)
            selected = [candidate for candidate in selected if candidate.index in requested]
            if {candidate.index for candidate in selected} != requested:
                raise ValueError("one or more candidate indices are unknown")
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("num_samples must be positive")
            selected = selected[:num_samples]
        results = []
        for candidate in selected:
            directory, skipped = self.generate_one(candidate)
            results.append({"sample_id": directory.name, "skipped": skipped})
        return {"generated": len(results), "results": results}

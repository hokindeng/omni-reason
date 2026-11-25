"""Deterministic four-file sample generation for Task 135."""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core import compute_sample_fingerprint

from .config import (
    CANONICAL_CODEC,
    CANONICAL_PIXEL_FORMAT,
    MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR,
    MAX_MEAN_ABSOLUTE_RGB_ERROR,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PRESENTATION_FPS,
    TASK_ID,
    TASK_NAME,
    VIDEO_TRACK_TIMESCALE,
    WINDOW_FRAMES,
    GenerationConfig,
)
from .generation_source import (
    FrameWindow,
    GenerationCandidate,
    GenerationCatalogue,
    PublisherFrameReader,
    load_generation_catalogue,
)
from .s3_store import ObjectRecord, S3Store
from .sample_io import validate_sample, write_sample
from .video import VideoFacts, write_and_validate_pair


@dataclass(frozen=True)
class GenerationResult:
    sample_id: str
    source_id: str
    local_action: str
    output_path: Path
    input: VideoFacts
    target: VideoFacts
    s3_objects: tuple[ObjectRecord, ...]

    def to_json(self) -> dict[str, Any]:
        """Return an audit-safe result without machine-local source/output paths."""
        return {
            "sample_id": self.sample_id,
            "source_id": self.source_id,
            "local_action": self.local_action,
            "input": asdict(self.input),
            "target": asdict(self.target),
            "s3_objects": [asdict(item) for item in self.s3_objects],
        }


def _media(filename: str, facts: VideoFacts) -> dict[str, str | int]:
    return {
        "file": filename,
        "width": facts.width,
        "height": facts.height,
        "fps": facts.fps,
        "num_frames": facts.num_frames,
    }


class TaskPipeline:
    def __init__(self, config: GenerationConfig) -> None:
        config.validate()
        self.config = config
        self.catalogue: GenerationCatalogue = load_generation_catalogue(
            config.inventories,
            config.quality_dispositions,
        )
        self.store = (
            S3Store(profile=config.profile, region=config.region)
            if config.s3_prefix is not None
            else None
        )

    def selected(self) -> tuple[GenerationCandidate, ...]:
        return self.catalogue.selected(
            num_samples=self.config.num_samples,
            sample_indices=self.config.sample_indices,
        )

    @staticmethod
    def sample_id(candidate: GenerationCandidate) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"

    def _metadata(
        self,
        candidate: GenerationCandidate,
        window: FrameWindow,
        input_facts: VideoFacts,
        target_facts: VideoFacts,
    ) -> dict[str, Any]:
        if (
            input_facts.width != target_facts.width
            or input_facts.height != target_facts.height
            or input_facts.fps != PRESENTATION_FPS
            or target_facts.fps != PRESENTATION_FPS
            or input_facts.num_frames != WINDOW_FRAMES
            or target_facts.num_frames != WINDOW_FRAMES
        ):
            raise ValueError("media facts violate the Task 135 contract")
        if (
            window.input_members[0] != candidate.first_input_frame_name
            or window.input_members[-1] != candidate.last_input_frame_name
            or window.target_members[0] != candidate.first_target_frame_name
            or window.target_members[-1] != candidate.last_target_frame_name
        ):
            raise ValueError("decoded source members differ from frozen inventory")
        sample_id = self.sample_id(candidate)
        optional = {
            "source_stratum": candidate.stratum,
            "source_pair_id": candidate.pair_id,
            "source_window": {
                "input_start_frame": candidate.input_start_frame,
                "input_end_frame_inclusive": candidate.input_end_frame,
                "target_start_frame": candidate.target_start_frame,
                "target_end_frame_inclusive": candidate.target_end_frame,
                "frame_count": WINDOW_FRAMES,
            },
            "temporal_correction": {
                "applied_target_offset_frames": (
                    candidate.applied_target_offset_frames
                ),
                "measurement_indeterminate": (
                    candidate.temporal_measurement_indeterminate
                ),
                "alignment_disposition": (
                    candidate.temporal_alignment_disposition
                ),
                "publisher_target_start_frame": (
                    candidate.publisher_target_start_frame
                ),
                "publisher_target_end_frame": (
                    candidate.publisher_target_end_frame
                ),
            },
            "source_members": {
                "input_first": window.input_members[0],
                "input_last": window.input_members[-1],
                "target_first": window.target_members[0],
                "target_last": window.target_members[-1],
            },
            "preprocessing": {
                "policy": (
                    "candidate_crop_then_identity_else_safe_passing_homography_"
                    "then_plan_gated_similarity_or_translation"
                ),
                "source_width": window.source_width,
                "source_height": window.source_height,
                "output_central_fraction": (
                    candidate.output_crop_fraction
                ),
                "method_frame_counts": dict(
                    sorted(Counter(window.preprocessing_methods).items())
                ),
                "per_frame_methods": list(window.preprocessing_methods),
                "target_to_input_matrices": list(
                    window.target_to_input_matrices
                ),
            },
            "inventory": {
                "file": candidate.inventory_file,
                "sha256": candidate.inventory_sha256,
            },
            "quality_disposition": {
                "file": candidate.quality_report_file,
                "sha256": candidate.quality_report_sha256,
                "prequality_index": candidate.prequality_index,
            },
            "presentation_fps": {
                "value": PRESENTATION_FPS,
                "basis": "task_defined_frame_sequence_playback",
                "publisher_native_fps_claimed": False,
            },
            "canonical_video": {
                "codec": CANONICAL_CODEC,
                "pixel_format": CANONICAL_PIXEL_FORMAT,
                "track_timescale": VIDEO_TRACK_TIMESCALE,
            },
            "source_rgb_error_policy": {
                "maximum_mean_absolute_error": MAX_MEAN_ABSOLUTE_RGB_ERROR,
                "maximum_frame_mean_absolute_error": (
                    MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR
                ),
            },
            "privacy": {
                "status": candidate.privacy,
                "requires_private_evidence": candidate.requires_private_evidence,
            },
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": candidate.dataset,
                "split": candidate.split,
                "sample_id": candidate.stable_key,
                "uri": candidate.source_uri,
            },
            "media": {
                "input": _media("input_video.mp4", input_facts),
                "target": _media("target_video.mp4", target_facts),
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.config.expected_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        return metadata

    def _render(
        self,
        candidate: GenerationCandidate,
        reader: PublisherFrameReader,
    ) -> GenerationResult:
        window = reader.read(candidate)
        sample_id = self.sample_id(candidate)
        destination = self.config.output_root / sample_id
        local_action = "skipped-valid-existing"
        if destination.exists():
            input_facts, target_facts = self._validate_existing(
                candidate, window, destination
            )
        else:
            local_action = "generated"
            with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary:
                temporary_root = Path(temporary)
                input_video = temporary_root / "input_video.mp4"
                target_video = temporary_root / "target_video.mp4"
                input_facts, target_facts = write_and_validate_pair(
                    window.input_rgb,
                    window.target_rgb,
                    input_video,
                    target_video,
                )
                metadata = self._metadata(
                    candidate,
                    window,
                    input_facts,
                    target_facts,
                )
                input_facts, target_facts = write_sample(
                    destination=destination,
                    input_frames=window.input_rgb,
                    target_frames=window.target_rgb,
                    input_video=input_video,
                    target_video=target_video,
                    metadata=metadata,
                    expected_commit=self.config.expected_commit,
                    input_facts=input_facts,
                    target_facts=target_facts,
                )
        s3_objects: tuple[ObjectRecord, ...] = ()
        if self.store is not None:
            assert self.config.s3_prefix is not None
            s3_objects = self.store.publish_sample(destination, self.config.s3_prefix)
        return GenerationResult(
            sample_id=sample_id,
            source_id=candidate.stable_key,
            local_action=local_action,
            output_path=destination,
            input=input_facts,
            target=target_facts,
            s3_objects=s3_objects,
        )

    def _validate_existing(
        self,
        candidate: GenerationCandidate,
        window: FrameWindow,
        destination: Path,
    ) -> tuple[VideoFacts, VideoFacts]:
        from .video import validate_existing_video

        input_facts = validate_existing_video(
            destination / "input_video.mp4",
            window.input_rgb,
            role="input",
        )
        target_facts = validate_existing_video(
            destination / "target_video.mp4",
            window.target_rgb,
            role="target",
        )
        metadata = self._metadata(
            candidate,
            window,
            input_facts,
            target_facts,
        )
        return validate_sample(
            destination,
            input_frames=window.input_rgb,
            target_frames=window.target_rgb,
            expected_metadata=metadata,
            expected_commit=self.config.expected_commit,
        )

    def generate(self) -> list[GenerationResult]:
        selected = self.selected()
        if not selected:
            raise RuntimeError("no samples selected")
        results: list[GenerationResult] = []
        with PublisherFrameReader(
            sdsd_root=self.config.sdsd_root,
            did_zip=self.config.did_zip,
            did_s3_uri=self.config.did_s3_uri,
            did_version_id=self.config.did_version_id,
            did_expected_size=self.config.did_expected_size,
            profile=self.config.profile,
            region=self.config.region,
        ) as reader:
            if self.config.workers == 1:
                rendered = map(lambda item: self._render(item, reader), selected)
                executor = None
            else:
                executor = ThreadPoolExecutor(
                    max_workers=self.config.workers,
                    thread_name_prefix="task135",
                )
                rendered = executor.map(
                    lambda item: self._render(item, reader),
                    selected,
                )
            try:
                for result in rendered:
                    results.append(result)
                    print(
                        f"{result.local_action} {result.sample_id} "
                        f"from {result.source_id}",
                        flush=True,
                    )
            finally:
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=True)
        return results

    def validate_output_set(self) -> dict[str, Any]:
        results = self.generate()
        fingerprints: set[str] = set()
        sources: set[str] = set()
        for result in results:
            metadata = json.loads(
                (result.output_path / "metadata.json").read_text(encoding="utf-8")
            )
            fingerprint = metadata["identity"]["sample_fingerprint"]
            source_id = metadata["source"]["sample_id"]
            if fingerprint in fingerprints:
                raise ValueError("duplicate sample fingerprint")
            if source_id in sources:
                raise ValueError("duplicate source window")
            fingerprints.add(fingerprint)
            sources.add(source_id)
        return {
            "eligible_candidate_count": len(self.catalogue.candidates),
            "sample_count": len(results),
            "unique_fingerprints": len(fingerprints),
            "unique_source_windows": len(sources),
            "results": [result.to_json() for result in results],
        }

from __future__ import annotations

import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core import compute_sample_fingerprint

from .config import (
    CANONICAL_CODEC,
    CANONICAL_PIXEL_FORMAT,
    EXPECTED_HEIGHT,
    EXPECTED_TARGET_FRAMES,
    EXPECTED_WIDTH,
    INPUT_FPS,
    INPUT_SOURCE_INDICES,
    MAX_ANCHOR_FRAME_MEAN_ABSOLUTE_RGB_ERROR,
    MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR,
    MAX_MEAN_ABSOLUTE_RGB_ERROR,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    SOURCE_ARCHIVE_SHA256,
    SOURCE_DATASET,
    SOURCE_MIRROR_PREFIX,
    TARGET_FPS,
    TASK_ID,
    TASK_NAME,
    PipelineConfig,
)
from .s3_store import ObjectRecord, S3Store
from .sample_io import validate_sample, write_sample
from .source import (
    Candidate,
    SourceInventory,
    load_source_inventory,
    validate_source_file,
)
from .video import (
    VideoFacts,
    decode_source,
    validate_existing_pair,
    write_and_validate_pair,
)


@dataclass(frozen=True)
class GenerationResult:
    sample_id: str
    source_id: str
    local_action: str
    output_path: str
    input: VideoFacts
    target: VideoFacts
    s3_objects: tuple[ObjectRecord, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source_id": self.source_id,
            "local_action": self.local_action,
            "output_path": self.output_path,
            "input": asdict(self.input),
            "target": asdict(self.target),
            "s3_objects": [asdict(item) for item in self.s3_objects],
        }


def _media(filename: str, facts: VideoFacts) -> dict[str, str | int | float]:
    return {
        "file": filename,
        "width": facts.width,
        "height": facts.height,
        "fps": float(facts.fps),
        "num_frames": facts.num_frames,
    }


class TaskPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        config.validate()
        self.config = config
        self.inventory: SourceInventory = load_source_inventory(config.source_inventory)
        self.store = (
            S3Store(profile=config.profile, region=config.region)
            if config.s3_prefix is not None
            else None
        )

    def selected(self) -> tuple[Candidate, ...]:
        return self.inventory.selected(
            num_samples=self.config.num_samples,
            sample_indices=self.config.sample_indices,
        )

    def _metadata(
        self,
        candidate: Candidate,
        input_facts: VideoFacts,
        target_facts: VideoFacts,
    ) -> dict[str, Any]:
        if (
            input_facts.width != EXPECTED_WIDTH
            or input_facts.height != EXPECTED_HEIGHT
            or input_facts.fps != INPUT_FPS
            or input_facts.num_frames != len(INPUT_SOURCE_INDICES)
            or target_facts.width != EXPECTED_WIDTH
            or target_facts.height != EXPECTED_HEIGHT
            or target_facts.fps != TARGET_FPS
            or target_facts.num_frames != EXPECTED_TARGET_FRAMES
        ):
            raise ValueError("media facts violate the Task 134 contract")
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
        optional = {
            "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
            "source_clip_relative_path": candidate.source_id,
            "source_scene_group": candidate.source_scene_group,
            "source_window": {"start": 0, "end_exclusive": EXPECTED_TARGET_FRAMES},
            "subsampling_phase": 0,
            "interpolation_factor": 4,
            "input_source_indices": list(INPUT_SOURCE_INDICES),
            "target_source_indices": {
                "start": 0,
                "end_inclusive": EXPECTED_TARGET_FRAMES - 1,
            },
            "ordered_source_frame_sha256": list(candidate.frame_rgb_sha256),
            "source_sequence_sha256": candidate.source_sequence_sha256,
            "canonical_video_codec": CANONICAL_CODEC,
            "canonical_pixel_format": CANONICAL_PIXEL_FORMAT,
            "source_rgb_error_policy": {
                "maximum_mean_absolute_error": MAX_MEAN_ABSOLUTE_RGB_ERROR,
                "maximum_frame_mean_absolute_error": (
                    MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR
                ),
                "maximum_anchor_frame_mean_absolute_error": (
                    MAX_ANCHOR_FRAME_MEAN_ABSOLUTE_RGB_ERROR
                ),
            },
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": SOURCE_DATASET,
                "split": "train",
                "sample_id": candidate.source_id,
                "uri": f"{SOURCE_MIRROR_PREFIX}{candidate.source_id}",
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
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        return metadata

    def _validate_existing(
        self,
        candidate: Candidate,
        source_frames: tuple[Any, ...],
        destination: Path,
    ) -> tuple[VideoFacts, VideoFacts]:
        input_facts, target_facts = validate_existing_pair(
            candidate,
            source_frames,
            destination / "input_video.mp4",
            destination / "target_video.mp4",
        )
        metadata = self._metadata(candidate, input_facts, target_facts)
        return validate_sample(
            destination,
            candidate=candidate,
            source_frames=source_frames,
            expected_metadata=metadata,
            expected_commit=self.config.expected_commit,
        )

    def render(self, candidate: Candidate) -> GenerationResult:
        source_path = validate_source_file(candidate, self.config.raw_root)
        source_frames = decode_source(source_path, candidate)
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
        destination = self.config.output_root / sample_id
        local_action = "skipped-valid-existing"
        if destination.exists():
            input_facts, target_facts = self._validate_existing(
                candidate,
                source_frames,
                destination,
            )
        else:
            local_action = "generated"
            with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary:
                temporary_root = Path(temporary)
                input_video = temporary_root / "input_video.mp4"
                target_video = temporary_root / "target_video.mp4"
                input_facts, target_facts = write_and_validate_pair(
                    source_frames,
                    candidate,
                    input_video,
                    target_video,
                )
                metadata = self._metadata(candidate, input_facts, target_facts)
                input_facts, target_facts = write_sample(
                    destination=destination,
                    candidate=candidate,
                    source_frames=source_frames,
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
            source_id=candidate.source_id,
            local_action=local_action,
            output_path=str(destination),
            input=input_facts,
            target=target_facts,
            s3_objects=s3_objects,
        )

    def generate(self) -> list[GenerationResult]:
        results: list[GenerationResult] = []
        selected = self.selected()
        if self.config.workers == 1:
            rendered = map(self.render, selected)
        else:
            executor = ThreadPoolExecutor(
                max_workers=self.config.workers,
                thread_name_prefix="task134",
            )
            rendered = executor.map(self.render, selected)
        try:
            for result in rendered:
                results.append(result)
                print(
                    f"{result.local_action} {result.sample_id} from {result.source_id}",
                    flush=True,
                )
        finally:
            if self.config.workers != 1:
                executor.shutdown(wait=True, cancel_futures=True)
        if not results:
            raise RuntimeError("no samples selected")
        return results

    def validate_output_set(self) -> dict[str, Any]:
        results = self.generate()
        fingerprints: set[str] = set()
        for result in results:
            metadata = json.loads(
                (Path(result.output_path) / "metadata.json").read_text(encoding="utf-8")
            )
            fingerprint = metadata["identity"]["sample_fingerprint"]
            if fingerprint in fingerprints:
                raise ValueError("duplicate sample fingerprint")
            fingerprints.add(fingerprint)
        return {
            "sample_count": len(results),
            "unique_fingerprints": len(fingerprints),
            "results": [result.to_json() for result in results],
        }

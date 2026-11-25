from __future__ import annotations

import hashlib
import json
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core import compute_sample_fingerprint

from .config import (
    FPS,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
    PipelineConfig,
)
from .s3_store import ObjectRecord, S3Store
from .sample_io import validate_sample, write_sample
from .source import (
    Candidate,
    SourceInventory,
    load_candidate_frames,
    load_source_inventory,
    materialize_lineage,
)
from .video import (
    VideoFacts,
    validate_existing_pair,
    write_and_validate_pair,
)


@dataclass(frozen=True)
class GenerationResult:
    sample_id: str
    source_id: str
    raw_cache_action: str
    local_action: str
    output_path: str
    input: VideoFacts
    target: VideoFacts
    s3_objects: tuple[ObjectRecord, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source_id": self.source_id,
            "raw_cache_action": self.raw_cache_action,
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


def _names_digest(names: tuple[str, ...]) -> str:
    return hashlib.sha256(
        "".join(f"{name}\n" for name in names).encode("utf-8")
    ).hexdigest()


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
        self._lineage_locks = {
            lineage.index: threading.Lock() for lineage in self.inventory.lineages
        }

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
        lineage = candidate.lineage
        if (
            input_facts.width != target_facts.width
            or input_facts.height != target_facts.height
            or input_facts.fps != FPS
            or target_facts.fps != FPS
            or input_facts.num_frames != len(lineage.frame_names)
            or target_facts.num_frames != len(lineage.frame_names)
        ):
            raise ValueError("media facts violate the Task 132 alignment contract")
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
        optional = {
            "upstream_source": lineage.source,
            "source_split": lineage.source_split,
            "gt_lineage_id": (
                f"{lineage.source}/{lineage.split}/{lineage.lineage_id}"
            ),
            "haze_beta": float(candidate.variant.beta),
            "hazy_folder": candidate.variant.hazy_folder,
            "ordered_frame_names_sha256": _names_digest(lineage.frame_names),
            "gt_sequence_sha256": lineage.gt_sequence_sha256,
            "hazy_sequence_sha256": candidate.variant.sequence_sha256,
            "lineage_package_sha256": lineage.object_sha256,
            "source_member_manifest_sha256": lineage.member_manifest_sha256,
            "source_geometry": {
                "width": lineage.width,
                "height": lineage.height,
            },
            "right_padding_pixels": lineage.width % 2,
            "bottom_padding_pixels": lineage.height % 2,
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": SOURCE_DATASET,
                "split": lineage.split,
                "sample_id": candidate.source_id,
                "uri": lineage.object_uri,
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

    def render(self, candidate: Candidate) -> GenerationResult:
        lineage = candidate.lineage
        with self._lineage_locks[lineage.index]:
            lineage_tar, raw_cache_action = materialize_lineage(
                lineage,
                self.config.raw_cache_root,
                profile=self.config.profile,
                region=self.config.region,
            )
        hazy_frames, gt_frames = load_candidate_frames(candidate, lineage_tar)
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
        destination = self.config.output_root / sample_id
        local_action = "skipped-valid-existing"
        if destination.exists():
            input_facts, target_facts = validate_existing_pair(
                destination,
                hazy_frames,
                gt_frames,
            )
            metadata = self._metadata(candidate, input_facts, target_facts)
            input_facts, target_facts = validate_sample(
                destination,
                hazy_frames=hazy_frames,
                gt_frames=gt_frames,
                expected_metadata=metadata,
                expected_commit=self.config.expected_commit,
            )
        else:
            local_action = "generated"
            with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary:
                temporary_root = Path(temporary)
                input_video = temporary_root / "input_video.mp4"
                target_video = temporary_root / "target_video.mp4"
                input_facts, target_facts = write_and_validate_pair(
                    hazy_frames,
                    gt_frames,
                    input_video,
                    target_video,
                )
                metadata = self._metadata(candidate, input_facts, target_facts)
                input_facts, target_facts = write_sample(
                    destination=destination,
                    hazy_frames=hazy_frames,
                    gt_frames=gt_frames,
                    input_video=input_video,
                    target_video=target_video,
                    metadata=metadata,
                    expected_commit=self.config.expected_commit,
                )
        s3_objects: tuple[ObjectRecord, ...] = ()
        if self.store is not None:
            assert self.config.s3_prefix is not None
            s3_objects = self.store.publish_sample(destination, self.config.s3_prefix)
        return GenerationResult(
            sample_id=sample_id,
            source_id=candidate.source_id,
            raw_cache_action=raw_cache_action,
            local_action=local_action,
            output_path=str(destination),
            input=input_facts,
            target=target_facts,
            s3_objects=s3_objects,
        )

    def generate(self) -> list[GenerationResult]:
        selected = self.selected()
        if not selected:
            raise RuntimeError("no samples selected")
        if self.config.workers == 1:
            rendered = map(self.render, selected)
            executor = None
        else:
            executor = ThreadPoolExecutor(
                max_workers=self.config.workers,
                thread_name_prefix="task132",
            )
            rendered = executor.map(self.render, selected)
        results: list[GenerationResult] = []
        try:
            for result in rendered:
                results.append(result)
                print(
                    f"{result.local_action} {result.sample_id} from {result.source_id}",
                    flush=True,
                )
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
        return results

    def validate_output_set(self) -> dict[str, Any]:
        results = self.generate()
        fingerprints: set[str] = set()
        source_ids: set[str] = set()
        for result in results:
            metadata = json.loads(
                (Path(result.output_path) / "metadata.json").read_text(encoding="utf-8")
            )
            fingerprint = metadata["identity"]["sample_fingerprint"]
            if fingerprint in fingerprints:
                raise ValueError("duplicate sample fingerprint")
            if result.source_id in source_ids:
                raise ValueError("duplicate source sample identity")
            fingerprints.add(fingerprint)
            source_ids.add(result.source_id)
        return {
            "sample_count": len(results),
            "unique_fingerprints": len(fingerprints),
            "unique_source_ids": len(source_ids),
            "results": [result.to_json() for result in results],
        }

"""Deterministic InFlux++ Synth full-subset Task 403 pipeline."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    DATASET,
    EXPECTED_SCENES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_S3_URI,
    REGION,
    SAMPLE_FRAMES,
    SOURCE_DATASET_REVISION,
    TASK_ID,
    TASK_NAME,
)
from .inventory import (
    PublisherInventory,
    PublisherScene,
    StagedInventory,
    expected_scene_keys,
    load_publisher_inventory,
    load_staged_inventory,
)
from .render import (
    RenderStats,
    load_camera_sequence,
    render_window,
    select_dynamic_window,
)
from .sample_io import (
    build_metadata,
    probe_video,
    publish_atomic_sample,
    publish_sample_s3,
    validate_sample,
)
from .source import make_s3_client, open_scene_workspace, sha256_file


@dataclass(frozen=True)
class Candidate:
    index: int
    partition: str
    scene_id: str

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def source_scene_uri(self) -> str:
        return f"{RAW_S3_URI}{self.partition}/{self.scene_id}/"


@dataclass(frozen=True)
class GenerationConfig:
    repository_root: Path
    publisher_inventory_path: Path
    output_root: Path
    expected_commit: str
    stage: str = "raw"
    staged_inventory_path: Path | None = None
    local_source_root: Path | None = None
    num_samples: int | None = None
    candidate_indices: tuple[int, ...] | None = None
    s3_prefix: str | None = None
    profile: str | None = None
    region: str = REGION

    def validate(self) -> None:
        if self.stage not in {"raw", "local", "validation", "full"}:
            raise ValueError("stage must be raw, local, validation, or full")
        if re.fullmatch(r"[0-9a-f]{40}", self.expected_commit) is None:
            raise ValueError("expected_commit must be a full lowercase commit SHA")
        if not self.publisher_inventory_path.is_file():
            raise ValueError("publisher inventory is absent")
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.candidate_indices is not None:
            raise ValueError("num_samples and candidate_indices are mutually exclusive")
        if self.candidate_indices is not None and (
            not self.candidate_indices
            or min(self.candidate_indices) < 0
            or len(self.candidate_indices) != len(set(self.candidate_indices))
        ):
            raise ValueError("candidate_indices must be unique non-negative integers")
        if self.stage == "raw":
            if (
                self.local_source_root is not None
                or self.staged_inventory_path is not None
                or self.s3_prefix is not None
            ):
                raise ValueError("raw generation reads canonical Raw S3 only")
        elif self.stage == "local":
            if self.local_source_root is None or not self.local_source_root.is_dir():
                raise ValueError("local generation requires --local-source-root")
            if self.staged_inventory_path is not None or self.s3_prefix is not None:
                raise ValueError("local generation cannot use formal staged/S3 outputs")
        else:
            if self.local_source_root is not None:
                raise ValueError("formal generation cannot read workstation/local Raw")
            if self.staged_inventory_path is None or not self.staged_inventory_path.is_file():
                raise ValueError("formal generation requires a staged source inventory")
            if self.s3_prefix is None:
                raise ValueError("formal generation requires an S3 output prefix")


class Task403Pipeline:
    def __init__(self, config: GenerationConfig) -> None:
        config.validate()
        self.config = config
        self.publisher: PublisherInventory = load_publisher_inventory(
            config.publisher_inventory_path
        )
        self.staged: StagedInventory | None = None
        self.s3 = None
        if config.staged_inventory_path is not None:
            self.staged = load_staged_inventory(
                config.staged_inventory_path,
                publisher=self.publisher,
            )
            self.s3 = make_s3_client(profile=config.profile, region=config.region)
        elif config.stage == "raw":
            self.s3 = make_s3_client(profile=config.profile, region=config.region)
        self.candidates = tuple(
            Candidate(index, partition, scene_id)
            for index, (partition, scene_id) in enumerate(expected_scene_keys())
        )
        if len(self.candidates) != EXPECTED_SCENES:
            raise ValueError("Task 403 candidate census differs")
        if config.stage == "full" and (
            self.staged is None or len(self.staged.scenes) != EXPECTED_SCENES
        ):
            raise ValueError("Task 403 Full requires all 818 staged full-subset scenes")

    def selected(self) -> tuple[Candidate, ...]:
        if self.config.candidate_indices is not None:
            if max(self.config.candidate_indices) >= len(self.candidates):
                raise ValueError("candidate index exceeds the Task 403 census")
            return tuple(self.candidates[index] for index in self.config.candidate_indices)
        if self.config.num_samples is not None:
            return self.candidates[: self.config.num_samples]
        return self.candidates

    def _publisher_scene(self, candidate: Candidate) -> PublisherScene:
        return self.publisher.scene(candidate.partition, candidate.scene_id)

    def _staged_scene(self, candidate: Candidate):
        if self.staged is None:
            return None
        return self.staged.scene(candidate.partition, candidate.scene_id)

    def _archive_facts(self, scene: PublisherScene) -> list[dict[str, object]]:
        return [
            {
                "name": archive.name,
                "bytes": archive.bytes,
                "sha256": archive.sha256,
            }
            for archive in scene.archives
        ]

    def _optional(
        self,
        candidate: Candidate,
        scene: PublisherScene,
        stats: RenderStats,
    ) -> dict[str, Any]:
        summary = stats.metadata_summary()
        # Render-frame hashes are execution evidence, not logical sample identity.
        summary.pop("render")
        return {
            "source_revision": SOURCE_DATASET_REVISION,
            "publisher_inventory_sha256": self.publisher.digest,
            "candidate_index": candidate.index,
            "partition": candidate.partition,
            "scene_id": candidate.scene_id,
            "publisher_archives": self._archive_facts(scene),
            **summary,
        }

    def _source_id(self, candidate: Candidate, first_frame: int, last_frame: int) -> str:
        return (
            f"{candidate.partition}/{candidate.scene_id}:"
            f"{first_frame:04d}-{last_frame:04d}"
        )

    def _validate_existing(self, candidate: Candidate, destination: Path) -> dict[str, Any]:
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        optional = metadata.get("optional", {})
        frame_window = optional.get("frame_window", {})
        scene = self._publisher_scene(candidate)
        if (
            metadata.get("sample_id") != candidate.sample_id
            or metadata.get("source", {}).get("dataset") != DATASET
            or metadata.get("source", {}).get("split") != candidate.partition
            or metadata.get("source", {}).get("uri") != candidate.source_scene_uri
            or optional.get("candidate_index") != candidate.index
            or optional.get("partition") != candidate.partition
            or optional.get("scene_id") != candidate.scene_id
            or optional.get("publisher_inventory_sha256") != self.publisher.digest
            or optional.get("publisher_archives") != self._archive_facts(scene)
            or frame_window.get("frame_count") != SAMPLE_FRAMES
            or metadata.get("source", {}).get("sample_id")
            != self._source_id(
                candidate,
                int(frame_window.get("first_frame_id", -1)),
                int(frame_window.get("last_frame_id", -1)),
            )
        ):
            raise ValueError(f"existing Task 403 sample identity differs: {destination}")
        input_facts, target_facts, metadata = validate_sample(
            destination,
            expected_prompt=PROMPT,
            expected_metadata=None,
            expected_commit=self.config.expected_commit,
        )
        return {
            "sample_id": candidate.sample_id,
            "candidate_index": candidate.index,
            "partition": candidate.partition,
            "scene_id": candidate.scene_id,
            "action": "skipped-valid",
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            "input_sha256": input_facts.sha256,
            "target_sha256": target_facts.sha256,
            "payload_bytes": sum((destination / name).stat().st_size for name in (
                "input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"
            )),
            "s3_objects": [],
        }

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            result = self._validate_existing(candidate, destination)
            if self.config.s3_prefix is not None:
                assert self.s3 is not None
                result["s3_objects"] = publish_sample_s3(
                    self.s3, destination, self.config.s3_prefix
                )
            return result

        publisher_scene = self._publisher_scene(candidate)
        staged_scene = self._staged_scene(candidate)
        with open_scene_workspace(
            publisher_scene=publisher_scene,
            staged_scene=staged_scene,
            local_source_root=self.config.local_source_root,
            s3_client=self.s3,
            raw_s3_scene=self.config.stage == "raw",
        ) as workspace:
            cameras = load_camera_sequence(workspace.cameras)
            selection = select_dynamic_window(cameras)
            materialized = workspace.materialize_window(selection.frame_ids)
            with tempfile.TemporaryDirectory(prefix=f"{candidate.sample_id}-render-") as temporary:
                root = Path(temporary)
                input_video = root / "input_video.mp4"
                target_video = root / "target_video.mp4"
                stats = render_window(
                    materialized,
                    cameras,
                    partition=candidate.partition,
                    scene_id=candidate.scene_id,
                    input_video=input_video,
                    target_video=target_video,
                    selection=selection,
                )
                input_facts = probe_video(input_video)
                target_facts = probe_video(target_video)
                optional = self._optional(candidate, publisher_scene, stats)
                metadata = build_metadata(
                    sample_id=candidate.sample_id,
                    task_id=TASK_ID,
                    task_name=TASK_NAME,
                    dataset=DATASET,
                    split=candidate.partition,
                    source_id=self._source_id(
                        candidate, selection.start_frame, selection.end_frame
                    ),
                    source_uri=candidate.source_scene_uri,
                    pipeline_name=PIPELINE_NAME,
                    pipeline_version=PIPELINE_VERSION,
                    pipeline_commit=self.config.expected_commit,
                    optional=optional,
                    input_facts=input_facts,
                    target_facts=target_facts,
                )
                published = publish_atomic_sample(
                    output_root=self.config.output_root,
                    sample_id=candidate.sample_id,
                    input_video=input_video,
                    target_video=target_video,
                    prompt=PROMPT,
                    metadata=metadata,
                )
        validated_input, validated_target, validated_metadata = validate_sample(
            published,
            expected_prompt=PROMPT,
            expected_metadata=metadata,
            expected_commit=self.config.expected_commit,
        )
        result: dict[str, Any] = {
            "sample_id": candidate.sample_id,
            "candidate_index": candidate.index,
            "partition": candidate.partition,
            "scene_id": candidate.scene_id,
            "action": "created",
            "source_id": validated_metadata["source"]["sample_id"],
            "sample_fingerprint": validated_metadata["identity"]["sample_fingerprint"],
            "input_sha256": validated_input.sha256,
            "target_sha256": validated_target.sha256,
            "input_raw_frames_sha256": stats.input_raw_frames_sha256,
            "target_raw_frames_sha256": stats.target_raw_frames_sha256,
            "payload_bytes": sum((published / name).stat().st_size for name in (
                "input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"
            )),
            "render_stats": stats.metadata_summary(),
            "s3_objects": [],
        }
        if self.config.s3_prefix is not None:
            assert self.s3 is not None
            result["s3_objects"] = publish_sample_s3(
                self.s3, published, self.config.s3_prefix
            )
        return result

    def generate(self) -> dict[str, Any]:
        selected = self.selected()
        if self.staged is not None:
            staged_keys = {(scene.partition, scene.scene_id) for scene in self.staged.scenes}
            missing = [
                f"{candidate.partition}/{candidate.scene_id}"
                for candidate in selected
                if (candidate.partition, candidate.scene_id) not in staged_keys
            ]
            if missing:
                raise ValueError(f"selected Task 403 scenes are not staged: {missing[:8]}")
        results = [self.generate_one(candidate) for candidate in selected]
        sample_ids = [item["sample_id"] for item in results]
        fingerprints = [item["sample_fingerprint"] for item in results]
        source_ids = [
            json.loads(
                (self.config.output_root / item["sample_id"] / "metadata.json").read_text(
                    encoding="utf-8"
                )
            )["source"]["sample_id"]
            for item in results
        ]
        if (
            len(sample_ids) != len(set(sample_ids))
            or len(fingerprints) != len(set(fingerprints))
            or len(source_ids) != len(set(source_ids))
        ):
            raise ValueError("Task 403 generated sample/source/fingerprint identity is not unique")
        return {
            "schema_version": "task403-generation-audit/1",
            "task_id": TASK_ID,
            "task_name": TASK_NAME,
            "pipeline_version": PIPELINE_VERSION,
            "pipeline_commit": self.config.expected_commit,
            "stage": self.config.stage,
            "publisher_inventory_sha256": self.publisher.digest,
            "staged_source_inventory_sha256": self.staged.digest if self.staged else None,
            "expected_full_samples": len(self.candidates),
            "selected_candidate_indices": [candidate.index for candidate in selected],
            "selected_samples": len(results),
            "created_samples": sum(item["action"] == "created" for item in results),
            "skipped_valid_samples": sum(item["action"] == "skipped-valid" for item in results),
            "payload_objects": 4 * len(results),
            "payload_bytes": sum(int(item["payload_bytes"]) for item in results),
            "s3_object_records": sum(len(item["s3_objects"]) for item in results),
            "sample_set_sha256": hashlib.sha256(
                json.dumps(
                    [
                        {
                            "sample_id": item["sample_id"],
                            "source_id": source_id,
                            "fingerprint": item["sample_fingerprint"],
                            "input_sha256": item["input_sha256"],
                            "target_sha256": item["target_sha256"],
                        }
                        for item, source_id in zip(results, source_ids)
                    ],
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
            "results": results,
        }


def audit_file_sha256(path: Path) -> str:
    return sha256_file(path)

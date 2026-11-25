"""Deterministic achieved-goal Two-Rooms video rollout pipeline for Task 470."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3

from .config import (
    CANONICAL_ROUTE_SPEED,
    DATASET,
    DOOR_CENTER_Y,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    PROMPT_POLICY,
    RENDERER_POLICY,
    ROUTE_POLICY,
    SELECTION_POLICY,
    SOURCE_PAYLOAD_BYTES,
    SOURCE_PAYLOAD_KEY,
    SOURCE_PAYLOAD_SHA256,
    SOURCE_PAYLOAD_URI,
    SOURCE_PAYLOAD_VERSION_ID,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
    WALL_CENTER_X,
)
from .inventory import (
    Candidate,
    CandidateInventory,
    load_candidate_inventory,
    load_source_inventory,
)
from .media import validate_task_media, write_png, write_video
from .sample_io import (
    build_metadata,
    publish_atomic_sample,
    publish_sample_s3,
    validate_sample,
)
from .source import (
    Task470Source,
    validate_source_inventory_record,
    validate_source_provenance,
)


@dataclass(frozen=True)
class GenerationConfig:
    source_hdf5: Path
    source_inventory_path: Path
    candidate_inventory_path: Path
    output_root: Path
    expected_commit: str
    stage: str = "local"
    num_samples: int | None = None
    sample_indices: tuple[int, ...] | None = None
    source_provenance_path: Path | None = None
    fixture_mode: bool = False
    verify_hdf5_sha256: bool = False
    s3_prefix: str | None = None
    profile: str | None = None
    region: str = "us-east-2"
    workers: int = 1

    def validate(self) -> None:
        if self.stage not in {"local", "validation", "full"}:
            raise ValueError("stage must be local, validation, or full")
        if re.fullmatch(r"[0-9a-f]{40}", self.expected_commit) is None:
            raise ValueError("expected_commit must be a full lowercase commit SHA")
        if not self.source_hdf5.is_file():
            raise ValueError(f"source HDF5 is absent: {self.source_hdf5}")
        for path in (self.source_inventory_path, self.candidate_inventory_path):
            if not path.is_file():
                raise ValueError(f"frozen inventory is absent: {path}")
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.sample_indices is not None:
            raise ValueError("num_samples and sample_indices are mutually exclusive")
        if self.sample_indices is not None and (
            not self.sample_indices
            or min(self.sample_indices) < 0
            or len(self.sample_indices) != len(set(self.sample_indices))
        ):
            raise ValueError("sample_indices must be unique non-negative integers")
        if not 1 <= self.workers <= 8:
            raise ValueError("workers must be between 1 and 8")
        if self.stage != "local" and self.fixture_mode:
            raise ValueError("formal generation cannot use fixture mode")
        if self.stage != "local" and self.source_provenance_path is None:
            raise ValueError("formal generation requires source provenance")
        if self.stage == "full" and (
            self.num_samples is not None or self.sample_indices is not None
        ):
            raise ValueError("Full must process the complete frozen inventory")


class GoalConditionedTwoRoomsPipeline:
    def __init__(self, config: GenerationConfig) -> None:
        config.validate()
        self.config = config
        self.source_inventory = load_source_inventory(config.source_inventory_path)
        if not config.fixture_mode:
            validate_source_inventory_record(self.source_inventory)
        self.candidate_inventory: CandidateInventory = load_candidate_inventory(
            config.candidate_inventory_path, purpose=config.stage
        )
        if (
            self.candidate_inventory.source_inventory_sha256
            != self.source_inventory["inventory_sha256"]
        ):
            raise ValueError("candidate/source inventory digests differ")
        self.provenance: dict[str, Any] | None = None
        if config.source_provenance_path is not None:
            self.provenance = validate_source_provenance(
                config.source_provenance_path,
                config.source_hdf5,
                verify_hdf5_sha256=config.verify_hdf5_sha256,
            )
            if (
                self.candidate_inventory.source_hdf5_sha256
                != self.provenance["hdf5_sha256"]
            ):
                raise ValueError("candidate inventory/HDF5 provenance digests differ")
        self.s3 = None
        if config.s3_prefix is not None:
            session = boto3.Session(
                profile_name=config.profile, region_name=config.region
            )
            self.s3 = session.client("s3")

    def _selection(self) -> tuple[Candidate, ...]:
        candidates = self.candidate_inventory.candidates
        if self.config.sample_indices is not None:
            candidates_by_index = {
                candidate.index: candidate for candidate in candidates
            }
            try:
                return tuple(
                    candidates_by_index[index] for index in self.config.sample_indices
                )
            except KeyError as error:
                raise ValueError(
                    "sample index is excluded or outside the frozen inventory"
                ) from error
        if self.config.num_samples is not None:
            return candidates[: self.config.num_samples]
        return candidates

    @staticmethod
    def _sample_id(candidate: Candidate) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"

    def _optional(self, candidate: Candidate, bundle) -> dict[str, Any]:
        provenance_hdf5_sha = (
            str(self.provenance["hdf5_sha256"])
            if self.provenance is not None
            else "fixture"
        )
        return {
            "source_revision": SOURCE_REVISION,
            "source_payload": {
                "key": SOURCE_PAYLOAD_KEY,
                "version_id": SOURCE_PAYLOAD_VERSION_ID,
                "bytes": SOURCE_PAYLOAD_BYTES,
                "sha256": SOURCE_PAYLOAD_SHA256,
            },
            "source_hdf5_sha256": provenance_hdf5_sha,
            "source_inventory_sha256": self.source_inventory["inventory_sha256"],
            "candidate_inventory_sha256": self.candidate_inventory.digest,
            "selection_policy": SELECTION_POLICY,
            "prompt_policy": PROMPT_POLICY,
            "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
            "episode": {
                "index": candidate.episode_index,
                "length": candidate.episode_length,
                "offset": candidate.episode_offset,
            },
            "window": {
                "history_start_step": candidate.history_start_step,
                "history_end_step": candidate.history_end_step,
                "source_future_start_step": candidate.source_future_start_step,
                "source_future_end_step": candidate.source_future_end_step,
                "reference_goal_step": candidate.reference_goal_step,
            },
            "source_navigation": {
                "crossing_step": candidate.source_crossing_step,
                "crossing_y": candidate.source_crossing_y,
                "start_side": "left" if candidate.start_side == -1 else "right",
                "goal_side": "left" if candidate.goal_side == -1 else "right",
                "final_goal_distance": candidate.final_goal_distance,
            },
            "source_array_sha256": {
                "history_pixels": bundle.history_sha256,
                "source_future_pixels": bundle.source_future_sha256,
                "reference_goal_frame": bundle.reference_frame_sha256,
            },
            "canonical_target_array_sha256": bundle.target_sha256,
            "canonical_route": {
                "policy": ROUTE_POLICY,
                "renderer_policy": RENDERER_POLICY,
                "start": [round(float(value), 6) for value in bundle.route.start],
                "doorway_center": [WALL_CENTER_X, DOOR_CENTER_Y],
                "goal": [round(float(value), 6) for value in bundle.route.goal],
                "speed_pixels_per_frame": CANONICAL_ROUTE_SPEED,
                "first_leg_distance": round(bundle.route.first_leg_distance, 6),
                "second_leg_distance": round(bundle.route.second_leg_distance, 6),
                "total_distance": round(bundle.route.distance, 6),
                "first_leg_frames": bundle.route.first_leg_frames,
                "second_leg_frames": bundle.route.second_leg_frames,
                "target_frames": bundle.route.frame_count,
                "positions_sha256": bundle.route.positions_sha256,
            },
            "reference_renderer_distance": bundle.reference_renderer_distance,
            "input_layout": "16-frame-real-history-only",
            "reference_semantics": (
                "lossless-achieved-terminal-goal-frame-removed-from-input"
            ),
            "target_layout": (
                f"{bundle.route.frame_count}-frame-deterministic-rendered-future-"
                "via-exact-doorway-center-ending-at-referenced-achieved-goal"
            ),
        }

    def _validate_existing(self, candidate: Candidate, destination: Path, bundle):
        metadata = json.loads(
            (destination / "metadata.json").read_text(encoding="utf-8")
        )
        optional = metadata.get("optional", {})
        if (
            metadata.get("sample_id") != self._sample_id(candidate)
            or metadata.get("source", {}).get("sample_id") != candidate.source_id
            or metadata.get("source", {}).get("uri")
            != f"{SOURCE_PAYLOAD_URI}?versionId={SOURCE_PAYLOAD_VERSION_ID}"
            or optional.get("source_inventory_sha256")
            != self.source_inventory["inventory_sha256"]
            or optional.get("candidate_inventory_sha256")
            != self.candidate_inventory.digest
            or optional.get("selection_policy") != SELECTION_POLICY
            or optional.get("prompt_policy") != PROMPT_POLICY
            or optional.get("source_array_sha256", {}).get("history_pixels")
            != bundle.history_sha256
            or optional.get("source_array_sha256", {}).get("source_future_pixels")
            != bundle.source_future_sha256
            or optional.get("source_array_sha256", {}).get("reference_goal_frame")
            != bundle.reference_frame_sha256
            or optional.get("canonical_target_array_sha256")
            != bundle.target_sha256
            or optional.get("canonical_route", {}).get("positions_sha256")
            != bundle.route.positions_sha256
        ):
            raise ValueError(
                f"existing Task 470 sample identity differs: {destination}"
            )
        input_facts, target_facts, reference_facts, relationship = validate_sample(
            destination,
            expected_prompt=PROMPT,
            expected_metadata=metadata,
            expected_commit=self.config.expected_commit,
            expected_input_frames=bundle.input_frames,
            expected_target_frames=bundle.target_frames,
            expected_reference_frame=bundle.reference_frame,
        )
        return self._result(
            candidate,
            action="skipped-valid",
            destination=destination,
            input_sha256=input_facts.sha256,
            target_sha256=target_facts.sha256,
            reference_sha256=reference_facts.sha256,
            relationship=relationship,
            s3_objects=[],
        )

    @staticmethod
    def _result(
        candidate: Candidate,
        *,
        action: str,
        destination: Path,
        input_sha256: str,
        target_sha256: str,
        reference_sha256: str,
        relationship: dict[str, Any],
        s3_objects: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "sample_id": GoalConditionedTwoRoomsPipeline._sample_id(candidate),
            "candidate_index": candidate.index,
            "source_id": candidate.source_id,
            "action": action,
            "input_sha256": input_sha256,
            "target_sha256": target_sha256,
            "reference_sha256": reference_sha256,
            "core_object_count": 4,
            "reference_object_count": 1,
            "payload_object_count": 5,
            "payload_bytes": sum(
                item.stat().st_size for item in destination.rglob("*") if item.is_file()
            ),
            "media_relationship": relationship,
            "s3_objects": s3_objects,
        }

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        sample_id = self._sample_id(candidate)
        destination = self.config.output_root / sample_id
        with Task470Source(
            self.config.source_hdf5, fixture_mode=self.config.fixture_mode
        ) as source:
            bundle = source.read_candidate(candidate)
        if destination.exists():
            result = self._validate_existing(candidate, destination, bundle)
            if self.s3 is not None:
                result["s3_objects"] = publish_sample_s3(
                    self.s3,
                    destination,
                    self.config.s3_prefix or "",
                    stage="Validation"
                    if self.config.stage == "validation"
                    else "Final",
                )
            return result

        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as directory:
            temporary = Path(directory)
            input_path = temporary / "input_video.mp4"
            target_path = temporary / "target_video.mp4"
            reference_path = temporary / "goal_state.png"
            write_video(input_path, bundle.input_frames)
            write_video(target_path, bundle.target_frames)
            write_png(reference_path, bundle.reference_frame)
            input_facts, target_facts, reference_facts, _ = validate_task_media(
                input_path,
                target_path,
                reference_path,
                expected_input_frames=bundle.input_frames,
                expected_target_frames=bundle.target_frames,
                expected_reference_frame=bundle.reference_frame,
            )
            metadata = build_metadata(
                sample_id=sample_id,
                dataset=DATASET,
                split="train",
                source_id=candidate.source_id,
                source_uri=(
                    f"{SOURCE_PAYLOAD_URI}?versionId={SOURCE_PAYLOAD_VERSION_ID}"
                ),
                pipeline_name=PIPELINE_NAME,
                pipeline_version=PIPELINE_VERSION,
                pipeline_commit=self.config.expected_commit,
                optional=self._optional(candidate, bundle),
                input_facts=input_facts,
                target_facts=target_facts,
                reference_facts=reference_facts,
            )
            publish_atomic_sample(
                output_root=self.config.output_root,
                sample_id=sample_id,
                input_video=input_path,
                target_video=target_path,
                reference_image=reference_path,
                prompt=PROMPT,
                metadata=metadata,
            )
        input_facts, target_facts, reference_facts, relationship = validate_sample(
            destination,
            expected_prompt=PROMPT,
            expected_metadata=metadata,
            expected_commit=self.config.expected_commit,
            expected_input_frames=bundle.input_frames,
            expected_target_frames=bundle.target_frames,
            expected_reference_frame=bundle.reference_frame,
        )
        objects = (
            publish_sample_s3(
                self.s3,
                destination,
                self.config.s3_prefix or "",
                stage="Validation" if self.config.stage == "validation" else "Final",
            )
            if self.s3 is not None
            else []
        )
        return self._result(
            candidate,
            action="created",
            destination=destination,
            input_sha256=input_facts.sha256,
            target_sha256=target_facts.sha256,
            reference_sha256=reference_facts.sha256,
            relationship=relationship,
            s3_objects=objects,
        )

    def generate(self) -> dict[str, Any]:
        selected = self._selection()
        if not selected:
            raise ValueError("Task 470 generation selection is empty")
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.config.workers
        ) as executor:
            results = list(executor.map(self.generate_one, selected))
        results.sort(key=lambda item: int(item["candidate_index"]))
        return {
            "schema_version": "task470-generation-audit/1",
            "task_id": TASK_ID,
            "task_name": TASK_NAME,
            "stage": self.config.stage,
            "pipeline_version": PIPELINE_VERSION,
            "pipeline_commit": self.config.expected_commit,
            "source_inventory_sha256": self.source_inventory["inventory_sha256"],
            "candidate_inventory_sha256": self.candidate_inventory.digest,
            "candidate_inventory_complete": self.candidate_inventory.complete,
            "selected_count": len(selected),
            "created_count": sum(item["action"] == "created" for item in results),
            "skipped_valid_count": sum(
                item["action"] == "skipped-valid" for item in results
            ),
            "payload_bytes": sum(int(item["payload_bytes"]) for item in results),
            "results": results,
        }


__all__ = ["GenerationConfig", "GoalConditionedTwoRoomsPipeline"]

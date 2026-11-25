"""Deterministic paired-media Task 444 pipeline."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    DATASET,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_POLICY,
    SOURCE_EXCLUSION_POLICY,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)
from .inventory import Candidate, Member, SourceInventory, load_inventory
from .s3_source import RefVideoSource, make_s3_client
from .sample_io import (
    build_metadata,
    probe_video,
    publish_atomic_sample,
    publish_sample_s3,
    validate_sample,
)


@dataclass(frozen=True)
class GenerationConfig:
    repository_root: Path
    inventory_path: Path
    output_root: Path
    expected_commit: str
    stage: str = "local"
    num_samples: int | None = None
    sample_indices: tuple[int, ...] | None = None
    s3_prefix: str | None = None
    profile: str | None = None
    region: str = "us-east-2"
    workers: int = 1

    def validate(self) -> None:
        if self.stage not in {"local", "validation", "full"}:
            raise ValueError("stage must be local, validation, or full")
        if re.fullmatch(r"[0-9a-f]{40}", self.expected_commit) is None:
            raise ValueError("expected_commit must be a full lowercase commit SHA")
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
        if not 1 <= self.workers <= 32:
            raise ValueError("workers must be between 1 and 32")
        if not self.inventory_path.is_file():
            raise ValueError(f"source inventory is absent: {self.inventory_path}")


class RefVideoRelightingPipeline:
    def __init__(self, config: GenerationConfig) -> None:
        config.validate()
        self.config = config
        self.inventory: SourceInventory = load_inventory(
            config.inventory_path, purpose=config.stage
        )
        self.s3 = make_s3_client(profile=config.profile, region=config.region)
        self.source = RefVideoSource(self.s3)

    def _selection(self) -> tuple[Candidate, ...]:
        candidates = self.inventory.candidates
        if self.config.sample_indices is not None:
            by_index = {item.index: item for item in candidates}
            excluded_indices = {
                item.index for item in self.inventory.excluded_candidates
            }
            if excluded_indices.intersection(self.config.sample_indices):
                raise ValueError(
                    "sample index is excluded by the Task 444 Owner source-quality policy"
                )
            try:
                return tuple(by_index[index] for index in self.config.sample_indices)
            except KeyError as error:
                raise ValueError(
                    "sample index is outside the frozen inventory"
                ) from error
        if self.config.num_samples is not None:
            return candidates[: self.config.num_samples]
        return candidates

    @staticmethod
    def _member_record(member: Member, sha256: str | None = None) -> dict[str, Any]:
        record: dict[str, Any] = {
            "member_name": member.name,
            "header_offset": member.header_offset,
            "size": member.size,
            "crc32": member.crc32,
        }
        if sha256 is not None:
            record["sha256"] = sha256
        return record

    def _optional(
        self,
        candidate: Candidate,
        input_sha256: str,
        target_sha256: str,
    ) -> dict[str, Any]:
        archive = candidate.archive
        return {
            "source_revision": SOURCE_REVISION,
            "source_inventory_sha256": self.inventory.digest,
            "archive": {
                "key": archive.key,
                "version_id": archive.version_id,
                "etag": archive.etag,
                "size": archive.size,
            },
            "prompt_policy": PROMPT_POLICY,
            "raw_instruction": candidate.raw_instruction,
            "raw_instruction_sha256": hashlib.sha256(
                candidate.raw_instruction.encode("utf-8")
            ).hexdigest(),
            "instruction_sha256": hashlib.sha256(
                candidate.prompt.encode("utf-8")
            ).hexdigest(),
            "reference_usage": "direction-converted-to-prompt-not-model-input",
            "direction": candidate.direction,
            "prompt_record": self._member_record(candidate.prompt_member),
            "reference": {
                **self._member_record(candidate.reference_member),
                "sha256": candidate.reference_sha256,
            },
            "input": self._member_record(candidate.input_member, input_sha256),
            "target": self._member_record(candidate.target_member, target_sha256),
        }

    def _validate_existing(
        self, candidate: Candidate, destination: Path
    ) -> dict[str, Any]:
        metadata = json.loads(
            (destination / "metadata.json").read_text(encoding="utf-8")
        )
        optional = metadata.get("optional", {})
        if (
            metadata.get("sample_id") != self._sample_id(candidate)
            or metadata.get("source", {}).get("sample_id") != candidate.source_id
            or metadata.get("source", {}).get("uri") != candidate.source_uri
            or optional.get("source_inventory_sha256") != self.inventory.digest
            or optional.get("reference", {}).get("sha256") != candidate.reference_sha256
            or optional.get("direction") != candidate.direction
            or optional.get("prompt_policy") != PROMPT_POLICY
        ):
            raise ValueError(
                f"existing Task 444 sample identity differs: {destination}"
            )
        input_facts, target_facts = validate_sample(
            destination,
            expected_prompt=candidate.prompt,
            expected_metadata=metadata,
            expected_commit=self.config.expected_commit,
            expected_input_sha256=optional["input"]["sha256"],
            expected_target_sha256=optional["target"]["sha256"],
        )
        return self._result(
            candidate,
            action="skipped-valid",
            destination=destination,
            input_sha256=input_facts.sha256,
            target_sha256=target_facts.sha256,
            s3_objects=[],
        )

    @staticmethod
    def _sample_id(candidate: Candidate) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"

    @staticmethod
    def _result(
        candidate: Candidate,
        *,
        action: str,
        destination: Path,
        input_sha256: str,
        target_sha256: str,
        s3_objects: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "sample_id": RefVideoRelightingPipeline._sample_id(candidate),
            "candidate_index": candidate.index,
            "source_id": candidate.source_id,
            "direction": candidate.direction["descriptor"],
            "direction_angle_degrees": candidate.direction["angle_degrees"],
            "action": action,
            "input_sha256": input_sha256,
            "target_sha256": target_sha256,
            "payload_bytes": sum(item.stat().st_size for item in destination.iterdir()),
            "s3_objects": s3_objects,
        }

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        sample_id = self._sample_id(candidate)
        destination = self.config.output_root / sample_id
        if destination.exists():
            result = self._validate_existing(candidate, destination)
            if self.config.s3_prefix is not None:
                result["s3_objects"] = publish_sample_s3(
                    self.s3, destination, self.config.s3_prefix
                )
            return result
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as directory:
            root = Path(directory)
            input_path = root / "input.mp4"
            target_path = root / "target.mp4"
            input_sha256 = self.source.download_member(
                candidate.archive, candidate.input_member, input_path
            )
            target_sha256 = self.source.download_member(
                candidate.archive, candidate.target_member, target_path
            )
            input_facts = probe_video(input_path)
            target_facts = probe_video(target_path)
            if (
                input_facts.width,
                input_facts.height,
                input_facts.fps,
                input_facts.num_frames,
            ) != (
                target_facts.width,
                target_facts.height,
                target_facts.fps,
                target_facts.num_frames,
            ):
                raise ValueError("Task 444 source pair geometry/timeline differs")
            if input_sha256 == target_sha256:
                raise ValueError("Task 444 source pair is byte-identical")
            metadata = build_metadata(
                sample_id=sample_id,
                task_id=TASK_ID,
                task_name=TASK_NAME,
                dataset=DATASET,
                split="publisher-unsplit",
                source_id=candidate.source_id,
                source_uri=candidate.source_uri,
                pipeline_name=PIPELINE_NAME,
                pipeline_version=PIPELINE_VERSION,
                pipeline_commit=self.config.expected_commit,
                optional=self._optional(candidate, input_sha256, target_sha256),
                input_facts=input_facts,
                target_facts=target_facts,
            )
            publish_atomic_sample(
                output_root=self.config.output_root,
                sample_id=sample_id,
                input_video=input_path,
                target_video=target_path,
                prompt=candidate.prompt,
                metadata=metadata,
            )
        input_facts, target_facts = validate_sample(
            destination,
            expected_prompt=candidate.prompt,
            expected_metadata=metadata,
            expected_commit=self.config.expected_commit,
            expected_input_sha256=input_sha256,
            expected_target_sha256=target_sha256,
        )
        objects = (
            publish_sample_s3(self.s3, destination, self.config.s3_prefix)
            if self.config.s3_prefix is not None
            else []
        )
        return self._result(
            candidate,
            action="created",
            destination=destination,
            input_sha256=input_facts.sha256,
            target_sha256=target_facts.sha256,
            s3_objects=objects,
        )

    def generate(self) -> dict[str, Any]:
        selected = self._selection()
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.config.workers
        ) as executor:
            results = list(executor.map(self.generate_one, selected))
        results.sort(key=lambda item: int(item["candidate_index"]))
        return {
            "schema_version": "task444-generation-audit/1",
            "task_id": TASK_ID,
            "task_name": TASK_NAME,
            "stage": self.config.stage,
            "pipeline_version": PIPELINE_VERSION,
            "pipeline_commit": self.config.expected_commit,
            "source_inventory_sha256": self.inventory.digest,
            "source_inventory_scope": self.inventory.scope,
            "source_inventory_complete": self.inventory.complete,
            "source_candidate_count": self.inventory.source_candidate_count,
            "eligible_candidate_count": len(self.inventory.candidates),
            "source_exclusion_policy": SOURCE_EXCLUSION_POLICY,
            "excluded_candidate_count": len(self.inventory.excluded_candidates),
            "excluded_sources": list(self.inventory.exclusion_records),
            "selected_count": len(selected),
            "created_count": sum(item["action"] == "created" for item in results),
            "skipped_valid_count": sum(
                item["action"] == "skipped-valid" for item in results
            ),
            "payload_bytes": sum(int(item["payload_bytes"]) for item in results),
            "results": results,
        }


__all__ = ["GenerationConfig", "RefVideoRelightingPipeline"]

"""Deterministic CoinVE pipeline with browser-safe Input and native Target."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    DATASET,
    INPUT_TRANSCODE_POLICY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_S3_URI,
    SOURCE_LICENSE,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
    OWNER_TAG_VALUE,
)
from .inventory import load_inventory
from .s3_source import download_raw, make_s3_client
from .sample_io import (
    FOUR_FILES,
    build_metadata,
    probe_video,
    publish_atomic_sample,
    publish_sample_s3,
    transcode_input,
    validate_inventory_facts,
    validate_input_transcode,
    validate_pair,
    validate_sample,
    video_facts_from_record,
    video_facts_record,
)


@dataclass(frozen=True)
class Candidate:
    record: dict[str, Any]

    @property
    def index(self) -> int:
        return int(self.record["candidate_index"])

    @property
    def line_number(self) -> int:
        return int(self.record["metadata_line_number"])

    @property
    def instructions(self) -> tuple[str, ...]:
        return tuple(self.record["instruction"])

    @property
    def prompt(self) -> str:
        # Exact publisher strings are joined only by LF, preserving list order.
        return "\n".join(self.instructions)

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def source_id(self) -> str:
        return (
            f"metadata-line-{self.line_number:09d}:"
            f"{self.record['metadata_line_sha256']}"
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
    stream_through: bool = False
    resume_audit_path: Path | None = None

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
        if not 1 <= self.workers <= 16:
            raise ValueError("workers must be between 1 and 16")
        if self.stream_through and (self.stage != "full" or self.s3_prefix is None):
            raise ValueError("stream-through is allowed only for published Full generation")
        if self.resume_audit_path is not None and (
            self.stage != "full"
            or not self.stream_through
            or not self.resume_audit_path.is_file()
        ):
            raise ValueError("resume audit requires published stream-through Full generation")
        if not self.inventory_path.is_file():
            raise ValueError(f"source inventory is absent: {self.inventory_path}")


class CoinVEPipeline:
    def __init__(self, config: GenerationConfig) -> None:
        config.validate()
        self.config = config
        self.inventory = load_inventory(config.inventory_path)
        self.s3 = make_s3_client(profile=config.profile, region=config.region)
        self.candidates = tuple(
            Candidate(item)
            for item in sorted(
                self.inventory["samples"], key=lambda row: int(row["candidate_index"])
            )
        )
        if config.stage == "full" and self.inventory["scope"] != "full":
            raise ValueError("Full generation requires a complete full-scope source inventory")
        self.resume_audit = None
        self.resume_by_key: dict[str, dict[str, Any]] = {}
        self.resume_by_sample: dict[str, dict[str, Any]] = {}
        if config.resume_audit_path is not None:
            self.resume_audit = json.loads(
                config.resume_audit_path.read_text(encoding="utf-8")
            )
            expected_prefix = f"s3://__OMNI_TV2V_BUCKET__/final/taxonomy/{TASK_ID}_{TASK_NAME}/"
            if (
                self.resume_audit.get("stage") != "full"
                or self.resume_audit.get("pipeline_commit") != config.expected_commit
                or self.resume_audit.get("source_inventory_sha256")
                != self.inventory["inventory_sha256"]
                or self.resume_audit.get("s3_prefix") != expected_prefix
                or self.resume_audit.get("selected_samples") != len(self.candidates)
            ):
                raise ValueError("Task 402 Full resume audit identity differs")
            self.resume_by_key = {
                item["key"]: item
                for item in self.resume_audit.get("s3_object_records", [])
            }
            self.resume_by_sample = {
                item["sample_id"]: item for item in self.resume_audit.get("samples", [])
            }
            if (
                len(self.resume_by_key) != 4 * len(self.candidates)
                or len(self.resume_by_sample) != len(self.candidates)
            ):
                raise ValueError("Task 402 Full resume audit records are incomplete")

    def selected(self) -> tuple[Candidate, ...]:
        by_index = {item.index: item for item in self.candidates}
        if self.config.sample_indices is not None:
            missing = sorted(set(self.config.sample_indices) - set(by_index))
            if missing:
                raise ValueError(f"sample indices absent from source inventory: {missing}")
            return tuple(by_index[index] for index in self.config.sample_indices)
        if self.config.num_samples is not None:
            return self.candidates[: self.config.num_samples]
        return self.candidates

    @staticmethod
    def _stable_raw(record: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in record.items()
            if key != "action"
        }

    def _stable_media(self, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "logical_path": item["logical_path"],
            "member": item["member"],
            "raw_s3": self._stable_raw(item["raw_s3"]),
        }

    def _source_uri(self, candidate: Candidate) -> str:
        uri = self.inventory["metadata"]["selected_rows_s3"]["uri"]
        return (
            f"{uri}#publisher-line={candidate.line_number}"
            f"&line-sha256={candidate.record['metadata_line_sha256']}"
        )

    def _optional(
        self,
        candidate: Candidate,
        raw_input_facts,
        output_input_facts,
    ) -> dict[str, Any]:
        record = candidate.record
        return {
            "source_revision": SOURCE_REVISION,
            "source_license": SOURCE_LICENSE,
            "commercial_use_cleared": False,
            "source_inventory_sha256": self.inventory["inventory_sha256"],
            "metadata_path": self.inventory["metadata"]["path"],
            "metadata_sha256": self.inventory["metadata"]["sha256"],
            "metadata_line_number": candidate.line_number,
            "metadata_line_sha256": record["metadata_line_sha256"],
            "instructions": list(candidate.instructions),
            "instruction_operations": list(record["instruction_operation"]),
            "instruction_objects": list(record["instruction_object"]),
            "instruction_count": len(candidate.instructions),
            "instruction_order": "publisher-list-order",
            "prompt_policy": "publisher-verbatim-lines-in-order",
            "prompt_sha256": hashlib.sha256(candidate.prompt.encode("utf-8")).hexdigest(),
            "target_provenance": "publisher-released-edited-target-from-same-metadata-row",
            "reference_required": False,
            "pair_contract": {
                "complete_publisher_timeline": True,
                "minimum_native_frames": 81,
                "same_frame_count": True,
                "same_timeline": True,
                "input_browser_compatibility_transcode": True,
                "target_publisher_bytes_preserved": True,
                "no_interpolation": True,
                "no_repeated_frame_padding": True,
                "editing_model_run": False,
            },
            "input": {
                **self._stable_media(record["input"]),
                "transform": {
                    "policy": INPUT_TRANSCODE_POLICY,
                    "purpose": "browser-compatibility-only",
                    "source": video_facts_record(raw_input_facts),
                    "output": video_facts_record(output_input_facts),
                    "preserved": [
                        "complete-frame-sequence",
                        "width",
                        "height",
                        "average-frame-rate",
                        "frame-count",
                        "stream-duration",
                        "format-duration",
                        "semantic-timeline",
                    ],
                    "interpolation": False,
                    "repeated_frame_padding": False,
                    "visual_edit_model": False,
                },
            },
            "target": self._stable_media(record["target"]),
        }

    def _metadata(
        self,
        candidate: Candidate,
        raw_input_facts,
        output_input_facts,
        target_facts,
    ) -> dict[str, Any]:
        return build_metadata(
            sample_id=candidate.sample_id,
            task_id=TASK_ID,
            task_name=TASK_NAME,
            dataset=DATASET,
            source_id=candidate.source_id,
            source_uri=self._source_uri(candidate),
            pipeline_name=PIPELINE_NAME,
            pipeline_version=PIPELINE_VERSION,
            pipeline_commit=self.config.expected_commit,
            optional=self._optional(candidate, raw_input_facts, output_input_facts),
            input_facts=output_input_facts,
            target_facts=target_facts,
        )

    def _validate_existing(
        self,
        candidate: Candidate,
        destination: Path,
        *,
        expected_metadata: dict[str, Any],
        expected_input: dict[str, Any],
        expected_target: dict[str, Any],
    ) -> dict[str, Any]:
        input_facts, target_facts = validate_sample(
            destination,
            expected_prompt=candidate.prompt,
            expected_metadata=expected_metadata,
            expected_commit=self.config.expected_commit,
            expected_input=expected_input,
            expected_target=expected_target,
        )
        return self._result(candidate, destination, "skipped-valid", input_facts, target_facts)

    def _result(self, candidate, destination, action, input_facts, target_facts):
        return {
            "sample_id": candidate.sample_id,
            "candidate_index": candidate.index,
            "metadata_line_number": candidate.line_number,
            "instruction_count": len(candidate.instructions),
            "action": action,
            "input_sha256": input_facts.sha256,
            "target_sha256": target_facts.sha256,
            "num_frames": input_facts.num_frames,
            "timeline_sha256": input_facts.timeline_sha256,
            "payload_bytes": sum(
                (destination / name).stat().st_size
                for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
            ),
            "s3_objects": [],
        }

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        if self.resume_audit is not None:
            return self._resume_one(candidate)
        destination = self.config.output_root / candidate.sample_id
        record = candidate.record
        with tempfile.TemporaryDirectory(prefix=f"{candidate.sample_id}-") as directory:
            root = Path(directory)
            raw_input_path = root / "input.raw.mp4"
            output_input_path = root / "input.browser.mp4"
            target_path = root / "target.mp4"
            download_raw(self.s3, record["input"]["raw_s3"], raw_input_path)
            download_raw(self.s3, record["target"]["raw_s3"], target_path)
            raw_input_facts = probe_video(raw_input_path)
            target_facts = probe_video(target_path)
            validate_inventory_facts(
                raw_input_facts, record["input"]["media"], role="raw Input"
            )
            validate_inventory_facts(target_facts, record["target"]["media"], role="Target")
            validate_pair(raw_input_facts, target_facts)
            output_input_facts = transcode_input(raw_input_path, output_input_path)
            validate_input_transcode(raw_input_facts, output_input_facts)
            validate_pair(output_input_facts, target_facts)
            metadata = self._metadata(
                candidate, raw_input_facts, output_input_facts, target_facts
            )
            expected_input = video_facts_record(output_input_facts)
            if destination.exists():
                result = self._validate_existing(
                    candidate,
                    destination,
                    expected_metadata=metadata,
                    expected_input=expected_input,
                    expected_target=record["target"]["media"],
                )
                if self.config.s3_prefix is not None:
                    result["s3_objects"] = publish_sample_s3(
                        self.s3, destination, self.config.s3_prefix
                    )
                result["sample_fingerprint"] = metadata["identity"]["sample_fingerprint"]
                if self.config.stream_through:
                    shutil.rmtree(destination)
                return result
            publish_atomic_sample(
                output_root=self.config.output_root,
                sample_id=candidate.sample_id,
                input_video=output_input_path,
                target_video=target_path,
                prompt=candidate.prompt,
                metadata=metadata,
            )
        input_facts, target_facts = validate_sample(
            destination,
            expected_prompt=candidate.prompt,
            expected_metadata=metadata,
            expected_commit=self.config.expected_commit,
            expected_input=expected_input,
            expected_target=record["target"]["media"],
        )
        result = self._result(candidate, destination, "created", input_facts, target_facts)
        if self.config.s3_prefix is not None:
            result["s3_objects"] = publish_sample_s3(self.s3, destination, self.config.s3_prefix)
        result["sample_fingerprint"] = metadata["identity"]["sample_fingerprint"]
        if self.config.stream_through:
            shutil.rmtree(destination)
        return result

    def _resume_one(self, candidate: Candidate) -> dict[str, Any]:
        prefix = f"final/taxonomy/{TASK_ID}_{TASK_NAME}/{candidate.sample_id}/"
        keys = {prefix + name for name in FOUR_FILES}
        if not keys.issubset(self.resume_by_key):
            raise ValueError(f"Task 402 Full resume objects are absent for {candidate.sample_id}")
        records = []
        for key in sorted(keys):
            expected = self.resume_by_key[key]
            request = {
                "Bucket": "__OMNI_TV2V_BUCKET__",
                "Key": key,
                "VersionId": expected["version_id"],
            }
            head = self.s3.head_object(**request)
            current = self.s3.head_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key)
            tags = self.s3.get_object_tagging(**request)
            tag_map = {item["Key"]: item["Value"] for item in tags["TagSet"]}
            if (
                current.get("VersionId") != expected["version_id"]
                or int(head["ContentLength"]) != int(expected["size"])
                or head.get("ServerSideEncryption") != "AES256"
                or head.get("Metadata", {}).get("sha256") != expected["sha256"]
                or tag_map.get("Owner") != OWNER_TAG_VALUE
                or tag_map.get("Task") != TASK_ID
            ):
                raise ValueError(f"Task 402 Full resume identity differs: {key}")
            records.append({**expected, "action": "verified-existing"})
        prompt_key = prefix + "prompt.txt"
        metadata_key = prefix + "metadata.json"
        bodies: dict[str, bytes] = {}
        for key in (prompt_key, metadata_key):
            expected = self.resume_by_key[key]
            response = self.s3.get_object(
                Bucket="__OMNI_TV2V_BUCKET__", Key=key, VersionId=expected["version_id"]
            )
            body = response["Body"]
            try:
                payload = body.read()
            finally:
                body.close()
            if (
                len(payload) != int(expected["size"])
                or hashlib.sha256(payload).hexdigest() != expected["sha256"]
            ):
                raise ValueError(f"Task 402 Full resume small-object body differs: {key}")
            bodies[key] = payload
        if bodies[prompt_key].decode("utf-8") != candidate.prompt + "\n":
            raise ValueError(f"Task 402 Full resume Prompt differs: {candidate.sample_id}")
        metadata = json.loads(bodies[metadata_key])
        summary = self.resume_by_sample[candidate.sample_id]
        raw_input = video_facts_from_record(candidate.record["input"]["media"])
        output_input = video_facts_from_record(
            metadata.get("optional", {}).get("input", {}).get("transform", {}).get("output", {})
        )
        target = video_facts_from_record(candidate.record["target"]["media"])
        expected_metadata = self._metadata(candidate, raw_input, output_input, target)
        if (
            metadata != expected_metadata
            or metadata.get("identity", {}).get("sample_fingerprint")
            != summary["sample_fingerprint"]
        ):
            raise ValueError(f"Task 402 Full resume Metadata differs: {candidate.sample_id}")
        return {
            "sample_id": candidate.sample_id,
            "candidate_index": candidate.index,
            "metadata_line_number": candidate.line_number,
            "instruction_count": len(candidate.instructions),
            "action": "skipped-valid",
            "input_sha256": summary["input_sha256"],
            "target_sha256": summary["target_sha256"],
            "num_frames": summary["num_frames"],
            "timeline_sha256": summary["timeline_sha256"],
            "payload_bytes": sum(int(item["size"]) for item in records),
            "sample_fingerprint": summary["sample_fingerprint"],
            "s3_objects": records,
        }

    def generate(self) -> dict[str, Any]:
        selected = self.selected()
        if not selected:
            raise RuntimeError("Task 402 selection is empty")
        if self.config.workers == 1:
            results = [self.generate_one(item) for item in selected]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.config.workers) as pool:
                results = list(pool.map(self.generate_one, selected))
        results.sort(key=lambda item: int(item["candidate_index"]))
        fingerprints = [str(item["sample_fingerprint"]) for item in results]
        if len(fingerprints) != len(set(fingerprints)):
            raise ValueError("selected Task 402 samples contain duplicate fingerprints")
        return {
            "schema_version": "task402-generation-audit/1",
            "stage": self.config.stage,
            "task_id": TASK_ID,
            "task_name": TASK_NAME,
            "pipeline_version": PIPELINE_VERSION,
            "pipeline_commit": self.config.expected_commit,
            "source_revision": SOURCE_REVISION,
            "source_inventory_sha256": self.inventory["inventory_sha256"],
            "raw_s3_uri": RAW_S3_URI,
            "inventory_scope": self.inventory["scope"],
            "available_samples": len(self.candidates),
            "selected_samples": len(results),
            "selected_indices": [int(item["candidate_index"]) for item in results],
            "created": sum(item["action"] == "created" for item in results),
            "skipped_valid": sum(item["action"] == "skipped-valid" for item in results),
            "payload_objects": 4 * len(results),
            "payload_bytes": sum(int(item["payload_bytes"]) for item in results),
            "s3_prefix": self.config.s3_prefix,
            "stream_through": self.config.stream_through,
            "resume_mode": (
                "exact-final-version-head-plus-small-body"
                if self.resume_audit is not None
                else "generation"
            ),
            "s3_object_records": [record for item in results for record in item["s3_objects"]],
            "samples": results,
        }

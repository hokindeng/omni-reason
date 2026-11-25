"""Deterministic source-native ReCo video-stylization pipeline."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .config import (
    CONFIG_KEY,
    DATASET,
    EXPECTED_CONFIG_ROWS,
    EXPECTED_ELIGIBLE_SAMPLES,
    EXPECTED_UNIQUE_MEDIA_PAIRS,
    EXPECTED_UNIQUE_SOURCE_MEMBERS,
    EXPECTED_UNIQUE_TARGET_MEMBERS,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_S3_URI,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)
from .inventory import Member, SourceInventory, load_inventory
from .s3_source import ReCoSource, make_s3_client
from .sample_io import (
    build_metadata,
    probe_video,
    publish_atomic_sample,
    publish_sample_s3,
    validate_sample,
)


@dataclass(frozen=True)
class Candidate:
    index: int
    config_index: int
    src_video: str
    target_video: str
    raw_prompt: str
    prompt: str
    prompt_rule: str

    @property
    def basename(self) -> str:
        return PurePosixPath(self.src_video).name

    @property
    def target_basename(self) -> str:
        return PurePosixPath(self.target_video).name

    @property
    def instruction_sha256(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def source_id(self) -> str:
        return f"style-row-{self.config_index:09d}:{self.instruction_sha256}"

    @property
    def split(self) -> str:
        # The publisher declares no split. Keeping one explicit unsplit pool prevents
        # unmeasured cross-basename content duplicates from leaking across invented splits.
        return "publisher-unsplit"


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


class ReCoPipeline:
    def __init__(self, config: GenerationConfig) -> None:
        config.validate()
        self.config = config
        self.inventory: SourceInventory = load_inventory(config.inventory_path)
        self.s3 = make_s3_client(profile=config.profile, region=config.region)
        self.source = ReCoSource(self.s3, self.inventory)
        self.candidates = self._load_candidates()

    def _load_candidates(self) -> tuple[Candidate, ...]:
        rows = json.loads(self.source.read_config())
        if not isinstance(rows, list) or len(rows) != EXPECTED_CONFIG_ROWS:
            raise ValueError("Task 154 config row count differs")
        source_variant_counts = Counter(
            row.get("src_video") for row in rows if isinstance(row, dict)
        )
        candidates = []
        triples = set()
        pairs = set()
        sources = set()
        targets = set()
        for config_index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"invalid Task 154 config row {config_index}")
            try:
                src_video = row["src_video"]
                target_video = row["tar_video"]
                raw_prompt = row["instruction_final_refine"]
            except KeyError as error:
                raise ValueError(f"invalid Task 154 config row {config_index}") from error
            if not isinstance(src_video, str) or not isinstance(target_video, str):
                raise ValueError(f"invalid Task 154 media path at config row {config_index}")
            prompt = self._validate_prompt(raw_prompt)
            prompt_rule = "publisher-verbatim"
            source_basename = PurePosixPath(src_video).name
            target_basename = PurePosixPath(target_video).name
            if (
                not prompt
                or not src_video.startswith("style/src_videos/")
                or not target_video.startswith("style/tar_videos/")
                or not source_basename.endswith(".mp4")
                or not target_basename.startswith(source_basename[:-4] + "-")
                or not target_basename.endswith(".mp4")
            ):
                raise ValueError(f"invalid Task 154 pair/prompt at config row {config_index}")
            triple = (src_video, target_video, prompt)
            if triple in triples:
                raise ValueError(f"duplicate Task 154 eligible triple at row {config_index}")
            triples.add(triple)
            pairs.add((src_video, target_video))
            sources.add(src_video)
            targets.add(target_video)
            self.inventory.resolve(src_video, role="input")
            self.inventory.resolve(target_video, role="target")
            candidates.append(
                Candidate(
                    len(candidates),
                    config_index,
                    src_video,
                    target_video,
                    raw_prompt,
                    prompt,
                    prompt_rule,
                )
            )
        if len(candidates) != EXPECTED_ELIGIBLE_SAMPLES:
            raise ValueError("Task 154 eligible sample count differs")
        if len(pairs) != EXPECTED_UNIQUE_MEDIA_PAIRS:
            raise ValueError("Task 154 unique media-pair count differs")
        if len(sources) != EXPECTED_UNIQUE_SOURCE_MEMBERS:
            raise ValueError("Task 154 unique source count differs")
        if len(targets) != EXPECTED_UNIQUE_TARGET_MEMBERS:
            raise ValueError("Task 154 unique target count differs")
        if not source_variant_counts or min(source_variant_counts.values()) != 1:
            raise ValueError("Task 154 minimum source-style multiplicity differs")
        if max(source_variant_counts.values()) != 13:
            raise ValueError("Task 154 maximum source-style multiplicity differs")
        self.source_variant_counts = dict(source_variant_counts)
        return tuple(candidates)

    @staticmethod
    def _validate_prompt(raw_prompt: str) -> str:
        if (
            not isinstance(raw_prompt, str)
            or not raw_prompt
            or raw_prompt != raw_prompt.strip()
        ):
            raise ValueError("Task 154 Prompt must be non-empty publisher-verbatim text")
        if not raw_prompt.startswith("Convert the video into ") or len(raw_prompt) > 500:
            raise ValueError("Task 154 Prompt is outside the frozen stylization contract")
        return raw_prompt

    def selected(self) -> tuple[Candidate, ...]:
        if self.config.sample_indices is not None:
            if max(self.config.sample_indices) >= len(self.candidates):
                raise ValueError("sample index exceeds the Task 154 census")
            return tuple(self.candidates[index] for index in self.config.sample_indices)
        if self.config.num_samples is not None:
            return self.candidates[: self.config.num_samples]
        return self.candidates

    @staticmethod
    def _member_record(member: Member, sha256: str) -> dict[str, Any]:
        return {
            "archive_key": member.archive.key,
            "archive_version_id": member.archive.version_id,
            "member_name": member.name,
            "offset_data": member.offset_data,
            "size": member.size,
            "sha256": sha256,
        }

    def _optional(
        self,
        candidate: Candidate,
        input_member: Member,
        target_member: Member,
        input_sha256: str,
        target_sha256: str,
    ) -> dict[str, Any]:
        return {
            "source_revision": SOURCE_REVISION,
            "source_inventory_sha256": self.inventory.digest,
            "config_row_index": candidate.config_index,
            "raw_instruction_sha256": hashlib.sha256(
                candidate.raw_prompt.encode("utf-8")
            ).hexdigest(),
            "instruction_sha256": candidate.instruction_sha256,
            "prompt_policy": candidate.prompt_rule,
            "source_group": candidate.src_video,
            "source_style_variant_count": self.source_variant_counts[candidate.src_video],
            "input": self._member_record(input_member, input_sha256),
            "target": self._member_record(target_member, target_sha256),
        }

    def _source_uri(self, candidate: Candidate) -> str:
        return (
            f"s3://__OMNI_TV2V_BUCKET__/{CONFIG_KEY}?versionId="
            f"{self.inventory.config['version_id']}#row={candidate.config_index}"
        )

    def _validate_existing(self, candidate: Candidate, destination: Path) -> dict[str, Any]:
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        optional = metadata.get("optional", {})
        if (
            metadata.get("sample_id") != candidate.sample_id
            or metadata.get("source", {}).get("sample_id") != candidate.source_id
            or metadata.get("source", {}).get("uri") != self._source_uri(candidate)
            or optional.get("config_row_index") != candidate.config_index
            or optional.get("raw_instruction_sha256")
            != hashlib.sha256(candidate.raw_prompt.encode("utf-8")).hexdigest()
            or optional.get("instruction_sha256") != candidate.instruction_sha256
            or optional.get("prompt_policy") != candidate.prompt_rule
            or optional.get("source_group") != candidate.src_video
            or optional.get("source_style_variant_count")
            != self.source_variant_counts[candidate.src_video]
            or optional.get("source_inventory_sha256") != self.inventory.digest
        ):
            raise ValueError(f"existing sample identity differs: {destination}")
        input_facts, target_facts = validate_sample(
            destination,
            expected_prompt=candidate.prompt,
            expected_metadata=metadata,
            expected_commit=self.config.expected_commit,
            expected_input_sha256=optional["input"]["sha256"],
            expected_target_sha256=optional["target"]["sha256"],
        )
        return {
            "sample_id": candidate.sample_id,
            "candidate_index": candidate.index,
            "action": "skipped-valid",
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
                result["s3_objects"] = publish_sample_s3(
                    self.s3, destination, self.config.s3_prefix
                )
            return result
        input_member = self.inventory.resolve(candidate.src_video, role="input")
        target_member = self.inventory.resolve(candidate.target_video, role="target")
        with tempfile.TemporaryDirectory(prefix=f"{candidate.sample_id}-") as directory:
            root = Path(directory)
            input_path = root / "input.mp4"
            target_path = root / "target.mp4"
            input_sha256 = self.source.download_member(input_member, input_path)
            target_sha256 = self.source.download_member(target_member, target_path)
            input_facts = probe_video(input_path)
            target_facts = probe_video(target_path)
            if input_facts.sha256 != input_sha256 or target_facts.sha256 != target_sha256:
                raise ValueError("downloaded Task 154 media hash differs")
            if input_sha256 == target_sha256:
                raise ValueError("Task 154 Input and Target are byte-identical")
            metadata = build_metadata(
                sample_id=candidate.sample_id,
                task_id=TASK_ID,
                task_name=TASK_NAME,
                dataset=DATASET,
                split=candidate.split,
                source_id=candidate.source_id,
                source_uri=self._source_uri(candidate),
                pipeline_name=PIPELINE_NAME,
                pipeline_version=PIPELINE_VERSION,
                pipeline_commit=self.config.expected_commit,
                optional=self._optional(
                    candidate,
                    input_member,
                    target_member,
                    input_sha256,
                    target_sha256,
                ),
                input_facts=input_facts,
                target_facts=target_facts,
            )
            publish_atomic_sample(
                output_root=self.config.output_root,
                sample_id=candidate.sample_id,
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
        objects = []
        if self.config.s3_prefix is not None:
            objects = publish_sample_s3(self.s3, destination, self.config.s3_prefix)
        return {
            "sample_id": candidate.sample_id,
            "candidate_index": candidate.index,
            "action": "created",
            "input_sha256": input_facts.sha256,
            "target_sha256": target_facts.sha256,
            "payload_bytes": sum((destination / name).stat().st_size for name in (
                "input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"
            )),
            "s3_objects": objects,
        }

    def generate(self) -> dict[str, Any]:
        selected = self.selected()
        if not selected:
            raise RuntimeError("Task 154 selection is empty")
        if self.config.workers == 1:
            results = [self.generate_one(item) for item in selected]
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=self.config.workers
            ) as pool:
                results = list(pool.map(self.generate_one, selected))
        results.sort(key=lambda item: int(item["candidate_index"]))
        fingerprints = []
        for result in results:
            path = self.config.output_root / str(result["sample_id"]) / "metadata.json"
            fingerprints.append(
                json.loads(path.read_text(encoding="utf-8"))["identity"][
                    "sample_fingerprint"
                ]
            )
        if len(fingerprints) != len(set(fingerprints)):
            raise ValueError("selected Task 154 samples contain duplicate fingerprints")
        return {
            "schema_version": "task154-generation-audit/1",
            "stage": self.config.stage,
            "task_id": TASK_ID,
            "task_name": TASK_NAME,
            "pipeline_version": PIPELINE_VERSION,
            "pipeline_commit": self.config.expected_commit,
            "source_revision": SOURCE_REVISION,
            "source_inventory_sha256": self.inventory.digest,
            "raw_s3_uri": RAW_S3_URI,
            "expected_full_samples": len(self.candidates),
            "selected_samples": len(results),
            "selected_indices": [int(item["candidate_index"]) for item in results],
            "created": sum(item["action"] == "created" for item in results),
            "skipped_valid": sum(item["action"] == "skipped-valid" for item in results),
            "payload_objects": 4 * len(results),
            "payload_bytes": sum(int(item["payload_bytes"]) for item in results),
            "s3_prefix": self.config.s3_prefix,
            "s3_object_records": [
                record for item in results for record in item["s3_objects"]
            ],
            "samples": results,
        }

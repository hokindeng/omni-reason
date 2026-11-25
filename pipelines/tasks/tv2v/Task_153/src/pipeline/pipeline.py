"""Deterministic native-pair Task 153 pipeline."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .config import (
    CONFIG_KEY,
    DATASET,
    EXPECTED_CONFIG_ROWS,
    EXPECTED_ELIGIBLE_SAMPLES,
    EXPECTED_ELIGIBLE_UNIQUE_MEDIA_PAIRS,
    EXPECTED_EXCLUDED_CONFIG_INDICES_SHA256,
    EXPECTED_EXCLUDED_CONFIG_ROWS,
    EXPECTED_PROMPT_CLARIFICATIONS,
    EXPECTED_PROMPT_NORMALIZATIONS,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_S3_URI,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)
from .inventory import Member, SourceInventory, load_inventory
from .prompt_policy import apply_prompt_clarification, load_prompt_clarifications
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
    prompt_clarification: str

    @property
    def basename(self) -> str:
        return PurePosixPath(self.src_video).name

    @property
    def instruction_sha256(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def source_id(self) -> str:
        return f"replace/{self.basename}:{self.instruction_sha256}"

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
        self.prompt_policy = load_prompt_clarifications()
        self.candidates = self._load_candidates()

    def _load_candidates(self) -> tuple[Candidate, ...]:
        rows = json.loads(self.source.read_config())
        if not isinstance(rows, list) or len(rows) != EXPECTED_CONFIG_ROWS:
            raise ValueError("Task 153 config row count differs")
        candidates = []
        triples = set()
        pairs = set()
        normalized_count = 0
        clarified_count = 0
        excluded = set()
        for config_index, row in enumerate(rows):
            try:
                src_video = row["src_video"]
                target_video = row["tar_video"]
                raw_prompt = row["instruction_final_refine"].strip()
            except (KeyError, AttributeError) as error:
                raise ValueError(f"invalid Task 153 config row {config_index}") from error
            normalized = self._normalize_prompt(raw_prompt)
            if normalized is None:
                excluded.add(config_index)
                continue
            prompt, prompt_rule = normalized
            normalized_count += prompt_rule != "strip-outer-whitespace"
            prompt, prompt_clarification = apply_prompt_clarification(
                config_row_index=config_index,
                publisher_prompt=raw_prompt,
                normalized_prompt=prompt,
                policy=self.prompt_policy,
            )
            clarified_count += prompt_clarification != "none"
            if (
                not prompt
                or not prompt.startswith("Replace ")
                or " with " not in prompt
                or not prompt.endswith(".")
                or not src_video.startswith("replace/src_videos/")
                or not target_video.startswith("replace/tar_videos/")
                or PurePosixPath(src_video).name != PurePosixPath(target_video).name
            ):
                raise ValueError(f"invalid Task 153 pair/prompt at config row {config_index}")
            triple = (src_video, target_video, prompt)
            if triple in triples:
                raise ValueError(f"duplicate Task 153 eligible triple at row {config_index}")
            triples.add(triple)
            pairs.add((src_video, target_video))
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
                    prompt_clarification,
                )
            )
        exclusion_digest = hashlib.sha256(
            ",".join(str(index) for index in sorted(excluded)).encode("ascii")
        ).hexdigest()
        if (
            len(excluded) != EXPECTED_EXCLUDED_CONFIG_ROWS
            or exclusion_digest != EXPECTED_EXCLUDED_CONFIG_INDICES_SHA256
        ):
            raise ValueError(
                "Task 153 prompt-exclusion identity differs: "
                f"count={len(excluded)}, sha256={exclusion_digest}"
            )
        if normalized_count != EXPECTED_PROMPT_NORMALIZATIONS:
            raise ValueError("Task 153 prompt-normalization count differs")
        if clarified_count != EXPECTED_PROMPT_CLARIFICATIONS:
            raise ValueError("Task 153 prompt-clarification count differs")
        if len(candidates) != EXPECTED_ELIGIBLE_SAMPLES:
            raise ValueError("Task 153 eligible sample count differs")
        if len(pairs) != EXPECTED_ELIGIBLE_UNIQUE_MEDIA_PAIRS:
            raise ValueError("Task 153 eligible unique media-pair count differs")
        return tuple(candidates)

    @staticmethod
    def _normalize_prompt(raw_prompt: str) -> tuple[str, str] | None:
        def strip_trailing_markup(prompt: str) -> str:
            if prompt.endswith('."`'):
                return prompt[:-2]
            if prompt.endswith('."') or prompt.endswith('.`'):
                return prompt[:-1]
            if prompt.endswith('.**'):
                return prompt[:-2]
            if prompt.endswith('.)'):
                return prompt[:-1]
            return prompt

        if raw_prompt.startswith("Replace "):
            prompt = strip_trailing_markup(raw_prompt)
            rule = (
                "strip-trailing-markup"
                if prompt != raw_prompt
                else "strip-outer-whitespace"
            )
            return prompt, rule
        if raw_prompt.startswith("**** Replace "):
            return strip_trailing_markup(raw_prompt[5:].strip()), "strip-leading-markdown"
        if raw_prompt.startswith("of the original instruction is also good."):
            match = re.search(r'"(Replace [^"\n]+\.)"', raw_prompt)
            if match is not None:
                return (
                    strip_trailing_markup(match.group(1)),
                    "extract-quoted-replace-instruction",
                )
        position = raw_prompt.rfind("  Replace ")
        if position >= 0:
            prompt = strip_trailing_markup(raw_prompt[position + 2 :].strip())
            if prompt.startswith("Replace ") and len(prompt) <= 500:
                return prompt, "extract-final-replace-instruction"
        return None

    def selected(self) -> tuple[Candidate, ...]:
        if self.config.sample_indices is not None:
            if max(self.config.sample_indices) >= len(self.candidates):
                raise ValueError("sample index exceeds the Task 153 census")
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
            "prompt_normalization": candidate.prompt_rule,
            "prompt_clarification": candidate.prompt_clarification,
            "prompt_clarification_policy_sha256": self.prompt_policy.sha256,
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
            or optional.get("prompt_normalization") != candidate.prompt_rule
            or optional.get("prompt_clarification") != candidate.prompt_clarification
            or optional.get("prompt_clarification_policy_sha256")
            != self.prompt_policy.sha256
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
                raise ValueError("downloaded Task 153 media hash differs")
            if input_sha256 == target_sha256:
                raise ValueError("Task 153 Input and Target are byte-identical")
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
            raise RuntimeError("Task 153 selection is empty")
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
            raise ValueError("selected Task 153 samples contain duplicate fingerprints")
        return {
            "schema_version": "task153-generation-audit/1",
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

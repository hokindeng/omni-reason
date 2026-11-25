from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import (
    DATASET_NAME,
    EXPECTED_SAMPLE_FILES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_S3_URI,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    PipelineConfig,
)
from .media import PairAudit, audit_pair, remux_video_only
from .source import Candidate, PotholeZipSource, file_sha256

SAMPLE_ID = re.compile(rf"^{TASK_ID}_{TASK_NAME}_[0-9]{{9}}$")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _bytes_sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class TaskPipeline:
    def __init__(self, config: PipelineConfig, source: PotholeZipSource):
        config.validate()
        self.config = config
        self.source = source
        status = subprocess.run(
            [
                "git",
                "-C",
                str(config.repository_root),
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
        self.local_dirty = bool(status)
        self.generation_commit = (
            resolve_clean_commit(config.repository_root)
            if config.formal
            else subprocess.run(
                ["git", "-C", str(config.repository_root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.strip()
        )

    def inventory(self) -> tuple[Candidate, ...]:
        return self.source.inventory()

    @staticmethod
    def inventory_report(candidates: tuple[Candidate, ...]) -> dict[str, Any]:
        counts = Counter(candidate.split for candidate in candidates)
        return {
            "schema": "task647-pothole-videos-v3-inventory/1",
            "candidate_count": len(candidates),
            "candidate_count_by_split": dict(counts),
            "ordering": "train,val,test then numeric source MP4 stem",
            "pairing": "same split and filename stem under rgb/ and mask/",
            "first_sample_id": candidates[0].sample_id if candidates else None,
            "last_sample_id": candidates[-1].sample_id if candidates else None,
        }

    @staticmethod
    def select(
        candidates: tuple[Candidate, ...],
        *,
        num_samples: int | None,
        sample_indices: tuple[int, ...] | None,
    ) -> tuple[Candidate, ...]:
        if num_samples is not None and sample_indices is not None:
            raise ValueError("num_samples and sample_indices are mutually exclusive")
        if num_samples is not None:
            if num_samples <= 0 or num_samples > len(candidates):
                raise ValueError(
                    f"num_samples must be in [1, {len(candidates)}], got {num_samples}"
                )
            return candidates[:num_samples]
        if sample_indices is not None:
            by_index = {candidate.index: candidate for candidate in candidates}
            missing = [index for index in sample_indices if index not in by_index]
            if missing:
                raise ValueError(f"Unknown canonical sample indices: {missing}")
            return tuple(by_index[index] for index in sample_indices)
        return candidates

    def _metadata(
        self,
        candidate: Candidate,
        audit: PairAudit,
        source_input_sha256: str,
        source_target_sha256: str,
        input_sha256: str,
        target_sha256: str,
    ) -> dict[str, Any]:
        optional = {
            "input_archive_member": candidate.input_member,
            "target_archive_member": candidate.target_member,
            "input_archive_crc32": f"{candidate.input_crc32:08x}",
            "target_archive_crc32": f"{candidate.target_crc32:08x}",
            "input_bytes": candidate.input_size,
            "target_bytes": candidate.target_size,
            "source_input_sha256": source_input_sha256,
            "source_target_sha256": source_target_sha256,
            "input_sha256": input_sha256,
            "target_sha256": target_sha256,
            "prompt_sha256": _bytes_sha256(PROMPT.encode("utf-8")),
            "mask_grayscale_max_chroma": audit.target.grayscale_max_chroma,
            "mask_chromatic_fraction": round(
                float(audit.target.chromatic_fraction), 12
            ),
            "mask_severe_chromatic_fraction": round(
                float(audit.target.severe_chromatic_fraction), 12
            ),
            "mask_intermediate_fraction": round(
                float(audit.target.intermediate_fraction), 12
            ),
            "mask_positive_fraction": round(float(audit.target.positive_fraction), 12),
            "mask_positive_threshold": 128,
        }
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {
                "id": TASK_ID,
                "name": TASK_NAME,
                "modality": TASK_MODALITY,
            },
            "source": {
                "dataset": DATASET_NAME,
                "split": candidate.split,
                "sample_id": candidate.source_id,
                "uri": (
                    f"{RAW_S3_URI}#pothole_video/"
                    f"{candidate.split}/{candidate.source_id}"
                ),
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": audit.input.width,
                    "height": audit.input.height,
                    "fps": audit.input.fps,
                    "num_frames": audit.input.num_frames,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": audit.target.width,
                    "height": audit.target.height,
                    "fps": audit.target.fps,
                    "num_frames": audit.target.num_frames,
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        return metadata

    @staticmethod
    def _exact_four_files(destination: Path) -> None:
        if not destination.is_dir():
            raise FileExistsError(f"Sample output path is not a directory: {destination}")
        entries = list(destination.iterdir())
        files = {entry.name for entry in entries if entry.is_file()}
        if files != EXPECTED_SAMPLE_FILES or any(entry.is_dir() for entry in entries):
            raise FileExistsError(
                f"Sample is not an exact four-file directory: {destination}"
            )

    def audit_candidate_output(
        self,
        destination: Path,
        candidate: Candidate,
    ) -> dict[str, Any]:
        self._exact_four_files(destination)
        if (destination / "prompt.txt").read_bytes() != PROMPT.encode("utf-8"):
            raise FileExistsError(f"Prompt differs from the canonical prompt: {destination}")
        input_path = destination / "input_video.mp4"
        target_path = destination / "target_video.mp4"
        input_sha256 = file_sha256(input_path)
        target_sha256 = file_sha256(target_path)
        source_input_sha256 = self.source.member_sha256(candidate.input_member)
        source_target_sha256 = self.source.member_sha256(candidate.target_member)
        audit = audit_pair(input_path, target_path)
        expected = self._metadata(
            candidate,
            audit,
            source_input_sha256,
            source_target_sha256,
            input_sha256,
            target_sha256,
        )
        observed = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            observed,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        if observed != expected:
            raise FileExistsError(f"Existing Metadata differs: {destination}")
        return {
            "sample_id": candidate.sample_id,
            "stable_key": candidate.stable_key,
            "source_input_sha256": source_input_sha256,
            "source_target_sha256": source_target_sha256,
            "input_sha256": input_sha256,
            "target_sha256": target_sha256,
            "media_audit": audit.as_dict(),
        }

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        if not SAMPLE_ID.fullmatch(candidate.sample_id):
            raise ValueError(f"Invalid canonical sample ID: {candidate.sample_id}")
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            result = self.audit_candidate_output(destination, candidate)
            return {"status": "resumed", "output": str(destination), **result}

        temporary = self.config.output_root / f".{candidate.sample_id}.tmp"
        if temporary.exists():
            raise FileExistsError(f"Temporary output collision: {temporary}")
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        temporary.mkdir()
        try:
            source_input_path = temporary / ".source_input.mp4"
            source_target_path = temporary / ".source_target.mp4"
            input_path = temporary / "input_video.mp4"
            target_path = temporary / "target_video.mp4"
            source_input_sha256, source_target_sha256 = self.source.extract_pair(
                candidate, source_input_path, source_target_path
            )
            remux_video_only(source_input_path, input_path)
            remux_video_only(source_target_path, target_path)
            source_input_path.unlink()
            source_target_path.unlink()
            input_sha256 = file_sha256(input_path)
            target_sha256 = file_sha256(target_path)
            audit = audit_pair(input_path, target_path)
            (temporary / "prompt.txt").write_bytes(PROMPT.encode("utf-8"))
            metadata = self._metadata(
                candidate,
                audit,
                source_input_sha256,
                source_target_sha256,
                input_sha256,
                target_sha256,
            )
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            self._exact_four_files(temporary)
            temporary.rename(destination)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

        return {
            "status": "generated",
            "sample_id": candidate.sample_id,
            "stable_key": candidate.stable_key,
            "output": str(destination),
            "source_input_sha256": source_input_sha256,
            "source_target_sha256": source_target_sha256,
            "input_sha256": input_sha256,
            "target_sha256": target_sha256,
            "media_audit": audit.as_dict(),
        }

    def generate(
        self, candidates: tuple[Candidate, ...]
    ) -> tuple[dict[str, Any], ...]:
        return tuple(self.generate_one(candidate) for candidate in candidates)

    def audit_output_root(
        self,
        candidates: tuple[Candidate, ...],
        *,
        expect_count: int | None = None,
    ) -> dict[str, Any]:
        if not self.config.output_root.is_dir():
            raise FileNotFoundError(f"Output root not found: {self.config.output_root}")
        by_id = {candidate.sample_id: candidate for candidate in candidates}
        entries = sorted(self.config.output_root.iterdir(), key=lambda path: path.name)
        if any(not entry.is_dir() for entry in entries):
            raise ValueError("Output root must contain sample directories only")
        if expect_count is not None and len(entries) != expect_count:
            raise ValueError(f"Expected {expect_count} sample directories, got {len(entries)}")
        unknown = [entry.name for entry in entries if entry.name not in by_id]
        if unknown:
            raise ValueError(f"Unknown sample directories: {unknown[:10]}")
        results = [
            self.audit_candidate_output(entry, by_id[entry.name]) for entry in entries
        ]
        commits = {
            json.loads((entry / "metadata.json").read_text(encoding="utf-8"))[
                "pipeline"
            ]["commit"]
            for entry in entries
        }
        if entries and commits != {self.generation_commit}:
            raise ValueError(f"Mixed or false generation commits: {sorted(commits)}")
        return {
            "schema": "task647-output-audit/1",
            "valid": True,
            "sample_count": len(results),
            "generation_commit": self.generation_commit,
            "sample_ids": [result["sample_id"] for result in results],
        }

    @staticmethod
    def write_report(path: Path, report: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = _canonical_json(report) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        path.write_text(payload, encoding="utf-8")

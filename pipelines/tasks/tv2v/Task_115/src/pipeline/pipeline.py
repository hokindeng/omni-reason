from __future__ import annotations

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
    FPS,
    FRAME_COUNT,
    LABEL_DICTIONARY_RELATIVE_PATH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_S3_PREFIX,
    REPAIR_ARCHIVE_KEY,
    REPAIR_ARCHIVE_SHA256,
    SOURCE_ARCHIVE_KEY,
    SOURCE_ARCHIVE_SHA256,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    PipelineConfig,
)
from .media import MediaAudit, encode_and_audit_pair
from .palette import OFFICIAL_PALETTE_SHA256, RENDER_PALETTE_SHA256
from .prompt import (
    build_sample_prompt,
    load_official_category_names,
    prompt_sha256,
)
from .source import Exclusion, SequenceRecord, VSPWSource

SAMPLE_ID = re.compile(rf"^{re.escape(TASK_ID)}_{re.escape(TASK_NAME)}_[0-9]{{9}}$")


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


class TaskPipeline:
    def __init__(self, config: PipelineConfig, source: VSPWSource):
        config.validate()
        self.config = config
        self.source = source
        self.category_names = load_official_category_names(
            source.root / LABEL_DICTIONARY_RELATIVE_PATH
        )
        self.local_dirty = bool(
            subprocess.run(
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
            ).stdout
        )
        self.generation_commit = (
            resolve_clean_commit(config.repository_root)
            if config.formal
            else subprocess.run(
                ["git", "-C", str(config.repository_root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )

    def inventory(
        self,
    ) -> tuple[tuple[SequenceRecord, ...], tuple[Exclusion, ...]]:
        return self.source.inventory()

    @staticmethod
    def select(
        candidates: tuple[SequenceRecord, ...],
        *,
        num_samples: int | None,
        sample_indices: tuple[int, ...] | None,
    ) -> tuple[SequenceRecord, ...]:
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

    @staticmethod
    def inventory_report(
        candidates: tuple[SequenceRecord, ...],
        exclusions: tuple[Exclusion, ...],
    ) -> dict[str, Any]:
        by_split = Counter(candidate.split for candidate in candidates)
        exclusions_by_reason = Counter(exclusion.reason for exclusion in exclusions)
        window_fallbacks = [
            candidate
            for candidate in candidates
            if candidate.window_start != candidate.centered_window_start
        ]
        repaired = [candidate for candidate in candidates if candidate.repaired]
        repaired_exclusions = [
            exclusion
            for exclusion in exclusions
            if exclusion.sequence_id == "988_f_Xvy_DCPt8"
        ]
        return {
            "schema": "task115-vspw-inventory/1",
            "ordering": "official split order train,val,test then exact upstream split-list order",
            "window_policy": (
                "nearest-to-center 45-frame window containing only documented labels "
                "over naturally ordered, non-empty, stem-aligned origin/mask pairs; "
                "lower start wins an equal-distance tie"
            ),
            "window_fallback_count": len(window_fallbacks),
            "window_fallbacks": [
                {
                    "sample_id": candidate.sample_id,
                    "split": candidate.split,
                    "source_sequence_id": candidate.sequence_id,
                    "centered_window_start": candidate.centered_window_start,
                    "selected_window_start": candidate.window_start,
                }
                for candidate in window_fallbacks
            ],
            "candidate_count": len(candidates),
            "candidate_count_by_split": dict(sorted(by_split.items())),
            "exclusion_count": len(exclusions),
            "exclusion_count_by_reason": dict(sorted(exclusions_by_reason.items())),
            "first_sample_id": candidates[0].sample_id if candidates else None,
            "last_sample_id": candidates[-1].sample_id if candidates else None,
            "repaired_sequence": (
                {
                    "eligible": True,
                    "sample_id": repaired[0].sample_id,
                    "index": repaired[0].index,
                    "split": repaired[0].split,
                }
                if len(repaired) == 1
                else {
                    "eligible": False,
                    "exclusion": (
                        repaired_exclusions[0].as_dict()
                        if len(repaired_exclusions) == 1
                        else None
                    ),
                }
            ),
            "palette": {
                "mapping": "raw label value directly indexes the fixed global palette",
                "void_labels": [0, 255],
                "void_render_rgb": [0, 0, 0],
                "official_palette_sha256": OFFICIAL_PALETTE_SHA256,
                "render_palette_sha256": RENDER_PALETTE_SHA256,
            },
            "prompt": {
                "policy": (
                    "inline official category-name/RGB rows for the exact label union "
                    "from the selected 45 Ground Truth masks"
                ),
                "category_dictionary": LABEL_DICTIONARY_RELATIVE_PATH,
                "sample_varying": True,
            },
        }

    def _metadata(
        self,
        candidate: SequenceRecord,
        audit: MediaAudit,
        prompt: str,
    ) -> dict[str, Any]:
        optional = {
            "source_sequence_id": candidate.sequence_id,
            "source_split_position": candidate.split_position,
            "aligned_frame_count": candidate.aligned_frame_count,
            "centered_window_start": candidate.centered_window_start,
            "selected_window_start": candidate.window_start,
            "selected_frame_stems": [frame.stem for frame in candidate.frames],
            "selection_policy": (
                "nearest-to-center-documented-label-45-over-natural-aligned-stems"
            ),
            "source_width": audit.source_width,
            "source_height": audit.source_height,
            "even_padding": {
                "right": audit.pad_right,
                "bottom": audit.pad_bottom,
                "mode": "edge-replication",
            },
            "official_repair_applied": candidate.repaired,
            "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
            "repair_archive_sha256": REPAIR_ARCHIVE_SHA256,
            "label_values": list(audit.label_values),
            "semantic_class_count": audit.semantic_class_count,
            "void_labels": [0, 255],
            "void_pixel_fraction": round(audit.void_pixel_fraction, 12),
            "palette_index_policy": "direct-global-label-index; label-255-overridden-to-black",
            "official_palette_sha256": OFFICIAL_PALETTE_SHA256,
            "render_palette_sha256": RENDER_PALETTE_SHA256,
            "prompt_sha256": prompt_sha256(prompt),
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
                "sample_id": candidate.sequence_id,
                "uri": (
                    f"{RAW_S3_PREFIX}/{SOURCE_ARCHIVE_KEY}#"
                    f"VSPW_480p/data/{candidate.sequence_id}"
                ),
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": audit.width,
                    "height": audit.height,
                    "fps": FPS,
                    "num_frames": FRAME_COUNT,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": audit.width,
                    "height": audit.height,
                    "fps": FPS,
                    "num_frames": FRAME_COUNT,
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

    def _validate_resume(self, destination: Path, candidate: SequenceRecord) -> None:
        observed_files = {path.name for path in destination.iterdir() if path.is_file()}
        if observed_files != EXPECTED_SAMPLE_FILES or any(
            path.is_dir() for path in destination.iterdir()
        ):
            raise FileExistsError(
                f"Existing sample is not an exact four-file directory: {destination}"
            )
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        expected_stems = [frame.stem for frame in candidate.frames]
        optional = metadata.get("optional", {})
        label_values = optional.get("label_values")
        if (
            not isinstance(label_values, list)
            or any(isinstance(label, bool) or not isinstance(label, int) for label in label_values)
        ):
            raise FileExistsError(f"Existing Metadata has invalid label values: {destination}")
        expected_prompt = build_sample_prompt(tuple(label_values), self.category_names)
        observed_prompt = (destination / "prompt.txt").read_bytes()
        if observed_prompt != expected_prompt.encode("utf-8"):
            raise FileExistsError(f"Existing Prompt differs: {destination}")
        if optional.get("prompt_sha256") != prompt_sha256(expected_prompt):
            raise FileExistsError(f"Existing Prompt hash differs: {destination}")
        if (
            metadata["source"]["sample_id"] != candidate.sequence_id
            or optional.get("selected_frame_stems") != expected_stems
        ):
            raise FileExistsError(f"Existing sample source identity differs: {destination}")

    def generate_one(self, candidate: SequenceRecord) -> dict[str, Any]:
        if not SAMPLE_ID.fullmatch(candidate.sample_id):
            raise ValueError(f"Invalid canonical sample ID: {candidate.sample_id}")
        output = self.config.output_root / candidate.sample_id
        if output.exists():
            if not output.is_dir():
                raise FileExistsError(f"Sample output path is not a directory: {output}")
            self._validate_resume(output, candidate)
            return {
                "status": "resumed",
                "sample_id": candidate.sample_id,
                "stable_key": candidate.stable_key,
                "output": str(output),
            }
        temporary = self.config.output_root / f".{candidate.sample_id}.tmp"
        if temporary.exists():
            raise FileExistsError(f"Temporary output collision: {temporary}")
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        temporary.mkdir()
        try:
            audit = encode_and_audit_pair(
                candidate.frames,
                temporary / "input_video.mp4",
                temporary / "target_video.mp4",
                ffmpeg=self.config.ffmpeg,
                ffprobe=self.config.ffprobe,
            )
            prompt = build_sample_prompt(audit.label_values, self.category_names)
            (temporary / "prompt.txt").write_bytes(prompt.encode("utf-8"))
            metadata = self._metadata(candidate, audit, prompt)
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            observed = {path.name for path in temporary.iterdir() if path.is_file()}
            if observed != EXPECTED_SAMPLE_FILES or any(
                path.is_dir() for path in temporary.iterdir()
            ):
                raise ValueError(f"Generated sample is not exact four-file: {temporary}")
            temporary.rename(output)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return {
            "status": "generated",
            "sample_id": candidate.sample_id,
            "stable_key": candidate.stable_key,
            "output": str(output),
            "media_audit": audit.as_dict(),
        }

    def generate(self, candidates: tuple[SequenceRecord, ...]) -> tuple[dict[str, Any], ...]:
        return tuple(self.generate_one(candidate) for candidate in candidates)

    @staticmethod
    def write_report(path: Path, report: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = _canonical_json(report) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        path.write_text(payload, encoding="utf-8")

    @staticmethod
    def write_exclusions(path: Path, exclusions: tuple[Exclusion, ...]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(_canonical_json(item.as_dict()) + "\n" for item in exclusions)
        if path.exists() and path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"Refusing to overwrite different exclusions: {path}")
        path.write_text(payload, encoding="utf-8")

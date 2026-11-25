"""Canonical Task 566 V2V sample generation."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from .artifacts import TaskSample, canonical_fingerprint, validate_sample, write_sample
from .choices import build_choice_set
from .config import (
    CHOICE_POLICY,
    DATASET,
    INVENTORY_SCHEMA,
    MODALITY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    TASK_ID,
    TASK_NAME,
    build_prompt,
    sample_id,
)
from .media import audit_pair, normalize_input, render_target, video_metadata
from .source import read_exact_source, sha256_file


class Task566Pipeline:
    def __init__(
        self,
        inventory_path: Path,
        source_cache: Path,
        output: Path,
        *,
        commit: str,
        allow_smoke_only: bool = False,
    ):
        self.inventory_path = inventory_path
        self.inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        if self.inventory.get("schema_version") != INVENTORY_SCHEMA:
            raise ValueError("source inventory schema mismatch")
        self.inventory_sha256 = sha256_file(inventory_path)
        self.source_cache = source_cache
        self.output = output
        self.commit = commit
        self.allow_smoke_only = allow_smoke_only

    def candidates(self) -> list[dict[str, Any]]:
        result = [
            record for record in self.inventory["candidates"] if record.get("eligible")
        ]
        result.sort(key=lambda record: record["ordinal"])
        if [record["ordinal"] for record in result] != list(range(len(result))):
            raise ValueError("eligible inventory ordinals are not continuous")
        return result

    def _record(self, ordinal: int) -> dict[str, Any]:
        candidates = self.candidates()
        if ordinal < 0 or ordinal >= len(candidates):
            raise ValueError(f"ordinal outside inventory scope: {ordinal}")
        record = candidates[ordinal]
        if not record.get("formal_eligible") and not self.allow_smoke_only:
            raise ValueError(
                "unscreened source is permitted only for explicit smoke runs"
            )
        return record

    def validate_task_sample(self, directory: Path) -> None:
        validate_sample(directory, self.commit)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        optional = metadata["optional"]
        if optional["source_inventory_sha256"] != self.inventory_sha256:
            raise ValueError("sample source inventory identity mismatch")
        record = self._record(optional["source_ordinal"])
        expected_choices = build_choice_set(self.candidates(), record["ordinal"])
        if optional["official_caption"] != record["caption"]:
            raise ValueError("sample caption differs from exact Panda metadata join")
        for key in ("policy", "options", "correct_option_label", "choice_set_sha256"):
            metadata_key = {
                "policy": "choice_policy",
                "options": "caption_options",
            }.get(key, key)
            if optional[metadata_key] != expected_choices[key]:
                raise ValueError(f"sample {metadata_key} differs from inventory-derived choices")
        prompt = build_prompt([item["text"] for item in expected_choices["options"]])
        if optional["prompt_sha256"] != hashlib.sha256(prompt.encode("utf-8")).hexdigest():
            raise ValueError("sample Prompt hash mismatch")
        if metadata["source"]["sample_id"] != (
            f"{record['video_id']}@{record['source_start']}..{record['source_end']}"
        ):
            raise ValueError("sample source identity mismatch")
        audit_pair(
            directory / "input_video.mp4",
            directory / "target_video.mp4",
            optional["caption_layout"]["band_height"],
        )

    def _generate_one(self, ordinal: int) -> tuple[Path, bool]:
        record = self._record(ordinal)
        identifier = sample_id(ordinal)
        destination = self.output / identifier
        choices = build_choice_set(self.candidates(), ordinal)
        prompt = build_prompt([item["text"] for item in choices["options"]])
        if choices["policy"] != CHOICE_POLICY:
            raise ValueError("choice policy mismatch")
        if destination.exists():
            self.validate_task_sample(destination)
            return destination, True
        with tempfile.TemporaryDirectory(prefix=f"{identifier}-") as temporary_name:
            temporary = Path(temporary_name)
            source = self.source_cache / record["source"]["sha256"] / "input_video.mp4"
            if not source.exists():
                read_exact_source(record, source)
            elif (
                source.stat().st_size != record["source"]["bytes"]
                or sha256_file(source) != record["source"]["sha256"]
            ):
                raise ValueError("cached source differs from version-bound inventory")
            normalized_input = temporary / "input_video.mp4"
            normalize_input(source, normalized_input)
            target = temporary / "target_video.mp4"
            layout = render_target(
                normalized_input, record["caption"], target, temporary
            )
            input_media = video_metadata(normalized_input)
            target_media = video_metadata(target)
            relationship = audit_pair(normalized_input, target, layout.band_height)
            metadata = {
                "schema_version": "1.2",
                "sample_id": identifier,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": MODALITY},
                "source": {
                    "dataset": DATASET,
                    "split": "training/full",
                    "sample_id": (
                        f"{record['video_id']}@"
                        f"{record['source_start']}..{record['source_end']}"
                    ),
                    "uri": (
                        f"s3://{record['source']['bucket']}/{record['source']['key']}"
                        f"?versionId={record['source']['version_id']}"
                    ),
                },
                "media": {
                    "input": {"file": "input_video.mp4", **input_media},
                    "target": {"file": "target_video.mp4", **target_media},
                },
                "pipeline": {
                    "name": PIPELINE_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": self.commit,
                },
                "optional": {
                    "source_inventory_sha256": self.inventory_sha256,
                    "source_ordinal": ordinal,
                    "source_archive_member": record["archive_member"],
                    "source_version_id": record["source"]["version_id"],
                    "source_sha256": record["source"]["sha256"],
                    "source_bytes": record["source"]["bytes"],
                    "input_sha256": sha256_file(normalized_input),
                    "source_video_id": record["video_id"],
                    "source_start": record["source_start"],
                    "source_end": record["source_end"],
                    "official_caption": record["caption"],
                    "caption_sha256": hashlib.sha256(
                        record["caption"].encode("utf-8")
                    ).hexdigest(),
                    "choice_policy": choices["policy"],
                    "caption_options": choices["options"],
                    "correct_option_label": choices["correct_option_label"],
                    "choice_set_sha256": choices["choice_set_sha256"],
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "caption_layout": {
                        "font_size": layout.font_size,
                        "line_spacing": layout.line_spacing,
                        "band_height": layout.band_height,
                        "lines": list(layout.lines),
                    },
                    "publisher_desirable_filter": record["desirable_filtering"],
                    "publisher_matching_score": record["matching_score"],
                    "source_text_screening": record.get("screening"),
                    "smoke_only_unscreened_source": not record["formal_eligible"],
                    **relationship,
                },
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = canonical_fingerprint(metadata)
            destination, skipped = write_sample(
                TaskSample(identifier, normalized_input, target, prompt, metadata),
                self.output,
            )
        self.validate_task_sample(destination)
        return destination, skipped

    def run(self, ordinals: list[int]) -> dict[str, Any]:
        if not ordinals or len(ordinals) != len(set(ordinals)):
            raise ValueError("ordinals must be a non-empty unique list")
        generated: list[str] = []
        skipped: list[str] = []
        for ordinal in sorted(ordinals):
            destination, was_skipped = self._generate_one(ordinal)
            (skipped if was_skipped else generated).append(destination.name)
        return {
            "schema_version": "task566-generation-result/1",
            "source_inventory_sha256": self.inventory_sha256,
            "choice_policy": CHOICE_POLICY,
            "requested": len(ordinals),
            "generated": generated,
            "skipped": skipped,
        }

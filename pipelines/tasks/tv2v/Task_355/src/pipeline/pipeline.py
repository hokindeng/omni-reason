"""Canonical four-file V2V Task 355 generation."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .artifacts import TaskSample, canonical_fingerprint, validate_sample, write_sample
from .config import (
    DATASET,
    EXPECTED_FULL_UNITS,
    MODALITY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    TASK_ID,
    TASK_NAME,
    build_prompt,
)
from .media import audit_pair, overlay_card, render_word_card, video_metadata
from .source import INVENTORY_SCHEMA, stream_selected_members


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Task355Pipeline:
    def __init__(self, inventory: Path, raw_cache: Path, output: Path, *, commit: str):
        self.inventory_path = inventory
        self.inventory = json.loads(inventory.read_text(encoding="utf-8"))
        if self.inventory.get("schema_version") != INVENTORY_SCHEMA:
            raise ValueError("source inventory schema mismatch")
        if self.inventory.get("selection", {}).get("expected_full_units") != EXPECTED_FULL_UNITS:
            raise ValueError("source inventory does not bind the frozen Full scope")
        self.inventory_sha256 = sha256_file(inventory)
        self.raw_cache = raw_cache
        self.output = output
        self.commit = commit

    def _record(self, ordinal: int) -> tuple[dict[str, Any], dict[str, Any]]:
        matches = [
            (label, record)
            for label in self.inventory["labels"]
            for record in label["selected"]
            if record["ordinal"] == ordinal
        ]
        if len(matches) != 1:
            raise ValueError(f"inventory ordinal is not unique: {ordinal}")
        return matches[0]

    def validate_task_sample(self, directory: Path) -> None:
        validate_sample(directory, self.commit)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": MODALITY}:
            raise ValueError("sample task identity mismatch")
        if metadata["media"]["input"] != {
            **metadata["media"]["target"],
            "file": "input_video.mp4",
        }:
            raise ValueError("Input and Target must be frame-aligned")
        optional = metadata["optional"]
        if optional.get("source_inventory_sha256") != self.inventory_sha256:
            raise ValueError("sample source inventory identity mismatch")
        display_label = optional.get("display_label")
        if not isinstance(display_label, str) or not display_label or display_label != display_label.upper():
            raise ValueError("sample display label is not uppercase")
        if (directory / "prompt.txt").read_bytes() != build_prompt(display_label).encode("utf-8"):
            raise ValueError("sample Prompt differs from the official annotation")

    def _generate_one(self, ordinal: int, input_video: Path) -> tuple[Path, bool]:
        label, record = self._record(ordinal)
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        destination = self.output / sample_id
        if destination.exists():
            self.validate_task_sample(destination)
            return destination, True
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_name:
            temporary = Path(temporary_name)
            source_copy = temporary / "input_video.mp4"
            shutil.copy2(input_video, source_copy)
            input_media = video_metadata(source_copy)
            card = temporary / "caption_card.png"
            card_height = render_word_card(
                label["display_label"], int(input_media["width"]), int(input_media["height"]), card
            )
            target = temporary / "target_video.mp4"
            overlay_card(source_copy, card, target, int(input_media["num_frames"]))
            target_media = video_metadata(target)
            if target_media != input_media:
                raise ValueError(f"Input/Target media identity differs: {input_media} != {target_media}")
            overlay_audit = audit_pair(source_copy, target, card_height)
            optional = {
                "source_inventory_sha256": self.inventory_sha256,
                "source_catalog_sha256": self.inventory["catalog_sha256"],
                "source_page_sha256": label["page_sha256"],
                "source_tar_etag": label["tar_identity"]["etag"],
                "source_tar_content_length": label["tar_identity"]["content_length"],
                "source_original_member": record["original_member"],
                "source_preview_name": record["preview_name"],
                "anonymous_participant_id": record["participant_id"],
                "official_sign_slug": label["slug"],
                "display_label": label["display_label"],
                "caption_card_height": card_height,
                "input_video_sha256": sha256_file(source_copy),
                **overlay_audit,
            }
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": MODALITY},
                "source": {
                    "dataset": DATASET,
                    "split": "game/train",
                    "sample_id": f"{label['slug']}/{record['original_member']}",
                    "uri": (
                        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_355_popsign_v1_0/"
                        f"source-inventory-{self.inventory_sha256}.json#"
                        f"{label['slug']}/{record['original_member']}"
                    ),
                },
                "media": {
                    "input": {"file": "input_video.mp4", **input_media},
                    "target": {"file": "target_video.mp4", **target_media},
                },
                "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": self.commit},
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = canonical_fingerprint(metadata)
            destination, skipped = write_sample(
                TaskSample(
                    sample_id,
                    source_copy,
                    target,
                    build_prompt(label["display_label"]),
                    metadata,
                ),
                self.output,
            )
        self.validate_task_sample(destination)
        return destination, skipped

    def run(self, ordinals: list[int], *, workers: int = 1) -> dict[str, Any]:
        if not ordinals or len(ordinals) != len(set(ordinals)):
            raise ValueError("ordinals must be a non-empty unique list")
        if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 8:
            raise ValueError("workers must be an integer from one through eight")
        if min(ordinals) < 0 or max(ordinals) >= EXPECTED_FULL_UNITS:
            raise ValueError("ordinal outside frozen Full scope")
        grouped: dict[int, set[int]] = {}
        skipped = []
        for ordinal in sorted(ordinals):
            sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
            destination = self.output / sample_id
            if destination.exists():
                self.validate_task_sample(destination)
                skipped.append(sample_id)
                continue
            label, _ = self._record(ordinal)
            grouped.setdefault(label["label_index"], set()).add(ordinal)
        generated = []
        for label_index, wanted in sorted(grouped.items()):
            label = self.inventory["labels"][label_index]
            raw = stream_selected_members(label, wanted, self.raw_cache / label["slug"])
            ordered = sorted(wanted)
            if workers == 1 or len(ordered) == 1:
                results = [self._generate_one(ordinal, raw[ordinal]) for ordinal in ordered]
            else:
                with ThreadPoolExecutor(max_workers=min(workers, len(ordered))) as executor:
                    results = list(
                        executor.map(
                            lambda ordinal: self._generate_one(ordinal, raw[ordinal]), ordered
                        )
                    )
            for destination, was_skipped in results:
                (skipped if was_skipped else generated).append(destination.name)
        return {
            "schema_version": "task355-generation-result/1",
            "inventory_sha256": self.inventory_sha256,
            "requested": len(ordinals),
            "workers": workers,
            "generated": generated,
            "skipped": skipped,
        }

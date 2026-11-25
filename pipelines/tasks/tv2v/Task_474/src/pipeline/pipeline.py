from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from . import config
from .formal import generate_candidate
from .inventory import load_candidates, load_raw_inventory

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class Task474Pipeline:
    def __init__(
        self,
        *,
        source_root: Path,
        output_root: Path,
        selection_path: Path = config.DEFAULT_SELECTION,
        raw_inventory_path: Path,
        num_samples: int | None = None,
    ):
        self.source_root = source_root.resolve()
        self.output_root = output_root.resolve()
        self.selection_path = selection_path.resolve()
        self.raw_inventory_path = raw_inventory_path.resolve()
        self.candidates, self.selection = load_candidates(self.selection_path)
        self.raw_inventory = load_raw_inventory(self.raw_inventory_path)
        if num_samples is None:
            self.selected = self.candidates
        elif (
            isinstance(num_samples, bool)
            or not isinstance(num_samples, int)
            or not 1 <= num_samples <= len(self.candidates)
        ):
            raise ValueError(f"num_samples must be in [1, {len(self.candidates)}]")
        else:
            self.selected = self.candidates[:num_samples]

    def dry_run(self) -> dict[str, Any]:
        return {
            "status": "DRY_RUN",
            "task": {"id": config.TASK_ID, "name": config.TASK_NAME},
            "selection_schema": self.selection["schema"],
            "candidate_count": len(self.candidates),
            "selected_count": len(self.selected),
            "raw_inventory_sha256": self.raw_inventory["inventory_sha256"],
            "sample_ids": [candidate.sample_id for candidate in self.selected],
        }

    def run(self, *, commit: str) -> dict[str, Any]:
        if not FULL_COMMIT.fullmatch(commit):
            raise ValueError("commit must be a full lowercase SHA")
        results = [
            generate_candidate(
                candidate,
                commit=commit,
                source_root=self.source_root,
                output_root=self.output_root,
                raw_inventory=self.raw_inventory,
            )
            for candidate in self.selected
        ]
        fingerprints = [row["sample"]["fingerprint"] for row in results]
        if len(fingerprints) != len(set(fingerprints)):
            raise ValueError("selected samples contain duplicate logical fingerprints")
        scene_splits: dict[str, str] = {}
        for candidate in self.selected:
            prior = scene_splits.setdefault(candidate.scene_path, candidate.task_split)
            if prior != candidate.task_split:
                raise ValueError("scene crosses task splits")
        return {
            "status": "PASS",
            "task": {"id": config.TASK_ID, "name": config.TASK_NAME},
            "commit": commit,
            "pipeline_version": config.PIPELINE_VERSION,
            "selection_schema": self.selection["schema"],
            "raw_inventory_sha256": self.raw_inventory["inventory_sha256"],
            "selected_count": len(results),
            "generated_count": sum(row["status"] == "GENERATED" for row in results),
            "skipped_count": sum(row["status"] == "SKIPPED_VALID" for row in results),
            "samples": results,
        }

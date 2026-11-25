"""Deterministic Raw-to-stutter/smooth four-file Task 278 pipeline."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from core import resolve_clean_commit

from . import config
from .media import SizeCeilingExceededError
from .sample_io import (
    list_remote_sample_objects,
    publish_sample,
    remote_sample_exists,
    render_sample,
    validate_task_sample,
    write_sample,
)
from .sources import (
    Candidate,
    audit_source_windows,
    build_candidates,
    candidate_source_ordinals,
    create_s3_client,
    load_selection,
    load_source_catalog,
    load_sources,
    resolve_sources,
    selection_episode_ids,
    stream_full_candidate_census,
)

_RUN_ID = re.compile(r"^[0-9a-f]{64}$")


def _select_candidates(
    candidates: list[Candidate],
    *,
    num_samples: int | None,
    candidate_indices: list[int] | None,
    selection_file: Path | None,
) -> list[tuple[Candidate, str]]:
    selectors = sum(
        value is not None for value in (num_samples, candidate_indices, selection_file)
    )
    if selectors > 1:
        raise ValueError("use only one candidate selector")
    if num_samples is not None:
        if num_samples < 1:
            raise ValueError("num_samples must be at least one")
        if num_samples > len(candidates):
            raise ValueError("num_samples exceeds the deterministic census")
        return [
            (candidate, "first deterministic candidate")
            for candidate in candidates[:num_samples]
        ]
    if candidate_indices is not None:
        if len(set(candidate_indices)) != len(candidate_indices):
            raise ValueError("candidate indices must be unique")
        by_index = {candidate.index: candidate for candidate in candidates}
        missing = [index for index in candidate_indices if index not in by_index]
        if missing:
            raise ValueError(f"unknown candidate indices: {missing}")
        return [
            (by_index[index], "explicit deterministic candidate index")
            for index in candidate_indices
        ]
    if selection_file is not None:
        return load_selection(selection_file, candidates)
    return [(candidate, "complete deterministic census") for candidate in candidates]


class TaskPipeline:
    def __init__(
        self,
        *,
        output_root: Path,
        cache_root: Path,
        raw_local_root: Path | None = None,
        local_only: bool,
        validation_s3_uri: str | None = None,
        validation_run_id: str | None = None,
        final_s3_uri: str | None = None,
        num_samples: int | None = None,
        candidate_indices: Iterable[int] | None = None,
        selection_file: Path | None = None,
        aws_profile: str | None = None,
        inventory_only: bool = False,
        inventory_workers: int = 1,
        generation_workers: int = 1,
        full_plan: Path | None = None,
        full_shard_index: int | None = None,
    ):
        modes = sum(
            bool(value) for value in (local_only, validation_s3_uri, final_s3_uri)
        )
        if modes != 1:
            raise ValueError(
                "use exactly one of local_only, validation_s3_uri, or final_s3_uri"
            )
        if bool(validation_s3_uri) != bool(validation_run_id):
            raise ValueError(
                "validation_s3_uri and validation_run_id must be supplied together"
            )
        if validation_run_id:
            if not _RUN_ID.fullmatch(validation_run_id):
                raise ValueError("validation_run_id must be a lowercase SHA-256")
            expected = config.validation_s3_uri(validation_run_id)
            if str(validation_s3_uri).rstrip("/") != expected:
                raise ValueError(f"Validation URI must be exactly {expected}/")
        if final_s3_uri and final_s3_uri.rstrip("/") != config.FINAL_S3_URI:
            raise ValueError(f"Final URI must be exactly {config.FINAL_S3_URI}/")
        if inventory_only and not local_only:
            raise ValueError("inventory-only mode is local read-only preflight")
        if bool(full_plan) != (full_shard_index is not None):
            raise ValueError("full_plan and full_shard_index must be supplied together")
        if full_plan and not final_s3_uri:
            raise ValueError("a Full shard plan is valid only with canonical Final")
        if full_plan and any(
            value is not None
            for value in (num_samples, candidate_indices, selection_file)
        ):
            raise ValueError("a Full shard plan does not accept sample selectors")
        self.output_root = Path(output_root)
        self.cache_root = Path(cache_root)
        self.raw_local_root = Path(raw_local_root) if raw_local_root else None
        self.local_only = local_only
        self.remote_output_uri = validation_s3_uri or final_s3_uri
        self.num_samples = num_samples
        self.candidate_indices = list(candidate_indices) if candidate_indices else None
        self.selection_file = Path(selection_file) if selection_file else None
        self.aws_profile = aws_profile
        self.inventory_only = inventory_only
        if not 1 <= inventory_workers <= 64:
            raise ValueError("inventory_workers must be between 1 and 64")
        self.inventory_workers = inventory_workers
        if not 1 <= generation_workers <= config.MAX_GENERATION_WORKERS:
            raise ValueError(
                "generation_workers must be between 1 and "
                f"{config.MAX_GENERATION_WORKERS}"
            )
        self.generation_workers = generation_workers
        self.full_plan = Path(full_plan) if full_plan else None
        self.full_shard_index = full_shard_index
        self._client = None
        repository_root = Path(__file__).resolve().parents[5]
        self.producing_commit = (
            self._git_head(repository_root)
            if local_only
            else resolve_clean_commit(repository_root)
        )

    @staticmethod
    def _git_head(repository_root: Path) -> str:
        result = subprocess.run(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return result.stdout.strip()

    @property
    def client(self):
        if self._client is None:
            self._client = create_s3_client(self.aws_profile)
        return self._client

    def _process_candidates(
        self,
        selected: list[tuple[Candidate, str]],
        *,
        known_remote_objects: dict[str, dict[str, int]] | None = None,
        delete_published_local: bool = False,
    ) -> list[dict[str, Any]]:
        def process_one(candidate: Candidate, selection_reason: str) -> dict[str, Any]:
            destination = self.output_root / candidate.sample_id
            known_sample_objects = (
                None
                if known_remote_objects is None
                else known_remote_objects.get(candidate.sample_id, {})
            )
            if destination.exists():
                audit = validate_task_sample(
                    destination,
                    expected_commit=self.producing_commit,
                    candidate=candidate,
                )
                status = "SKIPPED_VALID_LOCAL"
            elif self.remote_output_uri and remote_sample_exists(
                candidate.sample_id,
                self.remote_output_uri,
                expected_commit=self.producing_commit,
                client=self.client,
                candidate=candidate,
                known_objects=known_sample_objects,
            ):
                audit = None
                status = "SKIPPED_VALID_REMOTE"
            else:
                try:
                    with tempfile.TemporaryDirectory(
                        prefix="task278-render-",
                        dir=self.cache_root,
                    ) as temporary:
                        sample = render_sample(
                            candidate,
                            producing_commit=self.producing_commit,
                            work_root=Path(temporary),
                        )
                        write_sample(sample, self.output_root, candidate=candidate)
                except SizeCeilingExceededError as error:
                    if destination.exists():
                        raise RuntimeError(
                            "size-ceiling exclusion left a partial sample directory"
                        ) from error
                    return {
                        "candidate_index": candidate.index,
                        "sample_id": candidate.sample_id,
                        "selection_reason": selection_reason,
                        "status": "EXCLUDED_SIZE_CEILING",
                        "exclusion": error.exclusion_record(),
                        "local_audit": None,
                        "published_objects": [],
                    }
                audit = validate_task_sample(
                    destination,
                    expected_commit=self.producing_commit,
                    candidate=candidate,
                )
                status = "GENERATED_LOCAL"
            receipts: list[dict[str, Any]] = []
            if self.remote_output_uri is not None and destination.exists():
                receipts = publish_sample(
                    destination,
                    self.remote_output_uri,
                    expected_commit=self.producing_commit,
                    client=self.client,
                    candidate=candidate,
                    known_remote_absent=(
                        known_remote_objects is not None and not known_sample_objects
                    ),
                )
                if receipts:
                    status = "GENERATED_AND_PUBLISHED"
            if delete_published_local and destination.exists():
                if self.remote_output_uri is None:
                    raise ValueError(
                        "local cleanup requires verified remote publication"
                    )
                shutil.rmtree(destination)
            return {
                "candidate_index": candidate.index,
                "sample_id": candidate.sample_id,
                "selection_reason": selection_reason,
                "status": status,
                "local_audit": audit,
                "published_objects": receipts,
            }

        if not selected:
            return []
        with ThreadPoolExecutor(max_workers=self.generation_workers) as executor:
            futures = [
                executor.submit(process_one, candidate, reason)
                for candidate, reason in selected
            ]
            records = [future.result() for future in futures]
        return sorted(records, key=lambda row: int(row["candidate_index"]))

    @staticmethod
    def _record_counts(records: list[dict[str, Any]]) -> dict[str, int]:
        excluded = sum(
            record["status"] == "EXCLUDED_SIZE_CEILING" for record in records
        )
        return {
            "processed_candidate_count": len(records),
            "materialized_sample_count": len(records) - excluded,
            "excluded_size_ceiling_count": excluded,
        }

    def _run_full_shard(self) -> dict[str, Any]:
        from .full_shards import load_episode_audit, load_full_plan, select_full_shard

        if self.full_plan is None or self.full_shard_index is None:
            raise RuntimeError("Full shard configuration is incomplete")
        plan = load_full_plan(self.full_plan)
        if plan.get("producing_commit") != self.producing_commit:
            raise ValueError("Full plan producing commit disagrees with clean checkout")
        if int(plan.get("workers_per_shard", 0)) != self.generation_workers:
            raise ValueError("Full plan worker count disagrees with execution")
        catalog, source_inventory_sha256 = load_source_catalog(client=self.client)
        if plan.get("source_inventory_sha256") != source_inventory_sha256:
            raise ValueError("Full plan source inventory disagrees with Raw catalog")
        descriptors, audit_rows, selected_indices = select_full_shard(
            catalog,
            load_episode_audit(client=self.client),
            plan,
            self.full_shard_index,
        )
        selected_index_set = set(selected_indices)
        shard = plan["shards"][self.full_shard_index]
        first_index = descriptors[0].ordinal * config.SAMPLE_INDEX_EPISODE_FACTOR
        last_index = (
            descriptors[-1].ordinal + 1
        ) * config.SAMPLE_INDEX_EPISODE_FACTOR - 1
        known_remote_objects = list_remote_sample_objects(
            str(self.remote_output_uri),
            first_candidate_index=first_index,
            last_candidate_index=last_index,
            client=self.client,
        )
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        observed_census_candidates = observed_structural = observed_blocked = 0
        observed_selected_indices: set[int] = set()
        for descriptor, expected_episode in zip(descriptors, audit_rows, strict=True):
            if self.raw_local_root is None:
                source_scratch = tempfile.TemporaryDirectory(
                    prefix=f"task278-full-source-{descriptor.ordinal:05d}-",
                    dir=self.cache_root,
                )
                source_root = Path(source_scratch.name)
            else:
                source_scratch = None
                source_root = self.cache_root / "raw"
            try:
                source = resolve_sources(
                    [descriptor],
                    client=self.client,
                    cache_root=source_root,
                    raw_local_root=self.raw_local_root,
                )[0]
                candidates, episode_report, _window_rows = audit_source_windows(source)
                for key in (
                    "episode_id",
                    "source_ordinal",
                    "structural_windows",
                    "eligible_windows",
                    "blocked_windows",
                    "prompt_incompatible_windows",
                    "rejections_by_reason",
                ):
                    if episode_report[key] != expected_episode[key]:
                        raise ValueError(
                            f"Full source {descriptor.ordinal} drifted from census: {key}"
                        )
                observed_census_candidates += len(candidates)
                observed_structural += int(episode_report["structural_windows"])
                observed_blocked += int(episode_report["blocked_windows"])
                selected_candidates = [
                    candidate
                    for candidate in candidates
                    if candidate.index in selected_index_set
                ]
                observed_selected_indices.update(
                    candidate.index for candidate in selected_candidates
                )
                records.extend(
                    self._process_candidates(
                        [
                            (
                                candidate,
                                "immutable training-selection Full shard",
                            )
                            for candidate in selected_candidates
                        ],
                        known_remote_objects=known_remote_objects,
                        delete_published_local=True,
                    )
                )
            finally:
                if source_scratch is not None:
                    source_scratch.cleanup()
        if (
            observed_census_candidates != int(shard["census_candidate_count"])
            or observed_selected_indices != selected_index_set
            or len(records) != int(shard["candidate_count"])
            or observed_structural != int(shard["structural_window_count"])
            or observed_blocked != int(shard["blocked_window_count"])
        ):
            raise ValueError("Full shard observed totals disagree with immutable plan")
        return {
            "schema": "task278-generation-result/1",
            "result": "PASS",
            "pipeline_version": config.PIPELINE_VERSION,
            "producing_commit": self.producing_commit,
            "full_plan_id": plan["plan_id"],
            "training_selection_id": plan["training_selection"]["selection_id"],
            "full_shard_index": self.full_shard_index,
            "inventory": {
                "raw_episode_count": len(descriptors),
                "candidate_count": len(records),
                "census_candidate_count": observed_census_candidates,
                "structural_window_count": observed_structural,
                "blocked_window_count": observed_blocked,
                "candidate_count_scope": (
                    "immutable-training-selection-source-ordinal-shard"
                ),
                "source_inventory_sha256": source_inventory_sha256,
            },
            "requested_candidate_count": len(records),
            "output_counts": self._record_counts(records),
            "records": sorted(records, key=lambda row: int(row["candidate_index"])),
        }

    def run(self) -> dict[str, Any]:
        self.cache_root.mkdir(parents=True, exist_ok=True)
        if self.inventory_only:
            catalog, source_inventory_sha256 = load_source_catalog(client=self.client)
            census, artifacts = stream_full_candidate_census(
                catalog,
                cache_root=self.cache_root / "raw",
                artifact_root=self.output_root,
                raw_local_root=self.raw_local_root,
                workers=self.inventory_workers,
                aws_profile=self.aws_profile,
            )
            return {
                "schema": "task278-inventory-result/2",
                "result": "PASS",
                "pipeline_version": config.PIPELINE_VERSION,
                "producing_commit": self.producing_commit,
                "inventory": {
                    **census,
                    "complete_raw_episode_count": config.EXPECTED_SOURCE_EPISODES,
                    "candidate_count_scope": "complete-source-census",
                    "source_inventory_sha256": source_inventory_sha256,
                },
                "artifacts": artifacts,
            }
        if self.full_plan is not None:
            return self._run_full_shard()
        selected_episode_ids = (
            selection_episode_ids(self.selection_file)
            if self.selection_file is not None
            else None
        )
        selected_source_ordinals = (
            candidate_source_ordinals(self.candidate_indices)
            if self.candidate_indices is not None
            else None
        )
        sources, source_inventory_sha256 = load_sources(
            client=self.client,
            cache_root=self.cache_root / "raw",
            raw_local_root=self.raw_local_root,
            episode_ids=selected_episode_ids,
            source_ordinals=selected_source_ordinals,
        )
        candidates, census = build_candidates(sources)
        inventory = {
            **census,
            "complete_raw_episode_count": config.EXPECTED_SOURCE_EPISODES,
            "candidate_count_scope": (
                "gate-b-selected-source-episodes"
                if selected_episode_ids is not None
                else (
                    "candidate-index-selected-source-episodes"
                    if selected_source_ordinals is not None
                    else "complete-source-census"
                )
            ),
            "source_inventory_sha256": source_inventory_sha256,
        }
        selected = _select_candidates(
            candidates,
            num_samples=self.num_samples,
            candidate_indices=self.candidate_indices,
            selection_file=self.selection_file,
        )
        self.output_root.mkdir(parents=True, exist_ok=True)
        records = self._process_candidates(selected)
        return {
            "schema": "task278-generation-result/1",
            "result": "PASS",
            "pipeline_version": config.PIPELINE_VERSION,
            "producing_commit": self.producing_commit,
            "inventory": inventory,
            "requested_candidate_count": len(selected),
            "output_counts": self._record_counts(records),
            "records": records,
        }


def result_json(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2) + "\n"

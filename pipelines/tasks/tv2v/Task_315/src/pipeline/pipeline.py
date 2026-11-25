"""Task 315 deterministic candidate selection and four-file generation."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.base import (
    TaskSample,
    compute_sample_fingerprint,
    validate_sample,
    write_sample,
)

from .config import (
    DATASET_NAME,
    DATASET_REVISION,
    FPS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    OBJECT_MODEL_COUNT,
    OUTPUT_FRAME_COUNT,
    OUTPUT_FRAME_WINDOWS,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    RGB_STREAM,
    SOURCE_FRAME_COUNT,
    TASK_ID,
    TASK_NAME,
)
from .hot3d import (
    Candidate,
    inspect_clip,
    iter_output_frames,
    load_models,
    load_source_candidates,
    sha256_file,
)
from .render import encode_aligned_pair, stable_identity_colors


@dataclass(frozen=True)
class PlannedCandidate:
    sample_ordinal: int
    candidate: Candidate
    archive_sha256: str | None = None
    archive_size: int | None = None
    object_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class FrozenModel:
    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class EligibilityInventory:
    plans: tuple[PlannedCandidate, ...]
    object_models: dict[int, FrozenModel]


@dataclass(frozen=True)
class RenderPlan:
    source: PlannedCandidate
    window_index: int
    window_name: str
    frame_start: int
    frame_stop: int

    @property
    def sample_ordinal(self) -> int:
        return self.source.sample_ordinal * len(OUTPUT_FRAME_WINDOWS) + self.window_index

    @property
    def candidate(self) -> Candidate:
        return self.source.candidate


def _load_eligibility_inventory(
    path: Path, source_candidates: list[Candidate]
) -> EligibilityInventory:
    document = json.loads(path.read_text(encoding="utf-8"))
    document_keys = {
        "schema_version",
        "dataset_revision",
        "candidate_count",
        "eligible_count",
        "excluded_count",
        "exclusion_reason_counts",
        "models_info",
        "object_models",
        "entries",
        "inventory_digest",
    }
    if not isinstance(document, dict) or set(document) != document_keys:
        raise ValueError("Task 315 source inventory fields are not canonical")
    if document.get("schema_version") != "task315-source-inventory/1":
        raise ValueError("unsupported Task 315 source inventory")
    if document.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("source inventory dataset revision mismatch")
    entries = document.get("entries")
    if not isinstance(entries, list) or len(entries) != len(source_candidates):
        raise ValueError("formal source inventory must contain all frozen train/Aria clips")
    digest_payload = dict(document)
    observed_digest = digest_payload.pop("inventory_digest", None)
    rendered = json.dumps(digest_payload, sort_keys=True, separators=(",", ":"))
    expected_digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    if observed_digest != expected_digest:
        raise ValueError("source inventory digest mismatch")
    models_info = document.get("models_info")
    if (
        not isinstance(models_info, dict)
        or set(models_info) != {"path", "size", "sha256"}
        or models_info["path"] != "object_models_eval/models_info.json"
    ):
        raise ValueError("source inventory models_info identity is invalid")
    _validate_file_identity(models_info, "models_info")
    model_entries = document.get("object_models")
    if not isinstance(model_entries, list) or len(model_entries) != OBJECT_MODEL_COUNT:
        raise ValueError("source inventory object-model count mismatch")
    object_models: dict[int, FrozenModel] = {}
    for expected_bop_id, model in enumerate(model_entries, start=1):
        if (
            not isinstance(model, dict)
            or set(model) != {"bop_id", "path", "size", "sha256"}
            or model.get("bop_id") != expected_bop_id
            or model.get("path")
            != f"object_models_eval/obj_{expected_bop_id:06d}.glb"
        ):
            raise ValueError("source inventory object-model identity is invalid")
        _validate_file_identity(model, f"object model {expected_bop_id}")
        object_models[expected_bop_id] = FrozenModel(
            path=model["path"], sha256=model["sha256"], size=model["size"]
        )
    if [int(entry["clip_id"]) for entry in entries] != [
        candidate.clip_id for candidate in source_candidates
    ]:
        raise ValueError("source inventory order is not canonical")
    eligible: list[PlannedCandidate] = []
    exclusion_reason_counts: dict[str, int] = {}
    entry_keys = {
        "ordinal",
        "clip_id",
        "participant_id",
        "sequence_id",
        "first_timestamp_ns",
        "last_timestamp_ns",
        "archive_path",
        "archive_size",
        "archive_sha256",
        "eligible",
        "exclusion_reason",
        "exclusion_detail",
        "object_instance_ids",
        "selection_metrics",
    }
    for entry, candidate in zip(entries, source_candidates):
        if not isinstance(entry, dict) or set(entry) != entry_keys:
            raise ValueError(f"source inventory fields drift for clip {candidate.clip_id}")
        expected_facts = {
            "ordinal": candidate.ordinal,
            "clip_id": candidate.clip_id,
            "participant_id": candidate.participant_id,
            "sequence_id": candidate.sequence_id,
            "first_timestamp_ns": candidate.first_timestamp_ns,
            "last_timestamp_ns": candidate.last_timestamp_ns,
            "archive_path": candidate.archive_name,
        }
        if any(entry.get(key) != value for key, value in expected_facts.items()):
            raise ValueError(f"source inventory identity drift for clip {candidate.clip_id}")
        digest = entry.get("archive_sha256")
        size = entry.get("archive_size")
        try:
            _validate_file_identity(
                {"sha256": digest, "size": size}, f"archive for clip {candidate.clip_id}"
            )
        except ValueError as error:
            raise ValueError(
                f"source inventory lacks complete archive identity for clip {candidate.clip_id}"
            ) from error
        object_ids = entry.get("object_instance_ids")
        if (
            not isinstance(object_ids, list)
            or any(not isinstance(item, str) or not item for item in object_ids)
            or len(object_ids) != len(set(object_ids))
            or object_ids != sorted(object_ids)
        ):
            raise ValueError(f"invalid object ledger for clip {candidate.clip_id}")
        if not isinstance(entry.get("eligible"), bool):
            raise TypeError(f"invalid eligibility state for clip {candidate.clip_id}")
        if not entry["eligible"]:
            reason = entry.get("exclusion_reason")
            detail = entry.get("exclusion_detail")
            if not isinstance(reason, str) or not reason or not isinstance(detail, str):
                raise ValueError(f"excluded clip lacks reason/detail: {candidate.clip_id}")
            if object_ids:
                raise ValueError(f"excluded clip carries an object ledger: {candidate.clip_id}")
            if entry.get("selection_metrics") is not None:
                raise ValueError(f"excluded clip carries selection metrics: {candidate.clip_id}")
            exclusion_reason_counts[reason] = exclusion_reason_counts.get(reason, 0) + 1
            continue
        if entry.get("exclusion_reason") is not None or entry.get("exclusion_detail") is not None:
            raise ValueError(f"eligible clip carries an exclusion: {candidate.clip_id}")
        if not object_ids:
            raise ValueError(f"eligible clip lacks an object ledger: {candidate.clip_id}")
        _validate_selection_metrics(entry.get("selection_metrics"), candidate.clip_id)
        if entry["selection_metrics"]["object_instance_count"] != len(object_ids):
            raise ValueError(f"selection/object ledger count mismatch: {candidate.clip_id}")
        eligible.append(
            PlannedCandidate(
                sample_ordinal=len(eligible),
                candidate=candidate,
                archive_sha256=digest,
                archive_size=size,
                object_ids=tuple(object_ids),
            )
        )
    if not eligible:
        raise ValueError("source inventory contains no eligible clips")
    expected_counts = {
        "candidate_count": len(source_candidates),
        "eligible_count": len(eligible),
        "excluded_count": len(source_candidates) - len(eligible),
        "exclusion_reason_counts": dict(sorted(exclusion_reason_counts.items())),
    }
    if any(document.get(key) != value for key, value in expected_counts.items()):
        raise ValueError("source inventory census counts mismatch")
    return EligibilityInventory(tuple(eligible), object_models)


def _validate_file_identity(item: dict[str, Any], label: str) -> None:
    digest = item.get("sha256")
    size = item.get("size")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        or not isinstance(size, int)
        or isinstance(size, bool)
        or size <= 0
    ):
        raise ValueError(f"invalid frozen file identity: {label}")


def _validate_selection_metrics(value: Any, clip_id: int) -> None:
    expected_keys = {
        "object_instance_count",
        "min_modal_area_pixels",
        "mean_modal_to_amodal_ratio",
        "min_modal_to_amodal_ratio",
        "max_occlusion_fraction",
        "reappearing_identity_count",
        "max_internal_modal_gap_frames",
        "boundary_observation_count",
        "max_object_translation_m",
        "max_object_rotation_degrees",
    }
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ValueError(f"selection metrics drift for clip {clip_id}")
    integer_fields = {
        "object_instance_count",
        "min_modal_area_pixels",
        "reappearing_identity_count",
        "max_internal_modal_gap_frames",
        "boundary_observation_count",
    }
    if any(
        not isinstance(value[field], int)
        or isinstance(value[field], bool)
        or value[field] < 0
        for field in integer_fields
    ):
        raise ValueError(f"invalid selection metrics for clip {clip_id}")
    ratio_fields = {
        "mean_modal_to_amodal_ratio",
        "min_modal_to_amodal_ratio",
        "max_occlusion_fraction",
    }
    if any(
        isinstance(value[field], bool)
        or not isinstance(value[field], (int, float))
        or not 0.0 <= value[field] <= 1.0
        for field in ratio_fields
    ):
        raise ValueError(f"invalid selection metrics for clip {clip_id}")
    for field in ("max_object_translation_m", "max_object_rotation_degrees"):
        if (
            isinstance(value[field], bool)
            or not isinstance(value[field], (int, float))
            or not 0.0 <= value[field] < float("inf")
        ):
            raise ValueError(f"invalid selection metrics for clip {clip_id}")
    if (
        value["object_instance_count"] <= 0
        or value["min_modal_area_pixels"] > IMAGE_WIDTH * IMAGE_HEIGHT
        or value["min_modal_to_amodal_ratio"]
        > value["mean_modal_to_amodal_ratio"]
        or abs(
            value["max_occlusion_fraction"]
            - (1.0 - value["min_modal_to_amodal_ratio"])
        )
        > 1e-12
        or value["reappearing_identity_count"] > value["object_instance_count"]
        or value["max_internal_modal_gap_frames"] >= SOURCE_FRAME_COUNT
        or value["boundary_observation_count"]
        > SOURCE_FRAME_COUNT * value["object_instance_count"]
        or value["max_object_rotation_degrees"] > 180.0 + 1e-9
        or (
            value["reappearing_identity_count"] == 0
            and value["max_internal_modal_gap_frames"] != 0
        )
    ):
        raise ValueError(f"inconsistent selection metrics for clip {clip_id}")


class Task315Pipeline:
    def __init__(
        self,
        source_root: str | Path,
        output_root: str | Path,
        pipeline_commit: str,
        *,
        inventory: str | Path | None = None,
    ):
        self.source_root = Path(source_root)
        self.output_root = Path(output_root)
        self.pipeline_commit = pipeline_commit
        self.source_candidates = load_source_candidates(self.source_root)
        self.inventory = Path(inventory) if inventory is not None else None
        self.expected_models: dict[int, FrozenModel] = {}

    def _plans(
        self, num_samples: int | None, clip_ids: list[int] | None
    ) -> list[RenderPlan]:
        if num_samples is not None and clip_ids:
            raise ValueError("--num-samples and --clip-ids are mutually exclusive")
        if num_samples is not None and num_samples <= 0:
            raise ValueError("--num-samples must be positive")
        if clip_ids and len(clip_ids) != len(set(clip_ids)):
            raise ValueError("--clip-ids must be unique")
        if self.inventory is not None:
            inventory = _load_eligibility_inventory(
                self.inventory, self.source_candidates
            )
            plans = list(inventory.plans)
            self.expected_models = inventory.object_models
        else:
            if not clip_ids:
                raise ValueError(
                    "formal first-N/full generation requires a complete --inventory; "
                    "explicit --clip-ids is allowed only for bounded source inspection"
                )
            plans = [
                PlannedCandidate(sample_ordinal=item.ordinal, candidate=item)
                for item in self.source_candidates
            ]
        if clip_ids:
            wanted = set(clip_ids)
            selected = [plan for plan in plans if plan.candidate.clip_id in wanted]
            found = {plan.candidate.clip_id for plan in selected}
            missing = sorted(wanted - found)
            if missing:
                raise ValueError(f"unknown or ineligible clip IDs: {missing}")
            plans = selected
        if num_samples is not None:
            plans = plans[:num_samples]
        return [
            RenderPlan(source, window_index, window_name, frame_start, frame_stop)
            for source in plans
            for window_index, (window_name, frame_start, frame_stop) in enumerate(
                OUTPUT_FRAME_WINDOWS
            )
        ]

    @staticmethod
    def _sample_id(ordinal: int) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"

    def _expected_source(self, candidate: Candidate) -> dict[str, str]:
        return {
            "dataset": DATASET_NAME,
            "split": "train/Aria",
            "sample_id": f"clip-{candidate.clip_id:06d}",
            "uri": f"{RAW_PREFIX}{candidate.archive_name}",
        }

    def _existing_matches(self, destination: Path, plan: RenderPlan) -> None:
        metadata = validate_sample(destination, expected_commit=self.pipeline_commit)
        if metadata["source"] != self._expected_source(plan.candidate):
            raise RuntimeError(f"existing sample source collision: {destination.name}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise RuntimeError(f"existing sample Prompt collision: {destination.name}")
        if plan.source.archive_sha256 is not None and plan.source.object_ids is not None:
            candidate = plan.candidate
            model_ids = sorted(
                {
                    int(identity.split(":", 1)[0])
                    for identity in plan.source.object_ids
                }
            )
            expected_optional = {
                "dataset_revision": DATASET_REVISION,
                "archive_sha256": plan.source.archive_sha256,
                "archive_size": plan.source.archive_size,
                "clip_id": candidate.clip_id,
                "participant_id": candidate.participant_id,
                "source_sequence_id": candidate.sequence_id,
                "stream_id": RGB_STREAM,
                "first_timestamp_ns": candidate.first_timestamp_ns,
                "last_timestamp_ns": candidate.last_timestamp_ns,
                "output_window": plan.window_name,
                "output_frame_start": plan.frame_start,
                "output_frame_stop_exclusive": plan.frame_stop,
                "output_first_timestamp_ns": candidate.rgb_timestamps_ns[
                    plan.frame_start
                ],
                "output_last_timestamp_ns": candidate.rgb_timestamps_ns[
                    plan.frame_stop - 1
                ],
                "object_instance_ids": list(plan.source.object_ids),
                "object_model_sha256": {
                    str(bop_id): self.expected_models[bop_id].sha256
                    for bop_id in model_ids
                },
            }
            if metadata["optional"] != expected_optional:
                raise RuntimeError(f"existing sample provenance collision: {destination.name}")

    def generate_one(self, plan: RenderPlan) -> Path:
        candidate = plan.candidate
        archive_path = self.source_root / candidate.archive_name
        if not archive_path.is_file():
            raise FileNotFoundError(f"missing frozen source archive: {archive_path}")
        archive_size = archive_path.stat().st_size
        archive_sha256 = sha256_file(archive_path)
        if (
            plan.source.archive_size is not None
            and archive_size != plan.source.archive_size
        ):
            raise ValueError(f"archive size drift: {candidate.archive_name}")
        if (
            plan.source.archive_sha256 is not None
            and archive_sha256 != plan.source.archive_sha256
        ):
            raise ValueError(f"archive SHA-256 drift: {candidate.archive_name}")
        facts = inspect_clip(archive_path, candidate)
        if (
            plan.source.object_ids is not None
            and facts.object_ids != plan.source.object_ids
        ):
            raise ValueError(f"object ledger drift: {candidate.archive_name}")
        model_root = self.source_root / "object_models_eval"
        meshes = load_models(model_root, facts.object_bop_ids)
        for bop_id, mesh in meshes.items():
            expected_model = self.expected_models.get(bop_id)
            if self.inventory is not None and expected_model is None:
                raise ValueError(f"object model absent from source inventory: {bop_id}")
            if expected_model is not None:
                model_path = self.source_root / expected_model.path
                if (
                    model_path.stat().st_size != expected_model.size
                    or mesh.sha256 != expected_model.sha256
                ):
                    raise ValueError(f"object model identity drift: {bop_id}")
        colors = stable_identity_colors(facts.object_ids)
        sample_id = self._sample_id(plan.sample_ordinal)
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_name:
            temporary = Path(temporary_name)
            input_video = temporary / "input_video.mp4"
            target_video = temporary / "target_video.mp4"
            frame_count = encode_aligned_pair(
                iter_output_frames(archive_path, plan.frame_start, plan.frame_stop),
                input_video,
                target_video,
                meshes,
                colors,
            )
            if frame_count != OUTPUT_FRAME_COUNT:
                raise RuntimeError(
                    f"rendered {frame_count} frames instead of {OUTPUT_FRAME_COUNT}"
                )
            optional: dict[str, Any] = {
                "dataset_revision": DATASET_REVISION,
                "archive_sha256": archive_sha256,
                "archive_size": archive_size,
                "clip_id": candidate.clip_id,
                "participant_id": facts.participant_id,
                "source_sequence_id": facts.sequence_id,
                "stream_id": RGB_STREAM,
                "first_timestamp_ns": facts.first_timestamp_ns,
                "last_timestamp_ns": facts.last_timestamp_ns,
                "output_window": plan.window_name,
                "output_frame_start": plan.frame_start,
                "output_frame_stop_exclusive": plan.frame_stop,
                "output_first_timestamp_ns": candidate.rgb_timestamps_ns[
                    plan.frame_start
                ],
                "output_last_timestamp_ns": candidate.rgb_timestamps_ns[
                    plan.frame_stop - 1
                ],
                "object_instance_ids": list(facts.object_ids),
                "object_model_sha256": {
                    str(bop_id): meshes[bop_id].sha256 for bop_id in facts.object_bop_ids
                },
            }
            media = {
                "width": IMAGE_WIDTH,
                "height": IMAGE_HEIGHT,
                "fps": FPS,
                "num_frames": OUTPUT_FRAME_COUNT,
            }
            metadata: dict[str, Any] = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": self._expected_source(candidate),
                "media": {
                    "input": {"file": "input_video.mp4", **media},
                    "target": {"file": "target_video.mp4", **media},
                },
                "pipeline": {
                    "name": PIPELINE_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": self.pipeline_commit,
                },
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
            destination, skipped = write_sample(
                TaskSample(sample_id, input_video, target_video, PROMPT, metadata),
                self.output_root,
            )
            if skipped:
                raise RuntimeError(f"unexpected concurrent sample creation: {sample_id}")
            return destination

    def run(
        self,
        *,
        num_samples: int | None = None,
        clip_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        plans = self._plans(num_samples, clip_ids)
        counts = {"selected": len(plans), "processed": 0, "skipped": 0, "failed": 0}
        outputs: list[str] = []
        for plan in plans:
            destination = self.output_root / self._sample_id(plan.sample_ordinal)
            if destination.exists():
                self._existing_matches(destination, plan)
                counts["skipped"] += 1
                outputs.append(destination.name)
                continue
            try:
                generated = self.generate_one(plan)
            except Exception:
                counts["failed"] += 1
                raise
            counts["processed"] += 1
            outputs.append(generated.name)
        return {**counts, "samples": outputs}

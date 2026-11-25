"""Deterministic Task 157 four-file generation."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from typing import Any

from core.artifacts import (
    TaskSample,
    canonical_fingerprint,
    publish_sample_s3,
    validate_sample,
    video_metadata,
    write_sample,
)

from .config import (
    CONTACT_LABEL_PROVENANCE,
    DERIVATION_RULE_VERSION,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEXT,
    TASK_ID,
    TASK_NAME,
)
from .contact import (
    IntervalAssessment,
    assess_intervals,
    load_dense_interpolation,
    load_json,
)
from .render import (
    encode,
    extract_window,
    nominal_fps,
    render_frames,
    verify_encoded_pair,
)
from .source import (
    Candidate,
    SHA256,
    SourceRecord,
    cache_paths,
    canonical_file_sha256,
    load_candidate_manifest,
    load_source_inventory,
    obtain_asset,
    sha256_file,
)


def _state_json(state: Any) -> dict[str, Any]:
    return asdict(state)


class Task157Pipeline:
    def __init__(
        self,
        source_inventory: Path,
        candidate_manifest: Path,
        raw_cache: Path,
        output: Path,
        *,
        commit: str,
        download_raw: bool = False,
        aws_profile: str | None = None,
        s3_output_prefix: str | None = None,
        require_versioned_sources: bool = False,
    ):
        self.source_inventory_path = source_inventory
        self.candidate_manifest_path = candidate_manifest
        self.records = load_source_inventory(source_inventory)
        if require_versioned_sources:
            unversioned = [
                f"{record.video_id}.{name}"
                for record in self.records
                for name, asset in (
                    ("video", record.video),
                    ("sparse_annotations", record.sparse_annotations),
                    ("dense_annotations", record.dense_annotations),
                    ("sparse_rgb", record.sparse_rgb),
                )
                if asset.version_id is None
            ]
            if unversioned:
                raise ValueError(
                    f"formal source inventory is not versioned: {unversioned[:5]}"
                )
        self.candidates = load_candidate_manifest(candidate_manifest)
        manifest = json.loads(candidate_manifest.read_text(encoding="utf-8"))
        source_digest = canonical_file_sha256(source_inventory)
        if manifest.get("source_inventory_sha256") != source_digest:
            raise ValueError("candidate manifest/source inventory digest mismatch")
        if manifest.get("derivation_rule_version") != DERIVATION_RULE_VERSION:
            raise ValueError("candidate manifest derivation rule mismatch")
        known = {(item.split, item.video_id) for item in self.records}
        if any((item.split, item.video_id) not in known for item in self.candidates):
            raise ValueError("candidate manifest references an unknown source record")
        self.source_inventory_sha256 = source_digest
        self.candidate_manifest_sha256 = canonical_file_sha256(candidate_manifest)
        self.raw_cache = raw_cache
        self.output = output
        self.commit = commit
        self.download_raw = download_raw
        self.aws_profile = aws_profile
        self.s3_output_prefix = s3_output_prefix

    def _assets(self, record: SourceRecord) -> dict[str, Path]:
        paths = cache_paths(self.raw_cache, record)
        for name, asset in (
            ("video", record.video),
            ("sparse_annotations", record.sparse_annotations),
            ("dense_annotations", record.dense_annotations),
            ("sparse_rgb", record.sparse_rgb),
        ):
            obtain_asset(
                asset,
                paths[name],
                download_raw=self.download_raw,
                profile=self.aws_profile,
            )
        return paths

    @staticmethod
    def _assessment(
        candidate: Candidate, sparse: dict[str, Any], dense: dict[str, Any]
    ) -> IntervalAssessment:
        matches = [
            item
            for item in assess_intervals(sparse, dense)
            if item.interpolation_id == candidate.interpolation_id
        ]
        if len(matches) != 1:
            raise ValueError(f"expected one assessed interval: {candidate.candidate_id}")
        interval = matches[0]
        expected = (
            interval.video_id,
            interval.subsequence,
            interval.start_frame,
            interval.end_frame,
            interval.frame_count,
            interval.left_state.kind,
            interval.right_state.kind,
            (
                interval.left_state.contact.name
                if interval.left_state.contact is not None
                else None
            ),
            (
                interval.right_state.contact.name
                if interval.right_state.contact is not None
                else None
            ),
            bool(
                interval.left_state.on_hand_gloves
                or interval.right_state.on_hand_gloves
            ),
            min(interval.frame_entity_components.values()),
            max(interval.frame_entity_components.values()),
        )
        observed = (
            candidate.video_id,
            candidate.subsequence_id,
            candidate.start_frame,
            candidate.end_frame,
            candidate.frame_count,
            candidate.left_state_kind,
            candidate.right_state_kind,
            candidate.left_contact_name,
            candidate.right_contact_name,
            candidate.has_on_hand_glove,
            candidate.min_object_component_count,
            candidate.max_object_component_count,
        )
        if expected != observed or not interval.eligible:
            raise ValueError(f"candidate no longer matches eligible interval: {candidate.candidate_id}")
        return interval

    def validate_task_sample(self, directory: Path) -> None:
        validate_sample(directory, self.commit)
        if (directory / "prompt.txt").read_bytes() != PROMPT_TEXT.encode("utf-8"):
            raise ValueError("sample Prompt bytes do not match frozen Task 157 Prompt")
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        optional = metadata["optional"]
        required = {
            "contact_label_provenance": CONTACT_LABEL_PROVENANCE,
        }
        for key, expected in required.items():
            if optional.get(key) != expected:
                raise ValueError(f"metadata.optional.{key} mismatch")
        for key in (
            "source_video_sha256",
            "sparse_annotation_sha256",
            "dense_annotation_sha256",
            "sparse_rgb_sha256",
        ):
            if not isinstance(optional.get(key), str) or not SHA256.fullmatch(
                optional[key]
            ):
                raise ValueError(f"metadata.optional.{key} is not SHA-256")
        if metadata["media"]["input"] != {
            "file": "input_video.mp4",
            **video_metadata(directory / "input_video.mp4"),
        }:
            raise ValueError("input media metadata mismatch")
        if metadata["media"]["target"] != {
            "file": "target_video.mp4",
            **video_metadata(directory / "target_video.mp4"),
        }:
            raise ValueError("target media metadata mismatch")
        if metadata["media"]["input"] != {
            **metadata["media"]["target"],
            "file": "input_video.mp4",
        }:
            raise ValueError("Task 157 input and target must be frame-aligned")

    def generate_one(self, candidate: Candidate, record: SourceRecord) -> tuple[Path, bool]:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.sample_id_suffix}"
        destination = self.output / sample_id
        if destination.exists():
            self.validate_task_sample(destination)
            return destination, True
        assets = self._assets(record)
        sparse = load_json(assets["sparse_annotations"])
        dense = load_dense_interpolation(
            assets["dense_annotations"], candidate.interpolation_id
        )
        interval = self._assessment(candidate, sparse, dense)
        fps = nominal_fps(candidate.video_id)
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_name:
            temporary = Path(temporary_name)
            rgb_directory = temporary / "rgb"
            target_directory = temporary / "target"
            rgb_frames = extract_window(
                assets["video"],
                assets["sparse_rgb"],
                candidate.video_id,
                candidate.start_frame,
                candidate.end_frame,
                rgb_directory,
            )
            target_frames, union_masks, pixel_counts = render_frames(
                rgb_frames,
                dense,
                candidate.interpolation_id,
                candidate.start_frame,
                interval.left_state,
                interval.right_state,
                target_directory,
            )
            input_video = temporary / "input_video.mp4"
            target_video = temporary / "target_video.mp4"
            encode(rgb_frames, input_video, fps)
            encode(target_frames, target_video, fps)
            media_input = video_metadata(input_video)
            media_target = video_metadata(target_video)
            if media_input != media_target or media_input != {
                "width": FRAME_WIDTH,
                "height": FRAME_HEIGHT,
                "fps": float(fps),
                "num_frames": candidate.frame_count,
            }:
                raise ValueError("encoded input/target media do not match the frozen interval")
            pixel_audit = verify_encoded_pair(input_video, target_video, union_masks)
            active_entities = sorted(
                {
                    state.contact.name
                    for state in (interval.left_state, interval.right_state)
                    if state.kind == "contact" and state.contact is not None
                }
            )
            optional = {
                "contact_label_provenance": CONTACT_LABEL_PROVENANCE,
                "subsequence_id": candidate.subsequence_id,
                "interpolation_id": candidate.interpolation_id,
                "sparse_anchor_start_frame": candidate.start_frame,
                "sparse_anchor_end_frame": candidate.end_frame,
                "frame_count": candidate.frame_count,
                "left_hand_state": _state_json(interval.left_state),
                "right_hand_state": _state_json(interval.right_state),
                "active_semantic_entities": active_entities,
                "object_mask_pixel_count": pixel_counts["object"],
                "left_hand_mask_pixel_count": pixel_counts["left_hand"],
                "right_hand_mask_pixel_count": pixel_counts["right_hand"],
                **pixel_audit,
                "source_video_sha256": sha256_file(assets["video"]),
                "sparse_annotation_sha256": sha256_file(
                    assets["sparse_annotations"]
                ),
                "dense_annotation_sha256": sha256_file(
                    assets["dense_annotations"]
                ),
                "sparse_rgb_sha256": sha256_file(assets["sparse_rgb"]),
            }
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": {
                    "dataset": "EPIC-KITCHENS VISOR",
                    "split": candidate.split,
                    "sample_id": candidate.candidate_id,
                    "uri": (
                        f"{record.video.uri}#visor-frames="
                        f"{candidate.start_frame}-{candidate.end_frame}"
                    ),
                },
                "media": {
                    "input": {"file": "input_video.mp4", **media_input},
                    "target": {"file": "target_video.mp4", **media_target},
                },
                "pipeline": {
                    "name": PIPELINE_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": self.commit,
                },
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = canonical_fingerprint(metadata)
            destination, skipped = write_sample(
                TaskSample(sample_id, input_video, target_video, PROMPT_TEXT, metadata),
                self.output,
            )
        self.validate_task_sample(destination)
        return destination, skipped

    def run(
        self,
        num_samples: int | None = None,
        candidate_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        candidates = self.candidates
        if num_samples is not None and candidate_ids:
            raise ValueError("--num-samples and --candidate-ids are mutually exclusive")
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("--num-samples must be positive")
            candidates = candidates[:num_samples]
        elif candidate_ids:
            if len(candidate_ids) != len(set(candidate_ids)):
                raise ValueError("duplicate --candidate-ids")
            by_id = {item.candidate_id: item for item in candidates}
            missing = sorted(set(candidate_ids) - set(by_id))
            if missing:
                raise ValueError(f"unknown candidate IDs: {missing}")
            candidates = [by_id[item] for item in candidate_ids]
        records = {(item.split, item.video_id): item for item in self.records}
        counts: dict[str, Any] = {
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "published_objects": 0,
            "remote_skipped_objects": 0,
            "samples": [],
        }
        for candidate in candidates:
            try:
                destination, skipped = self.generate_one(
                    candidate, records[(candidate.split, candidate.video_id)]
                )
                counts["skipped" if skipped else "processed"] += 1
                remote = []
                if self.s3_output_prefix:
                    remote = publish_sample_s3(
                        destination,
                        self.s3_output_prefix,
                        profile=self.aws_profile,
                    )
                    counts["published_objects"] += sum(not item["skipped"] for item in remote)
                    counts["remote_skipped_objects"] += sum(item["skipped"] for item in remote)
                counts["samples"].append(
                    {
                        "sample_id": destination.name,
                        "candidate_id": candidate.candidate_id,
                        "skipped": skipped,
                        "remote": remote,
                    }
                )
            except Exception:
                counts["failed"] += 1
                raise
        return counts

"""Deterministic Task 300 five-part RV2V generation."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from core.artifacts import (
    TaskSample,
    canonical_fingerprint,
    publish_sample_s3,
    validate_sample,
    write_sample,
)

from .candidates import (
    Candidate,
    SourceRecord,
    _assess_group,
    cache_paths,
    load_anchor_subsequences,
    load_candidate_manifest,
    load_dense_interpolation,
    load_source_inventory,
    obtain_asset,
    sha256_file,
)
from .config import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MODALITY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    REFERENCE_PATH,
    REFERENCE_SCHEMA,
    TASK_ID,
    TASK_NAME,
    build_prompt,
    nominal_fps,
    ordered_entity_names,
)
from .media import (
    encode,
    extract_window,
    render_target_frames,
    verify_encoded_pair,
    video_metadata,
)
from .render import build_entity_palette, class_color


class Task300Pipeline:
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
    ):
        self.source_inventory_path = source_inventory
        self.candidate_manifest_path = candidate_manifest
        self.records = load_source_inventory(source_inventory)
        self.candidates = load_candidate_manifest(candidate_manifest)
        known = {(record.split, record.video_id) for record in self.records}
        if any((item.split, item.video_id) not in known for item in self.candidates):
            raise ValueError("candidate manifest references an unknown source record")
        self.source_inventory_sha256 = sha256_file(source_inventory)
        self.candidate_manifest_sha256 = sha256_file(candidate_manifest)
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
    def _validate_candidate(
        candidate: Candidate,
        dense_frames: list[dict[str, Any]],
        sparse_annotations: Path,
    ) -> None:
        anchor_subsequences = load_anchor_subsequences(
            sparse_annotations, candidate.video_id
        )
        observed, reasons = _assess_group(
            dense_frames,
            candidate.split,
            candidate.video_id,
            anchor_subsequences,
        )
        expected = asdict(candidate)
        expected.pop("index")
        if reasons or observed != expected:
            raise ValueError(
                f"candidate no longer matches dense source: {candidate.candidate_id}"
            )

    def validate_task_sample(self, directory: Path) -> None:
        validate_sample(directory, self.commit)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if metadata["task"] != {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": MODALITY,
        }:
            raise ValueError("sample task identity mismatch")
        if metadata["media"]["input"] != {
            **metadata["media"]["target"],
            "file": "input_video.mp4",
        }:
            raise ValueError("Task 300 Input and Target must be frame-aligned")
        optional = metadata["optional"]
        entity_names = optional.get("rendered_entity_names")
        if (
            not isinstance(entity_names, list)
            or entity_names != ordered_entity_names(entity_names)
        ):
            raise ValueError("rendered entity names are missing or not in frozen order")
        prompt_text = build_prompt()
        if (directory / "prompt.txt").read_bytes() != prompt_text.encode("utf-8"):
            raise ValueError("sample Prompt does not match the RV2V task contract")
        asset = metadata["reference"]["assets"]
        if len(asset) != 1 or asset[0]["path"] != REFERENCE_PATH:
            raise ValueError("sample must declare exactly the entity-palette Reference")
        if asset[0]["mime_type"] != "application/json" or asset[0]["properties"]:
            raise ValueError("entity-palette Reference declaration is invalid")
        palette = json.loads((directory / REFERENCE_PATH).read_text(encoding="utf-8"))
        if palette.get("schema_version") != REFERENCE_SCHEMA:
            raise ValueError("entity-palette Reference schema mismatch")
        objects = palette.get("objects")
        if not isinstance(objects, list) or not objects:
            raise ValueError("entity-palette Reference has no objects")
        if len({item.get("object_id") for item in objects}) != len(objects):
            raise ValueError("entity-palette Reference repeats an object ID")
        for item in objects:
            if item.get("rgb") != list(class_color(item.get("object_id"))):
                raise ValueError("entity-palette Reference RGB is not renderer-exact")
        if ordered_entity_names(item.get("label") for item in objects) != entity_names:
            raise ValueError("entity-palette labels disagree with Metadata")
        if optional.get("rendered_object_count") != len(objects):
            raise ValueError("entity-palette object count disagrees with Metadata")
        if optional.get("entity_palette_sha256") != asset[0]["sha256"]:
            raise ValueError("entity-palette digest disagrees with Metadata")
        if optional.get("source_inventory_sha256") != self.source_inventory_sha256:
            raise ValueError("sample source inventory identity mismatch")
        if optional.get("candidate_manifest_sha256") != self.candidate_manifest_sha256:
            raise ValueError("sample candidate manifest identity mismatch")

    def generate_one(
        self, candidate: Candidate, record: SourceRecord
    ) -> tuple[Path, bool]:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
        destination = self.output / sample_id
        if destination.exists():
            self.validate_task_sample(destination)
            return destination, True
        assets = self._assets(record)
        dense_frames = load_dense_interpolation(
            assets["dense_annotations"], candidate.interpolation_id
        )
        self._validate_candidate(
            candidate, dense_frames, assets["sparse_annotations"]
        )
        entity_names = ordered_entity_names(
            annotation["name"]
            for frame in dense_frames
            for annotation in frame["annotations"]
        )
        palette = build_entity_palette(
            annotation
            for frame in dense_frames
            for annotation in frame["annotations"]
        )
        prompt_text = build_prompt()
        fps = nominal_fps(candidate.video_id)

        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_name:
            temporary = Path(temporary_name)
            rgb_frames = extract_window(
                assets["video"],
                assets["sparse_rgb"],
                candidate.video_id,
                candidate.start_frame,
                candidate.end_frame,
                temporary / "rgb",
            )
            target_frames, supports, render_counts = render_target_frames(
                rgb_frames,
                dense_frames,
                candidate.video_id,
                candidate.start_frame,
                temporary / "target",
            )
            input_video = temporary / "input_video.mp4"
            target_video = temporary / "target_video.mp4"
            reference_root = temporary / "reference"
            reference_root.mkdir()
            palette_path = temporary / REFERENCE_PATH
            palette_path.write_text(
                json.dumps(palette, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            encode(rgb_frames, input_video, fps)
            encode(target_frames, target_video, fps)
            input_media = video_metadata(input_video)
            target_media = video_metadata(target_video)
            expected_media = {
                "width": FRAME_WIDTH,
                "height": FRAME_HEIGHT,
                "fps": float(fps),
                "num_frames": candidate.frame_count,
            }
            if input_media != expected_media or target_media != expected_media:
                raise ValueError("encoded media does not match the frozen interval")
            encoded_audit = verify_encoded_pair(input_video, target_video, supports)
            optional = {
                "source_inventory_sha256": self.source_inventory_sha256,
                "candidate_manifest_sha256": self.candidate_manifest_sha256,
                "interpolation_id": candidate.interpolation_id,
                "start_frame": candidate.start_frame,
                "end_frame": candidate.end_frame,
                "frame_count": candidate.frame_count,
                "min_entities_per_frame": candidate.min_entities_per_frame,
                "max_entities_per_frame": candidate.max_entities_per_frame,
                "unique_class_count": candidate.unique_class_count,
                "max_components_per_annotation": candidate.max_components_per_annotation,
                "max_label_characters": candidate.max_label_characters,
                "has_duplicate_name_frame": candidate.has_duplicate_name_frame,
                "has_hand_or_glove": candidate.has_hand_or_glove,
                "has_generated_frame": candidate.has_generated_frame,
                "has_filtered_ground_truth_frame": candidate.has_filtered_ground_truth_frame,
                "crosses_subsequence_boundary": candidate.crosses_subsequence_boundary,
                "has_degenerate_segment": candidate.has_degenerate_segment,
                "has_out_of_bounds_vertex": candidate.has_out_of_bounds_vertex,
                "rendered_entity_names": entity_names,
                "rendered_object_count": len(palette["objects"]),
                "entity_palette_schema": REFERENCE_SCHEMA,
                "entity_palette_sha256": sha256_file(palette_path),
                **render_counts,
                **encoded_audit,
                "source_video_version_id": record.video.version_id,
                "dense_annotation_version_id": record.dense_annotations.version_id,
                "sparse_annotation_version_id": record.sparse_annotations.version_id,
                "sparse_rgb_version_id": record.sparse_rgb.version_id,
                "source_video_sha256": sha256_file(assets["video"]),
                "dense_annotation_sha256": sha256_file(assets["dense_annotations"]),
                "sparse_annotation_sha256": sha256_file(assets["sparse_annotations"]),
                "sparse_rgb_sha256": sha256_file(assets["sparse_rgb"]),
            }
            metadata = {
                "schema_version": "1.0",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": MODALITY},
                "source": {
                    "dataset": "EPIC-KITCHENS VISOR",
                    "split": candidate.split,
                    "sample_id": candidate.candidate_id,
                    "uri": (
                        f"{record.video.uri}#visor-interpolation="
                        f"{candidate.interpolation_id}"
                    ),
                },
                "media": {
                    "input": {"file": "input_video.mp4", **input_media},
                    "target": {"file": "target_video.mp4", **target_media},
                },
                "reference": {
                    "directory": "reference",
                    "assets": [
                        {
                            "path": REFERENCE_PATH,
                            "mime_type": "application/json",
                            "bytes": palette_path.stat().st_size,
                            "sha256": sha256_file(palette_path),
                            "properties": {},
                        }
                    ],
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
                TaskSample(
                    sample_id,
                    input_video,
                    target_video,
                    prompt_text,
                    reference_root,
                    metadata,
                ),
                self.output,
            )
        self.validate_task_sample(destination)
        return destination, skipped

    def run(
        self,
        *,
        num_samples: int | None = None,
        candidate_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        if num_samples is not None and candidate_indices:
            raise ValueError("--num-samples and --candidate-indices are mutually exclusive")
        candidates = self.candidates
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("num_samples must be positive")
            candidates = candidates[:num_samples]
        elif candidate_indices:
            if len(candidate_indices) != len(set(candidate_indices)):
                raise ValueError("duplicate candidate indices")
            by_index = {item.index: item for item in candidates}
            missing = sorted(set(candidate_indices) - set(by_index))
            if missing:
                raise ValueError(f"unknown candidate indices: {missing}")
            candidates = [by_index[index] for index in candidate_indices]

        records = {(record.split, record.video_id): record for record in self.records}
        result: dict[str, Any] = {
            "processed": 0,
            "skipped": 0,
            "published_objects": 0,
            "remote_skipped_objects": 0,
            "samples": [],
        }
        for candidate in candidates:
            destination, skipped = self.generate_one(
                candidate, records[(candidate.split, candidate.video_id)]
            )
            result["skipped" if skipped else "processed"] += 1
            remote = []
            if self.s3_output_prefix:
                remote = publish_sample_s3(
                    destination,
                    self.s3_output_prefix,
                    profile=self.aws_profile,
                    tagging="Owner=task-owner&Task=Task_300&Role=validation-payload",
                )
                result["published_objects"] += sum(not item["skipped"] for item in remote)
                result["remote_skipped_objects"] += sum(item["skipped"] for item in remote)
            result["samples"].append(
                {
                    "sample_id": destination.name,
                    "candidate_id": candidate.candidate_id,
                    "skipped": skipped,
                    "remote": remote,
                }
            )
        return result

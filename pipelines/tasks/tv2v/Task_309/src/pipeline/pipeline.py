"""Task 309 deterministic generation, packaging, resume, and complete media QA."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import numpy as np

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import (
    EXPECTED_SAMPLE_FILES,
    HUMAN_OBJECT_CATEGORIES,
    MAX_OUTSIDE_OVERLAY_RGB_ERROR,
    MAX_CONCURRENT_RELATIONS,
    MAX_RENDER_RGB_ERROR,
    OVERLAY_MASK_GUARD_PIXELS,
    OVERLAY_SPEC_VERSION,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    SPATIAL_PREDICATES,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    TEXT_SCALE_MULTIPLIER,
    VIDEO_CODEC,
    VIDEO_COLOR_RANGE,
    VIDEO_COLOR_SPACE,
    VIDEO_CRF,
    VIDEO_PIXEL_FORMAT,
    PipelineConfig,
)
from .render import (
    FrameRenderer,
    LosslessVideoWriter,
    RGBFrameDecoder,
    color_for_tid,
    fps_fraction,
    paired_decoded_frames,
    probe_encoding,
)
from .source import Annotation, Candidate, Relation, VidORSource


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _hash_file(path: Path) -> dict[str, Any]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha256.update(block)
            md5.update(block)
            size += len(block)
    return {"bytes": size, "sha256": sha256.hexdigest(), "md5": md5.hexdigest()}


def _write_new(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


class TraceAccumulator:
    def __init__(self, annotation: Annotation):
        self.annotation = annotation
        self.digest = hashlib.sha256()
        self.frames = 0
        self.box_draws = 0
        self.relation_draws = 0
        self.guarded_mask_pixels = 0
        self.changed_pixels = 0
        self.relation_counts: Counter[tuple[int, int, str, int, int]] = Counter()
        self.relation_first: dict[tuple[int, int, str, int, int], int] = {}
        self.relation_last: dict[tuple[int, int, str, int, int], int] = {}

    def update(
        self,
        *,
        fid: int,
        rendered_tids: tuple[int, ...],
        active_relations: tuple[tuple[int, int, str, int, int], ...],
        guarded_mask: np.ndarray,
        changed_pixels: int,
    ) -> None:
        if fid != self.frames:
            raise ValueError("Render trace frames are not sequential")
        item = {
            "fid": fid,
            "rendered_tids": list(rendered_tids),
            "active_relations": [list(key) for key in active_relations],
        }
        self.digest.update(_canonical_bytes(item) + b"\n")
        self.frames += 1
        self.box_draws += len(rendered_tids)
        self.relation_draws += len(active_relations)
        self.guarded_mask_pixels += int(np.count_nonzero(guarded_mask))
        self.changed_pixels += changed_pixels
        for key in active_relations:
            self.relation_counts[key] += 1
            self.relation_first.setdefault(key, fid)
            self.relation_last[key] = fid

    def finish(self) -> dict[str, Any]:
        if self.frames != self.annotation.frame_count:
            raise ValueError("Render trace does not cover every source frame")
        expected_box_draws = sum(len(frame) for frame in self.annotation.trajectories)
        if self.box_draws != expected_box_draws:
            raise ValueError("Rendered box count differs from VidOR trajectories")
        expected_relation_draws = sum(
            relation.end_fid - relation.begin_fid
            for relation in self.annotation.relations
        )
        if self.relation_draws != expected_relation_draws:
            raise ValueError("Rendered relation-frame count differs from VidOR GT")
        expected_keys = {relation.key for relation in self.annotation.relations}
        if set(self.relation_counts) != expected_keys:
            raise ValueError("Rendered relation identities differ from VidOR GT")
        for relation in self.annotation.relations:
            duration = relation.end_fid - relation.begin_fid
            if (
                self.relation_counts[relation.key] != duration
                or self.relation_first[relation.key] != relation.begin_fid
                or self.relation_last[relation.key] != relation.end_fid - 1
            ):
                raise ValueError(
                    "Relation overlay does not obey exact [begin_fid,end_fid) timing"
                )
        if self.box_draws <= 0 or self.changed_pixels <= 0:
            raise ValueError(
                "Task 309 Target must contain at least one visible human box overlay"
            )
        return {
            "frame_count": self.frames,
            "trajectory_box_draws": self.box_draws,
            "relation_frame_draws": self.relation_draws,
            "guarded_overlay_mask_pixels": self.guarded_mask_pixels,
            "changed_preencode_pixels": self.changed_pixels,
            "render_trace_sha256": self.digest.hexdigest(),
            "relation_interval_alignment": "PASS",
            "relation_boundary_tolerance_frames": 0,
        }


class Task309Pipeline:
    def __init__(self, config: PipelineConfig, source: VidORSource):
        config.validate()
        self.config = config
        self.source = source
        if config.formal:
            self.generation_commit = resolve_clean_commit(config.repository_root)
            self.local_dirty = False
        else:
            self.generation_commit = subprocess.run(
                ["git", "-C", str(config.repository_root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.strip()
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
                    encoding="utf-8",
                ).stdout
            )
        self.raw_source_receipt, self.raw_objects = self._load_raw_source_receipt()
        self.archive_members, self.archive_by_member = self._load_archive_members()

    def _load_raw_source_receipt(
        self,
    ) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
        path = self.config.raw_source_receipt
        if path is None:
            return None, {}
        document = json.loads(path.read_text(encoding="utf-8"))
        if (
            document.get("schema") != "task309-raw-source-receipt/1"
            or document.get("status") != "PASS"
            or document.get("scope_complete") is not True
            or document.get("object_count") != 11
            or document.get("aws", {}).get("prefix")
            != self.config.raw_s3_prefix.rstrip("/") + "/"
        ):
            raise ValueError("Raw source receipt is incomplete or has the wrong identity")
        claimed_digest = document.get("receipt_sha256")
        digest_payload = dict(document)
        digest_payload.pop("receipt_sha256", None)
        if (
            not isinstance(claimed_digest, str)
            or hashlib.sha256(_canonical_bytes(digest_payload)).hexdigest()
            != claimed_digest
        ):
            raise ValueError("Raw source receipt digest differs")
        objects: dict[str, dict[str, Any]] = {}
        expected_prefix = urlparse(self.config.raw_s3_prefix).path.lstrip("/").rstrip("/") + "/"
        for item in document.get("objects", []):
            key = item.get("key")
            if not isinstance(key, str) or not key.startswith(expected_prefix):
                raise ValueError("Raw receipt object key is outside the Task 309 prefix")
            name = key.removeprefix(expected_prefix)
            if "/" in name or not name:
                raise ValueError("Raw receipt object is not an archive basename")
            if name in objects:
                raise ValueError("Raw receipt contains a duplicate object")
            if (
                not isinstance(item.get("version_id"), str)
                or not item["version_id"]
                or item.get("metadata_sha256") != item.get("full_stream_readback_sha256")
                or item.get("full_stream_readback_status") != "PASS"
                or item.get("server_side_encryption") != "AES256"
                or item.get("tags")
                != {"Owner": "task-owner", "Stage": "Raw", "Task": "Task_309"}
            ):
                raise ValueError(f"Raw receipt verification fields differ: {name}")
            objects[name] = item
        if len(objects) != 11 or sum(item["bytes"] for item in objects.values()) != document.get("total_bytes"):
            raise ValueError("Raw receipt object inventory differs from its totals")
        required = {
            "training-annotation.zip",
            "validation-annotation.zip",
            *self.config.video_archive_names,
        }
        if not required <= set(objects):
            raise ValueError("Raw receipt omits an annotation or selected video archive")
        return document, objects

    def _load_archive_members(
        self,
    ) -> tuple[dict[str, frozenset[str]], dict[str, str]]:
        archive_members: dict[str, frozenset[str]] = {}
        archive_by_member: dict[str, str] = {}
        for archive_name in sorted(self.config.video_archive_names):
            path = self.config.dataset_root / "manifests" / f"{archive_name}.json"
            if not path.is_file():
                raise ValueError(f"Materialized archive member manifest is missing: {path}")
            document = json.loads(path.read_text(encoding="utf-8"))
            if document.get("archive_name") != archive_name:
                raise ValueError("Archive member manifest name differs from runtime config")
            members = document.get("members")
            if (
                not isinstance(members, dict)
                or not members
                or any(not str(name).endswith(".mp4") for name in members)
            ):
                raise ValueError("Video archive member manifest is empty or contains non-video data")
            if self.raw_objects:
                raw = self.raw_objects[archive_name]
                if (
                    document.get("archive_bytes") != raw.get("bytes")
                    or document.get("archive_sha256") != raw.get("metadata_sha256")
                ):
                    raise ValueError(f"Materialized manifest differs from Raw receipt: {archive_name}")
            frozen = frozenset(str(name) for name in members)
            archive_members[archive_name] = frozen
            for member in frozen:
                if member in archive_by_member:
                    raise ValueError(f"Video member appears in multiple Raw archives: {member}")
                archive_by_member[member] = archive_name
        return archive_members, archive_by_member

    def candidates(self) -> tuple[Candidate, ...]:
        return self.source.candidates()

    def _require_archive_membership(self, selected: Iterable[Candidate]) -> None:
        for candidate in selected:
            if candidate.video_archive_member not in self.archive_by_member:
                raise ValueError(
                    f"{candidate.source_sample_id} is not in "
                    f"the selected video archives {self.config.video_archive_names}"
                )

    def _archive_for_candidate(self, candidate: Candidate) -> str:
        try:
            return self.archive_by_member[candidate.video_archive_member]
        except KeyError as error:
            raise ValueError(
                f"No selected video archive contains {candidate.source_sample_id}"
            ) from error

    def select(
        self,
        candidates: tuple[Candidate, ...],
        *,
        num_samples: int | None = None,
        sample_indices: tuple[int, ...] | None = None,
        all_samples: bool = False,
        available_only: bool = False,
    ) -> tuple[Candidate, ...]:
        choices = sum(
            value is not None and value is not False
            for value in (num_samples, sample_indices, all_samples, available_only)
        )
        if choices != 1:
            raise ValueError(
                "Select exactly one of num_samples, sample_indices, all_samples, "
                "or available_only"
            )
        if num_samples is not None:
            if not 0 < num_samples <= len(candidates):
                raise ValueError("num_samples is outside the candidate inventory")
            selected = candidates[:num_samples]
        elif sample_indices is not None:
            if (
                not sample_indices
                or min(sample_indices) < 0
                or len(sample_indices) != len(set(sample_indices))
            ):
                raise ValueError("sample_indices must be unique and non-negative")
            by_ordinal = {candidate.ordinal: candidate for candidate in candidates}
            missing = sorted(set(sample_indices) - set(by_ordinal))
            if missing:
                raise ValueError(f"Unknown sample indices: {missing}")
            selected = tuple(by_ordinal[index] for index in sorted(sample_indices))
        elif available_only:
            selected = tuple(candidate for candidate in candidates if candidate.video_path.is_file())
            if not selected:
                raise ValueError("No materialized VidOR candidate video is available")
        else:
            selected = candidates
        self._require_archive_membership(selected)
        missing_media = [
            candidate.source_sample_id
            for candidate in selected
            if not candidate.video_path.is_file()
        ]
        if missing_media:
            raise ValueError(f"Selected source videos are missing: {missing_media[:8]}")
        return selected

    def inventory_report(self) -> dict[str, Any]:
        report = self.source.inventory_report()
        report["prompt_sha256"] = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
        report["selected_video_archives"] = sorted(self.config.video_archive_names)
        report["selected_video_archive_member_count"] = len(self.archive_by_member)
        report["raw_source_receipt_sha256"] = (
            None
            if self.raw_source_receipt is None
            else self.raw_source_receipt["receipt_sha256"]
        )
        report["output_media"] = {
            "source_frame_mapping": "output fid equals source/GT fid",
            "crop": False,
            "resize": False,
            "temporal_resampling": False,
            "audio": False,
            "codec": VIDEO_CODEC,
            "crf": VIDEO_CRF,
            "pixel_format": VIDEO_PIXEL_FORMAT,
            "color_space": VIDEO_COLOR_SPACE,
            "color_range": VIDEO_COLOR_RANGE,
        }
        report["overlay_spec_version"] = OVERLAY_SPEC_VERSION
        report["report_sha256"] = hashlib.sha256(_canonical_bytes(report)).hexdigest()
        return report

    @staticmethod
    def write_report(path: Path, report: dict[str, Any]) -> None:
        payload = json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ).encode("utf-8") + b"\n"
        if path.exists():
            if path.read_bytes() != payload:
                raise FileExistsError(f"Refusing to overwrite a different report: {path}")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_new(path, payload)

    def _source_facts(
        self,
        candidate: Candidate,
    ) -> tuple[Annotation, dict[str, Any]]:
        if not candidate.video_path.is_file():
            raise ValueError(f"VidOR source video is missing: {candidate.video_path}")
        annotation = self.source.load_annotation(candidate)
        video = _hash_file(candidate.video_path)
        source_encoding = probe_encoding(candidate.video_path)
        if (
            source_encoding.width != annotation.width
            or source_encoding.height != annotation.height
            or abs(source_encoding.fps - float(fps_fraction(annotation.fps))) > 0.01
        ):
            raise ValueError(
                f"Source geometry/FPS differs from VidOR GT: {candidate.source_sample_id}"
            )
        video["encoding"] = source_encoding.__dict__
        return annotation, video

    @staticmethod
    def _encode(
        candidate: Candidate,
        annotation: Annotation,
        input_path: Path,
        target_path: Path,
    ) -> dict[str, Any]:
        input_writer = LosslessVideoWriter(
            input_path,
            width=annotation.width,
            height=annotation.height,
            fps=annotation.fps,
        )
        target_writer = LosslessVideoWriter(
            target_path,
            width=annotation.width,
            height=annotation.height,
            fps=annotation.fps,
        )
        renderer = FrameRenderer(annotation)
        trace = TraceAccumulator(annotation)
        try:
            for fid, frame in enumerate(
                RGBFrameDecoder(
                    candidate.video_path,
                    width=annotation.width,
                    height=annotation.height,
                    expected_frames=annotation.frame_count,
                )
            ):
                rendered = renderer.render(frame, fid)
                input_writer.write(frame)
                target_writer.write(rendered.target)
                trace.update(
                    fid=fid,
                    rendered_tids=rendered.rendered_tids,
                    active_relations=rendered.active_relation_keys,
                    guarded_mask=rendered.guarded_mask,
                    changed_pixels=int(
                        np.count_nonzero(np.any(rendered.target != frame, axis=2))
                    ),
                )
            renderer.finish()
            input_writer.finish(annotation.frame_count)
            target_writer.finish(annotation.frame_count)
        except BaseException:
            input_writer.terminate()
            target_writer.terminate()
            raise
        return trace.finish()

    @staticmethod
    def _validate_media(
        annotation: Annotation,
        input_path: Path,
        target_path: Path,
    ) -> dict[str, Any]:
        input_encoding = probe_encoding(input_path)
        target_encoding = probe_encoding(target_path)
        expected_rate = float(fps_fraction(annotation.fps))
        for role, encoding in (("input", input_encoding), ("target", target_encoding)):
            if (
                encoding.codec != "h264"
                or encoding.pixel_format != VIDEO_PIXEL_FORMAT
                or encoding.width != annotation.width
                or encoding.height != annotation.height
                or abs(encoding.fps - expected_rate) > 0.01
                or encoding.has_audio
            ):
                raise ValueError(f"{role} encoding differs from the frozen media contract")
        renderer = FrameRenderer(annotation)
        trace = TraceAccumulator(annotation)
        max_outside_error = 0
        outside_violation_pixels = 0
        max_render_error = 0
        changed_decoded_pixels = 0
        decoded = 0
        for fid, (input_frame, target_frame) in enumerate(
            paired_decoded_frames(
                input_path,
                target_path,
                width=annotation.width,
                height=annotation.height,
                expected_frames=annotation.frame_count,
            )
        ):
            rendered = renderer.render(input_frame, fid)
            decoded_difference = np.abs(
                target_frame.astype(np.int16) - input_frame.astype(np.int16)
            )
            outside = decoded_difference[~rendered.guarded_mask]
            outside_error = int(outside.max(initial=0))
            outside_pixels = int(
                np.count_nonzero(np.any(decoded_difference > 0, axis=2) & ~rendered.guarded_mask)
            )
            render_error = int(
                np.abs(
                    target_frame.astype(np.int16)
                    - rendered.target.astype(np.int16)
                ).max(initial=0)
            )
            max_outside_error = max(max_outside_error, outside_error)
            outside_violation_pixels += outside_pixels
            max_render_error = max(max_render_error, render_error)
            changed = int(np.count_nonzero(np.any(decoded_difference > 0, axis=2)))
            changed_decoded_pixels += changed
            trace.update(
                fid=fid,
                rendered_tids=rendered.rendered_tids,
                active_relations=rendered.active_relation_keys,
                guarded_mask=rendered.guarded_mask,
                changed_pixels=int(
                    np.count_nonzero(np.any(rendered.target != input_frame, axis=2))
                ),
            )
            decoded += 1
        renderer.finish()
        trace_summary = trace.finish()
        if decoded != annotation.frame_count:
            raise ValueError("Complete Input/Target decode did not cover every frame")
        if (
            max_outside_error > MAX_OUTSIDE_OVERLAY_RGB_ERROR
            or outside_violation_pixels
        ):
            raise ValueError(
                "Decoded Target changed pixels outside the guarded overlay mask"
            )
        if max_render_error > MAX_RENDER_RGB_ERROR:
            raise ValueError(
                f"Decoded Target differs from deterministic render: {max_render_error}"
            )
        if changed_decoded_pixels <= 0:
            raise ValueError("Decoded Task 309 Target is identical to Input")
        return {
            **trace_summary,
            "decoded_frames": decoded,
            "changed_decoded_pixels": changed_decoded_pixels,
            "outside_overlay_violation_pixels": outside_violation_pixels,
            "max_outside_overlay_rgb_error": max_outside_error,
            "max_target_render_rgb_error": max_render_error,
            "outside_overlay_identity": True,
            "input_encoding": input_encoding.__dict__,
            "target_encoding": target_encoding.__dict__,
        }

    def _metadata(
        self,
        candidate: Candidate,
        annotation: Annotation,
        video_facts: dict[str, Any],
        trace: dict[str, Any],
    ) -> dict[str, Any]:
        annotation_archive = (
            "training-annotation.zip"
            if candidate.split == "training"
            else "validation-annotation.zip"
        )
        video_archive = self._archive_for_candidate(candidate)
        video_raw = self.raw_objects.get(video_archive)
        annotation_raw = self.raw_objects.get(annotation_archive)
        objects = [
            {
                "tid": item.tid,
                "category": item.category,
                "identity_color_rgb": list(color_for_tid(item.tid)),
            }
            for item in annotation.objects
        ]
        if len({tuple(item["identity_color_rgb"]) for item in objects}) != len(objects):
            raise ValueError("Two object identities received the same rendered color")
        relations = [
            {
                "subject_tid": item.subject_tid,
                "object_tid": item.object_tid,
                "predicate": item.predicate,
                "predicate_kind": (
                    "spatial" if item.predicate in SPATIAL_PREDICATES else "action"
                ),
                "begin_fid_inclusive": item.begin_fid,
                "end_fid_exclusive": item.end_fid,
            }
            for item in annotation.relations
        ]
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {
                "id": TASK_ID,
                "name": TASK_NAME,
                "modality": TASK_MODALITY,
            },
            "source": {
                "dataset": "VidOR",
                "split": candidate.split,
                "sample_id": candidate.source_sample_id,
                "uri": f"{self.config.raw_s3_prefix}/{video_archive}",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": annotation.width,
                    "height": annotation.height,
                    "fps": annotation.fps,
                    "num_frames": annotation.frame_count,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": annotation.width,
                    "height": annotation.height,
                    "fps": annotation.fps,
                    "num_frames": annotation.frame_count,
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "optional": {
                "source_video": {
                    "dataset_ordinal": candidate.ordinal,
                    "upstream_source_ordinal": candidate.source_ordinal,
                    "video_id": annotation.video_id,
                    "member": candidate.video_archive_member,
                    "archive": video_archive,
                    "bytes": video_facts["bytes"],
                    "sha256": video_facts["sha256"],
                    "md5": video_facts["md5"],
                    "official_yfcc100m_video_hash": annotation.video_hash_raw,
                    "official_video_hash_semantics": (
                        "publisher YFCC100M collection index; not a source-file checksum"
                    ),
                    "upstream_encoding": video_facts["encoding"],
                },
                "annotation": {
                    "version": annotation.version,
                    "archive": annotation_archive,
                    "uri": f"{self.config.raw_s3_prefix}/{annotation_archive}",
                    "member": candidate.annotation_member,
                    "sha256": candidate.annotation_sha256,
                },
                "annotation_policy": {
                    "human_categories": sorted(HUMAN_OBJECT_CATEGORIES),
                    "object_filter": (
                        "official adult, child, and baby identities only"
                    ),
                    "relation_filter": (
                        "official relations with both subject and object in the "
                        "retained human identity set only"
                    ),
                    "minimum_covisible_humans": 2,
                    "maximum_covisible_humans": (
                        candidate.maximum_covisible_humans
                    ),
                    "valid_human_relation_negative": not candidate.relation_count,
                    "upstream": {
                        "object_count": candidate.upstream_object_count,
                        "object_categories": list(
                            candidate.upstream_object_categories
                        ),
                        "trajectory_box_count": candidate.upstream_box_count,
                        "publisher_generated_box_count": (
                            candidate.upstream_generated_box_count
                        ),
                        "frame_clipped_box_count": (
                            candidate.upstream_clipped_box_count
                        ),
                        "trajectory_sha256": (
                            candidate.upstream_trajectory_sha256
                        ),
                        "relation_count": candidate.upstream_relation_count,
                        "relation_frame_count": (
                            candidate.upstream_relation_frame_count
                        ),
                        "maximum_concurrent_relations": (
                            candidate.upstream_maximum_concurrent_relations
                        ),
                        "predicates": list(candidate.upstream_predicates),
                        "relation_sha256": candidate.upstream_relation_sha256,
                    },
                    "retained": {
                        "human_object_count": candidate.object_count,
                        "human_categories": list(candidate.object_categories),
                        "human_trajectory_box_count": candidate.box_count,
                        "publisher_generated_human_box_count": (
                            candidate.generated_box_count
                        ),
                        "frame_clipped_human_box_count": (
                            candidate.clipped_box_count
                        ),
                        "human_trajectory_sha256": candidate.trajectory_sha256,
                        "human_relation_count": candidate.relation_count,
                        "human_relation_frame_count": (
                            candidate.relation_frame_count
                        ),
                        "maximum_concurrent_human_relations": (
                            candidate.maximum_concurrent_relations
                        ),
                        "human_relation_predicates": list(candidate.predicates),
                        "human_relation_sha256": candidate.relation_sha256,
                    },
                },
                "objects": objects,
                "trajectory": {
                    "box_count": candidate.box_count,
                    "publisher_generated_box_count": candidate.generated_box_count,
                    "frame_clipped_box_count": candidate.clipped_box_count,
                    "trajectory_sha256": annotation.trajectory_sha256,
                    "coordinate_semantics": "half-open xyxy clipped to [0,width]x[0,height]",
                },
                "relations": {
                    "count": len(relations),
                    "spatial_count": sum(
                        item.predicate in SPATIAL_PREDICATES
                        for item in annotation.relations
                    ),
                    "action_count": sum(
                        item.predicate not in SPATIAL_PREDICATES
                        for item in annotation.relations
                    ),
                    "interval_semantics": "begin_fid inclusive, end_fid exclusive",
                    "relation_sha256": annotation.relation_sha256,
                    "items": relations,
                },
                "render": {
                    "spec_version": OVERLAY_SPEC_VERSION,
                    "identity_color": "HSV golden-ratio hue derived only from tid",
                    "object_label": "<human_category> #<tid>",
                    "relation_label": "<subject_tid>:<predicate>:<object_tid>",
                    "relation_direction": "left field is subject; right field is object",
                    "connector_lines": False,
                    "text_scale_multiplier": TEXT_SCALE_MULTIPLIER,
                    "label_layout_status": "PASS",
                    "label_overlap_tolerance": 0,
                    "label_layout": (
                        "deterministic non-overlapping shelves for self-contained "
                        "relation tuples, followed by collision-free local object labels"
                    ),
                    "maximum_concurrent_human_relations": (
                        candidate.maximum_concurrent_relations
                    ),
                    "maximum_admitted_concurrent_human_relations": (
                        MAX_CONCURRENT_RELATIONS
                    ),
                    "frame_mapping": "output fid equals source and GT fid",
                    "bbox_rule": "clip official trajectory box to frame; never interpolate or extrapolate",
                    "codec": VIDEO_CODEC,
                    "crf": VIDEO_CRF,
                    "pixel_format": VIDEO_PIXEL_FORMAT,
                    "color_space": VIDEO_COLOR_SPACE,
                    "color_range": VIDEO_COLOR_RANGE,
                    "audio": False,
                    "overlay_mask_guard_pixels": OVERLAY_MASK_GUARD_PIXELS,
                    **trace,
                },
            },
            "identity": {"sample_fingerprint": ""},
        }
        if self.raw_source_receipt is not None:
            if video_raw is None or annotation_raw is None:
                raise ValueError("Formal Metadata cannot resolve a Raw archive version")
            metadata["optional"]["raw_source_receipt_sha256"] = self.raw_source_receipt[
                "receipt_sha256"
            ]
            metadata["optional"]["source_video"].update(
                archive_bytes=video_raw["bytes"],
                archive_sha256=video_raw["metadata_sha256"],
                archive_version_id=video_raw["version_id"],
            )
            metadata["optional"]["annotation"].update(
                archive_bytes=annotation_raw["bytes"],
                archive_sha256=annotation_raw["metadata_sha256"],
                archive_version_id=annotation_raw["version_id"],
            )
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        return metadata

    def _validate_existing(
        self,
        destination: Path,
        candidate: Candidate,
        annotation: Annotation,
        video_facts: dict[str, Any],
    ) -> dict[str, Any]:
        actual = {path.name for path in destination.iterdir()}
        if actual != EXPECTED_SAMPLE_FILES:
            raise FileExistsError(f"Existing sample package is non-canonical: {destination}")
        if (destination / "prompt.txt").read_bytes() != PROMPT.encode("utf-8"):
            raise FileExistsError(f"Existing prompt differs: {destination}")
        media = self._validate_media(
            annotation,
            destination / "input_video.mp4",
            destination / "target_video.mp4",
        )
        metadata = self._metadata(candidate, annotation, video_facts, media)
        current = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        if current != metadata:
            raise FileExistsError(f"Existing metadata differs: {destination}")
        return {"status": "SKIPPED_EXACT", "media": media}

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        self._require_archive_membership((candidate,))
        annotation, video_facts = self._source_facts(candidate)
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            result = self._validate_existing(
                destination,
                candidate,
                annotation,
                video_facts,
            )
            result.update(
                sample_id=candidate.sample_id,
                source_sample_id=candidate.source_sample_id,
                output=str(destination),
            )
            return result
        self.config.output_root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{candidate.sample_id}.",
            dir=self.config.output_root.parent,
        ) as temporary:
            sample = Path(temporary) / candidate.sample_id
            sample.mkdir()
            input_path = sample / "input_video.mp4"
            target_path = sample / "target_video.mp4"
            encoded_trace = self._encode(
                candidate,
                annotation,
                input_path,
                target_path,
            )
            media = self._validate_media(annotation, input_path, target_path)
            for key in (
                "frame_count",
                "trajectory_box_draws",
                "relation_frame_draws",
                "render_trace_sha256",
                "relation_interval_alignment",
                "relation_boundary_tolerance_frames",
            ):
                if encoded_trace[key] != media[key]:
                    raise ValueError(f"Encode and independent media audit differ: {key}")
            metadata = self._metadata(candidate, annotation, video_facts, media)
            _write_new(sample / "prompt.txt", PROMPT.encode("utf-8"))
            _write_new(
                sample / "metadata.json",
                json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8") + b"\n",
            )
            if {path.name for path in sample.iterdir()} != EXPECTED_SAMPLE_FILES:
                raise ValueError("Generated sample does not have exactly four canonical files")
            self.config.output_root.mkdir(parents=True, exist_ok=True)
            os.rename(sample, destination)
        return {
            "status": "CREATED",
            "sample_id": candidate.sample_id,
            "source_sample_id": candidate.source_sample_id,
            "output": str(destination),
            "media": media,
            "files": {
                name: _hash_file(destination / name)
                for name in sorted(EXPECTED_SAMPLE_FILES)
            },
        }

    def generate(self, candidates: Iterable[Candidate]) -> tuple[dict[str, Any], ...]:
        return tuple(self.generate_one(candidate) for candidate in candidates)

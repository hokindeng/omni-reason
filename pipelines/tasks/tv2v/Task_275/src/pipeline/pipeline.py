"""Fail-closed OakInk2 real-RGB 81-to-81 continuation pipeline."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from core import compute_sample_fingerprint, resolve_clean_commit

from . import config
from .contracts import publish_sample, validate_sample
from .prompting import (
    PromptSpec,
    exact_prompt_bytes,
    prompt_spec_for_program,
    validate_prompt_spec,
)
from .source import (
    OBJECT_REPAIR,
    PROGRAM,
    UPSTREAM_MANIFEST,
    Candidate,
    CandidateExclusion,
    ProgramWindow,
    camera_serial,
    extract_frames,
    frame_positions,
    load_annotation,
    load_object_catalog,
    load_program_window,
    load_source_inventory,
    object_names_for_window,
    verify_cached,
)


class TaskPipeline:
    def __init__(self, values: dict | None = None):
        values = values or {}
        self.cache_root = Path(values.get("cache_root", config.DEFAULT_CACHE_ROOT))
        self.output_root = Path(values.get("output_root", config.DEFAULT_OUTPUT_ROOT))
        self.num_samples = values.get("num_samples")
        self.publish_uri = values.get("publish_uri")
        self.generation_run_id = values.get("generation_run_id")
        self.dry_run = bool(values.get("dry_run", False))
        self.pipeline_root = Path(__file__).resolve().parents[2]
        self.candidates = load_source_inventory()
        if self.num_samples is None:
            self.selected = self.candidates
        elif (
            not isinstance(self.num_samples, int)
            or isinstance(self.num_samples, bool)
            or self.num_samples <= 0
            or self.num_samples > len(self.candidates)
        ):
            raise ValueError(f"num_samples must be in [1, {len(self.candidates)}]")
        else:
            self.selected = self.candidates[:self.num_samples]
        if bool(self.publish_uri) != bool(self.generation_run_id):
            raise ValueError("publish_uri and generation_run_id must be supplied together")
        self._s3 = None

    def _repository_root(self) -> Path:
        return Path(
            subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=self.pipeline_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )

    @property
    def s3(self):
        if self._s3 is None:
            import boto3

            self._s3 = boto3.client("s3", region_name="us-east-2")
        return self._s3

    def _cache(self, source, destination: Path) -> Path:
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged = destination.with_name(f".{destination.name}.part")
            if staged.exists():
                staged.unlink()
            try:
                self.s3.download_file(
                    "__OMNI_TV2V_BUCKET__",
                    source.key,
                    str(staged),
                    ExtraArgs={"VersionId": source.version_id},
                )
                verify_cached(staged, source)
                staged.replace(destination)
            finally:
                staged.unlink(missing_ok=True)
        verify_cached(destination, source)
        return destination

    @staticmethod
    def _sample_id(candidate: Candidate) -> str:
        return f"{config.TASK_ID}_{config.TASK_NAME}_{candidate.ordinal:09d}"

    @staticmethod
    def _leakage_group(sequence: str) -> str:
        # OakInk sequence identities place scene/subject before ++seq. Keeping
        # that whole group in one split prevents adjacent or same-recording leak.
        return sequence.split("++seq", 1)[0]

    @classmethod
    def _split(cls, sequence: str) -> str:
        group_digest = hashlib.sha256(cls._leakage_group(sequence).encode()).hexdigest()
        bucket = int(group_digest[:8], 16) % 10
        return "train" if bucket < 8 else "validation" if bucket == 8 else "test"

    @staticmethod
    def _prompt(
        candidate: Candidate,
        window: ProgramWindow,
        object_names: tuple[str, ...],
    ) -> PromptSpec:
        if candidate.preferred_program is not None:
            if object_names != candidate.preferred_program.object_names:
                raise ValueError("curated Gate B natural object names drifted")
            spec = candidate.preferred_program.prompt_spec
        else:
            if len({name.casefold() for name in object_names}) < 2:
                raise CandidateExclusion(
                    "no-distinct-concrete-tool-or-target"
                )
            spec = prompt_spec_for_program(
                primitive=window.primitive,
                interaction_mode=window.interaction_mode,
                object_names=object_names,
            )
        validate_prompt_spec(spec, expected_object_names=object_names)
        return spec

    @staticmethod
    def _source_pair(candidate: Candidate) -> dict[str, str]:
        return {
            "annotation_uri": candidate.annotation.uri,
            "annotation_version_id": candidate.annotation.version_id,
            "annotation_sha256": candidate.annotation.sha256,
            "data_uri": candidate.data.uri,
            "data_version_id": candidate.data.version_id,
            "data_sha256": candidate.data.sha256,
            "program_uri": PROGRAM.uri,
            "program_version_id": PROGRAM.version_id,
            "program_sha256": PROGRAM.sha256,
            "object_catalog_uri": OBJECT_REPAIR.uri,
            "object_catalog_version_id": OBJECT_REPAIR.version_id,
            "object_catalog_sha256": OBJECT_REPAIR.sha256,
        }

    def _metadata(
        self,
        *,
        sample_id: str,
        candidate: Candidate,
        serial: str,
        window: ProgramWindow,
        positions: tuple[int, ...],
        width: int,
        height: int,
        commit: str,
        prompt_spec: PromptSpec,
        object_names: tuple[str, ...],
    ) -> dict:
        optional = {
            "candidate_ordinal": candidate.ordinal,
            "selection_stratum": candidate.risk_stratum,
            "sequence": candidate.sequence,
            "camera_serial": serial,
            "leakage_group": self._leakage_group(candidate.sequence),
            "continuation": {
                "frames_per_side": config.FRAMES_PER_SIDE,
                "input_frame_ids": list(window.input_frame_ids),
                "target_frame_ids": list(window.target_frame_ids),
                "input_source_positions": list(positions[:config.FRAMES_PER_SIDE]),
                "target_source_positions": list(positions[config.FRAMES_PER_SIDE:]),
                "boundary_frame_ids": [
                    window.input_frame_ids[-1],
                    window.target_frame_ids[0],
                ],
                "adjacent_without_overlap": True,
            },
            "program_selection": {
                "primitive": window.primitive,
                "interaction_mode": window.interaction_mode,
                "mocap_frame_range": list(window.frame_range),
                "official_description": window.official_description,
                "interacting_object_ids": list(window.interacting_object_ids),
                "object_names": list(object_names),
                "selection_reason": window.selection_reason,
                "input_object_motion": window.input_object_motion,
                "target_object_motion": window.target_object_motion,
            },
            "prompt_spec": prompt_spec.as_metadata(),
            "source_pair": self._source_pair(candidate),
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {
                "id": config.TASK_ID,
                "name": config.TASK_NAME,
                "modality": "v2v",
            },
            "source": {
                "dataset": config.SOURCE_DATASET,
                "split": self._split(candidate.sequence),
                "sample_id": candidate.sequence,
                "uri": candidate.data.uri,
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": width,
                    "height": height,
                    "fps": config.FPS,
                    "num_frames": config.FRAMES_PER_SIDE,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": width,
                    "height": height,
                    "fps": config.FPS,
                    "num_frames": config.FRAMES_PER_SIDE,
                },
            },
            "pipeline": {
                "name": config.TASK_NAME,
                "version": config.PIPELINE_VERSION,
                "commit": commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        return metadata

    def _validate_publish_uri(self) -> None:
        if not self.publish_uri:
            return
        if not re.fullmatch(r"[0-9a-f]{64}", str(self.generation_run_id)):
            raise ValueError("generation_run_id must be one lowercase SHA-256")
        pattern = re.escape(config.VALIDATION_PREFIX) + r"/runs/([0-9a-f]{64})/gate-b/?"
        matched = re.fullmatch(pattern, str(self.publish_uri))
        if not matched or matched.group(1) != self.generation_run_id:
            raise ValueError("Validation publish URI must bind the exact generation run ID")

    @staticmethod
    def _encode_video(image_paths: list[Path], output: Path) -> tuple[int, int, float]:
        if len(image_paths) != config.FRAMES_PER_SIDE:
            raise ValueError("each continuation side must contain exactly 81 source images")
        writer = imageio.get_writer(
            output,
            fps=config.FPS,
            codec="libx264",
            pixelformat="yuv420p",
            quality=8,
            macro_block_size=None,
        )
        first_shape = None
        previous = None
        temporal_delta = 0.0
        try:
            for path in image_paths:
                frame = np.asarray(imageio.imread(path), dtype=np.uint8)
                if frame.ndim != 3 or frame.shape[2] != 3:
                    raise ValueError("source frame is not RGB")
                if first_shape is None:
                    first_shape = frame.shape
                elif frame.shape != first_shape:
                    raise ValueError("source frames do not share one camera geometry")
                if previous is not None:
                    temporal_delta += float(
                        np.mean(np.abs(frame.astype(np.int16) - previous.astype(np.int16)))
                    )
                writer.append_data(frame)
                previous = frame
        finally:
            writer.close()
        if first_shape is None:
            raise ValueError("source frame list is empty")
        height, width = first_shape[:2]
        return width, height, temporal_delta

    def _render_candidate(
        self,
        candidate: Candidate,
        commit: str,
        program_path: Path,
        object_catalog: dict[str, str],
    ) -> dict:
        sample_id = self._sample_id(candidate)
        destination = self.output_root / sample_id
        print(
            f"[{candidate.ordinal}/{len(self.selected)}] {sample_id}: start",
            file=sys.stderr,
            flush=True,
        )
        if destination.exists():
            validation = validate_sample(
                destination,
                expected_commit=commit,
                expected_sample_id=sample_id,
                expected_source_pair=self._source_pair(candidate),
            )
            publication = (
                publish_sample(destination, self.publish_uri, s3_client=self.s3)
                if self.publish_uri
                else None
            )
            return {"status": "SKIPPED_VALID", "sample": validation, "publish": publication}

        annotation_path = self._cache(
            candidate.annotation,
            self.cache_root / "anno_preview" / f"{candidate.sequence}.pkl",
        )
        annotation = load_annotation(annotation_path)
        try:
            window = load_program_window(
                program_path,
                candidate.sequence,
                annotation,
                candidate.preferred_program,
            )
            object_names = object_names_for_window(object_catalog, window)
            prompt_spec = self._prompt(candidate, window, object_names)
        except CandidateExclusion as exclusion:
            return {
                "status": "EXCLUDED",
                "sample_id": sample_id,
                "sequence": candidate.sequence,
                "reason": exclusion.reason_code,
            }
        positions = frame_positions(annotation, window)
        requested_serial = (
            candidate.preferred_program.camera_serial
            if candidate.preferred_program is not None
            else None
        )
        serial = camera_serial(annotation, requested_serial)
        data_path = self._cache(
            candidate.data,
            self.cache_root / "data" / f"{candidate.sequence}.tar",
        )
        self.output_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="task275-continuation-frames-") as frame_temp:
            image_paths = extract_frames(
                data_path,
                Path(frame_temp),
                candidate.sequence,
                serial,
                window.frame_ids,
            )
            with tempfile.TemporaryDirectory(
                prefix=f".{sample_id}.", dir=self.output_root
            ) as staged_temp:
                staged = Path(staged_temp)
                input_width, input_height, input_rgb_motion = self._encode_video(
                    image_paths[:config.FRAMES_PER_SIDE],
                    staged / "input_video.mp4",
                )
                target_width, target_height, target_rgb_motion = self._encode_video(
                    image_paths[config.FRAMES_PER_SIDE:],
                    staged / "target_video.mp4",
                )
                if (input_width, input_height) != (target_width, target_height):
                    raise ValueError("Input and Target camera geometry drifted")
                if target_rgb_motion <= 0:
                    raise ValueError("Target RGB is frozen across all adjacent frames")
                metadata = self._metadata(
                    sample_id=sample_id,
                    candidate=candidate,
                    serial=serial,
                    window=window,
                    positions=positions,
                    width=input_width,
                    height=input_height,
                    commit=commit,
                    prompt_spec=prompt_spec,
                    object_names=object_names,
                )
                (staged / "prompt.txt").write_bytes(exact_prompt_bytes(prompt_spec))
                (staged / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                validation = validate_sample(
                    staged,
                    expected_commit=commit,
                    expected_sample_id=sample_id,
                    expected_source_pair=self._source_pair(candidate),
                )
                staged.replace(destination)
        publication = (
            publish_sample(destination, self.publish_uri, s3_client=self.s3)
            if self.publish_uri
            else None
        )
        return {
            "status": "GENERATED",
            "sample": validation,
            "program": {
                "primitive": window.primitive,
                "interaction_mode": window.interaction_mode,
                "mocap_frame_range": list(window.frame_range),
                "input_frame_ids": list(window.input_frame_ids),
                "target_frame_ids": list(window.target_frame_ids),
            },
            "quality": {
                "input_object_motion": window.input_object_motion,
                "target_object_motion": window.target_object_motion,
                "input_rgb_temporal_delta": input_rgb_motion,
                "target_rgb_temporal_delta": target_rgb_motion,
            },
            "publish": publication,
        }

    def run(self) -> dict:
        if self.dry_run:
            return {
                "status": "DRY_RUN",
                "candidate_count": len(self.candidates),
                "selected_count": len(self.selected),
                "curated_selected_count": sum(
                    candidate.preferred_program is not None for candidate in self.selected
                ),
                "selected_candidates": [
                    {
                        "ordinal": candidate.ordinal,
                        "sequence": candidate.sequence,
                        "risk_stratum": candidate.risk_stratum,
                        "primitive": (
                            candidate.preferred_program.primitive
                            if candidate.preferred_program else None
                        ),
                        "prompt": (
                            candidate.preferred_program.prompt_spec.text
                            if candidate.preferred_program else None
                        ),
                    }
                    for candidate in self.selected
                ],
                "frames_per_side": config.FRAMES_PER_SIDE,
                "fps": config.FPS,
                "duration_seconds_per_side": config.FRAMES_PER_SIDE / config.FPS,
                "source_inventory": UPSTREAM_MANIFEST.uri,
                "requires_program": PROGRAM.uri,
            }

        commit = resolve_clean_commit(self._repository_root())
        self._validate_publish_uri()
        program_path = self._cache(PROGRAM, self.cache_root / "program.tar")
        object_catalog_path = self._cache(
            OBJECT_REPAIR,
            self.cache_root / "object_repair.tar",
        )
        object_catalog = load_object_catalog(object_catalog_path)
        results = [
            self._render_candidate(candidate, commit, program_path, object_catalog)
            for candidate in self.selected
        ]
        return {
            "status": "PASS",
            "commit": commit,
            "pipeline_version": config.PIPELINE_VERSION,
            "source_count": 2 * len(self.selected) + 3,
            "candidate_count": len(self.candidates),
            "selected_count": len(self.selected),
            "generated_count": sum(item["status"] == "GENERATED" for item in results),
            "skipped_count": sum(item["status"] == "SKIPPED_VALID" for item in results),
            "excluded_count": sum(item["status"] == "EXCLUDED" for item in results),
            "samples": results,
        }

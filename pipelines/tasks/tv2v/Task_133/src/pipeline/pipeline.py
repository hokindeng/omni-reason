from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from core import compute_sample_fingerprint

from .config import (
    DHF1K_DATASET,
    OUTPUT_FPS,
    OUTPUT_FRAMES,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    TASK_ID,
    TASK_NAME,
    PipelineConfig,
)
from .gaze import FixationBatch, HollywoodGazeStore, load_fixations
from .render import Letterbox, render_pair
from .s3_store import ObjectRecord, S3Store
from .sample_io import validate_sample, write_sample
from .source import Candidate, discover_candidates
from .video import (
    VideoFacts,
    decode_selected_source_frames,
    write_and_validate_pair,
)


@dataclass(frozen=True)
class GenerationResult:
    sample_id: str
    source_id: str
    dataset: str
    local_action: str
    output_path: str
    input: VideoFacts
    target: VideoFacts
    s3_objects: tuple[ObjectRecord, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source_id": self.source_id,
            "dataset": self.dataset,
            "local_action": self.local_action,
            "output_path": self.output_path,
            "input": asdict(self.input),
            "target": asdict(self.target),
            "s3_objects": [asdict(item) for item in self.s3_objects],
        }


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _media(filename: str) -> dict[str, str | int | float]:
    return {
        "file": filename,
        "width": OUTPUT_WIDTH,
        "height": OUTPUT_HEIGHT,
        "fps": float(OUTPUT_FPS),
        "num_frames": OUTPUT_FRAMES,
    }


class TaskPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        config.validate()
        self.config = config
        self.candidates = discover_candidates(
            dhf1k_root=config.dhf1k_root,
            dhf1k_inventory=config.dhf1k_inventory,
            hollywood2_video_root=config.hollywood2_video_root,
            hollywood2_gaze_root=config.hollywood2_gaze_root,
            hollywood2_avi_inventory=config.hollywood2_avi_inventory,
            hollywood2_pts_audit=config.hollywood2_pts_audit,
            source_filter=config.source_filter,
        )
        self.gaze_store = (
            HollywoodGazeStore(config.hollywood2_gaze_root)
            if config.source_filter in {"all", "hollywood2"}
            and config.hollywood2_gaze_root is not None
            else None
        )
        self.s3_store = (
            S3Store(profile=config.profile, region=config.region)
            if config.s3_prefix is not None
            else None
        )

    def close(self) -> None:
        if self.gaze_store is not None:
            self.gaze_store.close()

    def selected(self) -> tuple[Candidate, ...]:
        candidates = self.candidates
        if self.config.sample_indices is not None:
            requested = set(self.config.sample_indices)
            selected = tuple(
                candidate
                for candidate in candidates
                if candidate.index in requested
            )
            missing = requested - {candidate.index for candidate in selected}
            if missing:
                raise ValueError(
                    "requested global sample indices are unavailable under "
                    f"source_filter={self.config.source_filter}: {sorted(missing)}"
                )
            return selected
        if self.config.num_samples is not None:
            return tuple(candidates[: self.config.num_samples])
        return tuple(candidates)

    def _metadata(
        self,
        candidate: Candidate,
        fixations: FixationBatch,
        layout: Letterbox,
        scene_cuts: tuple[int, ...],
        source_width: int,
        source_height: int,
    ) -> dict[str, Any]:
        selected_pts = candidate.selected_pts
        optional = {
            "viewing_paradigm": (
                "free-view"
                if candidate.dataset == DHF1K_DATASET
                else "task-driven"
            ),
            "source_window": {
                "native_start_frame": candidate.native_frame_indices[0],
                "native_end_frame": candidate.native_frame_indices[-1],
                "native_start_pts_seconds": _fraction_text(selected_pts[0]),
                "native_end_pts_seconds": _fraction_text(selected_pts[-1]),
                "native_frame_time_base_seconds": _fraction_text(
                    candidate.native_time_base
                ),
                "resampled_start_index": candidate.window_start,
                "resampled_end_index": (
                    candidate.window_start + OUTPUT_FRAMES - 1
                ),
                "selected_native_frame_indices": list(
                    candidate.native_frame_indices
                ),
                "scene_cut_frames": list(scene_cuts),
            },
            "source_geometry": {
                "width": source_width,
                "height": source_height,
                "content_rectangle": {
                    "left": layout.left,
                    "top": layout.top,
                    "width": layout.width,
                    "height": layout.height,
                },
            },
            "fixation_summary": fixations.summary,
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {
                "id": TASK_ID,
                "name": TASK_NAME,
                "modality": "v2v",
            },
            "source": {
                "dataset": candidate.dataset,
                "split": candidate.split,
                "sample_id": candidate.source_window_id,
                "uri": candidate.source_uri,
            },
            "media": {
                "input": _media("input_video.mp4"),
                "target": _media("target_video.mp4"),
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.config.expected_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = (
            compute_sample_fingerprint(metadata)
        )
        return metadata

    def render(self, candidate: Candidate) -> GenerationResult:
        source_frames = decode_selected_source_frames(candidate)
        source_height, source_width = source_frames[0].shape[:2]
        fixations = load_fixations(
            candidate,
            source_width=source_width,
            source_height=source_height,
            hollywood_store=self.gaze_store,
        )
        input_frames, target_frames, layout, scene_cuts = render_pair(
            source_frames,
            fixations.points_per_frame,
        )
        metadata = self._metadata(
            candidate,
            fixations,
            layout,
            scene_cuts,
            source_width,
            source_height,
        )
        destination = self.config.output_root / candidate.sample_id
        action = "skipped-valid-existing"
        if destination.exists():
            input_facts, target_facts = validate_sample(
                destination,
                input_frames=input_frames,
                target_frames=target_frames,
                expected_metadata=metadata,
                expected_commit=self.config.expected_commit,
            )
        else:
            action = "generated"
            with tempfile.TemporaryDirectory(
                prefix=f"{candidate.sample_id}-"
            ) as temporary:
                temporary_root = Path(temporary)
                input_video = temporary_root / "input_video.mp4"
                target_video = temporary_root / "target_video.mp4"
                input_facts, target_facts = write_and_validate_pair(
                    input_frames,
                    target_frames,
                    input_video,
                    target_video,
                )
                input_facts, target_facts = write_sample(
                    destination=destination,
                    input_frames=input_frames,
                    target_frames=target_frames,
                    input_video=input_video,
                    target_video=target_video,
                    metadata=metadata,
                    expected_commit=self.config.expected_commit,
                    input_facts=input_facts,
                    target_facts=target_facts,
                )
        s3_objects: tuple[ObjectRecord, ...] = ()
        if self.s3_store is not None:
            assert self.config.s3_prefix is not None
            s3_objects = self.s3_store.publish_sample(
                destination,
                self.config.s3_prefix,
            )
        return GenerationResult(
            sample_id=candidate.sample_id,
            source_id=candidate.source_window_id,
            dataset=candidate.dataset,
            local_action=action,
            output_path=str(destination),
            input=input_facts,
            target=target_facts,
            s3_objects=s3_objects,
        )

    def generate(self) -> list[GenerationResult]:
        results: list[GenerationResult] = []
        try:
            for candidate in self.selected():
                result = self.render(candidate)
                results.append(result)
                print(
                    f"{result.local_action} {result.sample_id} "
                    f"from {result.dataset}/{result.source_id}",
                    flush=True,
                )
        finally:
            self.close()
        if not results:
            raise RuntimeError("no samples selected")
        return results

    def validate_output_set(self) -> dict[str, Any]:
        results = self.generate()
        fingerprints: set[str] = set()
        for result in results:
            metadata = json.loads(
                (Path(result.output_path) / "metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            fingerprint = metadata["identity"]["sample_fingerprint"]
            if fingerprint in fingerprints:
                raise ValueError("duplicate sample fingerprint")
            fingerprints.add(fingerprint)
        return {
            "sample_count": len(results),
            "unique_fingerprints": len(fingerprints),
            "results": [result.to_json() for result in results],
        }

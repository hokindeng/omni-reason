"""Task_565 deterministic source-to-four-file pipeline."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from core.base import (
    TaskSample,
    canonical_fingerprint,
    validate_sample,
    video_metadata,
    write_sample,
)
from .config import (
    DRAWING_FRAMES,
    FRAMES_PER_SAMPLE,
    LINE_THICKNESS,
    PADDING,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    TASK_ID,
    TASK_NAME,
)
from .render import render_pair, validate_pair
from .source import derived_split, iter_candidates, source_uri


def _timestamp_nonmonotonic(record: dict) -> bool:
    previous = None
    for stroke in record["drawing"]:
        for value in stroke[2]:
            current = float(value)
            if previous is not None and current < previous:
                return True
            previous = current
    return False


class Task565Pipeline:
    def __init__(
        self,
        census: dict,
        output: Path,
        *,
        commit: str,
        raw_root: Path | None = None,
    ):
        self.census = census
        self.output = output
        self.commit = commit
        self.raw_root = raw_root

    def generate_one(self, ordinal: int, locator: dict, record: dict) -> Path:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_name:
            temporary = Path(temporary_name)
            input_video = temporary / "input_video.mp4"
            target_video = temporary / "target_video.mp4"
            facts = render_pair(record, input_video, target_video)
            validate_pair(input_video, target_video, facts["total_frame_count"])
            stroke_count = len(record["drawing"])
            point_count = sum(len(stroke[0]) for stroke in record["drawing"])
            optional = {
                "category": record["word"],
                "recognized": bool(record.get("recognized")),
                "stroke_count": stroke_count,
                "point_count": point_count,
                "contains_single_point_stroke": any(
                    len(stroke[0]) == 1 for stroke in record["drawing"]
                ),
                "timestamp_nonmonotonic": _timestamp_nonmonotonic(record),
                "source_object_name": locator["source_name"],
                "source_object_version_id": locator["source_version_id"],
                "source_object_sha256": locator["source_sha256"],
                "source_line_number": locator["source_line_number"],
                "blank_lead_frames": facts["blank_lead_frames"],
                "drawing_frame_count": facts["drawing_frame_count"],
                "final_hold_frames": facts["final_hold_frames"],
                "total_frame_count": FRAMES_PER_SAMPLE,
                "source_event_count": facts["source_event_count"],
                "input_event_checkpoints": facts["input_event_checkpoints"],
                "target_event_checkpoints": facts["target_event_checkpoints"],
                "stroke_schedule_mode": facts["stroke_schedule_mode"],
                "temporal_resampling_policy": "stroke-aware-equal-sequence-budget-63-frame",
                "input_temporal_mode": (
                    "source_complete_strokes_progressive_stroke_aware_81"
                ),
                "target_temporal_mode": (
                    "reversed_complete_strokes_progressive_stroke_aware_81"
                ),
                "input_stroke_frame_ranges": facts["input_stroke_frame_ranges"],
                "target_stroke_frame_ranges": facts["target_stroke_frame_ranges"],
                "normalization_scope": "complete_source_drawing",
                "render_padding_pixels": PADDING,
                "render_line_thickness_pixels": LINE_THICKNESS,
            }
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": {
                    "dataset": "Google Quick, Draw! raw moderated dataset",
                    "split": derived_split(record["key_id"]),
                    "sample_id": record["key_id"],
                    "uri": source_uri(
                        locator["source_name"],
                        locator["source_version_id"],
                        locator["source_line_number"],
                    ),
                },
                "media": {
                    "input": {"file": "input_video.mp4", **video_metadata(input_video)},
                    "target": {"file": "target_video.mp4", **video_metadata(target_video)},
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
                TaskSample(sample_id, input_video, target_video, PROMPT, metadata), self.output
            )
            if skipped:
                raise RuntimeError(f"unexpected existing sample: {sample_id}")
            validate_pair(
                destination / "input_video.mp4",
                destination / "target_video.mp4",
                facts["total_frame_count"],
            )
            return destination

    def run(
        self,
        *,
        num_samples: int | None = None,
        selection: list[dict] | None = None,
    ) -> dict[str, int]:
        counts = {"processed": 0, "skipped": 0, "failed": 0}
        for ordinal, locator, record in iter_candidates(
            self.census,
            num_samples=num_samples,
            selection=selection,
            raw_root=self.raw_root,
        ):
            destination = self.output / f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
            if destination.exists():
                validate_sample(destination, self.commit)
                metadata = json.loads(
                    (destination / "metadata.json").read_text(encoding="utf-8")
                )
                if int(metadata["optional"]["drawing_frame_count"]) != DRAWING_FRAMES:
                    raise ValueError(
                        "existing sample does not use the stroke-aware 63-frame drawing budget"
                    )
                validate_pair(
                    destination / "input_video.mp4",
                    destination / "target_video.mp4",
                    FRAMES_PER_SAMPLE,
                )
                counts["skipped"] += 1
                continue
            try:
                self.generate_one(ordinal, locator, record)
                counts["processed"] += 1
            except Exception:
                counts["failed"] += 1
                raise
        return counts

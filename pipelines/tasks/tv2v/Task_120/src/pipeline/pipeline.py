"""End-to-end Task 120 Stage 1 pipeline."""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List

from core import TaskSample, compute_sample_fingerprint, validate_sample, video_metadata, write_sample

from .config import (
    INPUT_VIDEO_CRF,
    INPUT_VIDEO_PIXEL_FORMAT,
    MAGNITUDE_SCALE_PX,
    PIPELINE_VERSION,
    PROMPT,
    RAW_S3_URI,
    SOURCE_DATASET,
    TARGET_VIDEO_CRF,
    TARGET_VIDEO_PIXEL_FORMAT,
    TASK_ID,
    TASK_NAME,
)
from .flow import decode_mask, read_flo, render_flow_hsv
from .sources import SequenceSource, discover_sequences
from .video import decode_rgb, validate_flow_round_trip, write_video

EXPECTED_SINTEL_CANDIDATES = 46


@dataclass(frozen=True)
class PipelineConfig:
    dataset_root: Path
    output_root: Path
    pipeline_commit: str
    num_samples: int | None = None
    candidate_indices: tuple[int, ...] | None = None
    source_filter: str | None = None

    def validate(self) -> None:
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.candidate_indices is not None:
            raise ValueError("num_samples and candidate_indices are mutually exclusive")
        if self.candidate_indices is not None:
            if not self.candidate_indices or any(index <= 0 for index in self.candidate_indices):
                raise ValueError("candidate_indices must contain positive one-based indices")
            if len(set(self.candidate_indices)) != len(self.candidate_indices):
                raise ValueError("candidate_indices must be unique")


def _source_metadata(sequence: SequenceSource) -> dict[str, str]:
    return {
        "dataset": SOURCE_DATASET,
        "split": f"training/{sequence.render_pass}",
        "sample_id": sequence.stable_key,
        "uri": (
            f"{RAW_S3_URI}{sequence.container}"
            f"#training/{sequence.render_pass}/{sequence.sequence}"
        ),
    }


def _optional_metadata(
    sequence: SequenceSource,
    magnitude_max: float,
    invalid_pixels: int,
    boundary_risk_pixels: int,
) -> dict:
    return {
        "render_pass": sequence.render_pass,
        "sequence": sequence.sequence,
        "rgb_frame_ids": sequence.rgb_frame_ids,
        "flow_frame_ids": sequence.flow_frame_ids,
        "flow_convention": "frame_t_to_frame_t_plus_1_pixels",
        "visualization": "opencv_hsv_2x2_square_root_v3",
        "magnitude_scale_px": MAGNITUDE_SCALE_PX,
        "measured_max_magnitude_px": magnitude_max,
        "invalid_pixel_count": invalid_pixels,
        "round_trip_boundary_risk_pixels": boundary_risk_pixels,
    }


def _read_flow_and_invalid(
    sequence: SequenceSource,
    frame_id: str,
) -> tuple:
    flow_label = f"{SOURCE_DATASET} flow {frame_id}"
    mask_label = f"{SOURCE_DATASET} mask {frame_id}"
    flow = read_flo(sequence.read_flow(frame_id), flow_label)
    invalid = decode_mask(sequence.read_invalid(frame_id), flow.shape[:2], mask_label)
    return flow, invalid


def _validate_existing(
    sample_dir: Path, sample_id: str, sequence: SequenceSource, pipeline_commit: str
) -> None:
    validate_sample(sample_dir, pipeline_commit)
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata["sample_id"] != sample_id or metadata["source"] != _source_metadata(sequence):
        raise FileExistsError(f"Existing sample source identity differs; refusing overwrite: {sample_dir}")
    if metadata["pipeline"] != {
        "name": TASK_NAME, "version": PIPELINE_VERSION, "commit": pipeline_commit
    }:
        raise FileExistsError(f"Existing sample pipeline version differs; refusing overwrite: {sample_dir}")
    optional = metadata["optional"]
    expected_optional = _optional_metadata(
        sequence,
        optional.get("measured_max_magnitude_px"),
        optional.get("invalid_pixel_count"),
        optional.get("round_trip_boundary_risk_pixels"),
    )
    if list(optional) != list(expected_optional):
        raise FileExistsError(f"Existing sample optional contract differs; refusing overwrite: {sample_dir}")
    for key, value in expected_optional.items():
        if key in {
            "measured_max_magnitude_px",
            "invalid_pixel_count",
            "round_trip_boundary_risk_pixels",
        }:
            continue
        if optional[key] != value:
            raise FileExistsError(
                f"Existing sample optional identity differs at {key}; refusing overwrite: {sample_dir}"
            )
    if optional["sequence"] != sequence.sequence:
        raise FileExistsError(f"Existing sample frame identity differs; refusing overwrite: {sample_dir}")
    input_media = metadata["media"]["input"]
    target_media = metadata["media"]["target"]
    if (
        (input_media["width"], input_media["height"], input_media["fps"])
        != (sequence.width, sequence.height, sequence.fps)
        or (target_media["width"], target_media["height"], target_media["fps"])
        != (sequence.width, sequence.height, sequence.fps)
        or input_media["num_frames"] != target_media["num_frames"] + 1
    ):
        raise FileExistsError(f"Existing sample media violates Task 120 contract: {sample_dir}")


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        config.validate()

    def run(self) -> List[Path]:
        sequences = discover_sequences(self.config.dataset_root)
        if len(sequences) != EXPECTED_SINTEL_CANDIDATES:
            for sequence in sequences:
                sequence.close()
            raise ValueError(
                f"Expected {EXPECTED_SINTEL_CANDIDATES} Sintel candidates, found {len(sequences)}"
            )
        output_root = Path(self.config.output_root).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        outputs: List[Path] = []
        candidates = list(enumerate(sequences, start=1))
        if self.config.source_filter:
            token = self.config.source_filter.lower()
            candidates = [item for item in candidates if token in item[1].stable_key.lower()]
            if not candidates:
                raise ValueError(f"source_filter matched no candidates: {self.config.source_filter}")
        if self.config.candidate_indices is not None:
            requested = set(self.config.candidate_indices)
            candidates = [item for item in candidates if item[0] in requested]
            missing = requested - {index for index, _ in candidates}
            if missing:
                raise ValueError(f"candidate indices unavailable after filtering: {sorted(missing)}")
        if self.config.num_samples is not None:
            candidates = candidates[: self.config.num_samples]
        try:
            for sample_index, sequence in candidates:
                sample_id = f"{TASK_ID}_{TASK_NAME}_{sample_index:09d}"
                sample_dir = output_root / sample_id
                if sample_dir.exists():
                    _validate_existing(
                        sample_dir, sample_id, sequence, self.config.pipeline_commit
                    )
                    outputs.append(sample_dir)
                    print(f"skipped valid {sample_id}")
                    continue
                magnitude_max = 0.0
                invalid_pixels = 0
                with tempfile.TemporaryDirectory(prefix="task120-") as temporary:
                    temporary_root = Path(temporary)
                    input_video = temporary_root / "input_video.mp4"
                    target_video = temporary_root / "target_video.mp4"

                    def input_frames():
                        for frame_id in sequence.rgb_frame_ids:
                            yield decode_rgb(sequence.read_image(frame_id), f"RGB {frame_id}"), frame_id

                    def target_frames():
                        nonlocal magnitude_max, invalid_pixels
                        for frame_id in sequence.flow_frame_ids:
                            input_frame = decode_rgb(sequence.read_image(frame_id), f"RGB {frame_id}")
                            flow, invalid = _read_flow_and_invalid(sequence, frame_id)
                            if flow.shape[:2] != input_frame.shape[:2]:
                                raise ValueError(f"RGB/flow shape mismatch at frame {frame_id}")
                            valid_flow = flow.copy()
                            valid_flow[invalid] = 0.0
                            magnitude = (valid_flow[..., 0] ** 2 + valid_flow[..., 1] ** 2) ** 0.5
                            magnitude_max = max(magnitude_max, float(magnitude.max()))
                            invalid_pixels += int(invalid.sum())
                            target_frame = render_flow_hsv(
                                valid_flow, invalid, MAGNITUDE_SCALE_PX
                            )
                            yield target_frame, frame_id

                    input_count, width, height = write_video(
                        input_frames(),
                        input_video,
                        sequence.fps,
                        crf=INPUT_VIDEO_CRF,
                        pixel_format=INPUT_VIDEO_PIXEL_FORMAT,
                    )
                    target_count, target_width, target_height = write_video(
                        target_frames(),
                        target_video,
                        sequence.fps,
                        crf=TARGET_VIDEO_CRF,
                        pixel_format=TARGET_VIDEO_PIXEL_FORMAT,
                    )
                    if (
                        (width, height) != (sequence.width, sequence.height)
                        or (target_width, target_height) != (sequence.width, sequence.height)
                        or input_count != target_count + 1
                    ):
                        raise ValueError("encoded media violates approved N-to-N-1 relationship")

                    def round_trip_references():
                        for frame_id in sequence.flow_frame_ids:
                            flow, invalid = _read_flow_and_invalid(sequence, frame_id)
                            valid_flow = flow.copy()
                            valid_flow[invalid] = 0.0
                            yield render_flow_hsv(valid_flow, invalid, MAGNITUDE_SCALE_PX), invalid, frame_id

                    round_trip = validate_flow_round_trip(target_video, round_trip_references())
                    metadata = {
                        "schema_version": "1.2",
                        "sample_id": sample_id,
                        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                        "source": _source_metadata(sequence),
                        "media": {
                            "input": {"file": "input_video.mp4", "width": width, "height": height, "fps": sequence.fps, "num_frames": input_count},
                            "target": {"file": "target_video.mp4", "width": width, "height": height, "fps": sequence.fps, "num_frames": target_count},
                        },
                        "pipeline": {
                            "name": TASK_NAME,
                            "version": PIPELINE_VERSION,
                            "commit": self.config.pipeline_commit,
                        },
                        "optional": _optional_metadata(
                            sequence,
                            magnitude_max,
                            invalid_pixels,
                            round_trip["boundary_risk_pixels"],
                        ),
                        "identity": {"sample_fingerprint": ""},
                    }
                    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
                    written = write_sample(
                        TaskSample(sample_id, input_video, target_video, PROMPT, metadata), output_root
                    )
                validate_sample(written, self.config.pipeline_commit)
                observed_input = video_metadata(written / "input_video.mp4")
                observed_target = video_metadata(written / "target_video.mp4")
                if observed_input["num_frames"] != observed_target["num_frames"] + 1:
                    raise RuntimeError("decoded media violates N-to-N-1 relationship")
                outputs.append(written)
                print(
                    f"generated {sample_id} from {sequence.stable_key}; "
                    f"round_trip={json.dumps(round_trip, sort_keys=True)}"
                )
        finally:
            for sequence in sequences:
                sequence.close()
        if not outputs and candidates:
            raise RuntimeError("No samples were generated")
        return outputs

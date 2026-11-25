"""Workflow 3.5 implementation for Task_327."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from core.base import TaskSample, probe_video, validate_sample, write_sample

from .catalog import Candidate, build_candidates, validate_official_catalog
from .config import (
    DEFAULT_PROMPT,
    FPS,
    MIN_TAIL_SIZE,
    OUTPUT_SIZE,
    PIPELINE_VERSION,
    RAW_S3_URI,
    SHARED_RAW_CATALOG_S3_URI,
    SHARED_RAW_SCENES_S3_URI,
    SOURCE_DATASET,
    SPLIT_ORDER,
    TASK_ID,
    TASK_NAME,
    WINDOW_SIZE,
)
from .render import UnusableWindowError, render_window, write_video_pair
from .sources import HypersimSource, download_raw_catalog

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class PipelineConfig:
    source_root: str
    output_root: Path
    pipeline_commit: str
    split_csv: Path | None = None
    num_samples: int | None = None
    candidate_indices: tuple[int, ...] | None = None
    strict_catalog: bool = True

    def validate(self) -> None:
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.candidate_indices is not None:
            raise ValueError("num_samples and candidate_indices are mutually exclusive")
        if self.candidate_indices is not None and (
            not self.candidate_indices
            or len(set(self.candidate_indices)) != len(self.candidate_indices)
            or any(index < 0 for index in self.candidate_indices)
        ):
            raise ValueError("candidate_indices must be non-negative and unique")
        if not self.source_root.strip():
            raise ValueError("source_root must be non-empty")
        if not FULL_COMMIT.fullmatch(self.pipeline_commit):
            raise ValueError("pipeline_commit must be a full lowercase commit SHA")


def _decode_count(path: Path) -> int:
    return int(probe_video(path)["num_frames"])


def _stream_metadata(path: Path) -> dict:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        return next(reader)
    finally:
        reader.close()


def _decoded_frame_std_min(path: Path) -> float:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(reader)
        width, height = metadata["source_size"]
        minimum = None
        for frame in reader:
            values = np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3)
            observed = float(values.std())
            minimum = observed if minimum is None else min(minimum, observed)
    finally:
        reader.close()
    if minimum is None:
        raise ValueError("decoded video contains no frames")
    return minimum


def _source_uri(candidate: Candidate) -> str:
    return (
        f"{RAW_S3_URI}scenes/{candidate.scene}/images"
        f"#{candidate.camera}/{candidate.start_frame:04d}-{candidate.end_frame:04d}"
    )


def _expected_window(candidate: Candidate) -> dict:
    return {
        "scene": candidate.scene,
        "camera": candidate.camera,
        "start_frame": candidate.start_frame,
        "end_frame": candidate.end_frame,
        "num_frames": len(candidate.frames),
        "contiguous_run_start_frame": candidate.run_start,
        "contiguous_run_end_frame": candidate.run_end,
    }


def _raw_dependencies(candidate: Candidate) -> dict:
    base = f"{candidate.scene}/images/scene_{candidate.camera}"
    frames = f"frame.{candidate.start_frame:04d}-{candidate.end_frame:04d}"
    return {
        "catalog": SHARED_RAW_CATALOG_S3_URI,
        "color": f"{SHARED_RAW_SCENES_S3_URI}{base}_final_hdf5#{frames}.color.hdf5",
        "render_entity_id": (
            f"{SHARED_RAW_SCENES_S3_URI}{base}_geometry_hdf5#"
            f"{frames}.render_entity_id.hdf5"
        ),
        "diffuse_reflectance": (
            f"{RAW_S3_URI}scenes/{base}_final_hdf5#"
            f"{frames}.diffuse_reflectance.hdf5"
        ),
    }


def validate_task_sample(
    path: Path,
    *,
    expected_commit: str,
    expected_candidate: Candidate | None = None,
    expected_sample_index: int | None = None,
) -> None:
    metadata = validate_sample(path, expected_commit=expected_commit)
    prompt = (path / "prompt.txt").read_text(encoding="utf-8")
    if prompt != DEFAULT_PROMPT + "\n":
        raise ValueError("prompt bytes do not match the frozen task-wide prompt")
    if metadata["task"] != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": "v2v",
    }:
        raise ValueError("metadata task does not match Task_327")
    if metadata["pipeline"] != {
        "name": TASK_NAME,
        "version": PIPELINE_VERSION,
        "commit": expected_commit,
    }:
        raise ValueError("metadata pipeline identity does not match this build")
    source = metadata["source"]
    if source["dataset"] != SOURCE_DATASET or source["split"] not in SPLIT_ORDER:
        raise ValueError("metadata source dataset or split is invalid")
    input_media = metadata["media"]["input"]
    target_media = metadata["media"]["target"]
    timing_keys = ("width", "height", "fps", "num_frames")
    if any(input_media[key] != target_media[key] for key in timing_keys):
        raise ValueError("input and target geometry/timing must match exactly")
    if (
        input_media["width"] != OUTPUT_SIZE[0]
        or input_media["height"] != OUTPUT_SIZE[1]
        or abs(float(input_media["fps"]) - FPS) > 0.01
    ):
        raise ValueError("media violates output geometry or FPS")
    optional = metadata["optional"]
    if tuple(optional) != (
        "window",
        "raw_dependencies",
        "tone_mapping",
        "target_encoding",
    ):
        raise ValueError("Task_327 optional metadata keys are not canonical")
    window = optional["window"]
    if tuple(window) != (
        "scene",
        "camera",
        "start_frame",
        "end_frame",
        "num_frames",
        "contiguous_run_start_frame",
        "contiguous_run_end_frame",
    ):
        raise ValueError("Task_327 window metadata keys are not canonical")
    if window["num_frames"] != input_media["num_frames"]:
        raise ValueError("window and media frame counts differ")
    raw_dependencies = optional["raw_dependencies"]
    if tuple(raw_dependencies) != (
        "catalog",
        "color",
        "render_entity_id",
        "diffuse_reflectance",
    ) or any(not uri.startswith("s3://") for uri in raw_dependencies.values()):
        raise ValueError("Task_327 Raw dependency lineage is not canonical")
    if not MIN_TAIL_SIZE <= window["num_frames"] <= WINDOW_SIZE:
        raise ValueError("window length is outside the frozen range")
    if window["end_frame"] - window["start_frame"] + 1 != window["num_frames"]:
        raise ValueError("window frame IDs are not contiguous")
    if not (
        window["contiguous_run_start_frame"]
        <= window["start_frame"]
        <= window["end_frame"]
        <= window["contiguous_run_end_frame"]
    ):
        raise ValueError("window lies outside its declared contiguous run")
    if (
        window["num_frames"] < WINDOW_SIZE
        and window["end_frame"] != window["contiguous_run_end_frame"]
    ):
        raise ValueError("a retained tail must end at its contiguous-run boundary")
    expected_source_id = (
        f"{window['scene']}/{window['camera']}/"
        f"{window['start_frame']:04d}-{window['end_frame']:04d}"
    )
    if source["sample_id"] != expected_source_id:
        raise ValueError("source sample ID does not match the declared window")
    tone = optional["tone_mapping"]
    if tuple(tone) != (
        "exposure_scale",
        "source_valid_pixel_percent",
        "input_clipped_channel_percent_mean",
        "input_clipped_channel_percent_max",
    ):
        raise ValueError("tone-mapping metadata keys are not canonical")
    if tone["exposure_scale"] <= 0:
        raise ValueError("exposure scale must be positive")
    for key in tuple(tone)[1:]:
        if not 0 <= tone[key] <= 100:
            raise ValueError(f"tone-mapping statistic outside [0, 100]: {key}")
    target = optional["target_encoding"]
    if tuple(target) != (
        "representation",
        "valid_pixel_percent",
        "out_of_range_channel_percent",
    ) or target["representation"] != "linear_rgb_clip_0_1_to_uint8":
        raise ValueError("target encoding metadata is not canonical")
    for key in ("valid_pixel_percent", "out_of_range_channel_percent"):
        if not 0 <= target[key] <= 100:
            raise ValueError(f"target statistic outside [0, 100]: {key}")
    if (expected_candidate is None) != (expected_sample_index is None):
        raise ValueError("candidate and sample index must be provided together")
    if expected_candidate is not None and expected_sample_index is not None:
        expected_sample_id = f"{TASK_ID}_{TASK_NAME}_{expected_sample_index:09d}"
        if metadata["sample_id"] != expected_sample_id:
            raise ValueError("sample ID does not match deterministic candidate index")
        if source != {
            "dataset": SOURCE_DATASET,
            "split": expected_candidate.split,
            "sample_id": expected_candidate.source_id,
            "uri": _source_uri(expected_candidate),
        }:
            raise ValueError("source identity does not match deterministic candidate")
        if window != _expected_window(expected_candidate):
            raise ValueError("window identity does not match deterministic candidate")
        if raw_dependencies != _raw_dependencies(expected_candidate):
            raise ValueError("Raw dependencies do not match deterministic candidate")
    stream_contract = {
        "input": ("h264", "yuv444p"),
        "target": ("h264", "yuv444p"),
    }
    for role, (codec, pixel_format) in stream_contract.items():
        if _decode_count(path / f"{role}_video.mp4") != input_media["num_frames"]:
            raise ValueError(f"{role} video does not decode completely")
        stream = _stream_metadata(path / f"{role}_video.mp4")
        if (
            stream.get("codec") != codec
            or not str(stream.get("pix_fmt", "")).startswith(pixel_format)
            or tuple(stream.get("source_size", ())) != OUTPUT_SIZE
            or abs(float(stream.get("fps", 0.0)) - FPS) > 0.01
        ):
            raise ValueError(f"{role} stream violates codec contract")


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        config.validate()

    def run(self) -> list[Path]:
        with tempfile.TemporaryDirectory(prefix="task327-catalog-") as temporary:
            split_csv = self.config.split_csv
            if split_csv is None:
                split_csv = download_raw_catalog(
                    Path(temporary) / "metadata_images_split_scene_v1.csv"
                )
            candidates, catalog_stats = build_candidates(split_csv)
            if self.config.strict_catalog:
                validate_official_catalog(catalog_stats)
            indexed = list(enumerate(candidates))
            if self.config.candidate_indices is not None:
                requested = set(self.config.candidate_indices)
                available = {index for index, _ in indexed}
                if not requested <= available:
                    raise ValueError(
                        "candidate indices outside catalog: "
                        f"{sorted(requested - available)}"
                    )
                indexed = [item for item in indexed if item[0] in requested]
            if self.config.num_samples is not None:
                indexed = indexed[: self.config.num_samples]
            return self._run_candidates(indexed)

    def _run_candidates(self, indexed: list[tuple[int, Candidate]]) -> list[Path]:
        output_root = Path(self.config.output_root).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        outputs: list[Path] = []
        source: HypersimSource | None = None
        try:
            for sample_index, candidate in indexed:
                sample_id = f"{TASK_ID}_{TASK_NAME}_{sample_index:09d}"
                sample_dir = output_root / sample_id
                if sample_dir.exists():
                    validate_task_sample(
                        sample_dir,
                        expected_commit=self.config.pipeline_commit,
                        expected_candidate=candidate,
                        expected_sample_index=sample_index,
                    )
                    outputs.append(sample_dir)
                    print(f"skipped valid {sample_id}")
                    continue
                if source is None:
                    source = HypersimSource(self.config.source_root)
                raw_frames = [
                    source.read_frame(candidate.scene, candidate.camera, frame)
                    for frame in candidate.frames
                ]
                try:
                    input_frames, target_frames, render_stats = render_window(raw_frames)
                except UnusableWindowError as error:
                    print(
                        f"excluded unusable {sample_id} from "
                        f"{candidate.source_id}: {error}"
                    )
                    continue
                with tempfile.TemporaryDirectory(prefix="task327-") as temporary:
                    temporary_root = Path(temporary)
                    input_video = temporary_root / "input_video.mp4"
                    target_video = temporary_root / "target_video.mp4"
                    frame_count = write_video_pair(
                        input_frames, target_frames, input_video, target_video
                    )
                    if frame_count != len(candidate.frames):
                        raise ValueError("rendered pair has an unexpected frame count")
                    if _decoded_frame_std_min(target_video) < 0.5:
                        print(
                            f"excluded unusable {sample_id} from "
                            f"{candidate.source_id}: encoded target has blank frame"
                        )
                        continue
                    status, written = write_sample(
                        TaskSample(
                            sample_id=sample_id,
                            input_video=input_video,
                            target_video=target_video,
                            prompt=DEFAULT_PROMPT,
                            task={
                                "id": TASK_ID,
                                "name": TASK_NAME,
                                "modality": "v2v",
                            },
                            source={
                                "dataset": SOURCE_DATASET,
                                "split": candidate.split,
                                "sample_id": candidate.source_id,
                                "uri": _source_uri(candidate),
                            },
                            pipeline={
                                "name": TASK_NAME,
                                "version": PIPELINE_VERSION,
                                "commit": self.config.pipeline_commit,
                            },
                            optional={
                                "window": _expected_window(candidate),
                                "raw_dependencies": _raw_dependencies(candidate),
                                "tone_mapping": {
                                    "exposure_scale": round(
                                        render_stats.exposure_scale, 12
                                    ),
                                    "source_valid_pixel_percent": round(
                                        render_stats.source_valid_pixel_percent, 8
                                    ),
                                    "input_clipped_channel_percent_mean": round(
                                        render_stats.input_clipped_channel_percent_mean, 8
                                    ),
                                    "input_clipped_channel_percent_max": round(
                                        render_stats.input_clipped_channel_percent_max, 8
                                    ),
                                },
                                "target_encoding": {
                                    "representation": "linear_rgb_clip_0_1_to_uint8",
                                    "valid_pixel_percent": round(
                                        render_stats.target_valid_pixel_percent, 8
                                    ),
                                    "out_of_range_channel_percent": round(
                                        render_stats.target_out_of_range_channel_percent, 8
                                    ),
                                },
                            },
                        ),
                        output_root,
                    )
                if status != "written":
                    raise ValueError("new destination unexpectedly resume-skipped")
                validate_task_sample(
                    written,
                    expected_commit=self.config.pipeline_commit,
                    expected_candidate=candidate,
                    expected_sample_index=sample_index,
                )
                outputs.append(written)
                print(f"generated {sample_id} from {candidate.source_id}")
        finally:
            if source is not None:
                source.close()
        return outputs

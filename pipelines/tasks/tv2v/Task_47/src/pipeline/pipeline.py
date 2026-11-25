"""Canonical Task 47 four-file sample generator."""
from __future__ import annotations

import itertools
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from core.base import compute_sample_fingerprint

from .catalog import Candidate, load_candidates
from .codec import (
    FfmpegWriter,
    encode_depth_rgb,
    probe_video,
    render_depth_visualization,
)
from .config import DEFAULT_PROMPT, PIPELINE_VERSION, TASK_ID, TASK_NAME, PipelineConfig
from .sources import RawStore, load_sequence
from .sample_io import TaskSample, validate_sample, video_metadata, write_sample


class TaskPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.candidates = load_candidates(config.ledger)
        self.store = RawStore(config.raw_root)

    def selected_candidates(self) -> tuple[Candidate, ...]:
        if self.config.candidate_indices is not None:
            maximum = len(self.candidates) - 1
            if any(value > maximum for value in self.config.candidate_indices):
                raise ValueError(f"candidate index exceeds maximum {maximum}")
            return tuple(self.candidates[value] for value in self.config.candidate_indices)
        if self.config.num_samples is not None:
            return self.candidates[: self.config.num_samples]
        return self.candidates

    def _expected_existing(self, candidate: Candidate) -> None:
        destination = self.config.output_root / candidate.sample_id
        validate_sample(
            destination,
            expected_commit=self.config.generation_commit,
        )
        metadata = json.loads((destination / "metadata.json").read_text())
        expected_source_id = f"{candidate.dataset}:{candidate.source_id}"
        expected_source_id += (
            f":segment={candidate.segment_index:04d}-of-{candidate.segment_count:04d}"
        )
        if metadata["source"]["sample_id"] != expected_source_id:
            raise ValueError(f"existing sample has wrong source identity: {destination}")
        optional = metadata["optional"]
        if optional.get("candidate_index") != candidate.index:
            raise ValueError(f"existing sample has wrong candidate index: {destination}")
        if optional.get("source_candidate_index") != candidate.source_candidate_index:
            raise ValueError(
                f"existing sample has wrong source candidate index: {destination}"
            )
        expected_segment = {
            "index": candidate.segment_index,
            "count": candidate.segment_count,
            "frame_start_inclusive": candidate.frame_start,
            "frame_end_exclusive": candidate.frame_end,
            "source_frame_count": candidate.source_paired_frames,
        }
        if optional.get("source_segment") != expected_segment:
            raise ValueError(f"existing sample has wrong source segment: {destination}")
        if optional.get("camera_view") != candidate.camera_view:
            raise ValueError(f"existing sample has wrong camera view: {destination}")
        if (destination / "prompt.txt").read_text() != DEFAULT_PROMPT + "\n":
            raise ValueError(f"existing sample has wrong prompt: {destination}")
        target_probe = probe_video(destination / "target_video.mp4")
        if (
            target_probe.get("codec_name") != "h264"
            or target_probe.get("profile") != "High"
            or target_probe.get("pix_fmt") != "yuv420p"
        ):
            raise ValueError(f"existing sample has non-canonical target codec: {destination}")
        if optional.get("depth_visualization") != {
            "normalization": "per-clip log depth over valid minimum-to-maximum",
            "color_map": "TURBO",
            "near": "dark purple/blue",
            "far": "dark red",
            "invalid": "black",
        }:
            raise ValueError(f"existing sample has wrong depth legend: {destination}")

    @staticmethod
    def _candidate_for_frame(
        candidates: tuple[Candidate, ...], frame_index: int, start_index: int
    ) -> tuple[Candidate | None, int]:
        while (
            start_index < len(candidates)
            and frame_index >= candidates[start_index].frame_end
        ):
            start_index += 1
        if start_index == len(candidates):
            return None, start_index
        candidate = candidates[start_index]
        if candidate.frame_start <= frame_index < candidate.frame_end:
            return candidate, start_index
        return None, start_index

    def _generate_group(self, candidates: tuple[Candidate, ...]) -> list[Path]:
        """Generate selected segments from one source using exactly two source passes."""
        candidates = tuple(sorted(candidates, key=lambda value: value.frame_start))
        representative = candidates[0]
        sequence = load_sequence(self.store, representative)
        if abs(sequence.fps - representative.source_fps) > 1e-6:
            raise ValueError(
                f"source FPS drift for {representative.source_id}: "
                f"{sequence.fps} != {representative.source_fps}"
            )
        statistics = {
            candidate.index: {
                "frame_count": 0,
                "valid_pixels": 0,
                "invalid_pixels": 0,
                "min_depth_mm": None,
                "max_depth_mm": None,
            }
            for candidate in candidates
        }
        group_index = 0
        for frame_index, frame in enumerate(
            itertools.islice(sequence.frames, candidates[-1].frame_end)
        ):
            candidate, group_index = self._candidate_for_frame(
                candidates, frame_index, group_index
            )
            if candidate is None:
                continue
            values = statistics[candidate.index]
            encoded = encode_depth_rgb(frame.depth_m, frame.valid)
            quantized = (
                (encoded[..., 0].astype("uint32") << 16)
                | (encoded[..., 1].astype("uint32") << 8)
                | encoded[..., 2].astype("uint32")
            )
            positive = quantized[quantized > 0]
            if positive.size:
                observed_min = int(positive.min())
                observed_max = int(positive.max())
                minimum = values["min_depth_mm"]
                maximum = values["max_depth_mm"]
                values["min_depth_mm"] = (
                    observed_min if minimum is None else min(minimum, observed_min)
                )
                values["max_depth_mm"] = (
                    observed_max if maximum is None else max(maximum, observed_max)
                )
            frame_valid_pixels = int(frame.valid.sum())
            values["valid_pixels"] += frame_valid_pixels
            values["invalid_pixels"] += int(frame.valid.size - frame_valid_pixels)
            values["frame_count"] += 1
        for candidate in candidates:
            values = statistics[candidate.index]
            if (
                values["frame_count"] != candidate.segment_frames
                or values["min_depth_mm"] is None
                or values["max_depth_mm"] is None
            ):
                raise ValueError(f"invalid depth statistics for {candidate.source_id}")

        render_sequence = load_sequence(self.store, representative)
        temporary_directories = {
            candidate.index: tempfile.TemporaryDirectory(prefix=f"{candidate.sample_id}-")
            for candidate in candidates
        }
        media: dict[int, dict[str, object]] = {}
        active_candidate: Candidate | None = None
        input_writer: FfmpegWriter | None = None
        target_writer: FfmpegWriter | None = None
        group_index = 0
        try:
            for frame_index, frame in enumerate(
                itertools.islice(render_sequence.frames, candidates[-1].frame_end)
            ):
                candidate, group_index = self._candidate_for_frame(
                    candidates, frame_index, group_index
                )
                if candidate is None:
                    continue
                if active_candidate != candidate:
                    if input_writer is not None and target_writer is not None:
                        input_writer.close()
                        target_writer.close()
                    height, width = frame.rgb.shape[:2]
                    temporary = Path(temporary_directories[candidate.index].name)
                    input_path = temporary / "input_video.mp4"
                    target_path = temporary / "target_video.mp4"
                    input_writer = FfmpegWriter(
                        input_path, width, height, render_sequence.fps, target=False
                    )
                    target_writer = FfmpegWriter(
                        target_path, width, height, render_sequence.fps, target=False
                    )
                    media[candidate.index] = {
                        "input_path": input_path,
                        "target_path": target_path,
                        "height": height,
                        "width": width,
                        "frame_count": 0,
                    }
                    active_candidate = candidate
                current = media[candidate.index]
                height = int(current["height"])
                width = int(current["width"])
                if frame.rgb.shape != (height, width, 3):
                    raise ValueError("Input geometry changes within sequence")
                if frame.depth_m.shape != (height, width):
                    raise ValueError("Target geometry changes within sequence")
                values = statistics[candidate.index]
                rendered = render_depth_visualization(
                    frame.depth_m,
                    frame.valid,
                    int(values["min_depth_mm"]),
                    int(values["max_depth_mm"]),
                )
                input_writer.write(frame.rgb)
                target_writer.write(rendered)
                current["frame_count"] = int(current["frame_count"]) + 1
            if input_writer is not None and target_writer is not None:
                input_writer.close()
                target_writer.close()
                input_writer = target_writer = None

            outputs = []
            for candidate in candidates:
                values = statistics[candidate.index]
                current = media[candidate.index]
                rendered_frame_count = int(current["frame_count"])
                if rendered_frame_count != candidate.segment_frames:
                    raise ValueError(
                        f"rendered {rendered_frame_count} frames, expected "
                        f"{candidate.segment_frames}"
                    )
                input_path = Path(current["input_path"])
                target_path = Path(current["target_path"])
                target_probe = probe_video(target_path)
                if (
                    target_probe.get("codec_name") != "h264"
                    or target_probe.get("profile") != "High"
                    or target_probe.get("pix_fmt") != "yuv420p"
                ):
                    raise ValueError(f"non-canonical target codec: {target_probe}")
                input_media = video_metadata(input_path)
                target_media = video_metadata(target_path)
                if input_media != target_media:
                    raise ValueError("Input and Target media properties differ")

                optional = {
                    "candidate_index": candidate.index,
                    "source_candidate_index": candidate.source_candidate_index,
                    "source_segment": {
                        "index": candidate.segment_index,
                        "count": candidate.segment_count,
                        "frame_start_inclusive": candidate.frame_start,
                        "frame_end_exclusive": candidate.frame_end,
                        "source_frame_count": candidate.source_paired_frames,
                    },
                    **render_sequence.optional,
                    "minimum_valid_depth_mm": values["min_depth_mm"],
                    "maximum_valid_depth_mm": values["max_depth_mm"],
                    "valid_pixel_count": values["valid_pixels"],
                    "invalid_pixel_count": values["invalid_pixels"],
                    "depth_visualization": {
                        "normalization": "per-clip log depth over valid minimum-to-maximum",
                        "color_map": "TURBO",
                        "near": "dark purple/blue",
                        "far": "dark red",
                        "invalid": "black",
                    },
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
                        "split": render_sequence.split,
                        "sample_id": (
                            f"{candidate.dataset}:{candidate.source_id}:"
                            f"segment={candidate.segment_index:04d}-of-"
                            f"{candidate.segment_count:04d}"
                        ),
                        "uri": (
                            f"{render_sequence.source_uri}"
                            f"{'&' if '#' in render_sequence.source_uri else '#'}"
                            f"frame_start={candidate.frame_start}"
                            f"&frame_end={candidate.frame_end}"
                        ),
                    },
                    "media": {
                        "input": {"file": "input_video.mp4", **input_media},
                        "target": {"file": "target_video.mp4", **target_media},
                    },
                    "pipeline": {
                        "name": TASK_NAME,
                        "version": PIPELINE_VERSION,
                        "commit": self.config.generation_commit,
                    },
                    "optional": optional,
                    "identity": {"sample_fingerprint": ""},
                }
                metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
                outputs.append(
                    write_sample(
                        TaskSample(
                            sample_id=candidate.sample_id,
                            input_video=input_path,
                            target_video=target_path,
                            prompt=DEFAULT_PROMPT,
                            metadata=metadata,
                        ),
                        self.config.output_root,
                        expected_commit=self.config.generation_commit,
                    )
                )
            return outputs
        finally:
            if input_writer is not None:
                input_writer.close()
            if target_writer is not None:
                target_writer.close()
            for directory in temporary_directories.values():
                directory.cleanup()

    def run(self) -> list[Path]:
        selected = self.selected_candidates()
        groups: dict[int, list[Candidate]] = defaultdict(list)
        for candidate in selected:
            groups[candidate.source_candidate_index].append(candidate)
        outputs_by_index: dict[int, Path] = {}
        for candidates in groups.values():
            missing = []
            for candidate in candidates:
                destination = self.config.output_root / candidate.sample_id
                if destination.exists():
                    self._expected_existing(candidate)
                    outputs_by_index[candidate.index] = destination
                else:
                    missing.append(candidate)
            if missing:
                generated = self._generate_group(tuple(missing))
                outputs_by_index.update(
                    (candidate.index, output)
                    for candidate, output in zip(missing, generated, strict=True)
                )
        return [outputs_by_index[candidate.index] for candidate in selected]

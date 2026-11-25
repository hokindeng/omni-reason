"""Task 308 deterministic selection, rendering, packaging, and per-frame QA."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import (
    EXPECTED_SAMPLE_FILES,
    MAX_OUTSIDE_OVERLAY_RGB_ERROR,
    MAX_RENDER_RGB_ERROR,
    OUTPUT_FPS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    OVERLAY_SPEC_VERSION,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    PipelineConfig,
)
from .render import (
    NativeFrameDecoder,
    RawVideoEncoder,
    SourceMediaFacts,
    draw_overlay,
    map_cycles,
    normalize_frame,
    output_frame_count,
    overlay_layout,
    overlay_mask,
    probe_output,
    probe_source,
    selected_source_indices,
    state_for_frame,
)
from .source import Candidate, RepCountSource


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_new(path: Path, value: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())


class Task308Pipeline:
    def __init__(self, config: PipelineConfig, source: RepCountSource):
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

    def candidates(self) -> tuple[Candidate, ...]:
        return self.source.candidates()

    @staticmethod
    def select(
        candidates: tuple[Candidate, ...],
        *,
        num_samples: int | None = None,
        sample_indices: tuple[int, ...] | None = None,
        all_samples: bool = False,
    ) -> tuple[Candidate, ...]:
        choices = sum(
            value is not None and value is not False
            for value in (num_samples, sample_indices, all_samples)
        )
        if choices != 1:
            raise ValueError(
                "Select exactly one of num_samples, sample_indices, or all_samples"
            )
        if num_samples is not None:
            if not 0 < num_samples <= len(candidates):
                raise ValueError("num_samples is outside the candidate inventory")
            return candidates[:num_samples]
        if sample_indices is not None:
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
            return tuple(by_ordinal[index] for index in sorted(sample_indices))
        return candidates

    def inventory_report(self) -> dict[str, Any]:
        report = self.source.inventory_report()
        report["prompt_sha256"] = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
        report["normalization"] = {
            "width": OUTPUT_WIDTH,
            "height": OUTPUT_HEIGHT,
            "fps": OUTPUT_FPS,
            "crop": False,
            "padding": "symmetric black",
            "source_frame_sampling": "floor(j * source_num_frames / output_num_frames)",
            "boundary_mapping": (
                "min(ceil(label/source_num_frames*output_num_frames), "
                "output_num_frames-1)"
            ),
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
                raise FileExistsError(f"Refusing to overwrite different report: {path}")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_new(path, payload)

    def _facts(
        self,
        candidate: Candidate,
    ) -> tuple[SourceMediaFacts, int, tuple[int, ...], tuple[Any, ...]]:
        source_media = probe_source(self.config.ffprobe, candidate.video_path)
        frames = output_frame_count(source_media)
        indices = selected_source_indices(source_media.num_frames, frames)
        cycles = map_cycles(
            candidate.cycles,
            source_frames=source_media.num_frames,
            output_frames=frames,
        )
        return source_media, frames, indices, cycles

    @staticmethod
    def _trace_digest(output_frames: int, cycles: tuple[Any, ...]) -> str:
        trace = []
        for frame_index in range(output_frames):
            state = state_for_frame(frame_index, cycles)
            trace.append(
                {
                    "frame": frame_index,
                    "count": state.count,
                    "active_cycle_index": state.active_cycle_index,
                    "progress": (
                        None if state.progress is None else round(state.progress, 12)
                    ),
                }
            )
        return hashlib.sha256(_canonical_bytes(trace)).hexdigest()

    def _metadata(
        self,
        candidate: Candidate,
        source_media: SourceMediaFacts,
        output_frames: int,
        source_indices: tuple[int, ...],
        cycles: tuple[Any, ...],
    ) -> dict[str, Any]:
        layout = overlay_layout()
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {
                "id": TASK_ID,
                "name": TASK_NAME,
                "modality": TASK_MODALITY,
            },
            "source": {
                "dataset": "RepCount Part-A",
                "split": candidate.split,
                "sample_id": candidate.source_sample_id,
                "uri": f"{self.config.raw_s3_prefix}/RepCountA.tar.gz",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": OUTPUT_WIDTH,
                    "height": OUTPUT_HEIGHT,
                    "fps": OUTPUT_FPS,
                    "num_frames": output_frames,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": OUTPUT_WIDTH,
                    "height": OUTPUT_HEIGHT,
                    "fps": OUTPUT_FPS,
                    "num_frames": output_frames,
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "optional": {
                "source_video_id": candidate.video_name,
                "action_class": candidate.action_class,
                "canonical_action_class": candidate.canonical_action_class,
                "source_video_bytes": candidate.video_path.stat().st_size,
                "source_video_sha256": _sha256_file(candidate.video_path),
                "source_width": source_media.width,
                "source_height": source_media.height,
                "source_fps": source_media.fps,
                "source_fps_fraction": source_media.fps_fraction,
                "source_num_frames": source_media.num_frames,
                "normalization": {
                    "width": OUTPUT_WIDTH,
                    "height": OUTPUT_HEIGHT,
                    "fps": OUTPUT_FPS,
                    "crop": False,
                    "padding_rgb": [0, 0, 0],
                    "selected_source_indices_sha256": hashlib.sha256(
                        _canonical_bytes(source_indices)
                    ).hexdigest(),
                },
                "total_repetitions": len(cycles),
                "cycles": [
                    {
                        "source_start": cycle.source_start,
                        "source_end": cycle.source_end,
                        "output_start": cycle.output_start,
                        "output_end": cycle.output_end,
                    }
                    for cycle in cycles
                ],
                "count_increment_frames": [
                    cycle.output_end for cycle in cycles
                ],
                "render_trace_sha256": self._trace_digest(output_frames, cycles),
                "overlay": {
                    "spec_version": OVERLAY_SPEC_VERSION,
                    "position": "bottom-center",
                    "allowed_rectangle_xyxy": [
                        layout.left,
                        layout.top,
                        layout.right,
                        layout.bottom,
                    ],
                    "counter_transition_tolerance_frames": 0,
                    "idle_ring_text": "—",
                    "active_progress": "linear over mapped GT start/end",
                },
            },
            "identity": {
                "sample_fingerprint": "",
            },
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        return metadata

    def _encode(
        self,
        candidate: Candidate,
        source_media: SourceMediaFacts,
        source_indices: tuple[int, ...],
        cycles: tuple[Any, ...],
        input_path: Path,
        target_path: Path,
    ) -> None:
        input_encoder = RawVideoEncoder(self.config.ffmpeg, input_path)
        target_encoder = RawVideoEncoder(self.config.ffmpeg, target_path)
        positions: dict[int, list[int]] = {}
        for output_index, source_index in enumerate(source_indices):
            positions.setdefault(source_index, []).append(output_index)
        written = 0
        try:
            for source_index, frame in enumerate(
                NativeFrameDecoder(
                    self.config.ffmpeg,
                    candidate.video_path,
                    source_media,
                )
            ):
                output_positions = positions.get(source_index, [])
                if not output_positions:
                    continue
                normalized = normalize_frame(frame)
                for output_index in output_positions:
                    state = state_for_frame(output_index, cycles)
                    target = draw_overlay(
                        normalized,
                        state=state,
                        total_count=len(cycles),
                    )
                    input_encoder.write(normalized)
                    target_encoder.write(target)
                    written += 1
            if written != len(source_indices):
                raise ValueError(
                    f"Encoded {written} normalized frames; expected {len(source_indices)}"
                )
            input_encoder.finish()
            target_encoder.finish()
        except BaseException:
            input_encoder.terminate()
            target_encoder.terminate()
            raise

    def _validate_media(
        self,
        input_path: Path,
        target_path: Path,
        *,
        cycles: tuple[Any, ...],
        expected_frames: int,
    ) -> dict[str, Any]:
        input_probe = probe_output(self.config.ffprobe, input_path)
        target_probe = probe_output(self.config.ffprobe, target_path)
        expected_probe = {
            "codec_name": "h264",
            "pixel_format": "yuv444p",
            "width": OUTPUT_WIDTH,
            "height": OUTPUT_HEIGHT,
            "fps": OUTPUT_FPS,
            "num_frames": expected_frames,
        }
        for role, probe in (("input", input_probe), ("target", target_probe)):
            for key, expected in expected_probe.items():
                if probe.get(key) != expected:
                    raise ValueError(
                        f"{role} {key} {probe.get(key)!r} != {expected!r}"
                    )
        facts = SourceMediaFacts(
            width=OUTPUT_WIDTH,
            height=OUTPUT_HEIGHT,
            fps_fraction=f"{int(OUTPUT_FPS)}/1",
            fps=OUTPUT_FPS,
            num_frames=expected_frames,
        )
        mask = overlay_mask()
        max_outside = 0
        max_render = 0
        decoded = 0
        input_frames = NativeFrameDecoder(self.config.ffmpeg, input_path, facts)
        target_frames = NativeFrameDecoder(self.config.ffmpeg, target_path, facts)
        for frame_index, pair in enumerate(
            itertools.zip_longest(input_frames, target_frames)
        ):
            input_frame, target_frame = pair
            if input_frame is None or target_frame is None:
                raise ValueError("Input/Target decoded frame counts differ")
            state = state_for_frame(frame_index, cycles)
            expected_target = draw_overlay(
                input_frame,
                state=state,
                total_count=len(cycles),
            )
            difference = np.abs(
                target_frame.astype(np.int16) - input_frame.astype(np.int16)
            )
            outside = int(difference[~mask].max(initial=0))
            render_error = int(
                np.abs(
                    target_frame.astype(np.int16)
                    - expected_target.astype(np.int16)
                ).max(initial=0)
            )
            max_outside = max(max_outside, outside)
            max_render = max(max_render, render_error)
            decoded += 1
        if decoded != expected_frames:
            raise ValueError(f"Decoded {decoded} frames; expected {expected_frames}")
        if max_outside > MAX_OUTSIDE_OVERLAY_RGB_ERROR:
            raise ValueError(
                f"Pixels changed outside overlay: max RGB error {max_outside}"
            )
        if max_render > MAX_RENDER_RGB_ERROR:
            raise ValueError(
                f"Target differs from exact per-frame render: max RGB error {max_render}"
            )
        transitions = [
            frame_index
            for frame_index in range(expected_frames)
            if (
                state_for_frame(frame_index, cycles).count
                != (
                    0
                    if frame_index == 0
                    else state_for_frame(frame_index - 1, cycles).count
                )
            )
        ]
        expected_transitions = [cycle.output_end for cycle in cycles]
        if transitions != expected_transitions:
            raise ValueError(
                f"Counter transitions {transitions} != GT ends {expected_transitions}"
            )
        return {
            "decoded_frames": decoded,
            "max_outside_overlay_rgb_error": max_outside,
            "max_target_render_rgb_error": max_render,
            "count_increment_frames": transitions,
            "gt_cycle_end_frames": expected_transitions,
            "counter_gt_alignment": "PASS",
            "input_probe": input_probe,
            "target_probe": target_probe,
        }

    def _validate_existing(
        self,
        destination: Path,
        metadata: dict[str, Any],
        cycles: tuple[Any, ...],
        expected_frames: int,
    ) -> dict[str, Any]:
        actual = {path.name for path in destination.iterdir()}
        if actual != EXPECTED_SAMPLE_FILES:
            raise FileExistsError(
                f"Existing sample has unexpected package files: {destination}"
            )
        if (destination / "prompt.txt").read_bytes() != PROMPT.encode("utf-8"):
            raise FileExistsError(f"Existing prompt differs: {destination}")
        current = json.loads((destination / "metadata.json").read_text("utf-8"))
        if current != metadata:
            raise FileExistsError(f"Existing metadata differs: {destination}")
        media = self._validate_media(
            destination / "input_video.mp4",
            destination / "target_video.mp4",
            cycles=cycles,
            expected_frames=expected_frames,
        )
        return {"status": "SKIPPED_EXACT", "media": media}

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        source_media, frames, indices, cycles = self._facts(candidate)
        metadata = self._metadata(
            candidate,
            source_media,
            frames,
            indices,
            cycles,
        )
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            result = self._validate_existing(destination, metadata, cycles, frames)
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
            self._encode(
                candidate,
                source_media,
                indices,
                cycles,
                input_path,
                target_path,
            )
            media = self._validate_media(
                input_path,
                target_path,
                cycles=cycles,
                expected_frames=frames,
            )
            _write_new(sample / "prompt.txt", PROMPT.encode("utf-8"))
            _write_new(
                sample / "metadata.json",
                json.dumps(
                    metadata,
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8") + b"\n",
            )
            if {path.name for path in sample.iterdir()} != EXPECTED_SAMPLE_FILES:
                raise ValueError("Generated sample package is not canonical")
            self.config.output_root.mkdir(parents=True, exist_ok=True)
            os.rename(sample, destination)
        return {
            "status": "CREATED",
            "sample_id": candidate.sample_id,
            "source_sample_id": candidate.source_sample_id,
            "output": str(destination),
            "media": media,
            "files": {
                name: {
                    "bytes": (destination / name).stat().st_size,
                    "sha256": _sha256_file(destination / name),
                }
                for name in sorted(EXPECTED_SAMPLE_FILES)
            },
        }

    def generate(self, candidates: Iterable[Candidate]) -> tuple[dict[str, Any], ...]:
        return tuple(self.generate_one(candidate) for candidate in candidates)

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import tempfile
import zipfile
from collections import Counter
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterable

from PIL import Image, ImageDraw

from core.base import TaskSample, media_info, sample_fingerprint, validate_sample, write_sample

from .config import (
    DATASET_URI,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    TASK_ID,
    TASK_NAME,
    PipelineConfig,
)
from .s3_zip import reader_for_uri


def natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


@dataclass(frozen=True)
class FrameAnnotation:
    image_name: str
    visibility: int
    x: float | None
    y: float | None


@dataclass(frozen=True)
class Candidate:
    clip_path: str
    start: int
    rows: tuple[FrameAnnotation, ...]
    exclusion_reason: str | None = None

    @property
    def source_id(self) -> str:
        clip = self.clip_path.removeprefix("Dataset/")
        return f"{clip}:frames-{self.start + 1}-{self.start + len(self.rows)}"


class DatasetArchive(AbstractContextManager["DatasetArchive"]):
    """Uniform read-only access to an extracted TrackNet tree or its S3 ZIP."""

    def __init__(self, dataset_root: Path | None = None, dataset_uri: str = DATASET_URI) -> None:
        self.root = Path(dataset_root) if dataset_root else None
        self.dataset_uri = dataset_uri
        self._zip: zipfile.ZipFile | None = None
        self._reader = None
        self._names: set[str] = set()

    def __enter__(self) -> "DatasetArchive":
        if self.root:
            if not self.root.is_dir():
                raise FileNotFoundError(self.root)
            return self
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError("boto3 is required to read the approved S3 TrackNet ZIP") from exc
        self._reader = reader_for_uri(boto3.client("s3"), self.dataset_uri)
        self._zip = zipfile.ZipFile(self._reader)
        self._names = set(self._zip.namelist())
        return self

    def __exit__(self, *exc_info) -> None:
        if self._zip:
            self._zip.close()
        if self._reader:
            self._reader.close()

    def label_paths(self) -> list[str]:
        if self.root:
            paths = [p.relative_to(self.root).as_posix() for p in self.root.rglob("Label.csv")]
        else:
            assert self._zip
            paths = [name for name in self._names if name.endswith("/Label.csv")]
        return sorted(paths, key=natural_key)

    def open_bytes(self, relative_path: str) -> BinaryIO:
        if self.root:
            path = self.root / relative_path
            if not path.is_file() and relative_path.startswith("Dataset/"):
                path = self.root / relative_path.removeprefix("Dataset/")
            return path.open("rb")
        assert self._zip
        return self._zip.open(relative_path)

    def exists(self, relative_path: str) -> bool:
        if self._zip:
            return relative_path in self._names
        try:
            with self.open_bytes(relative_path):
                return True
        except (FileNotFoundError, KeyError):
            return False


def _parse_coordinate(value: str) -> float | None:
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return float(stripped)
    except ValueError:
        return None


def read_annotations(archive: DatasetArchive, label_path: str) -> tuple[FrameAnnotation, ...]:
    with archive.open_bytes(label_path) as handle:
        text = io.TextIOWrapper(handle, encoding="utf-8-sig", newline="")
        rows = list(csv.reader(text))
    if rows and rows[0] and rows[0][0].strip().lower().startswith("file"):
        rows = rows[1:]
    annotations: list[FrameAnnotation] = []
    for row in rows:
        if len(row) < 4:
            annotations.append(FrameAnnotation("", -1, None, None))
            continue
        try:
            visibility = int(row[1].strip())
        except ValueError:
            visibility = -1
        annotations.append(FrameAnnotation(row[0].strip(), visibility, _parse_coordinate(row[2]), _parse_coordinate(row[3])))
    return tuple(annotations)


def exclusion_reason(archive: DatasetArchive, clip_path: str, rows: Iterable[FrameAnnotation], config: PipelineConfig) -> str | None:
    seen: set[str] = set()
    for row in rows:
        if not row.image_name or row.image_name in seen:
            return "missing_or_duplicate_image_name"
        seen.add(row.image_name)
        if not archive.exists(f"{clip_path}/{row.image_name}"):
            return "missing_image"
        if row.visibility == 0:
            if row.x is not None or row.y is not None:
                return "visibility_0_has_numeric_coordinates"
        elif row.visibility in {1, 2, 3}:
            if row.x is None or row.y is None:
                return "visible_row_has_malformed_coordinates"
            if not (0 <= row.x < config.source_width and 0 <= row.y < config.source_height):
                return "visible_coordinate_out_of_bounds"
        else:
            return "invalid_visibility_class"
    return None


class BallTrackingPipeline:
    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

    def inventory(self, archive: DatasetArchive, *, enforce_expected: bool = False) -> tuple[list[Candidate], list[Candidate]]:
        candidates: list[Candidate] = []
        for label_path in archive.label_paths():
            clip_path = str(PurePosixPath(label_path).parent)
            annotations = read_annotations(archive, label_path)
            for start in range(0, len(annotations), self.config.max_frames):
                rows = annotations[start : start + self.config.max_frames]
                if start and len(rows) < self.config.minimum_remainder_frames:
                    continue
                reason = exclusion_reason(archive, clip_path, rows, self.config)
                candidates.append(Candidate(clip_path, start, rows, reason))
        eligible = [candidate for candidate in candidates if not candidate.exclusion_reason]
        if enforce_expected and (
            len(candidates) != self.config.expected_pre_exclusion_windows
            or len(eligible) != self.config.expected_eligible_windows
        ):
            raise ValueError(
                f"approved inventory mismatch: got {len(candidates)} pre-exclusion/{len(eligible)} eligible, "
                f"expected {self.config.expected_pre_exclusion_windows}/{self.config.expected_eligible_windows}"
            )
        return candidates, eligible

    def generate(
        self,
        archive: DatasetArchive,
        output_root: Path,
        *,
        num_samples: int | None = None,
        sample_indices: set[int] | None = None,
    ) -> list[Path]:
        _, eligible = self.inventory(archive, enforce_expected=self.config.expected_eligible_windows == 185 and archive.root is None)
        selected_indices = sample_indices or set(range(1, (num_samples or len(eligible)) + 1))
        if selected_indices - set(range(1, len(eligible) + 1)):
            raise ValueError("requested sample index exceeds the eligible inventory")
        outputs: list[Path] = []
        output_root = Path(output_root)
        for index, candidate in enumerate(eligible, start=1):
            if index not in selected_indices:
                continue
            sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
            destination = output_root / sample_id
            if destination.exists():
                self.validate_existing(destination, candidate)
                outputs.append(destination)
                continue
            outputs.append(self._render_candidate(archive, candidate, sample_id, destination))
        return outputs

    def validate_existing(self, destination: Path, candidate: Candidate) -> None:
        validate_ball_tracking_sample(destination, self.config)
        existing = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        expected_pipeline = {"name": PIPELINE_NAME, "version": PIPELINE_VERSION}
        if existing["pipeline"] != expected_pipeline:
            raise ValueError(
                f"existing sample has the wrong pipeline identity: {destination}"
            )
        expected_identity = {
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {"dataset": "TrackNet", "split": "train", "sample_id": candidate.source_id, "uri": DATASET_URI},
            "optional": self._optional(candidate),
        }
        if existing["identity"]["sample_fingerprint"] != sample_fingerprint(expected_identity):
            raise ValueError(f"existing sample has the wrong logical identity: {destination}")

    def _render_candidate(self, archive: DatasetArchive, candidate: Candidate, sample_id: str, destination: Path) -> Path:
        with tempfile.TemporaryDirectory(prefix="task14-ball-") as temporary:
            work = Path(temporary)
            input_frames = work / "input"
            target_frames = work / "target"
            input_frames.mkdir()
            target_frames.mkdir()
            for frame_index, row in enumerate(candidate.rows, start=1):
                with archive.open_bytes(f"{candidate.clip_path}/{row.image_name}") as handle:
                    frame = Image.open(handle).convert("RGB").resize(
                        (self.config.output_width, self.config.output_height), Image.Resampling.LANCZOS
                    )
                target = frame.copy()
                if row.visibility in {1, 2, 3}:
                    assert row.x is not None and row.y is not None
                    x = row.x * self.config.output_width / self.config.source_width
                    y = row.y * self.config.output_height / self.config.source_height
                    ImageDraw.Draw(target).ellipse(
                        (x - self.config.circle_radius, y - self.config.circle_radius, x + self.config.circle_radius, y + self.config.circle_radius),
                        outline=self.config.circle_rgb,
                        width=self.config.circle_stroke,
                    )
                frame.save(input_frames / f"{frame_index:06d}.png")
                target.save(target_frames / f"{frame_index:06d}.png")
            input_video = work / "input_video.mp4"
            target_video = work / "target_video.mp4"
            self._encode(input_frames, input_video)
            self._encode(target_frames, target_video)
            measured = {"input": media_info(input_video), "target": media_info(target_video)}
            declared_media = {
                role: {key: measured[role][key] for key in ("file", "width", "height", "fps", "num_frames")}
                for role in ("input", "target")
            }
            optional = self._optional(candidate)
            metadata = {
                "schema_version": "1.1",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": {"dataset": "TrackNet", "split": "train", "sample_id": candidate.source_id, "uri": DATASET_URI},
                "media": declared_media,
                "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION},
                "optional": optional,
                "identity": {},
            }
            metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
            write_sample(TaskSample(PROMPT, input_video, target_video, metadata), destination)
        validate_ball_tracking_sample(destination, self.config)
        return destination

    def _optional(self, candidate: Candidate) -> dict[str, object]:
        counts = Counter(row.visibility for row in candidate.rows)
        track: list[dict[str, object]] = []
        for frame_index, row in enumerate(candidate.rows, start=1):
            point: dict[str, object] = {"frame": frame_index, "visibility": row.visibility}
            if row.visibility in {1, 2, 3}:
                assert row.x is not None and row.y is not None
                point.update(
                    x_source=row.x,
                    y_source=row.y,
                    x_output=row.x * self.config.output_width / self.config.source_width,
                    y_output=row.y * self.config.output_height / self.config.source_height,
                )
            track.append(point)
        return {
            "window": {"start_row": candidate.start + 1, "end_row": candidate.start + len(candidate.rows)},
            "coordinate_system": {"source_units": "pixels", "source_width": self.config.source_width, "source_height": self.config.source_height},
            "visibility_counts": {str(key): counts[key] for key in range(4)},
            "track": track,
            "marker": {"shape": "circle", "radius_px": self.config.circle_radius, "stroke_px": self.config.circle_stroke, "rgb": list(self.config.circle_rgb)},
        }

    def _encode(self, frames: Path, output: Path) -> None:
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(self.config.output_fps),
            "-i", str(frames / "%06d.png"), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-fps_mode", "cfr", "-r", str(self.config.output_fps), "-video_track_timescale", str(self.config.output_fps),
            "-g", str(self.config.output_gop_size), "-bf", str(self.config.output_b_frames),
            "-threads", "1", "-map_metadata", "-1", "-movflags", "+faststart", str(output),
        ]
        try:
            subprocess.run(command, check=True)
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg is required on PATH") from exc


def validate_ball_tracking_sample(sample_directory: Path, config: PipelineConfig | None = None) -> None:
    config = config or PipelineConfig()
    measured = validate_sample(sample_directory)
    if measured["input"]["num_frames"] != measured["target"]["num_frames"]:
        raise ValueError("input and target frame counts differ")
    expected_duration = measured["input"]["num_frames"] / config.output_fps
    if abs(measured["input"]["duration_seconds"] - measured["target"]["duration_seconds"]) > 0.000001:
        raise ValueError("input and target encoded durations differ")
    if any(abs(measured[role]["duration_seconds"] - expected_duration) > 0.000001 for role in ("input", "target")):
        raise ValueError("encoded duration does not equal frame_count / approved fps")
    for role in ("input", "target"):
        info = measured[role]
        if (info["width"], info["height"], round(info["fps"])) != (config.output_width, config.output_height, config.output_fps):
            raise ValueError(f"{role} media violates the approved 640x360/30fps contract")
    metadata = json.loads((Path(sample_directory) / "metadata.json").read_text(encoding="utf-8"))
    if (Path(sample_directory) / "prompt.txt").read_text(encoding="utf-8").strip() != PROMPT:
        raise ValueError("prompt does not match the approved Task 14 instruction")
    marker = metadata.get("optional", {}).get("marker")
    expected_marker = {"shape": "circle", "radius_px": config.circle_radius, "stroke_px": config.circle_stroke, "rgb": list(config.circle_rgb)}
    if marker != expected_marker:
        raise ValueError("metadata marker parameters do not match the approved design")
    track = metadata.get("optional", {}).get("track", [])
    if len(track) != measured["input"]["num_frames"]:
        raise ValueError("metadata track length does not match encoded frame count")
    for point in track:
        visibility = point.get("visibility")
        if visibility == 0 and any(key in point for key in ("x_source", "y_source", "x_output", "y_output")):
            raise ValueError("VC0 frame incorrectly carries a marker coordinate")
        if visibility in {1, 2, 3} and not all(key in point for key in ("x_source", "y_source", "x_output", "y_output")):
            raise ValueError("visible frame is missing marker coordinates")

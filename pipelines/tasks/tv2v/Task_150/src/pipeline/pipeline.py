from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)
from PIL import Image, ImageChops, ImageDraw

from .config import (
    BOX_COLOR_RGB,
    BOX_THICKNESS_PIXELS,
    DATASET_NAME,
    EXPECTED_CATEGORY_COUNT,
    EXPECTED_SAMPLE_FILES,
    EXPECTED_SEQUENCE_COUNT,
    EXPECTED_SEQUENCES_PER_CATEGORY,
    EXPECTED_TEST_SEQUENCE_COUNT,
    EXPECTED_TRAIN_SEQUENCE_COUNT,
    MAX_RGB_COLOR_CONVERSION_ERROR,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PLACEHOLDER_DESCRIPTIONS,
    PROMPT_TEMPLATE,
    RAW_S3_PREFIX,
    SOURCE_FPS,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    PipelineConfig,
)
from .source import (
    BoundingBox,
    LaSOTSource,
    SequenceAnnotations,
    SequenceLocation,
)

SAMPLE_ID = re.compile(rf"^{re.escape(TASK_ID)}_{re.escape(TASK_NAME)}_[0-9]{{9}}$")


@dataclass(frozen=True)
class Exclusion:
    scope: str
    sequence_id: str
    reason: str
    detail: str
    window_start_frame: int | None = None
    window_end_frame_exclusive: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "sequence_id": self.sequence_id,
            "reason": self.reason,
            "detail": self.detail,
            "window_start_frame": self.window_start_frame,
            "window_end_frame_exclusive": self.window_end_frame_exclusive,
        }


@dataclass(frozen=True)
class Candidate:
    index: int
    sample_id: str
    annotations: SequenceAnnotations
    start: int
    end: int

    @property
    def frame_count(self) -> int:
        return self.end - self.start

    @property
    def stable_key(self) -> str:
        return (
            f"{self.annotations.location.sequence_id}:"
            f"{self.start + 1:08d}-{self.end:08d}"
        )

    @property
    def visible_count(self) -> int:
        return sum(
            self.annotations.full_occlusion[index] == 0
            and self.annotations.out_of_view[index] == 0
            for index in range(self.start, self.end)
        )

    @property
    def fully_occluded_count(self) -> int:
        return sum(
            self.annotations.full_occlusion[index] == 1
            for index in range(self.start, self.end)
        )

    @property
    def out_of_view_count(self) -> int:
        return sum(
            self.annotations.out_of_view[index] == 1
            for index in range(self.start, self.end)
        )

    @property
    def both_hidden_flags_count(self) -> int:
        return sum(
            self.annotations.full_occlusion[index] == 1
            and self.annotations.out_of_view[index] == 1
            for index in range(self.start, self.end)
        )

    @property
    def visibility_stratum(self) -> str:
        if self.visible_count == 0:
            return "no-visible-frames"
        if self.visible_count == self.frame_count:
            return "fully-visible-window"
        return "visibility-transition"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _write_same_or_fail(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different file: {path}")
        return
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"Temporary output collision: {temporary}")
    temporary.write_bytes(payload)
    temporary.rename(path)


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class _RawVideoEncoder:
    def __init__(
        self,
        *,
        ffmpeg: str,
        destination: Path,
        width: int,
        height: int,
        fps: float,
    ):
        command = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            f"{fps:g}",
            "-i",
            "pipe:0",
            "-map_metadata",
            "-1",
            "-an",
            "-vf",
            (
                "scale=in_range=full:out_range=tv:out_color_matrix=bt709:"
                "flags=accurate_rnd+full_chroma_int,format=yuv444p"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv444p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-threads",
            "1",
            "-x264-params",
            (
                "keyint=30:min-keyint=30:scenecut=0:"
                "colorprim=bt709:transfer=bt709:colormatrix=bt709"
            ),
            "-movflags",
            "+faststart",
            "-video_track_timescale",
            "90000",
            str(destination),
        ]
        self.destination = destination
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, payload: bytes) -> None:
        if self.process.stdin is None:
            raise RuntimeError("FFmpeg encoder stdin is unavailable")
        self.process.stdin.write(payload)

    def finish(self) -> None:
        if self.process.stdin is None or self.process.stderr is None:
            raise RuntimeError("FFmpeg encoder pipes are unavailable")
        self.process.stdin.close()
        stderr = self.process.stderr.read().decode("utf-8", errors="replace")
        return_code = self.process.wait()
        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg failed for {self.destination.name}: {stderr.strip()}"
            )

    def terminate(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


class TaskPipeline:
    def __init__(self, config: PipelineConfig, source: LaSOTSource):
        config.validate()
        self.config = config
        self.source = source
        self.generation_commit = self._resolve_generation_commit()
        self.local_dirty = self._worktree_dirty()
        self.manual_exclusions = self._load_manual_exclusions(config.manual_exclusions)
        self._last_locations: tuple[SequenceLocation, ...] = ()

    def _git(self, *arguments: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(self.config.repository_root), *arguments],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return result.stdout.strip()

    def _worktree_dirty(self) -> bool:
        return bool(self._git("status", "--porcelain=v1", "--untracked-files=all"))

    def _resolve_generation_commit(self) -> str:
        if self.config.formal:
            return resolve_clean_commit(self.config.repository_root)
        commit = self._git("rev-parse", "HEAD")
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("Could not resolve a full local Git commit")
        return commit

    @staticmethod
    def _load_manual_exclusions(path: Path | None) -> dict[str, str]:
        if path is None:
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != "lasot-manual-exclusions/1"
            or set(payload) != {"schema_version", "sequences"}
            or not isinstance(payload["sequences"], dict)
        ):
            raise ValueError("Invalid manual exclusion manifest")
        result: dict[str, str] = {}
        for sequence_id, reason in payload["sequences"].items():
            if (
                not isinstance(sequence_id, str)
                or not sequence_id
                or not isinstance(reason, str)
                or not reason.strip()
            ):
                raise ValueError("Manual exclusions require non-empty string reasons")
            result[sequence_id] = reason.strip()
        return result

    @staticmethod
    def prompt(description: str) -> str:
        return PROMPT_TEMPLATE.format(description=description.strip())

    @staticmethod
    def _description_exclusion(description: str) -> tuple[str, str] | None:
        if not description:
            return ("empty-description", "nlp.txt is empty after edge trimming")
        normalized = " ".join(description.casefold().split())
        if normalized in PLACEHOLDER_DESCRIPTIONS:
            return (
                "placeholder-description",
                f"nlp.txt contains excluded placeholder {description!r}",
            )
        return None

    def inventory(self) -> tuple[tuple[Candidate, ...], tuple[Exclusion, ...]]:
        candidates_without_ids: list[Candidate] = []
        exclusions: list[Exclusion] = []
        locations = self.source.discover()
        self._last_locations = locations
        unknown_manual_exclusions = sorted(
            set(self.manual_exclusions)
            - {location.sequence_id for location in locations}
        )
        if unknown_manual_exclusions:
            raise ValueError(
                "Manual exclusion manifest contains unknown sequences: "
                f"{unknown_manual_exclusions[:10]}"
            )
        if self.config.formal:
            category_counts: dict[str, int] = {}
            split_counts: dict[str, int] = {}
            for location in locations:
                category_counts[location.category] = (
                    category_counts.get(location.category, 0) + 1
                )
                split_counts[location.split] = split_counts.get(location.split, 0) + 1
            if (
                len(locations) != EXPECTED_SEQUENCE_COUNT
                or len(category_counts) != EXPECTED_CATEGORY_COUNT
                or set(category_counts.values()) != {EXPECTED_SEQUENCES_PER_CATEGORY}
                or split_counts
                != {
                    "train": EXPECTED_TRAIN_SEQUENCE_COUNT,
                    "test": EXPECTED_TEST_SEQUENCE_COUNT,
                }
            ):
                raise ValueError(
                    "Formal generation requires the complete LaSOT conference "
                    "source: 1,400 sequences, 70 categories x 20, and "
                    "1,120 train / 280 test"
                )
        annotation_locations = tuple(
            location
            for location in locations
            if (self.config.split == "all" or location.split == self.config.split)
            and location.sequence_id not in self.manual_exclusions
        )
        annotation_results = self.source.load_annotations_many(annotation_locations)
        for location in locations:
            if self.config.split != "all" and location.split != self.config.split:
                continue
            if location.sequence_id in self.manual_exclusions:
                exclusions.append(
                    Exclusion(
                        scope="sequence",
                        sequence_id=location.sequence_id,
                        reason="manual-description-mismatch",
                        detail=self.manual_exclusions[location.sequence_id],
                    )
                )
                continue
            loaded = annotation_results[location.sequence_id]
            if isinstance(loaded, Exception):
                exclusions.append(
                    Exclusion(
                        scope="sequence",
                        sequence_id=location.sequence_id,
                        reason="invalid-source-or-annotations",
                        detail=str(loaded),
                    )
                )
                continue
            annotations = loaded
            description_exclusion = self._description_exclusion(annotations.description)
            if description_exclusion is not None:
                reason, detail = description_exclusion
                exclusions.append(
                    Exclusion(
                        scope="sequence",
                        sequence_id=location.sequence_id,
                        reason=reason,
                        detail=detail,
                    )
                )
                continue
            for start in range(0, annotations.frame_count, self.config.stride_frames):
                end = min(start + self.config.window_frames, annotations.frame_count)
                if end - start < self.config.min_window_frames:
                    exclusions.append(
                        Exclusion(
                            scope="window",
                            sequence_id=location.sequence_id,
                            reason="short-tail-window",
                            detail=(
                                f"{end - start} frames is below "
                                f"min_window_frames={self.config.min_window_frames}"
                            ),
                            window_start_frame=start,
                            window_end_frame_exclusive=end,
                        )
                    )
                    continue
                invalid_visible_box = next(
                    (
                        index
                        for index in range(start, end)
                        if annotations.full_occlusion[index] == 0
                        and annotations.out_of_view[index] == 0
                        and (
                            annotations.boxes[index].width <= 0
                            or annotations.boxes[index].height <= 0
                        )
                    ),
                    None,
                )
                if invalid_visible_box is not None:
                    exclusions.append(
                        Exclusion(
                            scope="window",
                            sequence_id=location.sequence_id,
                            reason="invalid-visible-bbox",
                            detail=(
                                "Visible frame has a non-positive bbox at "
                                f"zero-based frame {invalid_visible_box}"
                            ),
                            window_start_frame=start,
                            window_end_frame_exclusive=end,
                        )
                    )
                    continue
                candidates_without_ids.append(
                    Candidate(
                        index=-1,
                        sample_id="",
                        annotations=annotations,
                        start=start,
                        end=end,
                    )
                )
        candidates = tuple(
            replace(
                candidate,
                index=index,
                sample_id=f"{TASK_ID}_{TASK_NAME}_{index:09d}",
            )
            for index, candidate in enumerate(candidates_without_ids)
        )
        return candidates, tuple(exclusions)

    @staticmethod
    def select(
        candidates: tuple[Candidate, ...],
        *,
        num_samples: int | None,
        sample_indices: tuple[int, ...] | None,
    ) -> tuple[Candidate, ...]:
        if num_samples is not None and sample_indices is not None:
            raise ValueError("num_samples and sample_indices are mutually exclusive")
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("num_samples must be positive")
            if num_samples > len(candidates):
                raise ValueError(
                    f"Requested {num_samples} samples but only "
                    f"{len(candidates)} candidates are available"
                )
            return candidates[:num_samples]
        if sample_indices is not None:
            by_index = {candidate.index: candidate for candidate in candidates}
            missing = [index for index in sample_indices if index not in by_index]
            if missing:
                raise ValueError(f"Unknown sample indices: {missing}")
            return tuple(by_index[index] for index in sample_indices)
        return candidates

    def inventory_report(
        self,
        candidates: tuple[Candidate, ...],
        exclusions: tuple[Exclusion, ...],
    ) -> dict[str, Any]:
        containers: dict[tuple[str, str], dict[str, Any]] = {}
        for location in self._last_locations:
            key = (location.kind, location.container.name)
            item = containers.setdefault(
                key,
                {
                    "kind": location.kind,
                    "name": location.container.name,
                    "bytes": location.container_bytes,
                    "version_id": location.s3_version_id,
                    "sequence_count": 0,
                    "frame_count": 0,
                },
            )
            item["sequence_count"] += 1
            item["frame_count"] += location.frame_count
        source_inventory = [containers[key] for key in sorted(containers)]
        split_counts: dict[str, int] = {}
        stratum_counts: dict[str, int] = {}
        for candidate in candidates:
            split = candidate.annotations.location.split
            split_counts[split] = split_counts.get(split, 0) + 1
            stratum = candidate.visibility_stratum
            stratum_counts[stratum] = stratum_counts.get(stratum, 0) + 1
        report = {
            "schema_version": "task-150-source-inventory/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "dataset": DATASET_NAME,
            "configuration": {
                "split": self.config.split,
                "window_frames": self.config.window_frames,
                "stride_frames": self.config.stride_frames,
                "min_window_frames": self.config.min_window_frames,
                "fps": SOURCE_FPS,
            },
            "source_inventory": source_inventory,
            "candidate_count": len(candidates),
            "split_candidate_counts": dict(sorted(split_counts.items())),
            "visibility_stratum_counts": dict(sorted(stratum_counts.items())),
            "exclusion_count": len(exclusions),
            "exclusion_reason_counts": {},
            "first_candidate": candidates[0].stable_key if candidates else None,
            "last_candidate": candidates[-1].stable_key if candidates else None,
        }
        exclusion_reason_counts: dict[str, int] = {}
        for exclusion in exclusions:
            exclusion_reason_counts[exclusion.reason] = (
                exclusion_reason_counts.get(exclusion.reason, 0) + 1
            )
        report["exclusion_reason_counts"] = dict(
            sorted(exclusion_reason_counts.items())
        )
        report["structural_inventory_sha256"] = hashlib.sha256(
            _canonical_bytes(report)
        ).hexdigest()
        return report

    @staticmethod
    def write_exclusions(path: Path, exclusions: tuple[Exclusion, ...]) -> None:
        payload = b"".join(
            _canonical_bytes(exclusion.as_dict()) + b"\n" for exclusion in exclusions
        )
        _write_same_or_fail(path, payload)

    @staticmethod
    def write_report(path: Path, report: dict[str, Any]) -> None:
        payload = (
            json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
        )
        _write_same_or_fail(path, payload)

    def _load_rgb_frame(self, candidate: Candidate, frame_index: int) -> Image.Image:
        frame_name = candidate.annotations.location.frame_names[frame_index]
        with (
            self.source.open_frame(
                candidate.annotations.location, frame_name
            ) as stream,
            Image.open(stream) as image,
        ):
            image.load()
            return image.convert("RGB")

    @staticmethod
    def _box_pixels(
        box: BoundingBox, *, width: int, height: int
    ) -> tuple[int, int, int, int]:
        left = max(0, math.floor(box.x))
        top = max(0, math.floor(box.y))
        right = min(width - 1, math.ceil(box.x + box.width) - 1)
        bottom = min(height - 1, math.ceil(box.y + box.height) - 1)
        if left > right or top > bottom:
            raise ValueError("Visible bbox does not intersect the frame")
        return left, top, right, bottom

    def _expected_target(
        self, candidate: Candidate, frame_index: int, source_image: Image.Image
    ) -> Image.Image:
        target = source_image.copy()
        if (
            candidate.annotations.full_occlusion[frame_index] == 1
            or candidate.annotations.out_of_view[frame_index] == 1
        ):
            return target
        rectangle = self._box_pixels(
            candidate.annotations.boxes[frame_index],
            width=source_image.width,
            height=source_image.height,
        )
        draw = ImageDraw.Draw(target)
        draw.rectangle(
            rectangle,
            outline=BOX_COLOR_RGB,
            width=BOX_THICKNESS_PIXELS,
        )
        return target

    def _encode_pair(
        self,
        candidate: Candidate,
        input_path: Path,
        target_path: Path,
    ) -> tuple[int, int]:
        first = self._load_rgb_frame(candidate, candidate.start)
        width, height = first.size
        input_encoder = _RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=input_path,
            width=width,
            height=height,
            fps=SOURCE_FPS,
        )
        target_encoder = _RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=target_path,
            width=width,
            height=height,
            fps=SOURCE_FPS,
        )
        try:
            for frame_index in range(candidate.start, candidate.end):
                image = (
                    first
                    if frame_index == candidate.start
                    else self._load_rgb_frame(candidate, frame_index)
                )
                if image.size != (width, height):
                    raise ValueError(
                        f"Geometry changed in {candidate.stable_key}: "
                        f"{image.size} != {(width, height)}"
                    )
                target = self._expected_target(candidate, frame_index, image)
                input_encoder.write(image.tobytes())
                target_encoder.write(target.tobytes())
            input_encoder.finish()
            target_encoder.finish()
        except Exception:
            input_encoder.terminate()
            target_encoder.terminate()
            raise
        return width, height

    def _probe_video(self, path: Path) -> dict[str, Any]:
        result = subprocess.run(
            [
                self.config.ffprobe,
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        streams = json.loads(result.stdout)["streams"]
        video_streams = [
            stream for stream in streams if stream.get("codec_type") == "video"
        ]
        audio_streams = [
            stream for stream in streams if stream.get("codec_type") == "audio"
        ]
        if len(video_streams) != 1 or audio_streams:
            raise ValueError(f"Expected one video stream and no audio: {path}")
        stream = video_streams[0]
        frame_rate = Fraction(stream["avg_frame_rate"])
        return {
            "codec_name": stream.get("codec_name"),
            "profile": stream.get("profile"),
            "pixel_format": stream.get("pix_fmt"),
            "color_range": stream.get("color_range"),
            "color_space": stream.get("color_space"),
            "color_transfer": stream.get("color_transfer"),
            "color_primaries": stream.get("color_primaries"),
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "fps": float(frame_rate),
            "num_frames": int(stream["nb_frames"]),
        }

    def _metadata(
        self,
        candidate: Candidate,
        *,
        width: int,
        height: int,
    ) -> dict[str, Any]:
        location = candidate.annotations.location
        source_start = candidate.start + 1
        source_end = candidate.end
        optional = {
            "category": location.category,
            "sequence_id": location.sequence_id,
            "source_archive": f"{location.category}.zip",
            "source_member_prefix": f"{location.sequence_id}/",
            "description": candidate.annotations.description,
            "window_start_frame": candidate.start,
            "window_end_frame_exclusive": candidate.end,
            "window_length_frames": candidate.frame_count,
            "visible_frame_count": candidate.visible_count,
            "fully_occluded_frame_count": candidate.fully_occluded_count,
            "out_of_view_frame_count": candidate.out_of_view_count,
            "both_hidden_flags_frame_count": candidate.both_hidden_flags_count,
            "visibility_stratum": candidate.visibility_stratum,
        }
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {
                "id": TASK_ID,
                "name": TASK_NAME,
                "modality": TASK_MODALITY,
            },
            "source": {
                "dataset": DATASET_NAME,
                "split": location.split,
                "sample_id": (
                    f"{location.sequence_id}:frames-{source_start:08d}-{source_end:08d}"
                ),
                "uri": f"{RAW_S3_PREFIX}/{location.category}.zip",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": width,
                    "height": height,
                    "fps": SOURCE_FPS,
                    "num_frames": candidate.frame_count,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": width,
                    "height": height,
                    "fps": SOURCE_FPS,
                    "num_frames": candidate.frame_count,
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        return metadata

    def _decoder(self, path: Path) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            [
                self.config.ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def _verify_pixels(
        self,
        candidate: Candidate,
        *,
        input_path: Path,
        target_path: Path,
        width: int,
        height: int,
    ) -> None:
        frame_bytes = width * height * 3
        input_decoder = self._decoder(input_path)
        target_decoder = self._decoder(target_path)
        if (
            input_decoder.stdout is None
            or input_decoder.stderr is None
            or target_decoder.stdout is None
            or target_decoder.stderr is None
        ):
            raise RuntimeError("FFmpeg decoder pipes are unavailable")
        try:
            for frame_index in range(candidate.start, candidate.end):
                source_image = self._load_rgb_frame(candidate, frame_index)
                if source_image.size != (width, height):
                    raise ValueError("Source geometry changed during verification")
                expected_target_image = self._expected_target(
                    candidate, frame_index, source_image
                )
                observed_input_bytes = _read_exact(input_decoder.stdout, frame_bytes)
                observed_target_bytes = _read_exact(target_decoder.stdout, frame_bytes)
                if (
                    len(observed_input_bytes) != frame_bytes
                    or len(observed_target_bytes) != frame_bytes
                ):
                    raise ValueError(
                        f"Short decoded frame at source frame {frame_index}"
                    )
                observed_input_image = Image.frombytes(
                    "RGB", (width, height), observed_input_bytes
                )
                observed_target_image = Image.frombytes(
                    "RGB", (width, height), observed_target_bytes
                )
                input_error = ImageChops.difference(observed_input_image, source_image)
                target_error = ImageChops.difference(
                    observed_target_image, expected_target_image
                )
                input_max_error = max(
                    maximum for _, maximum in input_error.getextrema()
                )
                target_max_error = max(
                    maximum for _, maximum in target_error.getextrema()
                )
                if input_max_error > MAX_RGB_COLOR_CONVERSION_ERROR:
                    raise ValueError(
                        "Input browser-compatible color conversion exceeded "
                        f"{MAX_RGB_COLOR_CONVERSION_ERROR} at source frame "
                        f"{frame_index}: {input_max_error}"
                    )
                if target_max_error > MAX_RGB_COLOR_CONVERSION_ERROR:
                    raise ValueError(
                        "Target browser-compatible color conversion exceeded "
                        f"{MAX_RGB_COLOR_CONVERSION_ERROR} at source frame "
                        f"{frame_index}: {target_max_error}"
                    )
                expected_change = ImageChops.difference(
                    expected_target_image, source_image
                )
                red, green, blue = expected_change.split()
                expected_change_mask = ImageChops.lighter(
                    ImageChops.lighter(red, green), blue
                ).point(lambda value: 255 if value else 0)
                observed_change = ImageChops.difference(
                    observed_target_image, observed_input_image
                )
                background_change = observed_change.copy()
                background_change.paste((0, 0, 0), mask=expected_change_mask)
                if background_change.getbbox() is not None:
                    raise ValueError(
                        "Target changed decoded background pixels outside the "
                        f"expected bbox at source frame {frame_index}"
                    )
            if input_decoder.stdout.read(1) or target_decoder.stdout.read(1):
                raise ValueError("Output video contains unexpected extra frames")
            input_stderr = input_decoder.stderr.read().decode("utf-8", errors="replace")
            target_stderr = target_decoder.stderr.read().decode(
                "utf-8", errors="replace"
            )
            input_code = input_decoder.wait()
            target_code = target_decoder.wait()
            if input_code != 0 or target_code != 0:
                raise RuntimeError(
                    "FFmpeg decode failed: "
                    f"input={input_stderr.strip()} target={target_stderr.strip()}"
                )
        finally:
            for process in (input_decoder, target_decoder):
                if process.poll() is None:
                    process.terminate()
                    process.wait()

    def validate_sample(self, candidate: Candidate, path: Path) -> None:
        if path.name != candidate.sample_id or not SAMPLE_ID.fullmatch(path.name):
            raise ValueError(f"Invalid Task 150 sample directory: {path}")
        files = {item.name for item in path.iterdir() if item.is_file()}
        if files != EXPECTED_SAMPLE_FILES:
            raise ValueError(f"Sample does not contain exactly four files: {path}")
        if any((path / name).stat().st_size <= 0 for name in files):
            raise ValueError(f"Sample contains an empty file: {path}")
        expected_prompt = self.prompt(candidate.annotations.description).encode("utf-8")
        if (path / "prompt.txt").read_bytes() != expected_prompt:
            raise ValueError(f"Prompt bytes do not match the frozen template: {path}")
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        expected_metadata = self._metadata(
            candidate,
            width=metadata["media"]["input"]["width"],
            height=metadata["media"]["input"]["height"],
        )
        if metadata != expected_metadata:
            raise ValueError(
                f"Metadata does not describe the selected source window: {path}"
            )
        for role in ("input", "target"):
            observed = self._probe_video(path / f"{role}_video.mp4")
            declared = metadata["media"][role]
            if observed["codec_name"] != "h264":
                raise ValueError(f"{role} is not H.264")
            expected_encoding = {
                "profile": "High 4:4:4 Predictive",
                "pixel_format": "yuv444p",
                "color_range": "tv",
                "color_space": "bt709",
                "color_transfer": "bt709",
                "color_primaries": "bt709",
            }
            for field, expected in expected_encoding.items():
                if observed[field] != expected:
                    raise ValueError(
                        f"{role} {field} is {observed[field]!r}, expected {expected!r}"
                    )
            for field in ("width", "height", "num_frames"):
                if observed[field] != declared[field]:
                    raise ValueError(f"{role} {field} disagrees with metadata")
            if abs(observed["fps"] - float(declared["fps"])) > 1e-9:
                raise ValueError(f"{role} FPS disagrees with metadata")
        width = metadata["media"]["input"]["width"]
        height = metadata["media"]["input"]["height"]
        if metadata["media"]["input"] != {
            **metadata["media"]["target"],
            "file": "input_video.mp4",
        }:
            raise ValueError("Task 150 Input and Target media must be frame-aligned")
        self._verify_pixels(
            candidate,
            input_path=path / "input_video.mp4",
            target_path=path / "target_video.mp4",
            width=width,
            height=height,
        )

    def _generate_one(self, candidate: Candidate) -> tuple[Path, str]:
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            self.validate_sample(candidate, destination)
            return destination, "skipped-valid-existing"
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        temporary_parent = Path(
            tempfile.mkdtemp(
                prefix=f".{candidate.sample_id}-",
                dir=self.config.output_root,
            )
        )
        temporary = temporary_parent / candidate.sample_id
        temporary.mkdir()
        try:
            width, height = self._encode_pair(
                candidate,
                temporary / "input_video.mp4",
                temporary / "target_video.mp4",
            )
            (temporary / "prompt.txt").write_bytes(
                self.prompt(candidate.annotations.description).encode("utf-8")
            )
            metadata = self._metadata(candidate, width=width, height=height)
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            self.validate_sample(candidate, temporary)
            temporary.rename(destination)
            temporary_parent.rmdir()
        except Exception:
            shutil.rmtree(temporary_parent, ignore_errors=True)
            raise
        return destination, "generated"

    def generate(
        self,
        candidates: Iterable[Candidate],
    ) -> tuple[dict[str, Any], ...]:
        results: list[dict[str, Any]] = []
        for candidate in candidates:
            destination, status = self._generate_one(candidate)
            results.append(
                {
                    "sample_id": candidate.sample_id,
                    "candidate_index": candidate.index,
                    "stable_key": candidate.stable_key,
                    "visibility_stratum": candidate.visibility_stratum,
                    "status": status,
                    "output": str(destination),
                }
            )
        return tuple(results)

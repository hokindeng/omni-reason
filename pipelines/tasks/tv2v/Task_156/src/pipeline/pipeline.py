from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)
from PIL import Image, ImageChops

from .config import (
    DATASET_NAME,
    EXPECTED_SAMPLE_FILES,
    MAX_RGB_COLOR_CONVERSION_ERROR,
    OVERLAY_ALPHA_DENOMINATOR,
    OVERLAY_ALPHA_NUMERATOR,
    OVERLAY_COLOR_RGB,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PRESENTATION_FPS,
    PROMPT_TEMPLATE,
    RAW_S3_PREFIX,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    PipelineConfig,
)
from .rle import decode_rle
from .source import Exclusion, ExpressionRecord, MeViSSource

SAMPLE_ID = re.compile(rf"^{re.escape(TASK_ID)}_{re.escape(TASK_NAME)}_[0-9]{{9}}$")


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


@dataclass(frozen=True)
class Candidate:
    index: int
    sample_id: str
    record: ExpressionRecord

    @property
    def stable_key(self) -> str:
        return self.record.stable_key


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
                "keyint=25:min-keyint=25:scenecut=0:"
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
    def __init__(self, config: PipelineConfig, source: MeViSSource):
        config.validate()
        self.config = config
        self.source = source
        self.generation_commit = self._resolve_generation_commit()
        self.local_dirty = self._worktree_dirty()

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
    def prompt(expression: str) -> str:
        return PROMPT_TEMPLATE.format(expression=expression)

    def inventory(self) -> tuple[tuple[Candidate, ...], tuple[Exclusion, ...]]:
        records, exclusions = self.source.inventory()
        candidates = tuple(
            Candidate(
                index=index,
                sample_id=f"{TASK_ID}_{TASK_NAME}_{index:09d}",
                record=record,
            )
            for index, record in enumerate(records)
        )
        return candidates, exclusions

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
                    f"Requested {num_samples} samples but only {len(candidates)} exist"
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
        split_counts: dict[str, int] = {}
        instance_counts: dict[str, int] = {}
        visibility_counts: dict[str, int] = {}
        video_ids: set[tuple[str, str]] = set()
        frame_ids: set[tuple[str, str, str]] = set()
        object_ids: set[tuple[str, str, str]] = set()
        annotation_ids: set[tuple[str, str]] = set()
        for candidate in candidates:
            record = candidate.record
            split_counts[record.split] = split_counts.get(record.split, 0) + 1
            instance_counts[record.instance_stratum] = (
                instance_counts.get(record.instance_stratum, 0) + 1
            )
            visibility_counts[record.visibility_stratum] = (
                visibility_counts.get(record.visibility_stratum, 0) + 1
            )
            video_ids.add((record.split, record.video_id))
            frame_ids.update(
                (record.split, record.video_id, frame_name)
                for frame_name in record.frame_names
            )
            object_ids.update(
                (record.split, record.video_id, object_id)
                for object_id in record.object_ids
            )
            annotation_ids.update(
                (record.split, annotation_id) for annotation_id in record.annotation_ids
            )
        exclusion_counts: dict[str, int] = {}
        for exclusion in exclusions:
            exclusion_counts[exclusion.reason] = (
                exclusion_counts.get(exclusion.reason, 0) + 1
            )
        report: dict[str, Any] = {
            "schema_version": "task-156-source-inventory/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "dataset": DATASET_NAME,
            "configuration": {
                "splits": ["train", "valid_u"],
                "fps": PRESENTATION_FPS,
                "overlay_color_rgb": list(OVERLAY_COLOR_RGB),
                "overlay_alpha": (OVERLAY_ALPHA_NUMERATOR / OVERLAY_ALPHA_DENOMINATOR),
            },
            "candidate_count": len(candidates),
            "split_candidate_counts": dict(sorted(split_counts.items())),
            "candidate_video_count": len(video_ids),
            "candidate_frame_count": len(frame_ids),
            "object_reference_count": len(object_ids),
            "annotation_id_count": len(annotation_ids),
            "instance_stratum_counts": dict(sorted(instance_counts.items())),
            "visibility_stratum_counts": dict(sorted(visibility_counts.items())),
            "exclusion_count": len(exclusions),
            "exclusion_reason_counts": dict(sorted(exclusion_counts.items())),
            "first_candidate": candidates[0].stable_key if candidates else None,
            "last_candidate": candidates[-1].stable_key if candidates else None,
        }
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

    def _load_rgb_frame(
        self, record: ExpressionRecord, frame_index: int
    ) -> Image.Image:
        frame_name = record.frame_names[frame_index]
        with (
            self.source.open_frame(record, frame_name) as stream,
            Image.open(stream) as image,
        ):
            image.load()
            if image.format != "JPEG":
                raise ValueError(
                    f"Source frame is not JPEG: {record.stable_key}/{frame_name}"
                )
            return image.convert("RGB")

    def _union_mask(self, record: ExpressionRecord, frame_index: int) -> Image.Image:
        union = Image.new("L", (record.width, record.height), 0)
        for rle in self.source.union_rles_for_frame(record, frame_index):
            decoded = decode_rle(rle)
            if decoded.size != union.size:
                raise ValueError(
                    f"Mask geometry differs in {record.stable_key} frame {frame_index}"
                )
            union = ImageChops.lighter(union, decoded)
        return union

    @staticmethod
    def _overlay(source: Image.Image, mask: Image.Image) -> Image.Image:
        if source.mode != "RGB" or mask.mode != "L" or source.size != mask.size:
            raise ValueError("Overlay requires aligned RGB source and L mask")
        red, green, blue = source.split()
        denominator = OVERLAY_ALPHA_DENOMINATOR
        numerator = OVERLAY_ALPHA_NUMERATOR

        def blend_lut(overlay_value: int) -> list[int]:
            return [
                (
                    value * (denominator - numerator)
                    + overlay_value * numerator
                    + denominator // 2
                )
                // denominator
                for value in range(256)
            ]

        overlay = Image.merge(
            "RGB",
            (
                red.point(blend_lut(OVERLAY_COLOR_RGB[0])),
                green.point(blend_lut(OVERLAY_COLOR_RGB[1])),
                blue.point(blend_lut(OVERLAY_COLOR_RGB[2])),
            ),
        )
        return Image.composite(overlay, source, mask)

    def _expected_target(
        self,
        record: ExpressionRecord,
        frame_index: int,
        source_image: Image.Image,
    ) -> tuple[Image.Image, Image.Image]:
        mask = self._union_mask(record, frame_index)
        return self._overlay(source_image, mask), mask

    def _encode_pair(
        self,
        candidate: Candidate,
        input_path: Path,
        target_path: Path,
    ) -> tuple[int, int]:
        record = candidate.record
        first = self._load_rgb_frame(record, 0)
        width, height = first.size
        if (width, height) != (record.width, record.height):
            raise ValueError(
                f"JPEG/RLE geometry mismatch for {record.stable_key}: "
                f"{first.size} != {(record.width, record.height)}"
            )
        input_encoder = _RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=input_path,
            width=width,
            height=height,
            fps=PRESENTATION_FPS,
        )
        target_encoder = _RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=target_path,
            width=width,
            height=height,
            fps=PRESENTATION_FPS,
        )
        try:
            for frame_index in range(len(record.frame_names)):
                image = (
                    first
                    if frame_index == 0
                    else self._load_rgb_frame(record, frame_index)
                )
                if image.size != (width, height):
                    raise ValueError(
                        f"JPEG geometry changed in {record.stable_key}: "
                        f"{image.size} != {(width, height)}"
                    )
                target, _ = self._expected_target(record, frame_index, image)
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
        videos = [stream for stream in streams if stream.get("codec_type") == "video"]
        audios = [stream for stream in streams if stream.get("codec_type") == "audio"]
        if len(videos) != 1 or audios:
            raise ValueError(f"Expected one video stream and no audio: {path}")
        stream = videos[0]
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
            "fps": float(Fraction(stream["avg_frame_rate"])),
            "num_frames": int(stream["nb_frames"]),
        }

    def _metadata(self, candidate: Candidate) -> dict[str, Any]:
        record = candidate.record
        optional = {
            "video_id": record.video_id,
            "expression_id": record.expression_id,
            "expression": record.expression,
            "object_ids": list(record.object_ids),
            "annotation_ids": list(record.annotation_ids),
            "frame_names": list(record.frame_names),
            "target_instance_count": record.target_instance_count,
            "instance_visible_frame_counts": list(record.instance_visible_frame_counts),
            "frames_with_any_target": record.frames_with_any_target,
            "visibility_stratum": record.visibility_stratum,
            "instance_stratum": record.instance_stratum,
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
                "split": record.split,
                "sample_id": record.stable_key,
                "uri": f"{RAW_S3_PREFIX}/{record.split}/",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": record.width,
                    "height": record.height,
                    "fps": PRESENTATION_FPS,
                    "num_frames": len(record.frame_names),
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": record.width,
                    "height": record.height,
                    "fps": PRESENTATION_FPS,
                    "num_frames": len(record.frame_names),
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
    ) -> None:
        record = candidate.record
        frame_bytes = record.width * record.height * 3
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
            for frame_index in range(len(record.frame_names)):
                source_image = self._load_rgb_frame(record, frame_index)
                expected_target, mask = self._expected_target(
                    record, frame_index, source_image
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
                observed_input = Image.frombytes(
                    "RGB", source_image.size, observed_input_bytes
                )
                observed_target = Image.frombytes(
                    "RGB", source_image.size, observed_target_bytes
                )
                input_error = ImageChops.difference(observed_input, source_image)
                target_error = ImageChops.difference(observed_target, expected_target)
                if (
                    max(maximum for _, maximum in input_error.getextrema())
                    > MAX_RGB_COLOR_CONVERSION_ERROR
                ):
                    raise ValueError(
                        f"Input color conversion exceeded tolerance at frame {frame_index}"
                    )
                if (
                    max(maximum for _, maximum in target_error.getextrema())
                    > MAX_RGB_COLOR_CONVERSION_ERROR
                ):
                    raise ValueError(
                        f"Target color conversion exceeded tolerance at frame {frame_index}"
                    )
                observed_change = ImageChops.difference(observed_target, observed_input)
                background_change = observed_change.copy()
                background_change.paste((0, 0, 0), mask=mask)
                if background_change.getbbox() is not None:
                    raise ValueError(
                        f"Decoded target changed pixels outside GT mask at frame {frame_index}"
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
            raise ValueError(f"Invalid Task 156 sample directory: {path}")
        files = {item.name for item in path.iterdir() if item.is_file()}
        if files != EXPECTED_SAMPLE_FILES:
            raise ValueError(f"Sample does not contain exactly four files: {path}")
        if any((path / name).stat().st_size <= 0 for name in files):
            raise ValueError(f"Sample contains an empty file: {path}")
        expected_prompt = self.prompt(candidate.record.expression).encode("utf-8")
        if (path / "prompt.txt").read_bytes() != expected_prompt:
            raise ValueError(f"Prompt bytes do not match frozen template: {path}")
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        if metadata != self._metadata(candidate):
            raise ValueError(f"Metadata does not describe selected expression: {path}")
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
        if metadata["media"]["input"] != {
            **metadata["media"]["target"],
            "file": "input_video.mp4",
        }:
            raise ValueError("Task 156 Input and Target must be frame-aligned")
        self._verify_pixels(
            candidate,
            input_path=path / "input_video.mp4",
            target_path=path / "target_video.mp4",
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
            self._encode_pair(
                candidate,
                temporary / "input_video.mp4",
                temporary / "target_video.mp4",
            )
            (temporary / "prompt.txt").write_bytes(
                self.prompt(candidate.record.expression).encode("utf-8")
            )
            (temporary / "metadata.json").write_text(
                json.dumps(self._metadata(candidate), ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
            self.validate_sample(candidate, temporary)
            temporary.rename(destination)
            return destination, "generated"
        finally:
            if temporary_parent.exists():
                shutil.rmtree(temporary_parent)

    def generate(self, candidates: tuple[Candidate, ...]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for candidate in candidates:
            output, status = self._generate_one(candidate)
            results.append(
                {
                    "sample_id": candidate.sample_id,
                    "candidate_index": candidate.index,
                    "stable_key": candidate.stable_key,
                    "status": status,
                    "output": str(output),
                }
            )
        return results

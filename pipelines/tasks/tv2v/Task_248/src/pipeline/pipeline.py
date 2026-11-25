from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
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
    OUTPUT_FPS,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    PipelineConfig,
)
from .render import render_target_frame
from .source import Candidate, TAOSource


SAMPLE_ID = re.compile(rf"^{re.escape(TASK_ID)}_{re.escape(TASK_NAME)}_[0-9]{{9}}$")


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
            f"{OUTPUT_FPS:g}",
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
                "keyint=8:min-keyint=8:scenecut=0:"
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
        self.process.stderr.close()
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
        for stream in (self.process.stdin, self.process.stderr):
            if stream is not None and not stream.closed:
                stream.close()


class Task248Pipeline:
    def __init__(self, config: PipelineConfig, source: TAOSource):
        config.validate()
        self.config = config
        self.source = source
        if config.formal and any(
            item.version_id is None for item in source.inventory.objects.values()
        ):
            raise ValueError(
                "Formal generation requires VersionId for every Raw object"
            )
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
    def prompt(candidate: Candidate) -> str:
        return PROMPT_TEMPLATE.format(category=candidate.category_prompt)

    def candidates(self) -> tuple[Candidate, ...]:
        return self.source.candidates()

    def inventory_report(self) -> dict[str, Any]:
        return self.source.inventory_report()

    @staticmethod
    def select(
        candidates: tuple[Candidate, ...],
        *,
        num_samples: int | None,
        sample_indices: tuple[int, ...] | None,
        all_samples: bool,
    ) -> tuple[Candidate, ...]:
        selected_modes = sum(
            value
            for value in (
                num_samples is not None,
                sample_indices is not None,
                all_samples,
            )
        )
        if selected_modes != 1:
            raise ValueError(
                "Select exactly one of num_samples, sample_indices, or all_samples"
            )
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("num_samples must be positive")
            return candidates[:num_samples]
        if sample_indices is not None:
            by_index = {candidate.index: candidate for candidate in candidates}
            missing = [index for index in sample_indices if index not in by_index]
            if missing:
                raise ValueError(f"Unknown sample indices: {missing}")
            return tuple(by_index[index] for index in sample_indices)
        return candidates

    def _load_rgb_frame(self, candidate: Candidate, frame_index: int) -> Image.Image:
        with (
            self.source.open_frame(candidate, frame_index) as stream,
            Image.open(stream) as image,
        ):
            image.load()
            rgb = image.convert("RGB")
        frame = candidate.frames[frame_index]
        if rgb.size != (frame.width, frame.height):
            raise ValueError(
                f"Source JPEG geometry mismatch for {frame.file_name}: "
                f"{rgb.size} != {(frame.width, frame.height)}"
            )
        return rgb

    def _encode_pair(
        self,
        candidate: Candidate,
        input_path: Path,
        target_path: Path,
    ) -> tuple[int, int]:
        first = self._load_rgb_frame(candidate, 0)
        width, height = first.size
        input_encoder = _RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=input_path,
            width=width,
            height=height,
        )
        target_encoder = _RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=target_path,
            width=width,
            height=height,
        )
        try:
            for frame_index in range(candidate.frame_count):
                source_image = (
                    first
                    if frame_index == 0
                    else self._load_rgb_frame(candidate, frame_index)
                )
                if source_image.size != (width, height):
                    raise ValueError(
                        f"TAO source geometry changes within {candidate.stable_key}"
                    )
                target_image = render_target_frame(candidate, frame_index, source_image)
                input_encoder.write(source_image.tobytes())
                target_encoder.write(target_image.tobytes())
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

    def _metadata(
        self, candidate: Candidate, *, width: int, height: int
    ) -> dict[str, Any]:
        visible_frames_by_instance = []
        for instance in candidate.instances:
            visible_frames_by_instance.append(
                {
                    "instance_number": instance.instance_number,
                    "track_id": instance.track_id,
                    "visible_output_frame_indices": [
                        index
                        for index, boxes in enumerate(candidate.boxes_by_frame)
                        if instance.instance_number in boxes
                    ],
                }
            )
        optional = {
            "source_dataset": candidate.source_dataset,
            "source_video_id": candidate.video_id,
            "source_video_name": candidate.video_name,
            "target_category_id": candidate.category_id,
            "target_category_name": candidate.category_name,
            "prompt_category": candidate.category_prompt,
            "target_category_frequency": candidate.category_frequency,
            "official_frame_indices": [frame.frame_index for frame in candidate.frames],
            "official_frame_names_sha256": candidate.frame_names_sha256,
            "target_instances": visible_frames_by_instance,
            "target_instance_count": candidate.instance_count,
            "reappearing_instance_numbers": list(
                candidate.reappearing_instance_numbers
            ),
            "distractor_category_ids": list(candidate.distractor_category_ids),
            "max_simultaneous_visible_targets": candidate.max_simultaneous_targets,
            "target_annotation_digest_sha256": candidate.annotation_digest_sha256,
            "source_inventory_digest_sha256": self.source.inventory.inventory_digest,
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
                "split": candidate.split,
                "sample_id": candidate.stable_key,
                "uri": self.source.source_uri(candidate),
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": width,
                    "height": height,
                    "fps": OUTPUT_FPS,
                    "num_frames": candidate.frame_count,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": width,
                    "height": height,
                    "fps": OUTPUT_FPS,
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
            for frame_index in range(candidate.frame_count):
                source_image = self._load_rgb_frame(candidate, frame_index)
                expected_target = render_target_frame(
                    candidate, frame_index, source_image
                )
                observed_input_bytes = _read_exact(input_decoder.stdout, frame_bytes)
                observed_target_bytes = _read_exact(target_decoder.stdout, frame_bytes)
                if (
                    len(observed_input_bytes) != frame_bytes
                    or len(observed_target_bytes) != frame_bytes
                ):
                    raise ValueError(f"Short decoded frame at index {frame_index}")
                observed_input = Image.frombytes(
                    "RGB", (width, height), observed_input_bytes
                )
                observed_target = Image.frombytes(
                    "RGB", (width, height), observed_target_bytes
                )
                input_error = ImageChops.difference(observed_input, source_image)
                target_error = ImageChops.difference(observed_target, expected_target)
                input_max = max(maximum for _, maximum in input_error.getextrema())
                target_max = max(maximum for _, maximum in target_error.getextrema())
                if input_max > MAX_RGB_COLOR_CONVERSION_ERROR:
                    raise ValueError(
                        f"Input RGB error {input_max} exceeds "
                        f"{MAX_RGB_COLOR_CONVERSION_ERROR} at frame {frame_index}"
                    )
                if target_max > MAX_RGB_COLOR_CONVERSION_ERROR:
                    raise ValueError(
                        f"Target RGB error {target_max} exceeds "
                        f"{MAX_RGB_COLOR_CONVERSION_ERROR} at frame {frame_index}"
                    )
                expected_change = ImageChops.difference(expected_target, source_image)
                red, green, blue = expected_change.split()
                expected_mask = ImageChops.lighter(
                    ImageChops.lighter(red, green), blue
                ).point(lambda value: 255 if value else 0)
                observed_change = ImageChops.difference(observed_target, observed_input)
                background_change = observed_change.copy()
                background_change.paste((0, 0, 0), mask=expected_mask)
                if background_change.getbbox() is not None:
                    raise ValueError(
                        "Target changed decoded pixels outside official target "
                        f"boxes/labels at frame {frame_index}"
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
                for stream in (process.stdout, process.stderr):
                    if stream is not None and not stream.closed:
                        stream.close()

    def validate_sample(self, candidate: Candidate, path: Path) -> None:
        if path.name != candidate.sample_id or not SAMPLE_ID.fullmatch(path.name):
            raise ValueError(f"Invalid Task 248 sample directory: {path}")
        entries = list(path.iterdir())
        files = {item.name for item in entries}
        if files != EXPECTED_SAMPLE_FILES or any(
            not item.is_file() or item.is_symlink() for item in entries
        ):
            raise ValueError(f"Sample does not contain exactly four files: {path}")
        if any((path / name).stat().st_size <= 0 for name in files):
            raise ValueError(f"Sample contains an empty file: {path}")
        expected_prompt = self.prompt(candidate).encode("utf-8")
        if (path / "prompt.txt").read_bytes() != expected_prompt:
            raise ValueError(f"Prompt bytes do not match the frozen template: {path}")
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        width = metadata["media"]["input"]["width"]
        height = metadata["media"]["input"]["height"]
        if metadata != self._metadata(candidate, width=width, height=height):
            raise ValueError(f"Metadata does not bind the selected TAO pair: {path}")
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
            raise ValueError("Task 248 Input and Target must be frame-aligned")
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
                self.prompt(candidate).encode("utf-8")
            )
            metadata = self._metadata(candidate, width=width, height=height)
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            self.validate_sample(candidate, temporary)
            if destination.exists():
                raise FileExistsError(
                    f"Output appeared during generation: {destination}"
                )
            temporary.rename(destination)
            return destination, "generated"
        finally:
            if temporary_parent.exists():
                shutil.rmtree(temporary_parent)

    def generate(self, candidates: tuple[Candidate, ...]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for candidate in candidates:
            output, status = self._generate_one(candidate)
            files = []
            for name in sorted(EXPECTED_SAMPLE_FILES):
                path = output / name
                files.append(
                    {
                        "file": name,
                        "size_bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                )
            results.append(
                {
                    "status": status,
                    "sample_id": candidate.sample_id,
                    "candidate_index": candidate.index,
                    "stable_key": candidate.stable_key,
                    "output": str(output),
                    "files": files,
                }
            )
        return results

    @staticmethod
    def write_report(path: Path, report: dict[str, Any]) -> None:
        _write_same_or_fail(
            path,
            json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n",
        )

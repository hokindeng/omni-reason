"""Scalable open-movie implementation of Task 405."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline.config import FPS, FRAME_COUNT, HEIGHT, PROMPT, RAW_PREFIX, TASK_ID, TASK_NAME, WIDTH
from src.pipeline.film_source import FilmCandidate, load_source_lock, plan_candidates, select_candidates
from src.pipeline.rain_renderer import fitted_content_rect, render_rain_video


PIPELINE_VERSION = "0.3.0"
FOUR_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _rate(value: str) -> Fraction:
    numerator, denominator = value.split("/", 1)
    return Fraction(int(numerator), int(denominator))


def _encoding_args() -> list[str]:
    return [
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-level:v",
        "4.1",
        "-x264-params",
        "keyint=48:min-keyint=48:scenecut=0:open-gop=0",
        "-threads",
        "1",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
    ]


class OpenMovieRainRestorationPipeline:
    """Generate paired rain/clean clips from a sealed open-movie inventory."""

    def __init__(
        self,
        *,
        source_root: Path,
        source_lock: Path,
        output_root: Path,
        producing_commit: str,
    ) -> None:
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            raise RuntimeError("ffmpeg and ffprobe must be available on PATH")
        if re.fullmatch(r"[0-9a-f]{40}", producing_commit) is None:
            raise ValueError("producing commit must be a full lowercase Git SHA")
        self.source_root = source_root
        self.source_lock_path = source_lock
        self.output_root = output_root
        self.producing_commit = producing_commit
        self.source_lock, sources = load_source_lock(source_lock)
        self.source_lock_sha256 = sha256_file(source_lock)
        self.objects = {item["source_id"]: item for item in self.source_lock["objects"]}
        self.source_probes: dict[str, dict[str, Any]] = {}
        self._validate_local_sources()
        self.candidates = plan_candidates(sources)

    def _source_path(self, source_id: str) -> Path:
        return self.source_root / self.objects[source_id]["filename"]

    @staticmethod
    def _source_probe(path: Path) -> dict[str, Any]:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate:format=duration",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        payload = json.loads(result.stdout)
        if len(payload.get("streams", [])) != 1:
            raise ValueError(f"source must expose one selected video stream: {path}")
        stream = payload["streams"][0]
        return {
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "fps": _rate(stream["avg_frame_rate"]),
            "duration": float(payload["format"]["duration"]),
        }

    def _validate_local_sources(self) -> None:
        seen_paths: set[Path] = set()
        for source_id, item in self.objects.items():
            path = self._source_path(source_id)
            if path in seen_paths:
                raise ValueError(f"duplicate local source path: {path}")
            if not path.is_file() or path.stat().st_size != item["bytes"]:
                raise ValueError(f"local source size is invalid: {path}")
            if sha256_file(path) != item["sha256"]:
                raise ValueError(f"local source SHA-256 is invalid: {path}")
            probe = self._source_probe(path)
            available_frames = int(probe["duration"] * FPS)
            last_approved_frame = max(end for _, end in item["usable_intervals_24fps"])
            if available_frames < last_approved_frame:
                raise ValueError(f"approved interval exceeds source duration: {source_id}")
            if probe["width"] <= 0 or probe["height"] <= 0 or probe["fps"] <= 0:
                raise ValueError(f"invalid video stream: {source_id}")
            self.source_probes[source_id] = probe
            seen_paths.add(path)

    def select(self, count: int) -> tuple[FilmCandidate, ...]:
        return select_candidates(self.candidates, count)

    @staticmethod
    def _probe_output(path: Path) -> dict[str, Any]:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,profile,pix_fmt,width,height,avg_frame_rate,nb_frames",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        payload = json.loads(result.stdout)
        video = [stream for stream in payload.get("streams", []) if stream.get("codec_type") == "video"]
        audio = [stream for stream in payload.get("streams", []) if stream.get("codec_type") == "audio"]
        if len(video) != 1 or audio:
            raise ValueError(f"expected one video stream and no audio: {path}")
        stream = video[0]
        observed = {
            "file": path.name,
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "fps": float(_rate(stream["avg_frame_rate"])),
            "num_frames": int(stream["nb_frames"]),
        }
        if (
            stream.get("codec_name") != "h264"
            or stream.get("profile") != "High"
            or stream.get("pix_fmt") != "yuv420p"
            or observed["width"] != WIDTH
            or observed["height"] != HEIGHT
            or observed["fps"] != float(FPS)
            or observed["num_frames"] != FRAME_COUNT
            or abs(float(payload["format"]["duration"]) - FRAME_COUNT / FPS) > 0.001
        ):
            raise ValueError(f"output media contract mismatch: {path}")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return observed

    def _render_target(self, candidate: FilmCandidate, output: Path) -> tuple[int, int, int, int]:
        source = self._source_path(candidate.source_id)
        start_seconds = candidate.first_frame_24fps / FPS
        probe = self.source_probes[candidate.source_id]
        content_rect = fitted_content_rect(
            probe["width"],
            probe["height"],
            WIDTH,
            HEIGHT,
        )
        x, y, content_width, content_height = content_rect
        video_filter = (
            f"fps={FPS},"
            f"scale={content_width}:{content_height}:flags=lanczos,"
            f"pad={WIDTH}:{HEIGHT}:{x}:{y}:color=black,"
            "setsar=1,format=yuv420p"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-ss",
                f"{start_seconds:.9f}",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-vf",
                video_filter,
                "-frames:v",
                str(FRAME_COUNT),
                *_encoding_args(),
                str(output),
            ],
            check=True,
        )
        return content_rect

    def _metadata(self, candidate: FilmCandidate) -> dict[str, Any]:
        item = self.objects[candidate.source_id]
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": "Blender Studio Open Movies + deterministic temporal particle rain",
                "split": "curated-open-movie",
                "sample_id": candidate.source_id_text,
                "uri": RAW_PREFIX,
            },
            "media": {
                "input": {"file": "input_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": float(FPS), "num_frames": FRAME_COUNT},
                "target": {"file": "target_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": float(FPS), "num_frames": FRAME_COUNT},
            },
            "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": self.producing_commit},
            "optional": {
                "candidate_ordinal": candidate.ordinal,
                "candidate_pool_index": candidate.pool_index,
                "film_source_id": candidate.source_id,
                "film_title": candidate.title,
                "source_filename": candidate.filename,
                "source_release_id": item["release_id"],
                "source_url": item["source_url"],
                "source_official_record_url": item["official_record_url"],
                "source_sha256": candidate.source_sha256,
                "source_s3_uri": item["s3_uri"],
                "source_s3_version_id": item["s3_version_id"],
                "source_license": item["license"],
                "source_attribution": item["attribution"],
                "source_frame_start_24fps": candidate.first_frame_24fps,
                "source_frame_end_24fps": candidate.last_frame_24fps,
                "rain_renderer": "task405-temporal-particle-rain/1",
                "rain_seed": candidate.rain_seed,
                "source_lock_sha256": self.source_lock_sha256,
                "content_acceptance_threshold": None,
            },
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=self.producing_commit, require_1_2=True)
        return metadata

    def _validate_sample(self, root: Path, expected: dict[str, Any]) -> dict[str, Any]:
        if not root.is_dir() or {item.name for item in root.iterdir()} != FOUR_FILES:
            raise ValueError(f"sample four-file contract failed: {root}")
        if any(not (root / name).is_file() or (root / name).stat().st_size <= 0 for name in FOUR_FILES):
            raise ValueError(f"sample payload is invalid: {root}")
        if (root / "prompt.txt").read_bytes() != PROMPT.encode("utf-8"):
            raise ValueError(f"prompt bytes differ: {root}")
        observed_metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        if observed_metadata != expected:
            raise ValueError(f"metadata differs: {root}")
        input_media = self._probe_output(root / "input_video.mp4")
        target_media = self._probe_output(root / "target_video.mp4")
        if expected["media"] != {"input": input_media, "target": target_media}:
            raise ValueError(f"media metadata differs: {root}")
        input_sha = sha256_file(root / "input_video.mp4")
        target_sha = sha256_file(root / "target_video.mp4")
        if input_sha == target_sha:
            raise ValueError(f"input and target are unexpectedly identical: {root}")
        return {
            "input_sha256": input_sha,
            "target_sha256": target_sha,
            "input_bytes": (root / "input_video.mp4").stat().st_size,
            "target_bytes": (root / "target_video.mp4").stat().st_size,
        }

    @staticmethod
    def _publish_create_only(temporary: Path, destination: Path) -> None:
        try:
            destination.mkdir()
        except FileExistsError as error:
            raise ValueError(f"destination appeared during generation: {destination}") from error
        for name in sorted(FOUR_FILES):
            os.rename(temporary / name, destination / name)
        temporary.rmdir()

    def generate(self, candidates: Iterable[FilmCandidate]) -> dict[str, Any]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        rows = []
        for candidate in candidates:
            metadata = self._metadata(candidate)
            destination = self.output_root / candidate.sample_id
            if destination.exists():
                media = self._validate_sample(destination, metadata)
                rows.append({"sample_id": candidate.sample_id, "status": "skipped-valid-existing", **media})
                continue
            temporary = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=self.output_root))
            try:
                target = temporary / "target_video.mp4"
                content_rect = self._render_target(candidate, target)
                render_rain_video(
                    target,
                    temporary / "input_video.mp4",
                    seed=candidate.rain_seed,
                    frame_count=FRAME_COUNT,
                    fps=FPS,
                    width=WIDTH,
                    height=HEIGHT,
                    content_rect=content_rect,
                )
                (temporary / "prompt.txt").write_text(PROMPT, encoding="utf-8")
                (temporary / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                media = self._validate_sample(temporary, metadata)
                self._publish_create_only(temporary, destination)
                rows.append({"sample_id": candidate.sample_id, "status": "created", **media})
            except Exception:
                shutil.rmtree(temporary, ignore_errors=True)
                raise
        return {
            "schema": "task405-open-movie-generation-audit/1",
            "pipeline_version": PIPELINE_VERSION,
            "producing_commit": self.producing_commit,
            "source_lock_sha256": self.source_lock_sha256,
            "candidate_inventory_count": len(self.candidates),
            "sample_count": len(rows),
            "samples": rows,
        }

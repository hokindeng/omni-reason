"""Build frame-aligned RobustSpring-rain to Spring-clean V2V samples."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline.config import (
    CLEAN_PATTERN,
    EXPECTED_CLEAN_ARCHIVE_BYTES,
    EXPECTED_CLEAN_DATAFILE_ID,
    EXPECTED_CLEAN_DOI,
    EXPECTED_CLEAN_MD5,
    EXPECTED_CLEAN_PUBLISHER_ETAG,
    EXPECTED_CLEAN_SHA256,
    EXPECTED_RAIN_ARCHIVE_BYTES,
    EXPECTED_RAIN_DATAFILE_ID,
    EXPECTED_RAIN_DOI,
    EXPECTED_RAIN_MD5,
    EXPECTED_RAIN_PUBLISHER_ETAG,
    EXPECTED_RAIN_SHA256,
    EXPECTED_SEQUENCE_LENGTHS,
    FPS,
    FRAME_COUNT,
    HEIGHT,
    PIPELINE_VERSION,
    PROMPT,
    RAIN_PATTERN,
    RAW_PREFIX,
    SAMPLE_COUNT,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
FOUR_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    sequence: str
    first_frame: int
    last_frame: int
    window_position: str

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"

    @property
    def source_id(self) -> str:
        return (
            f"sequence={self.sequence};camera=left;"
            f"frames={self.first_frame:04d}-{self.last_frame:04d}"
        )


def _hash_file(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _rate(value: str) -> Fraction:
    numerator, denominator = value.split("/", 1)
    return Fraction(int(numerator), int(denominator))


class RainRestorationPipeline:
    def __init__(
        self,
        *,
        clean_archive: Path,
        rain_archive: Path,
        source_lock: Path,
        output_root: Path,
        producing_commit: str,
    ) -> None:
        self.clean_archive = clean_archive
        self.rain_archive = rain_archive
        self.source_lock_path = source_lock
        self.output_root = output_root
        self.producing_commit = producing_commit
        self.source_lock = json.loads(source_lock.read_text(encoding="utf-8"))
        self.source_lock_sha256 = _sha256_file(source_lock)
        self._validate_runtime()
        self._validate_source_lock()
        self.clean_index, self.rain_index = self._index_archives()
        self.candidates, self.selection_audit = self._plan_candidates()

    def _validate_runtime(self) -> None:
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            raise RuntimeError("ffmpeg and ffprobe must be available on PATH")
        if re.fullmatch(r"[0-9a-f]{40}", self.producing_commit) is None:
            raise ValueError("producing commit must be a full lowercase Git SHA")

    def _validate_source_lock(self) -> None:
        expected_keys = {
            "schema",
            "task",
            "raw_prefix",
            "license",
            "privacy",
            "cadence",
            "objects",
        }
        if set(self.source_lock) != expected_keys:
            raise ValueError("source lock schema fields are invalid")
        if self.source_lock["schema"] != "task405-raw-source-lock/1":
            raise ValueError("source lock schema is invalid")
        if self.source_lock["task"] != {"id": TASK_ID, "name": TASK_NAME}:
            raise ValueError("source lock task identity is invalid")
        if self.source_lock["raw_prefix"] != RAW_PREFIX:
            raise ValueError("source lock Raw prefix is non-canonical")
        if self.source_lock["license"] != "CC BY 4.0":
            raise ValueError("source lock license does not match approved source")
        if self.source_lock["privacy"] != "synthetic-open-movie-no-personal-data":
            raise ValueError("source lock privacy disposition is invalid")
        if self.source_lock["cadence"] != {
            "fps": FPS,
            "basis": "official-spring-movie-24fps-plus-consecutive-dataset-frames",
        }:
            raise ValueError("source lock cadence is invalid")

        objects = self.source_lock["objects"]
        if set(objects) != {"clean", "rain"}:
            raise ValueError("source lock must contain clean and rain objects")
        expectations = {
            "clean": (
                self.clean_archive,
                "test_frame_left.zip",
                EXPECTED_CLEAN_ARCHIVE_BYTES,
                EXPECTED_CLEAN_MD5,
                EXPECTED_CLEAN_SHA256,
                EXPECTED_CLEAN_DOI,
                "2.0",
                EXPECTED_CLEAN_DATAFILE_ID,
                EXPECTED_CLEAN_PUBLISHER_ETAG,
            ),
            "rain": (
                self.rain_archive,
                "rain.zip",
                EXPECTED_RAIN_ARCHIVE_BYTES,
                EXPECTED_RAIN_MD5,
                EXPECTED_RAIN_SHA256,
                EXPECTED_RAIN_DOI,
                "1.0",
                EXPECTED_RAIN_DATAFILE_ID,
                EXPECTED_RAIN_PUBLISHER_ETAG,
            ),
        }
        for role, (
            path,
            filename,
            size,
            expected_md5,
            expected_sha256,
            expected_doi,
            expected_version,
            expected_datafile_id,
            expected_publisher_etag,
        ) in expectations.items():
            item = objects[role]
            required = {
                "filename",
                "bytes",
                "md5",
                "sha256",
                "doi",
                "version",
                "datafile_id",
                "publisher_etag",
                "s3_uri",
                "s3_version_id",
                "etag",
            }
            if set(item) != required:
                raise ValueError(f"source lock objects.{role} fields are invalid")
            if item["filename"] != filename or item["bytes"] != size:
                raise ValueError(f"source lock objects.{role} identity is invalid")
            if item["md5"] != expected_md5:
                raise ValueError(f"source lock objects.{role} MD5 is invalid")
            if re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is None:
                raise ValueError(f"source lock objects.{role} SHA-256 is invalid")
            if item["sha256"] != expected_sha256:
                raise ValueError(f"source lock objects.{role} SHA-256 is invalid")
            if (
                item["doi"] != expected_doi
                or item["version"] != expected_version
                or item["datafile_id"] != expected_datafile_id
                or item["publisher_etag"] != expected_publisher_etag
            ):
                raise ValueError(f"source lock objects.{role} publisher identity is invalid")
            if item["s3_uri"] != f"{RAW_PREFIX}archives/{filename}":
                raise ValueError(f"source lock objects.{role} S3 URI is invalid")
            if (
                not isinstance(item["s3_version_id"], str)
                or not item["s3_version_id"]
                or not isinstance(item["etag"], str)
                or re.fullmatch(r"[0-9a-f]{32}(?:-[1-9][0-9]*)?", item["etag"])
                is None
            ):
                raise ValueError(f"source lock objects.{role} lacks S3 identity")
            if not path.is_file() or path.stat().st_size != size:
                raise ValueError(f"local {role} archive size is invalid")
            observed_md5, observed_sha256 = _hash_file(path)
            if observed_md5 != item["md5"] or observed_sha256 != item["sha256"]:
                raise ValueError(f"local {role} archive digest is invalid")

    @staticmethod
    def _logical_index(
        archive: zipfile.ZipFile,
        pattern: re.Pattern[str],
    ) -> dict[tuple[str, int], zipfile.ZipInfo]:
        result: dict[tuple[str, int], zipfile.ZipInfo] = {}
        for item in archive.infolist():
            match = pattern.fullmatch(item.filename)
            if match is None:
                continue
            key = (match.group("sequence"), int(match.group("frame")))
            if key in result:
                raise ValueError(f"duplicate source frame identity: {key}")
            result[key] = item
        return result

    def _index_archives(
        self,
    ) -> tuple[
        dict[tuple[str, int], zipfile.ZipInfo],
        dict[tuple[str, int], zipfile.ZipInfo],
    ]:
        with zipfile.ZipFile(self.clean_archive) as clean_zip:
            clean = self._logical_index(clean_zip, re.compile(CLEAN_PATTERN))
            bad_clean_member = clean_zip.testzip()
        with zipfile.ZipFile(self.rain_archive) as rain_zip:
            rain = self._logical_index(rain_zip, re.compile(RAIN_PATTERN))
            bad_rain_member = rain_zip.testzip()
        if bad_clean_member is not None or bad_rain_member is not None:
            raise ValueError(
                f"ZIP CRC failure: clean={bad_clean_member}, rain={bad_rain_member}"
            )
        if len(clean) != 1000 or len(rain) != 1000:
            raise ValueError("expected exactly 1000 clean/rain left-camera frames")
        if set(clean) != set(rain):
            raise ValueError("clean/rain sequence-camera-frame identities differ")
        return clean, rain

    def _plan_candidates(self) -> tuple[list[Candidate], dict[str, Any]]:
        by_sequence: dict[str, list[int]] = defaultdict(list)
        for sequence, frame in sorted(self.clean_index):
            by_sequence[sequence].append(frame)
        observed_lengths = {key: len(value) for key, value in by_sequence.items()}
        if observed_lengths != EXPECTED_SEQUENCE_LENGTHS:
            raise ValueError("source sequence lengths differ from approved inventory")
        for sequence, frames in by_sequence.items():
            if frames != list(range(1, len(frames) + 1)):
                raise ValueError(f"sequence {sequence} is not contiguous from frame 1")

        eligible = [
            (sequence, frames)
            for sequence, frames in sorted(by_sequence.items())
            if len(frames) >= FRAME_COUNT
        ]
        base_count, remainder = divmod(SAMPLE_COUNT, len(eligible))
        planned: list[tuple[str, int, str]] = []
        overlap_rows = []
        for sequence_index, (sequence, frames) in enumerate(eligible):
            clip_count = base_count + (1 if sequence_index < remainder else 0)
            max_offset = len(frames) - FRAME_COUNT
            offsets = [
                round(position * max_offset / (clip_count - 1))
                for position in range(clip_count)
            ]
            starts = [frames[0] + offset for offset in offsets]
            if len(starts) != len(set(starts)):
                raise ValueError(f"sequence {sequence} cannot provide distinct windows")
            labels = (
                ["leading", "center", "trailing"]
                if clip_count == 3
                else ["leading", "trailing"]
            )
            for start, label in zip(starts, labels, strict=True):
                planned.append((sequence, start, label))
            overlap_rows.append(
                {
                    "sequence": sequence,
                    "clip_count": clip_count,
                    "starts": starts,
                    "maximum_adjacent_overlap_frames": max(
                        FRAME_COUNT - (right - left)
                        for left, right in zip(starts, starts[1:])
                    ),
                }
            )

        candidates = [
            Candidate(
                ordinal=index,
                sequence=sequence,
                first_frame=start,
                last_frame=start + FRAME_COUNT - 1,
                window_position=label,
            )
            for index, (sequence, start, label) in enumerate(planned, start=1)
        ]
        if len(candidates) != SAMPLE_COUNT:
            raise ValueError("candidate planner did not produce exactly 20 samples")
        for candidate in candidates:
            keys = [
                (candidate.sequence, frame)
                for frame in range(candidate.first_frame, candidate.last_frame + 1)
            ]
            if all(
                self.clean_index[key].CRC == self.rain_index[key].CRC
                and self.clean_index[key].file_size == self.rain_index[key].file_size
                for key in keys
            ):
                raise ValueError(f"candidate has byte-identical clean/rain frames: {candidate}")

        return candidates, {
            "schema": "task405-candidate-plan/1",
            "candidate_count": len(candidates),
            "eligible_sequences": [sequence for sequence, _ in eligible],
            "excluded_short_sequences": [
                {
                    "sequence": sequence,
                    "frame_count": len(frames),
                    "reason": f"fewer-than-{FRAME_COUNT}-contiguous-frames",
                }
                for sequence, frames in sorted(by_sequence.items())
                if len(frames) < FRAME_COUNT
            ],
            "overlap": overlap_rows,
            "selection_policy": (
                "All structurally eligible sequences; two or three evenly spaced "
                f"{FRAME_COUNT}-frame windows per sequence; no quality or "
                "rain-strength threshold."
            ),
        }

    def select(self, num_samples: int | None) -> list[Candidate]:
        if num_samples is None:
            return list(self.candidates)
        if num_samples <= 0 or num_samples > len(self.candidates):
            raise ValueError(f"num_samples must be in 1..{len(self.candidates)}")
        return list(self.candidates[:num_samples])

    @staticmethod
    def _member_path(kind: str, sequence: str, frame: int) -> str:
        root = "rain" if kind == "rain" else "spring"
        return (
            f"{root}/test/{sequence}/frame_left/"
            f"frame_left_{frame:04d}.png"
        )

    @staticmethod
    def _png_dimensions(header: bytes) -> tuple[int, int]:
        if len(header) < 24 or header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
            raise ValueError("source member is not a valid PNG")
        return struct.unpack(">II", header[16:24])

    def _extract_window(
        self,
        archive: zipfile.ZipFile,
        *,
        kind: str,
        candidate: Candidate,
        destination: Path,
    ) -> None:
        destination.mkdir(parents=True)
        for local_index, source_frame in enumerate(
            range(candidate.first_frame, candidate.last_frame + 1), start=1
        ):
            member = self._member_path(kind, candidate.sequence, source_frame)
            output = destination / f"frame_{local_index:04d}.png"
            with archive.open(member) as source, output.open("wb") as target:
                header = source.read(24)
                if self._png_dimensions(header) != (WIDTH, HEIGHT):
                    raise ValueError(f"unexpected PNG dimensions: {member}")
                target.write(header)
                shutil.copyfileobj(source, target, length=1024 * 1024)

    @staticmethod
    def _encode(frame_root: Path, output: Path) -> None:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-framerate",
                str(FPS),
                "-start_number",
                "1",
                "-i",
                str(frame_root / "frame_%04d.png"),
                "-frames:v",
                str(FRAME_COUNT),
                "-map",
                "0:v:0",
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
                str(output),
            ],
            check=True,
        )

    @staticmethod
    def _probe(path: Path) -> dict[str, Any]:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,profile,pix_fmt,width,height,"
                "avg_frame_rate,nb_frames",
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
        payload = json.loads(completed.stdout)
        video_streams = [
            stream
            for stream in payload.get("streams", [])
            if stream.get("codec_type") == "video"
        ]
        audio_streams = [
            stream
            for stream in payload.get("streams", [])
            if stream.get("codec_type") == "audio"
        ]
        if len(video_streams) != 1 or audio_streams:
            raise ValueError(f"expected one video stream and no audio: {path}")
        stream = video_streams[0]
        observed = {
            "file": path.name,
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "fps": float(_rate(stream["avg_frame_rate"])),
            "num_frames": int(stream["nb_frames"]),
        }
        if stream.get("codec_name") != "h264" or stream.get("profile") != "High":
            raise ValueError(f"video is not H.264 High profile: {path}")
        if stream.get("pix_fmt") != "yuv420p":
            raise ValueError(f"video is not yuv420p: {path}")
        if observed != {
            "file": path.name,
            "width": WIDTH,
            "height": HEIGHT,
            "fps": float(FPS),
            "num_frames": FRAME_COUNT,
        }:
            raise ValueError(f"video media contract mismatch: {path}: {observed}")
        duration = float(payload["format"]["duration"])
        if abs(duration - FRAME_COUNT / FPS) > 0.001:
            raise ValueError(f"video duration mismatch: {path}: {duration}")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-f",
                "null",
                "-",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return observed

    def _metadata(self, candidate: Candidate) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {
                "id": TASK_ID,
                "name": TASK_NAME,
                "modality": "v2v",
            },
            "source": {
                "dataset": "Spring v2.0 + RobustSpring v1.0",
                "split": "test",
                "sample_id": candidate.source_id,
                "uri": RAW_PREFIX,
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "fps": float(FPS),
                    "num_frames": FRAME_COUNT,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "fps": float(FPS),
                    "num_frames": FRAME_COUNT,
                },
            },
            "pipeline": {
                "name": TASK_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.producing_commit,
            },
            "optional": {
                "candidate_ordinal": candidate.ordinal,
                "sequence_id": candidate.sequence,
                "source_frame_start": candidate.first_frame,
                "source_frame_end": candidate.last_frame,
                "window_position": candidate.window_position,
                "input_member_first": self._member_path(
                    "rain", candidate.sequence, candidate.first_frame
                ),
                "input_member_last": self._member_path(
                    "rain", candidate.sequence, candidate.last_frame
                ),
                "target_member_first": self._member_path(
                    "clean", candidate.sequence, candidate.first_frame
                ),
                "target_member_last": self._member_path(
                    "clean", candidate.sequence, candidate.last_frame
                ),
            },
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.producing_commit,
            require_1_2=True,
        )
        return metadata

    def _validate_sample(
        self,
        sample_root: Path,
        expected_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        if not sample_root.is_dir():
            raise ValueError(f"sample directory is missing: {sample_root}")
        observed_names = {item.name for item in sample_root.iterdir()}
        if observed_names != FOUR_FILES:
            raise ValueError(
                f"sample must contain exactly four files: {sample_root}: {observed_names}"
            )
        if any(not (sample_root / name).is_file() for name in FOUR_FILES):
            raise ValueError(f"sample contains a non-file payload: {sample_root}")
        if any((sample_root / name).stat().st_size <= 0 for name in FOUR_FILES):
            raise ValueError(f"sample contains an empty payload: {sample_root}")
        if (sample_root / "prompt.txt").read_bytes() != PROMPT.encode("utf-8"):
            raise ValueError(f"Prompt bytes differ: {sample_root}")
        metadata = json.loads(
            (sample_root / "metadata.json").read_text(encoding="utf-8")
        )
        if metadata != expected_metadata:
            raise ValueError(f"existing Metadata differs: {sample_root}")
        validate_metadata(
            metadata,
            sample_id=expected_metadata["sample_id"],
            expected_commit=self.producing_commit,
            require_1_2=True,
        )
        input_media = self._probe(sample_root / "input_video.mp4")
        target_media = self._probe(sample_root / "target_video.mp4")
        if metadata["media"] != {"input": input_media, "target": target_media}:
            raise ValueError(f"media and Metadata differ: {sample_root}")
        input_sha = _sha256_file(sample_root / "input_video.mp4")
        target_sha = _sha256_file(sample_root / "target_video.mp4")
        if input_sha == target_sha:
            raise ValueError(f"Input and Target are unexpectedly byte-identical: {sample_root}")
        return {
            "input_sha256": input_sha,
            "target_sha256": target_sha,
            "input_bytes": (sample_root / "input_video.mp4").stat().st_size,
            "target_bytes": (sample_root / "target_video.mp4").stat().st_size,
        }

    @staticmethod
    def _publish_sample_create_only(temporary: Path, destination: Path) -> None:
        try:
            destination.mkdir()
        except FileExistsError as error:
            raise ValueError(
                f"sample destination appeared during generation: {destination}"
            ) from error
        for name in sorted(FOUR_FILES):
            os.rename(temporary / name, destination / name)
        temporary.rmdir()

    def generate(self, candidates: Iterable[Candidate]) -> dict[str, Any]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        results = []
        with zipfile.ZipFile(self.clean_archive) as clean_zip, zipfile.ZipFile(
            self.rain_archive
        ) as rain_zip:
            for candidate in candidates:
                expected_metadata = self._metadata(candidate)
                destination = self.output_root / candidate.sample_id
                if destination.exists():
                    media = self._validate_sample(destination, expected_metadata)
                    results.append(
                        {
                            "sample_id": candidate.sample_id,
                            "status": "skipped-valid-existing",
                            **media,
                        }
                    )
                    continue

                temporary = Path(
                    tempfile.mkdtemp(
                        prefix=f".{candidate.sample_id}.", dir=self.output_root
                    )
                )
                try:
                    input_frames = temporary / "input_frames"
                    target_frames = temporary / "target_frames"
                    self._extract_window(
                        rain_zip,
                        kind="rain",
                        candidate=candidate,
                        destination=input_frames,
                    )
                    self._extract_window(
                        clean_zip,
                        kind="clean",
                        candidate=candidate,
                        destination=target_frames,
                    )
                    self._encode(input_frames, temporary / "input_video.mp4")
                    self._encode(target_frames, temporary / "target_video.mp4")
                    shutil.rmtree(input_frames)
                    shutil.rmtree(target_frames)
                    (temporary / "prompt.txt").write_bytes(PROMPT.encode("utf-8"))
                    (temporary / "metadata.json").write_text(
                        json.dumps(expected_metadata, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    media = self._validate_sample(temporary, expected_metadata)
                    self._publish_sample_create_only(temporary, destination)
                    results.append(
                        {
                            "sample_id": candidate.sample_id,
                            "status": "generated",
                            **media,
                        }
                    )
                finally:
                    if temporary.exists():
                        shutil.rmtree(temporary)

        return {
            "schema": "task405-generation-audit/1",
            "status": "PASS",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "pipeline_version": PIPELINE_VERSION,
            "producing_commit": self.producing_commit,
            "source_lock_sha256": self.source_lock_sha256,
            "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
            "candidate_plan": self.selection_audit,
            "processed_count": len(results),
            "samples": results,
        }

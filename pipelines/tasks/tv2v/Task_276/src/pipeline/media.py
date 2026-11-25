"""Media probing and fail-closed alignment checks for Task 276."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any

from .config import FPS, FRAMES, HEIGHT, WIDTH


# These strings are serialized in demo evidence and are therefore an API.
TOO_FEW_FRAMES = "TOO_FEW_FRAMES"
DECODE_FAILED = "DECODE_FAILED"
FRAME_COUNT_MISMATCH = "FRAME_COUNT_MISMATCH"
RESOLUTION_MISMATCH = "RESOLUTION_MISMATCH"
FPS_MISMATCH = "FPS_MISMATCH"
DURATION_MISMATCH = "DURATION_MISMATCH"
TIME_BASE_MISMATCH = "TIME_BASE_MISMATCH"
AUDIO_NOT_ALLOWED = "AUDIO_NOT_ALLOWED"
EMPTY_MASK = "EMPTY_MASK"
TEXT_PAIR_INVALID = "TEXT_PAIR_INVALID"

FFMPEG_TIMEOUT_SECONDS = 30
# ffprobe's *_timestamp_time fields are rendered to six decimal places.  A
# delta can therefore accumulate one microsecond of textual rounding error.
FFPROBE_TIMESTAMP_TEXT_QUANTUM = Fraction(1, 1_000_000)
MAX_PTS_LINE_BYTES = 128
MAX_PROBE_JSON_BYTES = 256 * 1024
MAX_PROBE_STDERR_BYTES = 64 * 1024
_REASON_ORDER = (
    TOO_FEW_FRAMES, DECODE_FAILED, FRAME_COUNT_MISMATCH, RESOLUTION_MISMATCH,
    FPS_MISMATCH, DURATION_MISMATCH, TIME_BASE_MISMATCH, AUDIO_NOT_ALLOWED,
    EMPTY_MASK, TEXT_PAIR_INVALID,
)


class MediaContractError(ValueError):
    """A video or mask violates the fixed Task 276 media contract."""


class MediaEnvironmentError(MediaContractError):
    """Media tooling/environment failed; candidate quality is inconclusive."""


class MediaToolUnavailable(MediaEnvironmentError):
    """FFmpeg/ffprobe is unavailable; the caller must treat media QA as blocked."""


class Quality(str, Enum):
    """Stable eligibility state for a media decision."""

    PASS = "PASS"
    FAIL = "FAIL"


@dataclass(frozen=True)
class MediaProbe:
    """Legacy fixed-profile view used by the existing ViTeX writer."""

    width: int
    height: int
    fps: Fraction
    frames: int
    has_audio: bool


@dataclass(frozen=True)
class MediaFacts:
    """Exact ffprobe facts for one video stream, without a local path."""

    width: int
    height: int
    fps: Fraction
    num_frames: int
    duration: Fraction
    time_base: Fraction
    codec_type: str
    has_audio: bool
    start_time: Fraction
    pts_count: int
    pts_sha256: str

    def __post_init__(self) -> None:
        if self.codec_type != "video" or not isinstance(self.has_audio, bool):
            raise ValueError("invalid media stream facts")
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in (self.width, self.height, self.num_frames)):
            raise ValueError("media dimensions and frame count must be positive integers")
        if any(not isinstance(value, Fraction) or value <= 0 for value in (self.fps, self.duration, self.time_base)):
            raise ValueError("media timing facts must be positive rationals")
        if not isinstance(self.start_time, Fraction) or self.start_time < 0:
            raise ValueError("media start time must be a non-negative rational")
        if not isinstance(self.pts_count, int) or isinstance(self.pts_count, bool) or self.pts_count <= 0:
            raise ValueError("media PTS count must be a positive integer")
        if not isinstance(self.pts_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.pts_sha256) is None:
            raise ValueError("media PTS sha256 must be lowercase 64-hex")

    def record(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "fps": str(self.fps),
            "num_frames": self.num_frames,
            "duration": str(self.duration),
            "time_base": str(self.time_base),
            "start_time": str(self.start_time),
            "pts_count": self.pts_count,
            "pts_sha256": self.pts_sha256,
            "codec_type": self.codec_type,
            "has_audio": self.has_audio,
        }


@dataclass(frozen=True)
class MediaDecision:
    """Immutable, non-mutating eligibility result for one aligned triplet."""

    result: Quality
    reason_codes: tuple[str, ...]
    input_sha256: str | None
    target_sha256: str | None
    mask_sha256: str | None
    input_facts: MediaFacts | None
    target_facts: MediaFacts | None
    mask_facts: MediaFacts | None

    def __post_init__(self) -> None:
        if not isinstance(self.result, Quality):
            raise ValueError("result must be a Quality")
        if not isinstance(self.reason_codes, tuple) or any(code not in _REASON_ORDER for code in self.reason_codes):
            raise ValueError("reason codes are invalid")
        ordered = tuple(code for code in _REASON_ORDER if code in self.reason_codes)
        if self.reason_codes != ordered:
            raise ValueError("reason codes must be unique and canonical")
        for value in (self.input_sha256, self.target_sha256, self.mask_sha256):
            if value is not None and (not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None):
                raise ValueError("sha256 must be lowercase 64-hex or None")
        if any(value is not None and not isinstance(value, MediaFacts) for value in (self.input_facts, self.target_facts, self.mask_facts)):
            raise ValueError("facts must be MediaFacts or None")
        if self.result is Quality.PASS:
            if self.reason_codes:
                raise ValueError("PASS cannot have reasons")
            if any(value is None for value in (self.input_sha256, self.target_sha256, self.mask_sha256, self.input_facts, self.target_facts, self.mask_facts)):
                raise ValueError("PASS requires complete hashes and facts")
            facts = (self.input_facts, self.target_facts, self.mask_facts)
            if any(fact.has_audio for fact in facts[:2]):
                raise ValueError("PASS input and target audio are forbidden")
            if any(fact.pts_count != fact.num_frames for fact in facts):
                raise ValueError("PASS PTS count must equal num_frames")
            if len({(
                fact.width, fact.height, fact.fps, fact.num_frames, fact.time_base,
                fact.start_time, fact.pts_count, fact.pts_sha256,
            ) for fact in facts}) != 1:
                raise ValueError("PASS facts must be aligned")
            duration_bound = max(*(fact.time_base for fact in facts), FFPROBE_TIMESTAMP_TEXT_QUANTUM)
            if len({fact.duration for fact in facts}) != 1:
                raise ValueError("PASS facts must be aligned")
            if any(abs(fact.duration - Fraction(fact.num_frames, 1) / fact.fps) > duration_bound for fact in facts):
                raise ValueError("PASS duration must match frame evidence")
        elif not self.reason_codes:
            raise ValueError("FAIL requires a reason")

    def record(self) -> dict[str, object]:
        return {
            "input_sha256": self.input_sha256,
            "target_sha256": self.target_sha256,
            "mask_sha256": self.mask_sha256,
            "media": {
                "input": None if self.input_facts is None else self.input_facts.record(),
                "target": None if self.target_facts is None else self.target_facts.record(),
                "mask": None if self.mask_facts is None else self.mask_facts.record(),
            },
            "result": self.result,
            "reason_codes": list(self.reason_codes),
        }


def _read_probe_json(command: list[str]) -> str:
    """Run one metadata probe with tempfile-backed, size-bounded output."""
    try:
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            result = subprocess.run(
                command,
                check=False,
                stdout=stdout,
                stderr=stderr,
                timeout=FFMPEG_TIMEOUT_SECONDS,
            )
            stderr.seek(0, os.SEEK_END)
            if stderr.tell() > MAX_PROBE_STDERR_BYTES:
                raise MediaEnvironmentError("ffprobe stderr is too large")
            if result.returncode != 0:
                raise MediaContractError("ffprobe failed")
            stdout.seek(0, os.SEEK_END)
            if stdout.tell() > MAX_PROBE_JSON_BYTES:
                raise MediaEnvironmentError("ffprobe JSON is too large")
            stdout.seek(0)
            payload = stdout.read(MAX_PROBE_JSON_BYTES + 1)
    except FileNotFoundError as error:
        raise MediaToolUnavailable(f"required media binary is unavailable: {command[0]}") from error
    except subprocess.TimeoutExpired as error:
        raise MediaEnvironmentError("media command timed out") from error
    except OSError as error:
        raise MediaEnvironmentError("media command could not run") from error
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise MediaEnvironmentError("ffprobe emitted malformed JSON") from error


def _positive_int(value: object, field: str) -> int:
    if value is None:
        raise MediaContractError(f"ffprobe {field} is missing or invalid")
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise MediaEnvironmentError(f"ffprobe {field} has an invalid JSON type")
    text = str(value)
    if not text.isascii() or not text.isdecimal() or int(text) <= 0:
        raise MediaContractError(f"ffprobe {field} is missing or invalid")
    return int(text)


def _positive_fraction(value: object, field: str) -> Fraction:
    if value is None:
        raise MediaContractError(f"ffprobe {field} is missing or invalid")
    if not isinstance(value, str):
        raise MediaEnvironmentError(f"ffprobe {field} has an invalid JSON type")
    text = str(value)
    if text.lower() in {"nan", "n/a", "inf", "+inf", "-inf"}:
        raise MediaContractError(f"ffprobe {field} is missing or invalid")
    try:
        fraction = Fraction(text)
    except (ValueError, ZeroDivisionError) as error:
        raise MediaContractError(f"ffprobe {field} is missing or invalid") from error
    if fraction <= 0:
        raise MediaContractError(f"ffprobe {field} is missing or invalid")
    return fraction


def _nonnegative_fraction(value: object, field: str) -> Fraction:
    if value is None:
        raise MediaContractError(f"ffprobe {field} is missing or invalid")
    if not isinstance(value, str):
        raise MediaEnvironmentError(f"ffprobe {field} has an invalid JSON type")
    text = str(value)
    if text.lower() in {"nan", "n/a", "inf", "+inf", "-inf"}:
        raise MediaContractError(f"ffprobe {field} is missing or invalid")
    try:
        fraction = Fraction(text)
    except (ValueError, ZeroDivisionError) as error:
        raise MediaContractError(f"ffprobe {field} is missing or invalid") from error
    if fraction < 0:
        raise MediaContractError(f"ffprobe {field} is missing or invalid")
    return fraction


def _parse_pts(raw_line: bytes) -> Fraction:
    try:
        if len(raw_line) > MAX_PTS_LINE_BYTES:
            raise ValueError("ffprobe PTS line is too long")
        text = raw_line.decode("ascii").strip()
        fields = next(csv.reader([text], strict=True))
        if not fields:
            raise MediaContractError("ffprobe frame PTS is missing")
        if len(fields) not in (1, 2) or (len(fields) == 2 and fields[1] != ""):
            raise ValueError("unexpected ffprobe CSV fields")
        timestamp = fields[0]
        if timestamp in ("", "N/A"):
            raise MediaContractError("ffprobe frame PTS is missing")
        if re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", timestamp) is None:
            raise ValueError("unexpected ffprobe timestamp syntax")
        decimal = Decimal(timestamp)
    except MediaContractError:
        raise
    except (UnicodeDecodeError, csv.Error, InvalidOperation, ValueError) as error:
        raise MediaEnvironmentError("ffprobe emitted malformed frame PTS") from error
    if not text or not decimal.is_finite():
        raise MediaEnvironmentError("ffprobe emitted malformed frame PTS")
    return Fraction(decimal)


def _update_fraction_digest(digest: Any, value: Fraction) -> None:
    digest.update(f"{value.numerator}/{value.denominator}\n".encode("ascii"))


def _probe_frame_timeline(
    path: str | Path,
    *,
    num_frames: int,
    fps: Fraction,
    time_base: Fraction,
    start_time: Fraction,
) -> tuple[int, str]:
    """Stream normalized frame PTS through a bounded tempfile-backed probe."""
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(path),
    ]
    try:
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            result = subprocess.run(
                command,
                check=False,
                stdout=stdout,
                stderr=stderr,
                timeout=FFMPEG_TIMEOUT_SECONDS,
            )
            stderr.seek(0, os.SEEK_END)
            if stderr.tell() > MAX_PROBE_STDERR_BYTES:
                raise MediaEnvironmentError("ffprobe stderr is too large")
            if result.returncode != 0:
                raise MediaContractError("ffprobe frame timeline failed")
            stdout.seek(0)
            digest = hashlib.sha256()
            count = 0
            previous: Fraction | None = None
            expected_delta = Fraction(1, 1) / fps
            cadence_bound = max(time_base, FFPROBE_TIMESTAMP_TEXT_QUANTUM)
            while True:
                raw_line = stdout.readline(MAX_PTS_LINE_BYTES + 1)
                if not raw_line:
                    break
                current = _parse_pts(raw_line)
                if previous is None:
                    if current != start_time:
                        raise MediaContractError("ffprobe frame PTS start does not match stream start_time")
                else:
                    if current <= previous:
                        raise MediaContractError("ffprobe frame PTS must be strictly increasing")
                    if abs((current - previous) - expected_delta) > cadence_bound:
                        raise MediaContractError("ffprobe frame PTS cadence is irregular")
                _update_fraction_digest(digest, current)
                previous = current
                count += 1
    except FileNotFoundError as error:
        raise MediaToolUnavailable("required media binary is unavailable: ffprobe") from error
    except subprocess.TimeoutExpired as error:
        raise MediaEnvironmentError("media command timed out") from error
    except OSError as error:
        raise MediaEnvironmentError("media command could not run") from error
    if count != num_frames:
        raise MediaContractError("ffprobe frame PTS count does not match num_frames")
    return count, digest.hexdigest()


def _duration(stream: dict[str, object], format_data: dict[str, object]) -> Fraction:
    stream_duration = stream.get("duration")
    format_duration = format_data.get("duration")
    parsed_stream = (
        None
        if stream_duration in (None, "N/A")
        else _positive_fraction(stream_duration, "duration")
    )
    parsed_format = (
        None
        if format_duration in (None, "N/A")
        else _positive_fraction(format_duration, "duration")
    )
    if parsed_stream is not None:
        return parsed_stream
    if parsed_format is not None:
        return parsed_format
    raise MediaContractError("ffprobe duration is missing or invalid")


def probe_media_facts(path: str | Path) -> MediaFacts:
    """Probe one unambiguous video stream with ffprobe, without shell expansion."""
    raw_payload = _read_probe_json(
        [
            "ffprobe", "-v", "error", "-count_frames", "-show_entries",
            "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,nb_frames,duration,time_base,start_time:format=duration",
            "-of", "json", str(path),
        ]
    )
    try:
        payload = json.loads(raw_payload)
    except (TypeError, json.JSONDecodeError) as error:
        raise MediaEnvironmentError("ffprobe emitted malformed JSON") from error
    if not isinstance(payload, dict):
        raise MediaEnvironmentError("ffprobe JSON top level must be an object")
    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise MediaEnvironmentError("ffprobe streams must be a list")
    if any(not isinstance(stream, dict) for stream in streams):
        raise MediaEnvironmentError("ffprobe stream entries must be objects")
    if any(not isinstance(stream.get("codec_type"), str) or not stream["codec_type"] for stream in streams):
        raise MediaEnvironmentError("ffprobe stream codec_type must be a non-empty string")
    format_data = payload.get("format")
    if not isinstance(format_data, dict):
        raise MediaEnvironmentError("ffprobe format must be an object")
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    if len(video_streams) != 1:
        raise MediaContractError("ffprobe must contain exactly one video stream")
    stream = video_streams[0]
    average = _positive_fraction(stream.get("avg_frame_rate"), "avg_frame_rate")
    nominal = _positive_fraction(stream.get("r_frame_rate"), "r_frame_rate")
    if average != nominal:
        raise MediaContractError("ffprobe frame rate is ambiguous")
    frame_value = stream.get("nb_read_frames", stream.get("nb_frames"))
    num_frames = _positive_int(frame_value, "num_frames")
    fps = average
    time_base = _positive_fraction(stream.get("time_base"), "time_base")
    start_time = _nonnegative_fraction(stream.get("start_time"), "start_time")
    pts_count, pts_sha256 = _probe_frame_timeline(
        path,
        num_frames=num_frames,
        fps=fps,
        time_base=time_base,
        start_time=start_time,
    )
    return MediaFacts(
        width=_positive_int(stream.get("width"), "width"),
        height=_positive_int(stream.get("height"), "height"),
        fps=fps,
        num_frames=num_frames,
        duration=_duration(stream, format_data),
        time_base=time_base,
        codec_type="video",
        has_audio=any(isinstance(item, dict) and item.get("codec_type") == "audio" for item in streams),
        start_time=start_time,
        pts_count=pts_count,
        pts_sha256=pts_sha256,
    )


def probe_video(path: str | Path) -> MediaProbe:
    """Legacy ViTeX probe with its historical PyAV fallback."""
    command = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError:
        return _probe_video_av(path)
    payload = json.loads(result.stdout)
    videos = [stream for stream in payload.get("streams", []) if stream.get("codec_type") == "video"]
    if len(videos) != 1:
        raise MediaContractError("expected exactly one video stream")
    stream = videos[0]
    try:
        return MediaProbe(int(stream["width"]), int(stream["height"]), Fraction(stream["avg_frame_rate"]), int(stream["nb_frames"]), any(item.get("codec_type") == "audio" for item in payload.get("streams", [])))
    except (KeyError, ValueError, ZeroDivisionError) as error:
        raise MediaContractError("incomplete video stream metadata") from error


def _probe_video_av(path: str | Path) -> MediaProbe:
    import av

    with av.open(str(path)) as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise MediaContractError("expected exactly one video stream")
        stream = streams[0]
        frames = sum(1 for _ in container.decode(stream))
        rate = stream.average_rate
        if rate is None:
            raise MediaContractError("incomplete video stream metadata")
        return MediaProbe(int(stream.width), int(stream.height), Fraction(rate.numerator, rate.denominator), frames, bool(container.streams.audio))


def _identity(path: str | Path) -> tuple[tuple[int, int, int, int], str]:
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
            raise MediaEnvironmentError("media path must be a regular non-symlink file")
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns), digest.hexdigest()
    except MediaEnvironmentError:
        raise
    except OSError as error:
        raise MediaEnvironmentError("media path could not be read safely") from error


def _decode_video(path: str | Path) -> bool:
    try:
        with tempfile.TemporaryFile() as stderr:
            result = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"], stdout=subprocess.DEVNULL, stderr=stderr, timeout=FFMPEG_TIMEOUT_SECONDS, check=False)
    except FileNotFoundError as error:
        raise MediaToolUnavailable("required media binary is unavailable: ffmpeg") from error
    except subprocess.TimeoutExpired as error:
        raise MediaEnvironmentError("media command timed out") from error
    except OSError as error:
        raise MediaEnvironmentError("media command could not run") from error
    except MediaEnvironmentError:
        raise
    except MediaContractError:
        return False
    return result.returncode == 0


def _mask_has_nonzero_pixel(path: str | Path) -> bool | None:
    try:
        with tempfile.TemporaryFile() as raw, tempfile.TemporaryFile() as stderr:
            result = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=raw, stderr=stderr, timeout=FFMPEG_TIMEOUT_SECONDS, check=False)
            if result.returncode != 0:
                return None
            raw.seek(0)
            return any(any(chunk) for chunk in iter(lambda: raw.read(1024 * 1024), b""))
    except FileNotFoundError as error:
        raise MediaToolUnavailable("required media binary is unavailable: ffmpeg") from error
    except subprocess.TimeoutExpired as error:
        raise MediaEnvironmentError("media command timed out") from error
    except OSError as error:
        raise MediaEnvironmentError("media command could not run") from error


def _text_pair_is_valid(source_text: object, target_text: object) -> bool:
    try:
        source_text = normalize_text(source_text)
        target_text = normalize_text(target_text)
    except ValueError:
        return False
    return source_text != target_text


def normalize_text(value: object) -> str:
    """Canonical NFC/trimmed text shared by CSV ingestion and media QA."""
    if not isinstance(value, str):
        raise ValueError("text must be a string")
    normalized = unicodedata.normalize("NFC", value).strip()
    if not normalized or any(unicodedata.category(char).startswith("C") for char in normalized):
        raise ValueError("text is empty or contains a control character")
    return normalized


def _duration_matches_frame_evidence(facts: MediaFacts) -> bool:
    return abs(facts.duration - Fraction(facts.num_frames, 1) / facts.fps) <= max(facts.time_base, Fraction(1, 1_000_000))


def validate_aligned_pair(
    input_path: str | Path,
    target_path: str | Path,
    mask_path: str | Path,
    source_text: object,
    target_text: object,
    min_frames: int = 10,
) -> MediaDecision:
    """Return a complete, non-mutating PASS/FAIL decision for one VTE pair."""
    if not isinstance(min_frames, int) or isinstance(min_frames, bool) or min_frames < 1:
        raise ValueError("min_frames must be a positive integer")
    if not _text_pair_is_valid(source_text, target_text):
        return MediaDecision(Quality.FAIL, (TEXT_PAIR_INVALID,), None, None, None, None, None, None)

    paths = (input_path, target_path, mask_path)
    identities = tuple(_identity(path) for path in paths)
    hashes = tuple(item[1] for item in identities)
    facts: list[MediaFacts | None] = []
    reasons: set[str] = set()
    for path in paths:
        try:
            facts.append(probe_media_facts(path))
        except MediaEnvironmentError:
            raise
        except MediaContractError:
            facts.append(None)
            reasons.add(DECODE_FAILED)

    for path in paths[:2]:
        if not _decode_video(path):
            reasons.add(DECODE_FAILED)
    mask_nonempty = _mask_has_nonzero_pixel(mask_path)
    if mask_nonempty is None:
        reasons.add(DECODE_FAILED)
    elif not mask_nonempty:
        reasons.add(EMPTY_MASK)

    if tuple(_identity(path) for path in paths) != identities:
        raise MediaEnvironmentError("media file changed during validation")

    available = [fact for fact in facts if fact is not None]
    if len(available) == 3:
        if any(fact.num_frames < min_frames for fact in available[:2]):
            reasons.add(TOO_FEW_FRAMES)
        if len({fact.num_frames for fact in available}) != 1:
            reasons.add(FRAME_COUNT_MISMATCH)
        if len({(fact.width, fact.height) for fact in available}) != 1:
            reasons.add(RESOLUTION_MISMATCH)
        if len({fact.fps for fact in available}) != 1:
            reasons.add(FPS_MISMATCH)
        if len({fact.time_base for fact in available}) != 1:
            reasons.add(TIME_BASE_MISMATCH)
        # TIME_BASE_MISMATCH is retained as the serialized compatibility code
        # for exact timeline identity, per the established Task 5 contract.
        aggregate_cadence = {(fact.num_frames, fact.fps) for fact in available}
        if len(aggregate_cadence) == 1 and len({
            (fact.start_time, fact.pts_count, fact.pts_sha256) for fact in available
        }) != 1:
            reasons.add(TIME_BASE_MISMATCH)
        if any(fact.has_audio for fact in available[:2]):
            reasons.add(AUDIO_NOT_ALLOWED)
        if len({fact.duration for fact in available}) != 1:
            reasons.add(DURATION_MISMATCH)
        if any(not _duration_matches_frame_evidence(fact) for fact in available):
            reasons.add(DURATION_MISMATCH)

    ordered = tuple(
        code for code in (
            TOO_FEW_FRAMES, DECODE_FAILED, FRAME_COUNT_MISMATCH, RESOLUTION_MISMATCH,
            FPS_MISMATCH, DURATION_MISMATCH, TIME_BASE_MISMATCH, AUDIO_NOT_ALLOWED,
            EMPTY_MASK, TEXT_PAIR_INVALID,
        ) if code in reasons
    )
    return MediaDecision(
        Quality.PASS if not ordered else Quality.FAIL, ordered, hashes[0], hashes[1], hashes[2], facts[0], facts[1], facts[2]
    )


def validate_triplet(
    input_probe: MediaProbe,
    target_probe: MediaProbe,
    mask_probe: MediaProbe,
    *,
    mask_nonempty: bool,
) -> None:
    """Require exact frame-aligned Input, Target, and audit mask media."""
    expected = {"width": WIDTH, "height": HEIGHT, "fps": Fraction(FPS, 1), "frames": FRAMES}
    for role, probe in (("input", input_probe), ("target", target_probe), ("mask", mask_probe)):
        for field, value in expected.items():
            if getattr(probe, field) != value:
                raise MediaContractError(f"{role} {field} mismatch")
    if input_probe.has_audio or target_probe.has_audio:
        raise MediaContractError("input and target audio are forbidden")
    if not mask_nonempty:
        raise MediaContractError("mask is empty across the complete clip")


def mask_nonzero_counts(path: str | Path) -> list[int]:
    """Decode every legacy fixed-profile mask frame and count nonzero bytes."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    try:
        result = subprocess.run(command, check=True, capture_output=True)
    except FileNotFoundError:
        return _mask_nonzero_counts_av(path)
    frame_bytes = WIDTH * HEIGHT
    if len(result.stdout) % frame_bytes:
        raise MediaContractError("decoded mask byte count is not frame-aligned")
    counts = [sum(value != 0 for value in result.stdout[offset : offset + frame_bytes]) for offset in range(0, len(result.stdout), frame_bytes)]
    if len(counts) != FRAMES:
        raise MediaContractError("mask frames mismatch")
    return counts


def _mask_nonzero_counts_av(path: str | Path) -> list[int]:
    import av
    import numpy as np

    with av.open(str(path)) as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise MediaContractError("expected exactly one mask video stream")
        counts = [int(np.count_nonzero(frame.to_ndarray(format="gray"))) for frame in container.decode(streams[0])]
    if len(counts) != FRAMES:
        raise MediaContractError("mask frames mismatch")
    return counts

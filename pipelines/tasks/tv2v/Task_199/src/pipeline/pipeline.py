"""Generate deterministic aligned dashcam compression-restoration pairs."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from core.base import TaskSample, validate_sample, write_sample
from .config import (
    DEGRADATION_PROFILES, EXPECTED_CANDIDATE_COUNT,
    EXPECTED_CANDIDATE_PROFILE_COUNTS, EXPECTED_SOURCE_PROFILE_COUNTS,
    EXPECTED_WINDOW_FRAME_MAX, EXPECTED_WINDOW_FRAME_MIN, FPS, GOP,
    PIPELINE_NAME, PIPELINE_VERSION, PROMPT, RAW_ARCHIVES, SOURCE_DATASET,
    SOURCE_HEIGHT, SOURCE_INVENTORY, SOURCE_WIDTH, SPLIT_ORDER, TARGET_CRF,
    TARGET_WINDOW_FRAMES, TASK_ID, TASK_NAME,
)


@dataclass(frozen=True)
class SourceRecord:
    split: str
    source_video_id: str
    relative_path: str
    sha256: str
    source_bytes: int
    decoded_frames: int
    duration_seconds: float
    r_frame_rate: str
    rotation: int
    pixel_format: str
    encoded_width: int
    encoded_height: int


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    source: SourceRecord
    window_ordinal: int
    frame_start: int
    frame_end: int

    @property
    def num_frames(self) -> int:
        return self.frame_end - self.frame_start


class RangeReadAudit:
    """Thread-safe byte/request accounting for exact-version S3 ranged reads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, int]] = {}

    def record(self, uri: str, byte_count: int) -> None:
        with self._lock:
            item = self._records.setdefault(uri, {"requests": 0, "bytes": 0})
            item["requests"] += 1
            item["bytes"] += byte_count

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            objects = {
                uri: dict(values) for uri, values in sorted(self._records.items())
            }
        return {
            "requests": sum(item["requests"] for item in objects.values()),
            "bytes": sum(item["bytes"] for item in objects.values()),
            "objects": objects,
        }


def _verify_s3_object_identity(
    descriptor: dict[str, Any], client: Any | None = None
) -> Any:
    import boto3

    s3 = client or boto3.client("s3")
    bucket, key = _parse_s3_uri(str(descriptor["uri"]))
    expected = {
        "ContentLength": int(descriptor["bytes"]),
        "VersionId": str(descriptor["version_id"]),
        "ETag": str(descriptor["etag"]),
        "ChecksumSHA256": str(descriptor["checksum_sha256"]),
    }
    for label, arguments in (
        ("current", {"Bucket": bucket, "Key": key, "ChecksumMode": "ENABLED"}),
        (
            "pinned",
            {
                "Bucket": bucket,
                "Key": key,
                "VersionId": descriptor["version_id"],
                "ChecksumMode": "ENABLED",
            },
        ),
    ):
        response = s3.head_object(**arguments)
        observed = {
            "ContentLength": int(response["ContentLength"]),
            "VersionId": str(response.get("VersionId")),
            "ETag": str(response.get("ETag", "")).strip('"'),
            "ChecksumSHA256": str(response.get("ChecksumSHA256")),
        }
        if observed != expected:
            raise ValueError(
                f"{label} S3 object identity mismatch for {descriptor['uri']}: "
                f"expected={expected}, observed={observed}"
            )
    return s3


class S3RangeReader(io.RawIOBase):
    """Seekable exact-VersionId S3 object reader with bounded block caching."""

    def __init__(
        self,
        descriptor: dict[str, Any],
        client: Any | None = None,
        block_size: int = 8 * 1024 * 1024,
        audit: RangeReadAudit | None = None,
    ) -> None:
        super().__init__()
        if block_size < 1:
            raise ValueError("S3 range block size must be positive")
        self._descriptor = descriptor
        self._client = _verify_s3_object_identity(descriptor, client)
        self._bucket, self._key = _parse_s3_uri(str(descriptor["uri"]))
        self._size = int(descriptor["bytes"])
        self._block_size = block_size
        self._audit = audit
        self._position = 0
        self._cache_start = 0
        self._cache = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._position + offset
        elif whence == io.SEEK_END:
            position = self._size + offset
        else:
            raise ValueError(f"unsupported seek whence: {whence}")
        if position < 0:
            raise ValueError("negative S3 seek position")
        self._position = position
        return position

    def _fetch(self, start: int, minimum_bytes: int) -> None:
        end = min(self._size, start + max(self._block_size, minimum_bytes)) - 1
        if end < start:
            self._cache_start = start
            self._cache = b""
            return
        response = self._client.get_object(
            Bucket=self._bucket,
            Key=self._key,
            VersionId=self._descriptor["version_id"],
            Range=f"bytes={start}-{end}",
        )
        if str(response.get("VersionId")) != str(self._descriptor["version_id"]):
            raise ValueError(f"S3 ranged read VersionId mismatch: {self._key}")
        body = response["Body"]
        try:
            payload = body.read()
        finally:
            body.close()
        if len(payload) != end - start + 1:
            raise ValueError(f"short S3 ranged read: {self._key}")
        self._cache_start = start
        self._cache = payload
        if self._audit is not None:
            self._audit.record(str(self._descriptor["uri"]), len(payload))

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed S3 range reader")
        if self._position >= self._size:
            return b""
        requested = self._size - self._position if size is None or size < 0 else size
        remaining = min(requested, self._size - self._position)
        output = bytearray()
        while remaining:
            cache_end = self._cache_start + len(self._cache)
            if not (self._cache_start <= self._position < cache_end):
                self._fetch(self._position, remaining)
                cache_end = self._cache_start + len(self._cache)
            offset = self._position - self._cache_start
            take = min(remaining, cache_end - self._position)
            output.extend(self._cache[offset : offset + take])
            self._position += take
            remaining -= take
        return bytes(output)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def _ensure_cached_object(
    descriptor: dict[str, Any], destination: Path, allow_download: bool
) -> None:
    if destination.exists():
        if destination.stat().st_size != int(descriptor["bytes"]):
            raise ValueError(f"cached object byte mismatch: {destination}")
        if sha256_file(destination) != descriptor["sha256"]:
            raise ValueError(f"cached object SHA-256 mismatch: {destination}")
        return
    if not allow_download:
        raise FileNotFoundError(f"missing cached Raw object: {destination}")
    import boto3

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    bucket, key = _parse_s3_uri(str(descriptor["uri"]))
    boto3.client("s3").download_file(
        bucket, key, str(partial), ExtraArgs={"VersionId": descriptor["version_id"]}
    )
    if partial.stat().st_size != int(descriptor["bytes"]):
        raise ValueError(f"downloaded object byte mismatch: {destination}")
    if sha256_file(partial) != descriptor["sha256"]:
        raise ValueError(f"downloaded object SHA-256 mismatch: {destination}")
    partial.replace(destination)


def prepare_raw_cache(
    raw_cache_dir: Path,
    allow_download: bool,
    verify_archive_sha: bool = True,
    source_mode: str = "archive-cache",
) -> tuple[Path, dict[str, Path | None]]:
    if source_mode not in {"archive-cache", "s3-range"}:
        raise ValueError(f"unsupported source mode: {source_mode}")
    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    inventory_path = raw_cache_dir / "merged_videos.jsonl"
    if source_mode == "s3-range":
        client = _verify_s3_object_identity(SOURCE_INVENTORY)
        for split in SPLIT_ORDER:
            _verify_s3_object_identity(RAW_ARCHIVES[split], client)
    _ensure_cached_object(SOURCE_INVENTORY, inventory_path, allow_download)
    archives: dict[str, Path | None] = {}
    for split in SPLIT_ORDER:
        descriptor = RAW_ARCHIVES[split]
        if source_mode == "s3-range":
            archives[split] = None
            continue
        archive_path = raw_cache_dir / str(descriptor["filename"])
        if verify_archive_sha:
            _ensure_cached_object(descriptor, archive_path, allow_download)
        elif not archive_path.is_file():
            raise FileNotFoundError(f"missing local archive: {archive_path}")
        archives[split] = archive_path
    return inventory_path, archives


def load_source_inventory(
    path: Path, require_full_inventory: bool = True
) -> list[SourceRecord]:
    records: list[SourceRecord] = []
    seen_ids: set[tuple[str, str]] = set()
    seen_sha: set[str] = set()
    split_counts = {split: 0 for split in SPLIT_ORDER}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            split = str(raw.get("source_split"))
            source_id = str(raw.get("source_video_id"))
            if split not in RAW_ARCHIVES:
                raise ValueError(f"inventory line {line_number}: unknown split")
            expected_member = (
                f"bdd100k/videos/{RAW_ARCHIVES[split]['member_split']}/{source_id}.mov"
            )
            if raw.get("relative_path") != expected_member:
                raise ValueError(f"inventory line {line_number}: member path mismatch")
            if raw.get("filename") != f"{source_id}.mov" or raw.get("extension") != ".mov":
                raise ValueError(f"inventory line {line_number}: source filename mismatch")
            if raw.get("decode_ok") is not True or int(raw.get("video_stream_count", 0)) != 1:
                raise ValueError(f"inventory line {line_number}: source decode/stream invalid")
            if int(raw.get("display_width", 0)) != SOURCE_WIDTH or int(raw.get("display_height", 0)) != SOURCE_HEIGHT:
                raise ValueError(f"inventory line {line_number}: display geometry mismatch")
            if raw.get("codec_name") != "h264" or raw.get("pix_fmt") not in {"yuv420p", "yuvj420p"}:
                raise ValueError(f"inventory line {line_number}: codec/pixel format mismatch")
            if raw.get("eligible_pre_dedupe") is not True:
                raise ValueError(f"inventory line {line_number}: source not eligible")
            decoded_frames = int(raw.get("decoded_frames", 0))
            duration_seconds = float(raw.get("duration_seconds", 0.0))
            if decoded_frames < 81 or duration_seconds < 2.7:
                raise ValueError(f"inventory line {line_number}: source below eligibility bounds")
            sha = str(raw.get("sha256"))
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError(f"inventory line {line_number}: invalid source SHA-256")
            identity = (split, source_id)
            if identity in seen_ids or sha in seen_sha:
                raise ValueError(f"inventory line {line_number}: duplicate ID or source bytes")
            seen_ids.add(identity)
            seen_sha.add(sha)
            records.append(
                SourceRecord(
                    split=split,
                    source_video_id=source_id,
                    relative_path=expected_member,
                    sha256=sha,
                    source_bytes=int(raw["bytes"]),
                    decoded_frames=decoded_frames,
                    duration_seconds=duration_seconds,
                    r_frame_rate=str(raw["r_frame_rate"]),
                    rotation=int(raw.get("rotation", 0)),
                    pixel_format=str(raw["pix_fmt"]),
                    encoded_width=int(raw["encoded_width"]),
                    encoded_height=int(raw["encoded_height"]),
                )
            )
            split_counts[split] += 1
    if not records:
        raise ValueError("source inventory is empty")
    if require_full_inventory:
        expected_counts = {
            split: int(RAW_ARCHIVES[split]["source_count"]) for split in SPLIT_ORDER
        }
        if split_counts != expected_counts or len(records) != sum(expected_counts.values()):
            raise ValueError(
                f"full source inventory mismatch: counts={split_counts}, total={len(records)}"
            )
    split_rank = {split: index for index, split in enumerate(SPLIT_ORDER)}
    return sorted(
        records,
        key=lambda item: (split_rank[item.split], item.source_video_id.encode("utf-8")),
    )


def degradation_profile(split: str, source_video_id: str) -> dict[str, Any]:
    digest = hashlib.sha256(
        split.encode("utf-8") + b"\0" + source_video_id.encode("utf-8")
    ).digest()
    index = int.from_bytes(digest[:8], "big") % len(DEGRADATION_PROFILES)
    return dict(DEGRADATION_PROFILES[index])


def plan_source_windows(decoded_frames: int) -> list[tuple[int, int]]:
    """Partition all frames into contiguous windows balanced nearest 81 frames."""
    if decoded_frames < 1:
        raise ValueError("decoded frame count must be positive")
    window_count = max(
        1,
        (decoded_frames + TARGET_WINDOW_FRAMES // 2) // TARGET_WINDOW_FRAMES,
    )
    base, remainder = divmod(decoded_frames, window_count)
    windows: list[tuple[int, int]] = []
    start = 0
    for window_ordinal in range(window_count):
        length = base + (1 if window_ordinal < remainder else 0)
        end = start + length
        windows.append((start, end))
        start = end
    if start != decoded_frames:
        raise AssertionError("window partition does not cover the source")
    return windows


def build_candidates(records: list[SourceRecord]) -> list[Candidate]:
    candidates: list[Candidate] = []
    for record in records:
        for window_ordinal, (frame_start, frame_end) in enumerate(
            plan_source_windows(record.decoded_frames)
        ):
            candidates.append(
                Candidate(
                    ordinal=len(candidates),
                    source=record,
                    window_ordinal=window_ordinal,
                    frame_start=frame_start,
                    frame_end=frame_end,
                )
            )
    if len(records) == 3_000:
        lengths = [candidate.num_frames for candidate in candidates]
        if len(candidates) != EXPECTED_CANDIDATE_COUNT:
            raise ValueError(f"window candidate census mismatch: {len(candidates)}")
        if (
            min(lengths) != EXPECTED_WINDOW_FRAME_MIN
            or max(lengths) != EXPECTED_WINDOW_FRAME_MAX
        ):
            raise ValueError(
                f"window frame range mismatch: {min(lengths)}..{max(lengths)}"
            )
        if sum(lengths) != sum(record.decoded_frames for record in records):
            raise ValueError("window census does not preserve every source frame")
    return candidates


def logical_inventory(
    candidates: list[Candidate],
) -> tuple[list[dict[str, Any]], str]:
    logical = []
    source_profile_counts = {profile["name"]: 0 for profile in DEGRADATION_PROFILES}
    candidate_profile_counts = {
        profile["name"]: 0 for profile in DEGRADATION_PROFILES
    }
    seen_sources: set[SourceRecord] = set()
    for candidate in candidates:
        record = candidate.source
        profile = degradation_profile(record.split, record.source_video_id)
        if record not in seen_sources:
            source_profile_counts[profile["name"]] += 1
            seen_sources.add(record)
        candidate_profile_counts[profile["name"]] += 1
        logical.append(
            {
                "ordinal": candidate.ordinal,
                "split": record.split,
                "source_video_id": record.source_video_id,
                "relative_path": record.relative_path,
                "source_sha256": record.sha256,
                "source_decoded_frames": record.decoded_frames,
                "window_ordinal": candidate.window_ordinal,
                "frame_start_inclusive": candidate.frame_start,
                "frame_end_exclusive": candidate.frame_end,
                "window_frames": candidate.num_frames,
                "source_pixel_format": record.pixel_format,
                "source_rotation_degrees": record.rotation,
                "degradation_profile": profile["name"],
            }
        )
    if len(seen_sources) == 3_000:
        if source_profile_counts != EXPECTED_SOURCE_PROFILE_COUNTS:
            raise ValueError(f"source profile census mismatch: {source_profile_counts}")
        if candidate_profile_counts != EXPECTED_CANDIDATE_PROFILE_COUNTS:
            raise ValueError(
                f"candidate profile census mismatch: {candidate_profile_counts}"
            )
    digest = hashlib.sha256(
        json.dumps(logical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return logical, digest


def _selected_ordinals(
    count: int, ordinals: list[int] | None, num_samples: int | None
) -> list[int]:
    selected = (
        list(ordinals)
        if ordinals is not None
        else list(range(min(count, num_samples if num_samples is not None else count)))
    )
    if len(selected) != len(set(selected)) or any(value < 0 or value >= count for value in selected):
        raise ValueError("candidate ordinals must be unique and in range")
    return selected


def _source_frame_count(path: Path) -> int:
    output = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1",
            str(path),
        ],
        text=True,
    ).strip()
    return int(output)


def _common_encode_options() -> list[str]:
    return [
        "-an", "-c:v", "libx264", "-preset", "medium", "-profile:v", "high",
        "-pix_fmt", "yuv420p", "-threads", "1", "-g", str(GOP),
        "-keyint_min", str(GOP), "-sc_threshold", "0", "-bf", "3", "-refs", "3",
        "-x264-params",
        (
            "open-gop=0:aq-mode=1:aq-strength=1.0:colorprim=bt709:"
            "transfer=bt709:colormatrix=bt709:range=limited"
        ),
        "-map_metadata", "-1",
        "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-movflags", "+faststart",
        "-video_track_timescale", "90000",
    ]


def _encode_target(
    source: Path, target: Path, frame_start: int, frames: int
) -> None:
    filter_graph = (
        f"trim=start_frame={frame_start}:end_frame={frame_start + frames},"
        f"setpts=N/({FPS}*TB),scale={SOURCE_WIDTH}:{SOURCE_HEIGHT}:"
        "flags=lanczos:out_range=tv,setsar=1,format=yuv420p"
    )
    # Autorotation is enabled by default. Do not spell the option explicitly:
    # FFmpeg 6.x parses it as a boolean-with-argument while FFmpeg 8.x parses it
    # as an argument-less flag, so omission is the cross-version-stable form.
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-map", "0:v:0", "-vf", filter_graph,
        "-frames:v", str(frames), "-r", str(FPS), "-fps_mode", "cfr",
        *_common_encode_options(), "-crf", str(TARGET_CRF), str(target),
    ]
    subprocess.run(command, check=True)


def _encode_input(
    target: Path, input_video: Path, frames: int, profile: dict[str, Any]
) -> None:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(target),
        "-map", "0:v:0", "-vf",
        f"setpts=N/({FPS}*TB),setsar=1,format=yuv420p",
        "-frames:v", str(frames), "-r", str(FPS), "-fps_mode", "cfr",
        *_common_encode_options(), "-crf", str(profile["crf"]),
        "-maxrate", str(profile["maxrate"]), "-bufsize", str(profile["bufsize"]),
        str(input_video),
    ]
    subprocess.run(command, check=True)


def _presentation_timeline(path: Path) -> list[tuple[int, int]]:
    payload = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_packets", "-show_entries", "packet=pts,duration", "-of", "json",
                str(path),
            ],
            text=True,
        )
    )
    return sorted(
        (int(packet["pts"]), int(packet.get("duration", 0)))
        for packet in payload.get("packets", [])
    )


def _color_tags(path: Path) -> dict[str, str | None]:
    streams = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries",
                "stream=color_range,color_space,color_transfer,color_primaries",
                "-of", "json", str(path),
            ],
            text=True,
        )
    ).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    return {
        key: streams[0].get(key)
        for key in ("color_range", "color_space", "color_transfer", "color_primaries")
    }


def _quality_metrics(input_video: Path, target_video: Path) -> tuple[float, float]:
    psnr_command = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(input_video), "-i",
        str(target_video), "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-",
    ]
    ssim_command = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(input_video), "-i",
        str(target_video), "-lavfi", "[0:v][1:v]ssim", "-f", "null", "-",
    ]
    psnr_output = subprocess.run(
        psnr_command, check=True, capture_output=True, text=True
    ).stderr
    ssim_output = subprocess.run(
        ssim_command, check=True, capture_output=True, text=True
    ).stderr
    psnr_matches = re.findall(r"average:([0-9.]+|inf)", psnr_output)
    ssim_matches = re.findall(r"All:([0-9.]+)", ssim_output)
    if not psnr_matches or not ssim_matches:
        raise ValueError("could not measure Input/Target PSNR and SSIM")
    psnr = math.inf if psnr_matches[-1] == "inf" else float(psnr_matches[-1])
    return psnr, float(ssim_matches[-1])


def validate_compression_sample(
    directory: Path,
    expected_commit: str,
    candidate: Candidate,
    expected_profile: dict[str, Any],
) -> dict[str, Any]:
    metadata, probes = validate_sample(directory, expected_commit)
    record = candidate.source
    expected_source_id = (
        f"{record.source_video_id}/frames-"
        f"{candidate.frame_start:06d}-{candidate.frame_end - 1:06d}"
    )
    if metadata.get("source") != {
        "dataset": SOURCE_DATASET,
        "split": record.split,
        "sample_id": expected_source_id,
        "uri": str(RAW_ARCHIVES[record.split]["uri"]),
    }:
        raise ValueError("Metadata source/window identity mismatch")
    input_probe = probes["input"]
    target_probe = probes["target"]
    for role, probe in probes.items():
        if (probe["width"], probe["height"]) != (SOURCE_WIDTH, SOURCE_HEIGHT):
            raise ValueError(f"{role} geometry is not 1280x720")
        if probe["fps"] != FPS or probe["codec"] != "h264" or probe["pixel_format"] != "yuv420p":
            raise ValueError(f"{role} codec/FPS/pixel format mismatch")
        color = _color_tags(directory / f"{role}_video.mp4")
        if color != {
            "color_range": "tv",
            "color_space": "bt709",
            "color_transfer": "bt709",
            "color_primaries": "bt709",
        }:
            raise ValueError(f"{role} color contract mismatch: observed={color}")
    if (
        input_probe["num_frames"] != target_probe["num_frames"]
        or input_probe["num_frames"] != candidate.num_frames
    ):
        raise ValueError("Input/Target/window frame count mismatch")
    if abs(input_probe["start_time"] - target_probe["start_time"]) > 1e-9:
        raise ValueError("Input/Target start-time mismatch")
    if _presentation_timeline(directory / "input_video.mp4") != _presentation_timeline(directory / "target_video.mp4"):
        raise ValueError("Input/Target presentation timeline mismatch")
    optional = metadata["optional"]
    expected_source_facts = {
        "source_member": record.relative_path,
        "source_sha256": record.sha256,
        "source_decoded_frames": record.decoded_frames,
        "source_duration_seconds": record.duration_seconds,
        "source_r_frame_rate": record.r_frame_rate,
        "source_rotation_degrees": record.rotation,
        "source_pixel_format": record.pixel_format,
        "source_encoded_width": record.encoded_width,
        "source_encoded_height": record.encoded_height,
    }
    if any(optional.get(key) != value for key, value in expected_source_facts.items()):
        raise ValueError("Metadata source facts mismatch")
    expected_window = {
        "ordinal": candidate.window_ordinal,
        "frame_start_inclusive": candidate.frame_start,
        "frame_end_exclusive": candidate.frame_end,
        "num_frames": candidate.num_frames,
        "target_frames": TARGET_WINDOW_FRAMES,
        "partition_policy": "nearest-window-count-balanced-full-coverage-v1",
    }
    if optional.get("window") != expected_window:
        raise ValueError("Metadata window identity mismatch")
    for key in ("name", "crf", "maxrate", "bufsize"):
        metadata_key = f"degradation_{'profile' if key == 'name' else key}"
        if optional.get(metadata_key) != expected_profile[key]:
            raise ValueError(f"degradation profile metadata mismatch: {metadata_key}")
    psnr, ssim = _quality_metrics(
        directory / "input_video.mp4", directory / "target_video.mp4"
    )
    if not math.isfinite(psnr) or psnr <= 0 or not (0.0 < ssim < 1.0):
        raise ValueError(f"Input is not a finite non-identical degradation: PSNR={psnr}, SSIM={ssim}")
    return {"metadata": metadata, "psnr_db": psnr, "ssim": ssim}


def _extract_source(
    archive: zipfile.ZipFile, record: SourceRecord, destination: Path
) -> None:
    try:
        info = archive.getinfo(record.relative_path)
    except KeyError as error:
        raise ValueError(f"missing source archive member: {record.relative_path}") from error
    if info.file_size != record.source_bytes:
        raise ValueError(f"source member byte mismatch: {record.relative_path}")
    with archive.open(info) as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
    if sha256_file(destination) != record.sha256:
        raise ValueError(f"source member SHA-256 mismatch: {record.relative_path}")
    if _source_frame_count(destination) != record.decoded_frames:
        raise ValueError(f"source member decoded-frame mismatch: {record.relative_path}")


def _task_sample(
    candidate: Candidate,
    profile: dict[str, Any],
    commit: str,
    sample_id: str,
    input_video: Path,
    target_video: Path,
) -> TaskSample:
    record = candidate.source
    descriptor = RAW_ARCHIVES[record.split]
    return TaskSample(
        sample_id=sample_id,
        input_video=input_video,
        target_video=target_video,
        prompt=PROMPT,
        task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        source={
            "dataset": SOURCE_DATASET,
            "split": record.split,
            "sample_id": (
                f"{record.source_video_id}/frames-"
                f"{candidate.frame_start:06d}-{candidate.frame_end - 1:06d}"
            ),
            "uri": str(descriptor["uri"]),
        },
        pipeline={
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        optional={
            "source_member": record.relative_path,
            "source_sha256": record.sha256,
            "source_decoded_frames": record.decoded_frames,
            "source_duration_seconds": record.duration_seconds,
            "source_r_frame_rate": record.r_frame_rate,
            "source_rotation_degrees": record.rotation,
            "source_pixel_format": record.pixel_format,
            "source_encoded_width": record.encoded_width,
            "source_encoded_height": record.encoded_height,
            "degradation_profile": profile["name"],
            "degradation_crf": profile["crf"],
            "degradation_maxrate": profile["maxrate"],
            "degradation_bufsize": profile["bufsize"],
            "window": {
                "ordinal": candidate.window_ordinal,
                "frame_start_inclusive": candidate.frame_start,
                "frame_end_exclusive": candidate.frame_end,
                "num_frames": candidate.num_frames,
                "target_frames": TARGET_WINDOW_FRAMES,
                "partition_policy": "nearest-window-count-balanced-full-coverage-v1",
            },
        },
    )


def _sample_audit_result(
    directory: Path,
    candidate: Candidate,
    profile: dict[str, Any],
    status: str,
    psnr_db: float,
    ssim: float,
) -> dict[str, Any]:
    record = candidate.source
    artifacts = {}
    for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"):
        path = directory / name
        artifacts[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return {
        "ordinal": candidate.ordinal,
        "sample_id": directory.name,
        "status": status,
        "source_split": record.split,
        "source_video_id": record.source_video_id,
        "source_sha256": record.sha256,
        "source_decoded_frames": record.decoded_frames,
        "window_ordinal": candidate.window_ordinal,
        "frame_start_inclusive": candidate.frame_start,
        "frame_end_exclusive": candidate.frame_end,
        "window_frames": candidate.num_frames,
        "degradation_profile": profile["name"],
        "degradation_crf": profile["crf"],
        "degradation_maxrate": profile["maxrate"],
        "degradation_bufsize": profile["bufsize"],
        "psnr_db": psnr_db,
        "ssim": ssim,
        "input_over_target_bytes": round(
            artifacts["input_video.mp4"]["bytes"] / artifacts["target_video.mp4"]["bytes"],
            8,
        ),
        "artifacts": artifacts,
    }


def _validate_existing_candidate(
    candidate: Candidate,
    output_root: Path,
    commit: str,
) -> dict[str, Any]:
    record = candidate.source
    profile = degradation_profile(record.split, record.source_video_id)
    sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.ordinal:09d}"
    destination = output_root / sample_id
    sample = _task_sample(
        candidate, profile, commit, sample_id,
        destination / "input_video.mp4",
        destination / "target_video.mp4",
    )
    status, destination = write_sample(sample, output_root)
    result = validate_compression_sample(destination, commit, candidate, profile)
    if status != "skipped":
        raise ValueError("existing sample did not follow skip path")
    return _sample_audit_result(
        destination, candidate, profile, status,
        float(result["psnr_db"]), float(result["ssim"]),
    )


def _generate_source_candidates(
    record: SourceRecord,
    candidates: list[Candidate],
    archive_path: Path | None,
    output_root: Path,
    commit: str,
    range_audit: RangeReadAudit | None,
) -> list[dict[str, Any]]:
    profile = degradation_profile(record.split, record.source_video_id)
    with tempfile.TemporaryDirectory(prefix="task199-") as temporary_name, ExitStack() as stack:
        if archive_path is None:
            reader = stack.enter_context(
                S3RangeReader(RAW_ARCHIVES[record.split], audit=range_audit)
            )
            archive = stack.enter_context(zipfile.ZipFile(reader))
        else:
            archive = stack.enter_context(zipfile.ZipFile(archive_path))
        temporary = Path(temporary_name)
        source_path = temporary / "source.mov"
        _extract_source(archive, record, source_path)
        results: list[dict[str, Any]] = []
        for candidate in candidates:
            target_video = temporary / f"target-{candidate.ordinal:09d}.mp4"
            input_video = temporary / f"input-{candidate.ordinal:09d}.mp4"
            _encode_target(
                source_path,
                target_video,
                candidate.frame_start,
                candidate.num_frames,
            )
            _encode_input(
                target=target_video,
                input_video=input_video,
                frames=candidate.num_frames,
                profile=profile,
            )
            sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.ordinal:09d}"
            sample = _task_sample(
                candidate, profile, commit, sample_id, input_video, target_video
            )
            status, destination = write_sample(sample, output_root)
            result = validate_compression_sample(
                destination, commit, candidate, profile
            )
            if status != "written":
                raise ValueError("new sample unexpectedly followed skip path")
            results.append(
                _sample_audit_result(
                    destination, candidate, profile, status,
                    float(result["psnr_db"]), float(result["ssim"]),
                )
            )
        return results


def generate(
    raw_cache_dir: Path,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    inventory_json: Path | None = None,
    allow_download: bool = True,
    verify_archive_sha: bool = True,
    require_full_inventory: bool = True,
    workers: int = 1,
    source_mode: str = "archive-cache",
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError("workers must be at least one")
    inventory_path, archive_paths = prepare_raw_cache(
        raw_cache_dir, allow_download, verify_archive_sha, source_mode
    )
    records = load_source_inventory(inventory_path, require_full_inventory)
    candidates = build_candidates(records)
    logical, inventory_sha = logical_inventory(candidates)
    profile_counts = {profile["name"]: 0 for profile in DEGRADATION_PROFILES}
    for item in logical:
        profile_counts[item["degradation_profile"]] += 1
    if inventory_json:
        inventory_json.parent.mkdir(parents=True, exist_ok=True)
        inventory_json.write_text(
            json.dumps(
                {
                    "schema_version": "task199-source-inventory/2",
                    "raw_archives": RAW_ARCHIVES,
                    "source_inventory": SOURCE_INVENTORY,
                    "source_count": len(records),
                    "candidate_count": len(candidates),
                    "profile_counts": profile_counts,
                    "logical_inventory_sha256": inventory_sha,
                    "candidates": logical,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    selected = _selected_ordinals(len(candidates), ordinals, num_samples)
    range_audit = RangeReadAudit() if source_mode == "s3-range" else None
    sample_results: list[dict[str, Any]] = []
    missing_by_source: dict[SourceRecord, list[Candidate]] = {}
    for ordinal in selected:
        candidate = candidates[ordinal]
        destination = output_root / f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        if destination.exists():
            sample_results.append(
                _validate_existing_candidate(candidate, output_root, commit)
            )
        else:
            missing_by_source.setdefault(candidate.source, []).append(candidate)

    source_jobs = list(missing_by_source.items())

    def process_source(
        job: tuple[SourceRecord, list[Candidate]],
    ) -> list[dict[str, Any]]:
        record, source_candidates = job
        return _generate_source_candidates(
            record,
            source_candidates,
            archive_paths[record.split],
            output_root,
            commit,
            range_audit,
        )

    if workers == 1:
        generated_groups = [process_source(job) for job in source_jobs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            generated_groups = list(executor.map(process_source, source_jobs))
    for group in generated_groups:
        sample_results.extend(group)
    sample_results.sort(key=lambda item: int(item["ordinal"]))
    written = sum(item["status"] == "written" for item in sample_results)
    skipped = sum(item["status"] == "skipped" for item in sample_results)
    psnr_values = [float(item["psnr_db"]) for item in sample_results]
    ssim_values = [float(item["ssim"]) for item in sample_results]
    return {
        "schema_version": "task199-generation-audit/2",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "source_count": len(records),
        "candidate_count": len(candidates),
        "profile_counts": profile_counts,
        "logical_inventory_sha256": inventory_sha,
        "source_access": {
            "mode": source_mode,
            "full_archive_download": source_mode == "archive-cache",
            "range_read": range_audit.snapshot() if range_audit is not None else None,
        },
        "selected_count": len(selected),
        "workers": workers,
        "written": written,
        "skipped": skipped,
        "psnr_db_min": min(psnr_values) if psnr_values else None,
        "psnr_db_max": max(psnr_values) if psnr_values else None,
        "ssim_min": min(ssim_values) if ssim_values else None,
        "ssim_max": max(ssim_values) if ssim_values else None,
        "samples": sample_results,
    }

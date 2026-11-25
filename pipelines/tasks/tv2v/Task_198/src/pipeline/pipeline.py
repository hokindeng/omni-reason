"""Generate deterministic 4x spatial SR pairs from verified BDD100K videos."""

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
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from core.base import TaskSample, validate_sample, write_sample
from .config import (
    CRF, EXPECTED_CANDIDATE_COUNT, EXPECTED_WINDOW_FRAME_MAX,
    EXPECTED_WINDOW_FRAME_MIN, FPS, GOP, INPUT_HEIGHT, INPUT_WIDTH,
    PIPELINE_NAME, PIPELINE_VERSION, PROMPT, RAW_ARCHIVES, SOURCE_DATASET,
    SOURCE_HEIGHT, SOURCE_INVENTORY, SOURCE_WIDTH, SPLIT_ORDER, TARGET_WINDOW_FRAMES,
    TASK_ID, TASK_NAME,
)


@dataclass(frozen=True)
class SourceRecord:
    split: str
    source_video_id: str
    relative_path: str
    sha256: str
    source_bytes: int
    decoded_frames: int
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
            objects = {uri: dict(value) for uri, value in sorted(self._records.items())}
        return {
            "requests": sum(value["requests"] for value in objects.values()),
            "bytes": sum(value["bytes"] for value in objects.values()),
            "objects": objects,
        }


class S3RangeReader(io.RawIOBase):
    """Seekable reader for one pinned S3 object with bounded range caching."""

    def __init__(
        self,
        descriptor: dict[str, Any],
        block_size: int = 8 * 1024 * 1024,
        audit: RangeReadAudit | None = None,
    ) -> None:
        super().__init__()
        import boto3

        self._descriptor = descriptor
        self._client = boto3.client("s3")
        self._bucket, self._key = _parse_s3_uri(str(descriptor["uri"]))
        self._size = int(descriptor["bytes"])
        for label, extra in (
            ("current", {}),
            ("pinned", {"VersionId": descriptor["version_id"]}),
        ):
            response = self._client.head_object(
                Bucket=self._bucket, Key=self._key, ChecksumMode="ENABLED", **extra
            )
            observed = {
                "bytes": int(response["ContentLength"]),
                "version_id": str(response.get("VersionId")),
                "etag": str(response.get("ETag", "")).strip('"'),
                "checksum_sha256": str(response.get("ChecksumSHA256")),
            }
            expected = {
                "bytes": self._size,
                "version_id": str(descriptor["version_id"]),
                "etag": str(descriptor["etag"]),
                "checksum_sha256": str(descriptor["checksum_sha256"]),
            }
            if observed != expected:
                raise ValueError(
                    f"{label} S3 archive identity mismatch for {self._key}: "
                    f"expected={expected}, observed={observed}"
                )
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

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed S3 range reader")
        if self._position >= self._size:
            return b""
        requested = self._size - self._position if size < 0 else size
        remaining = min(requested, self._size - self._position)
        output = bytearray()
        while remaining:
            cache_end = self._cache_start + len(self._cache)
            if not (self._cache_start <= self._position < cache_end):
                start = self._position
                end = min(self._size, start + max(self._block_size, remaining)) - 1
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
                    self._cache = body.read()
                finally:
                    body.close()
                if len(self._cache) != end - start + 1:
                    raise ValueError(f"short S3 ranged read: {self._key}")
                self._cache_start = start
                cache_end = self._cache_start + len(self._cache)
                if self._audit is not None:
                    self._audit.record(str(self._descriptor["uri"]), len(self._cache))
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
                    decoded_frames=int(raw["decoded_frames"]),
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


def plan_source_windows(decoded_frames: int) -> list[tuple[int, int]]:
    """Partition every source frame into contiguous windows nearest 81 frames.

    The number of windows is the nearest positive integer to ``frames / 81``.
    Remainder frames are distributed over the earliest windows, so no source
    frame is dropped or duplicated and window lengths differ by at most one.
    """
    if decoded_frames < 1:
        raise ValueError("decoded frame count must be positive")
    window_count = max(1, (decoded_frames + TARGET_WINDOW_FRAMES // 2) // TARGET_WINDOW_FRAMES)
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
            raise ValueError(
                f"window candidate census mismatch: {len(candidates)}"
            )
        if min(lengths) != EXPECTED_WINDOW_FRAME_MIN or max(lengths) != EXPECTED_WINDOW_FRAME_MAX:
            raise ValueError(
                f"window frame range mismatch: {min(lengths)}..{max(lengths)}"
            )
        if sum(lengths) != sum(record.decoded_frames for record in records):
            raise ValueError("window census does not preserve every source frame")
    return candidates


def logical_inventory(candidates: list[Candidate]) -> tuple[list[dict[str, Any]], str]:
    logical = [
        {
            "ordinal": candidate.ordinal,
            "split": candidate.source.split,
            "source_video_id": candidate.source.source_video_id,
            "relative_path": candidate.source.relative_path,
            "source_sha256": candidate.source.sha256,
            "source_decoded_frames": candidate.source.decoded_frames,
            "window_ordinal": candidate.window_ordinal,
            "frame_start_inclusive": candidate.frame_start,
            "frame_end_exclusive": candidate.frame_end,
            "window_frames": candidate.num_frames,
            "source_pixel_format": candidate.source.pixel_format,
            "source_rotation_degrees": candidate.source.rotation,
        }
        for candidate in candidates
    ]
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


def _encode_pairs(
    source: Path, outputs: list[tuple[Candidate, Path, Path]]
) -> None:
    if not outputs:
        return
    branches = "".join(f"[source{index}]" for index in range(len(outputs)))
    filter_parts = [
        f"[0:v]scale={SOURCE_WIDTH}:{SOURCE_HEIGHT}:flags=lanczos,"
        f"setsar=1,format=yuv420p,split={len(outputs)}{branches}"
    ]
    for index, (candidate, _, _) in enumerate(outputs):
        filter_parts.append(
            f"[source{index}]trim=start_frame={candidate.frame_start}:"
            f"end_frame={candidate.frame_end},setpts=N/({FPS}*TB),"
            f"split=2[target{index}][input_source{index}]"
        )
        filter_parts.append(
            f"[input_source{index}]scale={INPUT_WIDTH}:{INPUT_HEIGHT}:flags=area,"
            f"setsar=1,format=yuv420p[input{index}]"
        )
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-filter_complex", ";".join(filter_parts),
    ]
    for index, (candidate, input_video, target_video) in enumerate(outputs):
        command.extend(
            [
                "-map", f"[target{index}]", "-an",
                "-frames:v", str(candidate.num_frames), "-r", str(FPS),
                "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "medium",
                "-crf", str(CRF), "-pix_fmt", "yuv420p", "-threads", "1",
                "-g", str(GOP), "-keyint_min", str(GOP), "-sc_threshold", "0",
                "-map_metadata", "-1", "-movflags", "+faststart",
                "-video_track_timescale", "90000", str(target_video),
                "-map", f"[input{index}]", "-an",
                "-frames:v", str(candidate.num_frames), "-r", str(FPS),
                "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "medium",
                "-crf", str(CRF), "-pix_fmt", "yuv420p", "-threads", "1",
                "-g", str(GOP), "-keyint_min", str(GOP), "-sc_threshold", "0",
                "-map_metadata", "-1", "-movflags", "+faststart",
                "-video_track_timescale", "90000", str(input_video),
            ]
        )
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


def _downsample_psnr(input_video: Path, target_video: Path) -> float:
    command = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(input_video), "-i",
        str(target_video), "-lavfi",
        f"[1:v]scale={INPUT_WIDTH}:{INPUT_HEIGHT}:flags=area[reference];[0:v][reference]psnr",
        "-f", "null", "-",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    matches = re.findall(r"average:([0-9.]+|inf)", completed.stderr)
    if not matches:
        raise ValueError("could not measure Input/downsampled-Target PSNR")
    return math.inf if matches[-1] == "inf" else float(matches[-1])


def validate_super_resolution_sample(
    directory: Path, expected_commit: str, candidate: Candidate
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
    if (input_probe["width"], input_probe["height"]) != (INPUT_WIDTH, INPUT_HEIGHT):
        raise ValueError("Input geometry is not 320x180")
    if (target_probe["width"], target_probe["height"]) != (SOURCE_WIDTH, SOURCE_HEIGHT):
        raise ValueError("Target geometry is not 1280x720")
    if target_probe["width"] != input_probe["width"] * 4 or target_probe["height"] != input_probe["height"] * 4:
        raise ValueError("Input/Target geometry is not exactly 4x")
    if input_probe["num_frames"] != target_probe["num_frames"] or input_probe["num_frames"] != candidate.num_frames:
        raise ValueError("Input/Target/window frame count mismatch")
    if input_probe["fps"] != FPS or target_probe["fps"] != FPS:
        raise ValueError("Input/Target must use canonical 30 FPS")
    if abs(input_probe["start_time"] - target_probe["start_time"]) > 1e-9:
        raise ValueError("Input/Target start-time mismatch")
    if _presentation_timeline(directory / "input_video.mp4") != _presentation_timeline(directory / "target_video.mp4"):
        raise ValueError("Input/Target presentation timeline mismatch")
    optional = metadata.get("optional", {})
    expected_source_facts = {
        "source_member": record.relative_path,
        "source_sha256": record.sha256,
        "source_decoded_frames": record.decoded_frames,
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
    psnr = _downsample_psnr(
        directory / "input_video.mp4", directory / "target_video.mp4"
    )
    if psnr < 35.0:
        raise ValueError(f"Input is not a faithful area downsample of Target: PSNR={psnr}")
    return {"metadata": metadata, "downsample_psnr_db": psnr}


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
            "source_r_frame_rate": record.r_frame_rate,
            "source_rotation_degrees": record.rotation,
            "source_pixel_format": record.pixel_format,
            "source_encoded_width": record.encoded_width,
            "source_encoded_height": record.encoded_height,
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
    ordinal: int,
    candidate: Candidate,
    status: str,
    downsample_psnr_db: float,
) -> dict[str, Any]:
    record = candidate.source
    artifacts = {}
    for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"):
        path = directory / name
        artifacts[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return {
        "ordinal": ordinal,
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
        "downsample_psnr_db": downsample_psnr_db,
        "artifacts": artifacts,
    }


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
    source_mode: str = "archive-cache",
) -> dict[str, Any]:
    inventory_path, archive_paths = prepare_raw_cache(
        raw_cache_dir, allow_download, verify_archive_sha, source_mode
    )
    records = load_source_inventory(inventory_path, require_full_inventory)
    candidates = build_candidates(records)
    logical, inventory_sha = logical_inventory(candidates)
    if inventory_json:
        inventory_json.parent.mkdir(parents=True, exist_ok=True)
        inventory_json.write_text(
            json.dumps(
                {
                    "schema_version": "task198-source-inventory/1",
                    "raw_archives": RAW_ARCHIVES,
                    "source_inventory": SOURCE_INVENTORY,
                    "source_count": len(records),
                    "candidate_count": len(candidates),
                    "logical_inventory_sha256": inventory_sha,
                    "candidates": logical,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    selected = _selected_ordinals(len(candidates), ordinals, num_samples)
    written = skipped = 0
    sample_results_by_ordinal: dict[int, dict[str, Any]] = {}
    missing_by_source: dict[SourceRecord, list[Candidate]] = {}
    range_audit = RangeReadAudit() if source_mode == "s3-range" else None

    for ordinal in selected:
        candidate = candidates[ordinal]
        destination = output_root / f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        if not destination.exists():
            missing_by_source.setdefault(candidate.source, []).append(candidate)
            continue
        sample = _task_sample(
            candidate,
            commit,
            destination.name,
            destination / "input_video.mp4",
            destination / "target_video.mp4",
        )
        status, destination = write_sample(sample, output_root)
        result = validate_super_resolution_sample(destination, commit, candidate)
        if status != "skipped":
            raise ValueError("existing sample did not follow skip path")
        sample_results_by_ordinal[ordinal] = _sample_audit_result(
            destination,
            ordinal,
            candidate,
            status,
            float(result["downsample_psnr_db"]),
        )
        skipped += 1

    for record, source_candidates in missing_by_source.items():
        with tempfile.TemporaryDirectory(prefix="task198-") as temporary_name, ExitStack() as stack:
            archive_path = archive_paths[record.split]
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
            pair_outputs = [
                (
                    candidate,
                    temporary / f"input-{candidate.ordinal:09d}.mp4",
                    temporary / f"target-{candidate.ordinal:09d}.mp4",
                )
                for candidate in source_candidates
            ]
            _encode_pairs(source_path, pair_outputs)
            for candidate, input_video, target_video in pair_outputs:
                ordinal = candidate.ordinal
                sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
                sample = _task_sample(
                    candidate,
                    commit,
                    sample_id,
                    input_video,
                    target_video,
                )
                status, destination = write_sample(sample, output_root)
                result = validate_super_resolution_sample(
                    destination, commit, candidate
                )
                sample_results_by_ordinal[ordinal] = _sample_audit_result(
                    destination,
                    ordinal,
                    candidate,
                    status,
                    float(result["downsample_psnr_db"]),
                )
                if status == "written":
                    written += 1
                else:
                    raise ValueError("new sample unexpectedly followed skip path")
    sample_results = [sample_results_by_ordinal[ordinal] for ordinal in selected]
    psnr_values = [float(result["downsample_psnr_db"]) for result in sample_results]
    finite_psnr = [value for value in psnr_values if math.isfinite(value)]
    return {
        "schema_version": "task198-generation-audit/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "source_count": len(records),
        "candidate_count": len(candidates),
        "logical_inventory_sha256": inventory_sha,
        "source_access": {
            "mode": source_mode,
            "full_archive_download": source_mode == "archive-cache",
            "range_read": range_audit.snapshot() if range_audit is not None else None,
        },
        "selected_count": len(selected),
        "written": written,
        "skipped": skipped,
        "downsample_psnr_db_min": min(finite_psnr) if finite_psnr else "inf",
        "downsample_psnr_db_max": max(finite_psnr) if finite_psnr else "inf",
        "samples": sample_results,
    }

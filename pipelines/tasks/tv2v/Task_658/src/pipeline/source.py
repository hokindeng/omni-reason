"""Deterministic SA-V source discovery and candidate inventory for Task 658."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import re
import subprocess
import tarfile
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from .config import DEFAULT_CONFIG, SOURCE_SHARDS, PipelineConfig


VIDEO_ID = re.compile(r"^sav_(\d{6})$")


class PipelineError(ValueError):
    """Fail-closed Task 658 contract error."""


@dataclass(frozen=True)
class SourceRef:
    video_id: str
    archive: str
    member: str
    source_type: str
    tar_offset_data: int | None = None
    member_size_bytes: int = 0


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_or_fail(path: Path, payload: bytes) -> str:
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise PipelineError(f"refusing to overwrite differing file: {path}")
        return "verified-existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return "created"


def write_json(path: Path, value: Mapping[str, Any]) -> str:
    return _same_or_fail(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        + b"\n",
    )


def _rate(value: str) -> float:
    try:
        rate = float(Fraction(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise PipelineError(f"invalid frame rate: {value!r}") from exc
    if not math.isfinite(rate) or rate <= 0:
        raise PipelineError(f"invalid frame rate: {value!r}")
    return rate


def probe_video(path: Path, ffprobe: str = "ffprobe") -> dict[str, Any]:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            (
                "format=duration,size:"
                "stream=index,codec_name,codec_type,width,height,avg_frame_rate,"
                "nb_frames,pix_fmt"
            ),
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
    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise PipelineError("ffprobe streams are missing")
    videos = [item for item in streams if item.get("codec_type") == "video"]
    if len(videos) != 1:
        raise PipelineError("source must contain exactly one video stream")
    stream = videos[0]
    try:
        width = int(stream["width"])
        height = int(stream["height"])
        fps = _rate(stream["avg_frame_rate"])
        duration = float(payload["format"]["duration"])
        frames = int(stream.get("nb_frames") or round(duration * fps))
    except (KeyError, TypeError, ValueError) as exc:
        raise PipelineError("source video probe is incomplete") from exc
    if min(width, height, frames, duration) <= 0:
        raise PipelineError("source video media values must be positive")
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": frames,
        "duration": duration,
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
        "audio_stream_count": sum(
            item.get("codec_type") == "audio" for item in streams
        ),
        "stream_count": len(streams),
        "size_bytes": int(payload["format"]["size"]),
    }


def output_geometry(width: int, height: int, long_edge: int) -> tuple[int, int]:
    if min(width, height, long_edge) <= 0:
        raise PipelineError("geometry must be positive")
    scale = min(1.0, long_edge / max(width, height))
    output_width = max(2, int(width * scale) // 2 * 2)
    output_height = max(2, int(height * scale) // 2 * 2)
    return output_width, output_height


def validate_source_window(
    path: Path,
    *,
    start_frame: int,
    window_frames: int,
    ffmpeg: str = "ffmpeg",
) -> tuple[str, float]:
    """Decode the whole window at proxy resolution and reject unreadable/flat clips."""
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-vf",
            (
                f"trim=start_frame={start_frame}:"
                f"end_frame={start_frame + window_frames},scale=64:64"
            ),
            "-frames:v",
            str(window_frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    frame_bytes = 64 * 64
    if len(result.stdout) != frame_bytes * window_frames:
        raise PipelineError("source window did not decode to exactly 96 proxy frames")
    midpoint = window_frames // 2
    frame = result.stdout[midpoint * frame_bytes : (midpoint + 1) * frame_bytes]
    if max(frame) - min(frame) < 8:
        raise PipelineError("source midpoint is too spatially flat for visible breathing")
    sampled_frames = [
        result.stdout[index * frame_bytes : (index + 1) * frame_bytes : 16]
        for index in range(window_frames)
    ]
    temporal_total = sum(
        abs(left - right)
        for previous, current in zip(sampled_frames, sampled_frames[1:])
        for left, right in zip(previous, current)
    )
    temporal_count = (window_frames - 1) * len(sampled_frames[0])
    temporal_mae = temporal_total / temporal_count
    if not math.isfinite(temporal_mae) or temporal_mae < 0:
        raise PipelineError("source proxy temporal motion metric is invalid")
    return hashlib.sha256(result.stdout).hexdigest(), temporal_mae


def _validated_member(archive: str, name: str) -> SourceRef | None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise PipelineError(f"unsafe tar member: {name}")
    if path.suffix.lower() != ".mp4":
        return None
    if len(path.parts) != 3 or path.parts[0] != "sav_train":
        raise PipelineError(f"unexpected SA-V video member layout: {name}")
    expected_directory = archive.removesuffix(".tar")
    if path.parts[1] != expected_directory:
        raise PipelineError(f"SA-V shard/member mismatch: {archive} {name}")
    match = VIDEO_ID.fullmatch(path.stem)
    if match is None:
        raise PipelineError(f"malformed SA-V video id: {name}")
    return SourceRef(path.stem, archive, path.as_posix(), "tar")


def discover_sources(
    raw_root: Path,
    *,
    formal: bool,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[list[SourceRef], list[dict[str, Any]]]:
    config.validate()
    refs: list[SourceRef] = []
    source_objects: list[dict[str, Any]] = []
    extracted = sorted(raw_root.glob("sav_train/sav_*/sav_*.mp4"))
    if extracted and formal:
        raise PipelineError("formal inventory requires the six immutable tar shards")
    if extracted:
        for path in extracted:
            relative = path.relative_to(raw_root).as_posix()
            archive = f"{path.parent.name}.tar"
            ref = _validated_member(archive, relative)
            if ref is None:
                raise PipelineError(f"non-video source discovered: {path}")
            refs.append(
                replace(
                    ref,
                    source_type="extracted",
                    member_size_bytes=path.stat().st_size,
                )
            )
    else:
        expected = {item.name: item for item in SOURCE_SHARDS}
        for name, spec in expected.items():
            path = raw_root / name
            if not path.is_file():
                if formal:
                    raise PipelineError(f"required SA-V shard is missing: {path}")
                continue
            size = path.stat().st_size
            digest = sha256_file(path) if formal else None
            if formal and (size != spec.size_bytes or digest != spec.sha256):
                raise PipelineError(f"official SA-V shard identity differs: {name}")
            source_objects.append(
                {"key": name, "size_bytes": size, "sha256": digest or "not-computed"}
            )
            with tarfile.open(path, mode="r:") as archive_file:
                for member in archive_file:
                    if not member.isfile():
                        continue
                    ref = _validated_member(name, member.name)
                    if ref is not None:
                        refs.append(
                            replace(
                                ref,
                                tar_offset_data=member.offset_data,
                                member_size_bytes=member.size,
                            )
                        )
        if formal and set(item["key"] for item in source_objects) != set(expected):
            raise PipelineError("formal source subset is incomplete")

    refs.sort(key=lambda item: (int(VIDEO_ID.fullmatch(item.video_id).group(1)), item.archive))
    ids = [item.video_id for item in refs]
    if len(ids) != len(set(ids)):
        raise PipelineError("duplicate SA-V video ids detected")
    if not refs:
        raise PipelineError("no SA-V training videos were discovered")
    return refs, source_objects


def materialize_source(
    ref: SourceRef | Mapping[str, Any], raw_root: Path, destination: Path
) -> Path:
    source_type = (
        ref.source_type if isinstance(ref, SourceRef) else str(ref["source_type"])
    )
    member = ref.member if isinstance(ref, SourceRef) else str(ref["member"])
    archive_name = ref.archive if isinstance(ref, SourceRef) else str(ref["archive"])
    if source_type == "extracted":
        path = raw_root / member
        if not path.is_file():
            raise PipelineError(f"extracted source is missing: {path}")
        return path
    if source_type != "tar":
        raise PipelineError(f"unsupported source type: {source_type}")
    archive_path = raw_root / archive_name
    offset = (
        ref.tar_offset_data
        if isinstance(ref, SourceRef)
        else ref.get("tar_offset_data")
    )
    size = (
        ref.member_size_bytes
        if isinstance(ref, SourceRef)
        else ref.get("member_size_bytes")
    )
    if not isinstance(offset, int) or offset < 0 or not isinstance(size, int) or size <= 0:
        raise PipelineError(f"source tar offset/size is invalid: {archive_name}#{member}")
    remaining = size
    with archive_path.open("rb") as stream, destination.open("xb") as output:
        stream.seek(offset)
        while remaining:
            chunk = stream.read(min(8 * 1024 * 1024, remaining))
            if not chunk:
                raise PipelineError(f"source member is truncated: {archive_name}#{member}")
            output.write(chunk)
            remaining -= len(chunk)
    return destination


def _inspect_source_ref(
    ref: SourceRef,
    *,
    raw_root: Path,
    temp_root: Path,
    ffmpeg: str,
    ffprobe: str,
    config: PipelineConfig,
) -> dict[str, Any]:
    temporary = temp_root / f"{ref.video_id}.mp4"
    try:
        path = materialize_source(ref, raw_root, temporary)
        probe = probe_video(path, ffprobe)
        if abs(probe["fps"] - config.fps) > 1e-6:
            raise PipelineError("source FPS is not 24")
        if probe["num_frames"] < config.window_frames:
            raise PipelineError("source is shorter than 96 frames")
        if min(probe["width"], probe["height"]) < 64:
            raise PipelineError("source geometry is too small")
        if probe["audio_stream_count"] != 0 or probe["stream_count"] != 1:
            raise PipelineError("source must contain one video stream and no audio")
        video_hash = sha256_file(path)
        output_width, output_height = output_geometry(
            probe["width"], probe["height"], config.max_output_long_edge
        )
        start_frame = (probe["num_frames"] - config.window_frames) // 2
        proxy_sha256, proxy_temporal_mae = validate_source_window(
            path,
            start_frame=start_frame,
            window_frames=config.window_frames,
            ffmpeg=ffmpeg,
        )
        return {
            "probe": probe,
            "video_hash": video_hash,
            "output_width": output_width,
            "output_height": output_height,
            "start_frame": start_frame,
            "proxy_sha256": proxy_sha256,
            "proxy_temporal_mae": proxy_temporal_mae,
        }
    finally:
        temporary.unlink(missing_ok=True)


def _exclusion_reason(exc: BaseException) -> str:
    """Return a deterministic reason without leaking host-local temporary paths."""
    if isinstance(exc, PipelineError):
        return str(exc)
    if isinstance(exc, subprocess.CalledProcessError):
        return f"media command failed with exit code {exc.returncode}"
    if isinstance(exc, tarfile.TarError):
        return f"tar read failed: {type(exc).__name__}"
    if isinstance(exc, OSError):
        return f"source I/O failed: {type(exc).__name__}"
    return f"source inspection failed: {type(exc).__name__}"


def build_candidate_inventory(
    *,
    raw_root: Path,
    output: Path,
    summary_output: Path,
    requested_samples: int,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    formal: bool = False,
    workers: int = 1,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    if requested_samples <= 0 or requested_samples > config.expected_final_samples:
        raise PipelineError(
            f"requested_samples must be in 1..{config.expected_final_samples}"
        )
    if formal and requested_samples != config.expected_final_samples:
        raise PipelineError("formal inventory must contain the complete 3,200 samples")
    if workers < 1 or workers > 8:
        raise PipelineError("candidate inspection workers must be in 1..8")
    if not formal and workers != 1:
        raise PipelineError("non-formal inventory uses exactly one inspection worker")
    refs, source_objects = discover_sources(raw_root, formal=formal, config=config)
    rows: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    video_hashes: set[str] = set()
    eligible_source_count = 0
    with tempfile.TemporaryDirectory(prefix="task658-source-") as temp_text:
        temp_root = Path(temp_text)
        def inspect(ref: SourceRef) -> tuple[SourceRef, dict[str, Any] | None, str | None]:
            try:
                return (
                    ref,
                    _inspect_source_ref(
                        ref,
                        raw_root=raw_root,
                        temp_root=temp_root,
                        ffmpeg=ffmpeg,
                        ffprobe=ffprobe,
                        config=config,
                    ),
                    None,
                )
            except (
                OSError,
                ValueError,
                subprocess.CalledProcessError,
                tarfile.TarError,
            ) as exc:
                return ref, None, _exclusion_reason(exc)

        if workers == 1:
            inspected = map(inspect, refs)
            executor = None
        else:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
            inspected = executor.map(inspect, refs)
        try:
            for ref, observed, error in inspected:
                if not formal and len(rows) >= requested_samples:
                    break
                if error is not None or observed is None:
                    exclusions.append(
                        {
                            "video_id": ref.video_id,
                            "archive": ref.archive,
                            "member": ref.member,
                            "reason": error or "source inspection failed",
                        }
                    )
                    continue
                video_hash = observed["video_hash"]
                if video_hash in video_hashes:
                    exclusions.append(
                        {
                            "video_id": ref.video_id,
                            "archive": ref.archive,
                            "member": ref.member,
                            "reason": "duplicate source video bytes",
                        }
                    )
                    continue
                video_hashes.add(video_hash)
                eligible_source_count += 1
                if len(rows) >= requested_samples:
                    continue
                candidate_index = len(rows)
                amplitude = config.amplitude_percent(candidate_index)
                probe = observed["probe"]
                start_frame = observed["start_frame"]
                rows.append(
                    {
                        "candidate_index": candidate_index,
                        "sample_id": config.sample_id(candidate_index),
                        "prompt": config.prompt(),
                        "split": config.source_split,
                        "video_id": ref.video_id,
                        "archive": ref.archive,
                        "member": ref.member,
                        "source_type": ref.source_type,
                        "tar_offset_data": ref.tar_offset_data,
                        "member_size_bytes": ref.member_size_bytes,
                        "source_video_sha256": video_hash,
                        "source_width": probe["width"],
                        "source_height": probe["height"],
                        "source_num_frames": probe["num_frames"],
                        "source_duration_seconds": round(probe["duration"], 9),
                        "source_start_frame": start_frame,
                        "source_end_frame_exclusive": start_frame
                        + config.window_frames,
                        "source_window_proxy_sha256": observed["proxy_sha256"],
                        "source_proxy_temporal_mae": round(
                            observed["proxy_temporal_mae"], 6
                        ),
                        "output_width": observed["output_width"],
                        "output_height": observed["output_height"],
                        "breathing_amplitude_percent": amplitude,
                    }
                )
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

    if len(rows) != requested_samples:
        raise PipelineError(
            f"only {len(rows)} eligible videos found for {requested_samples} requested samples"
        )
    payload = b"".join(canonical_bytes(row) + b"\n" for row in rows)
    digest = hashlib.sha256(payload).hexdigest()
    summary = {
        "schema_version": "task-658-candidate-inventory/1",
        "task_id": config.task_id,
        "task_name": config.task_name,
        "candidate_inventory_sha256": digest,
        "candidate_count": len(rows),
        "discovered_source_count": len(refs),
        "eligible_source_count": eligible_source_count,
        "unused_eligible_source_count": eligible_source_count - len(rows),
        "expected_full_candidate_count": config.expected_final_samples,
        "is_complete_full_inventory": len(rows) == config.expected_final_samples,
        "amplitude_counts": dict(
            sorted(
                Counter(
                    str(row["breathing_amplitude_percent"]) for row in rows
                ).items()
            )
        ),
        "excluded_before_assignment": exclusions,
        "source_objects": source_objects,
        "configuration_sha256": canonical_sha256(config.manifest_dict()),
    }
    _same_or_fail(output, payload)
    write_json(summary_output, summary)
    return summary


def load_candidates(
    path: Path,
    summary_path: Path | None = None,
    *,
    require_full: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> list[dict[str, Any]]:
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.splitlines() if line]
    if not rows:
        raise PipelineError("candidate inventory is empty")
    if require_full and len(rows) != config.expected_final_samples:
        raise PipelineError("formal generation requires exactly 3,200 candidates")
    expected_shards = {item.name: item for item in SOURCE_SHARDS}
    video_ids: set[str] = set()
    video_hashes: set[str] = set()
    for index, row in enumerate(rows):
        if row.get("candidate_index") != index or row.get(
            "sample_id"
        ) != config.sample_id(index):
            raise PipelineError("candidate inventory IDs are not continuous")
        if row.get("prompt") != config.prompt():
            raise PipelineError("candidate Prompt bytes differ")
        if (
            row.get("source_end_frame_exclusive")
            - row.get("source_start_frame")
            != config.window_frames
        ):
            raise PipelineError("candidate source window differs")
        if row.get("breathing_amplitude_percent") != config.amplitude_percent(index):
            raise PipelineError("candidate amplitude stratum differs")
        video_id = row.get("video_id")
        archive = row.get("archive")
        member = row.get("member")
        if not isinstance(video_id, str) or VIDEO_ID.fullmatch(video_id) is None:
            raise PipelineError("candidate source video ID is invalid")
        if archive not in expected_shards:
            raise PipelineError("candidate source archive is outside the pinned subset")
        expected_member = (
            f"sav_train/{str(archive).removesuffix('.tar')}/{video_id}.mp4"
        )
        if member != expected_member:
            raise PipelineError("candidate source archive member is invalid")
        if row.get("split") != config.source_split:
            raise PipelineError("candidate source split differs")
        source_width = row.get("source_width")
        source_height = row.get("source_height")
        source_frames = row.get("source_num_frames")
        source_duration = row.get("source_duration_seconds")
        start_frame = row.get("source_start_frame")
        end_frame = row.get("source_end_frame_exclusive")
        if (
            not isinstance(source_width, int)
            or not isinstance(source_height, int)
            or min(source_width, source_height) < 64
            or not isinstance(source_frames, int)
            or source_frames < config.window_frames
            or not isinstance(source_duration, (int, float))
            or not math.isfinite(source_duration)
            or source_duration <= 0
            or not isinstance(start_frame, int)
            or not isinstance(end_frame, int)
            or start_frame != (source_frames - config.window_frames) // 2
            or end_frame != start_frame + config.window_frames
        ):
            raise PipelineError("candidate source media/window facts are invalid")
        if (
            not isinstance(row.get("member_size_bytes"), int)
            or row["member_size_bytes"] <= 0
        ):
            raise PipelineError("candidate source member size is invalid")
        if row.get("source_type") == "tar" and (
            not isinstance(row.get("tar_offset_data"), int)
            or row["tar_offset_data"] < 0
        ):
            raise PipelineError("candidate tar offset is invalid")
        if row.get("source_type") not in {"tar", "extracted"}:
            raise PipelineError("candidate source type is invalid")
        if require_full and row.get("source_type") != "tar":
            raise PipelineError("formal candidate source must use an immutable tar shard")
        video_hash = str(row.get("source_video_sha256", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", video_hash):
            raise PipelineError("candidate source video hash is invalid")
        if not re.fullmatch(
            r"[0-9a-f]{64}", str(row.get("source_window_proxy_sha256", ""))
        ):
            raise PipelineError("candidate source window proxy hash is invalid")
        if (
            not isinstance(row.get("source_proxy_temporal_mae"), (int, float))
            or not math.isfinite(row["source_proxy_temporal_mae"])
            or row["source_proxy_temporal_mae"] < 0
        ):
            raise PipelineError("candidate source proxy temporal MAE is invalid")
        expected_width, expected_height = output_geometry(
            source_width, source_height, config.max_output_long_edge
        )
        if (
            not isinstance(row.get("output_width"), int)
            or not isinstance(row.get("output_height"), int)
            or row["output_width"] <= 0
            or row["output_height"] <= 0
            or row["output_width"] % 2
            or row["output_height"] % 2
            or (row["output_width"], row["output_height"])
            != (expected_width, expected_height)
        ):
            raise PipelineError("candidate output geometry is invalid")
        if video_id in video_ids or video_hash in video_hashes:
            raise PipelineError("candidate inventory contains a duplicate source")
        video_ids.add(video_id)
        video_hashes.add(video_hash)
    if summary_path is not None:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_amplitudes = dict(
            sorted(
                Counter(
                    str(row["breathing_amplitude_percent"]) for row in rows
                ).items()
            )
        )
        if (
            summary.get("schema_version") != "task-658-candidate-inventory/1"
            or summary.get("task_id") != config.task_id
            or summary.get("task_name") != config.task_name
            or summary.get("candidate_inventory_sha256")
            != hashlib.sha256(payload).hexdigest()
            or summary.get("candidate_count") != len(rows)
            or summary.get("expected_full_candidate_count")
            != config.expected_final_samples
            or summary.get("is_complete_full_inventory")
            != (len(rows) == config.expected_final_samples)
            or summary.get("amplitude_counts") != expected_amplitudes
            or summary.get("configuration_sha256")
            != canonical_sha256(config.manifest_dict())
        ):
            raise PipelineError("candidate summary does not bind the inventory")
        if require_full:
            source_objects = summary.get("source_objects")
            expected_source_objects = [
                {
                    "key": item.name,
                    "size_bytes": item.size_bytes,
                    "sha256": item.sha256,
                }
                for item in SOURCE_SHARDS
            ]
            discovered = summary.get("discovered_source_count")
            eligible = summary.get("eligible_source_count")
            if (
                source_objects != expected_source_objects
                or not isinstance(discovered, int)
                or not isinstance(eligible, int)
                or discovered < eligible
                or eligible < len(rows)
                or summary.get("unused_eligible_source_count")
                != eligible - len(rows)
                or not isinstance(summary.get("excluded_before_assignment"), list)
            ):
                raise PipelineError("formal candidate census summary differs")
    return rows

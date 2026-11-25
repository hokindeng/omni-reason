"""VECTOR action-order annotations -> explicit-language video reordering.

The input is a deterministic non-identity permutation of complete Kinetics
clips. The prompt explicitly names the desired action sequence. The target
contains exactly the same clips in that action order. When an action repeats,
the target preserves those clips' relative order from the model-visible input.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core import (
    TaskSample,
    ValidationError,
    sample_fingerprint,
    validate_sample,
    write_sample,
)

TASK_ID = "Task_33"
TASK_NAME = "Task_33_vector_narrative_reordering"
TASK_SLUG = "vector_narrative_reordering"
FINAL_DATASET_DIR = TASK_NAME
PIPELINE_VERSION = "1.4.0"
SCHEMA_VERSION = "task33-vector-explicit-action-order-v3"
RAW_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/Task_33_vector_narrative_reordering_data-pipeline"
ANNOTATION_COMMIT = "d34a247ad6f6cc8996366fbe71848ab70f7ee076"


class PipelineError(RuntimeError):
    """A source record or media operation cannot safely form a sample."""


@dataclass(frozen=True)
class GenerateOptions:
    archives_root: Path
    output_root: Path
    pipeline_commit: str
    output_fps: float = 16.0
    output_size: int = 512
    num_samples: int | None = None
    sample_indices: tuple[int, ...] | None = None
    fail_fast: bool = False
    rejections_path: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.pipeline_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", self.pipeline_commit):
            raise PipelineError("pipeline_commit must be a full lowercase 40-character Git SHA")
        if not math.isfinite(self.output_fps) or self.output_fps <= 0:
            raise PipelineError("output_fps must be a positive finite number")
        if self.output_size < 64 or self.output_size % 2:
            raise PipelineError("output_size must be an even integer of at least 64")
        if self.num_samples is not None and self.num_samples <= 0:
            raise PipelineError("num_samples must be positive")
        if self.num_samples is not None and self.sample_indices is not None:
            raise PipelineError("num_samples and sample_indices are mutually exclusive")
        if self.sample_indices is not None:
            if not self.sample_indices:
                raise PipelineError("sample_indices must not be empty")
            if tuple(sorted(set(self.sample_indices))) != self.sample_indices:
                raise PipelineError("sample_indices must be unique and sorted")
            if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in self.sample_indices):
                raise PipelineError("sample_indices must contain non-negative integers")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"cannot read JSON {path}: {exc}") from exc


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def _require_string_list(value: Any, *, field: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise PipelineError(f"{field} must be a non-empty list")
    result = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise PipelineError(f"{field}[{index}] must be a non-empty string")
        result.append(item.strip())
    return result


def _safe_relative_path(value: str, *, field: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not value or path.name != value:
        raise PipelineError(f"unsafe {field}: {value!r}")
    return path


def _stable_id(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:24]


def _action_order(record: Mapping[str, Any]) -> tuple[list[str], str]:
    # Task 2 intentionally obfuscates class_order; class_order_old is its
    # source action sequence and is therefore the only language-safe choice.
    if record.get("class_order_old") is not None:
        return _require_string_list(record["class_order_old"], field="class_order_old"), "class_order_old"
    return _require_string_list(record.get("class_order"), field="class_order"), "class_order"


def build_candidates(
    annotations_root: Path,
    class_map_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build all unambiguous action-order candidates and explicit rejects.

    No media is read here.  The caller can examine the JSONL before a costly
    archive index scan or video extraction begins.
    """
    annotations_root = Path(annotations_root)
    if not annotations_root.is_dir():
        raise PipelineError(f"annotations root does not exist: {annotations_root}")
    raw_class_map = _read_json(class_map_path)
    if not isinstance(raw_class_map, dict) or not raw_class_map:
        raise PipelineError("Kinetics video-to-class map must be a non-empty object")
    class_map = {str(video): str(action).strip() for video, action in raw_class_map.items()}
    files = sorted(annotations_root.rglob("*.jsonl"))
    if not files:
        raise PipelineError(f"no .jsonl annotations found below {annotations_root}")

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for annotation_file in files:
        relative_file = annotation_file.relative_to(annotations_root).as_posix()
        try:
            lines = annotation_file.read_text(encoding="utf-8-sig").splitlines()
        except OSError as exc:
            raise PipelineError(f"cannot read annotation {annotation_file}: {exc}") from exc
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PipelineError(f"{relative_file}:{line_number} is invalid JSON") from exc
            if not isinstance(record, dict):
                raise PipelineError(f"{relative_file}:{line_number} must contain a JSON object")
            combination_id = record.get("combination_id")
            if not isinstance(combination_id, str) or not combination_id.strip():
                raise PipelineError(f"{relative_file}:{line_number} missing combination_id")
            base = {
                "annotation_file": relative_file,
                "annotation_line": line_number,
                "combination_id": combination_id,
            }
            try:
                actions, action_field = _action_order(record)
                videos = _require_string_list(record.get("videos"), field="videos")
            except PipelineError as exc:
                rejected.append({**base, "reason": "malformed_annotation", "detail": str(exc)})
                continue
            if len(actions) != len(videos):
                rejected.append({**base, "reason": "action_video_length_mismatch"})
                continue
            if len(set(videos)) != len(videos):
                rejected.append({**base, "reason": "duplicate_video_in_combination"})
                continue
            missing = [video for video in videos if video not in class_map]
            if missing:
                rejected.append({**base, "reason": "video_missing_from_class_map", "videos": missing})
                continue
            mismatches = [
                {"video": video, "expected_action": action, "class_map_action": class_map[video]}
                for video, action in zip(videos, actions)
                if class_map[video] != action
            ]
            if mismatches:
                rejected.append({**base, "reason": "action_class_map_mismatch", "mismatches": mismatches})
                continue
            candidate_id = _stable_id(SCHEMA_VERSION, relative_file, str(line_number), combination_id)
            accepted.append(
                {
                    "candidate_id": candidate_id,
                    "task_id": TASK_ID,
                    "task_name": TASK_NAME,
                    "schema_version": SCHEMA_VERSION,
                    "split": "raw_validation",
                    "source": {
                        "dataset": "VECTOR / Kinetics-700-2020 validation",
                        "raw_prefix": RAW_PREFIX,
                        "vector_commit": ANNOTATION_COMMIT,
                        "annotation_file": relative_file,
                        "annotation_line": line_number,
                        "source_subtask": relative_file.split("/", 1)[0],
                        "combination_id": combination_id,
                    },
                    "action_order": actions,
                    "action_order_field": action_field,
                    "source_video_order": videos,
                }
            )
    accepted.sort(key=lambda row: (row["source"]["annotation_file"], row["source"]["annotation_line"]))
    source_combination_groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in accepted:
        source_combination_groups.setdefault(tuple(row["source_video_order"]), []).append(row)
    for group in source_combination_groups.values():
        for occurrence_index, row in enumerate(group):
            row["source_combination_occurrence_index_zero_based"] = occurrence_index
            row["source_combination_total_annotation_rows"] = len(group)
    for index, row in enumerate(accepted):
        row["sample_index"] = index
        row["sample_name"] = f"{TASK_NAME}_{index:09d}"
    return accepted, rejected


def read_candidate_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise PipelineError(f"cannot read candidate manifest {path}: {exc}") from exc
    required = {
        "candidate_id",
        "task_id",
        "task_name",
        "schema_version",
        "split",
        "source",
        "action_order",
        "action_order_field",
        "source_video_order",
        "source_combination_occurrence_index_zero_based",
        "source_combination_total_annotation_rows",
        "sample_index",
        "sample_name",
    }
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PipelineError(f"candidate manifest {path}:{line_number} is invalid JSON") from exc
        if not isinstance(row, dict) or set(row) != required:
            raise PipelineError(f"candidate manifest {path}:{line_number} is malformed")
        sample_index = row["sample_index"]
        if isinstance(sample_index, bool) or not isinstance(sample_index, int):
            raise PipelineError(f"candidate manifest {path}:{line_number}.sample_index is invalid")
        if sample_index != len(rows):
            raise PipelineError(
                f"candidate manifest {path}:{line_number} is not in continuous deterministic order"
            )
        expected_sample_name = f"{TASK_NAME}_{sample_index:09d}"
        if row["sample_name"] != expected_sample_name:
            raise PipelineError(
                f"candidate manifest {path}:{line_number}.sample_name must be {expected_sample_name}"
            )
        if row["task_id"] != TASK_ID or row["task_name"] != TASK_NAME:
            raise PipelineError(f"candidate manifest {path}:{line_number} has the wrong task identity")
        if row["schema_version"] != SCHEMA_VERSION or row["split"] != "raw_validation":
            raise PipelineError(f"candidate manifest {path}:{line_number} has the wrong schema or split")
        actions = _require_string_list(row["action_order"], field=f"manifest:{line_number}.action_order")
        videos = _require_string_list(row["source_video_order"], field=f"manifest:{line_number}.source_video_order")
        if len(actions) != len(videos) or len(set(videos)) != len(videos):
            raise PipelineError(f"candidate manifest {path}:{line_number} violates action/video ordering")
        source = row["source"]
        expected_source_keys = {
            "dataset",
            "raw_prefix",
            "vector_commit",
            "annotation_file",
            "annotation_line",
            "source_subtask",
            "combination_id",
        }
        if not isinstance(source, dict) or set(source) != expected_source_keys:
            raise PipelineError(f"candidate manifest {path}:{line_number}.source must be an object")
        annotation_file = Path(str(source["annotation_file"]))
        if (
            annotation_file.is_absolute()
            or ".." in annotation_file.parts
            or annotation_file.suffix != ".jsonl"
            or annotation_file.as_posix() != source["annotation_file"]
        ):
            raise PipelineError(f"candidate manifest {path}:{line_number} has an unsafe annotation path")
        annotation_line = source["annotation_line"]
        if isinstance(annotation_line, bool) or not isinstance(annotation_line, int) or annotation_line < 1:
            raise PipelineError(f"candidate manifest {path}:{line_number} has an invalid annotation line")
        combination_id = source["combination_id"]
        if not isinstance(combination_id, str) or not combination_id.strip():
            raise PipelineError(f"candidate manifest {path}:{line_number} has an invalid combination ID")
        if source != {
            "dataset": "VECTOR / Kinetics-700-2020 validation",
            "raw_prefix": RAW_PREFIX,
            "vector_commit": ANNOTATION_COMMIT,
            "annotation_file": annotation_file.as_posix(),
            "annotation_line": annotation_line,
            "source_subtask": annotation_file.parts[0],
            "combination_id": combination_id,
        }:
            raise PipelineError(f"candidate manifest {path}:{line_number} has inconsistent source provenance")
        if row["action_order_field"] not in {"class_order", "class_order_old"}:
            raise PipelineError(f"candidate manifest {path}:{line_number} has an invalid action-order field")
        expected_candidate_id = _stable_id(
            SCHEMA_VERSION,
            annotation_file.as_posix(),
            str(annotation_line),
            combination_id,
        )
        if row["candidate_id"] != expected_candidate_id:
            raise PipelineError(f"candidate manifest {path}:{line_number} has an invalid candidate ID")
        occurrence = row["source_combination_occurrence_index_zero_based"]
        occurrence_total = row["source_combination_total_annotation_rows"]
        if (
            isinstance(occurrence, bool)
            or not isinstance(occurrence, int)
            or isinstance(occurrence_total, bool)
            or not isinstance(occurrence_total, int)
            or occurrence_total < 1
            or not 0 <= occurrence < occurrence_total
        ):
            raise PipelineError(f"candidate manifest {path}:{line_number} has invalid occurrence facts")
        rows.append(row)
    if not rows:
        raise PipelineError(f"candidate manifest contains no accepted samples: {path}")
    annotation_positions = [
        (row["source"]["annotation_file"], row["source"]["annotation_line"])
        for row in rows
    ]
    if annotation_positions != sorted(annotation_positions) or len(annotation_positions) != len(set(annotation_positions)):
        raise PipelineError("candidate manifest annotation positions are duplicated or out of order")
    candidate_ids = [row["candidate_id"] for row in rows]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise PipelineError("candidate manifest contains duplicate candidate IDs")
    source_combination_groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        source_combination_groups.setdefault(tuple(row["source_video_order"]), []).append(row)
    for group in source_combination_groups.values():
        for occurrence, row in enumerate(group):
            if row["source_combination_occurrence_index_zero_based"] != occurrence:
                raise PipelineError("candidate manifest occurrence indexes are not deterministic")
            if row["source_combination_total_annotation_rows"] != len(group):
                raise PipelineError("candidate manifest occurrence totals do not match the source group")
    return rows


def build_archive_index(archives_root: Path) -> list[dict[str, str]]:
    """Map Kinetics MP4 basename to its tar member without extracting videos."""
    archives_root = Path(archives_root).resolve()
    if not archives_root.is_dir():
        raise PipelineError(f"archives root does not exist: {archives_root}")
    archives = sorted(path for path in archives_root.rglob("*.tar.gz") if path.is_file())
    if not archives:
        raise PipelineError(f"no .tar.gz archives found below {archives_root}")
    seen: dict[str, str] = {}
    index: list[dict[str, str]] = []
    for archive in archives:
        relative_archive = archive.relative_to(archives_root).as_posix()
        try:
            with tarfile.open(archive, "r:gz") as handle:
                for member in handle:
                    if not member.isfile() or not member.name.lower().endswith(".mp4"):
                        continue
                    video = Path(member.name).name
                    _safe_relative_path(video, field="archive video filename")
                    previous = seen.get(video)
                    if previous is not None:
                        raise PipelineError(f"duplicate video {video} in {previous} and {relative_archive}")
                    seen[video] = relative_archive
                    index.append(
                        {
                            "video": video,
                            "archive_relpath": relative_archive,
                            "member_name": member.name,
                        }
                    )
        except (OSError, tarfile.TarError) as exc:
            raise PipelineError(f"cannot read archive {archive}: {exc}") from exc
    if not index:
        raise PipelineError("archive index contains no MP4 members")
    return sorted(index, key=lambda row: row["video"])


def read_archive_index(path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise PipelineError(f"cannot read archive index {path}: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PipelineError(f"archive index {path}:{line_number} is invalid JSON") from exc
        if not isinstance(row, dict):
            raise PipelineError(f"archive index {path}:{line_number} must be an object")
        try:
            video = _safe_relative_path(str(row["video"]), field="index video").name
            archive = str(row["archive_relpath"])
            member = str(row["member_name"])
        except (KeyError, PipelineError) as exc:
            raise PipelineError(f"archive index {path}:{line_number} is malformed") from exc
        relative_archive = Path(archive)
        if relative_archive.is_absolute() or ".." in relative_archive.parts or not member:
            raise PipelineError(f"archive index {path}:{line_number} has unsafe path")
        if video in rows:
            raise PipelineError(f"archive index has duplicate video {video}")
        rows[video] = {"archive_relpath": archive, "member_name": member}
    if not rows:
        raise PipelineError(f"archive index contains no rows: {path}")
    return rows


def _run(command: Sequence[str]) -> None:
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode:
        raise PipelineError(
            f"command failed ({completed.returncode}): {' '.join(command)}\n{completed.stderr[-2000:]}"
        )


def _probe_media(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise PipelineError(f"ffprobe failed for {path}: {completed.stderr[-1000:]}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"ffprobe returned invalid JSON for {path}") from exc
    if not isinstance(payload, dict):
        raise PipelineError(f"ffprobe returned an invalid payload for {path}")
    return payload


def _video_stream(path: Path) -> dict[str, Any]:
    payload = _probe_media(path)
    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise PipelineError(f"ffprobe returned no streams for {path}")
    video = [stream for stream in streams if isinstance(stream, dict) and stream.get("codec_type") == "video"]
    if len(video) != 1:
        raise PipelineError(f"expected exactly one video stream in {path}, found {len(video)}")
    if any(isinstance(stream, dict) and stream.get("codec_type") == "audio" for stream in streams):
        raise PipelineError(f"audio is forbidden in Task 33 sample media: {path}")
    return video[0]


def _frame_rate(stream: Mapping[str, Any], *, path: Path) -> float:
    rate = stream.get("avg_frame_rate")
    try:
        numerator, denominator = str(rate).split("/", 1)
        value = float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError) as exc:
        raise PipelineError(f"invalid frame rate in {path}: {rate!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise PipelineError(f"invalid frame rate in {path}: {rate!r}")
    return value


def _media_item(path: Path) -> dict[str, Any]:
    stream = _video_stream(path)
    try:
        width, height = int(stream["width"]), int(stream["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PipelineError(f"missing dimensions in {path}") from exc
    frame_value = stream.get("nb_read_frames") or stream.get("nb_frames")
    try:
        num_frames = int(frame_value)
    except (TypeError, ValueError) as exc:
        raise PipelineError(f"ffprobe did not provide a frame count for {path}") from exc
    if width < 1 or height < 1 or num_frames < 1:
        raise PipelineError(f"invalid dimensions or frame count in {path}")
    return {
        "file": path.name,
        "width": width,
        "height": height,
        "fps": _frame_rate(stream, path=path),
        "num_frames": num_frames,
    }


def _normalise_segment(source: Path, destination: Path, *, fps: float, size: int) -> None:
    rate = f"{fps:g}"
    filtergraph = (
        f"scale={size}:{size}:force_original_aspect_ratio=decrease,"
        f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={rate}"
    )
    _run(
        [
            "ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(source), "-map", "0:v:0", "-an",
            "-vf", filtergraph, "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-g", str(max(1, round(fps * 2))), "-movflags", "+faststart", str(destination),
        ]
    )
    _video_stream(destination)


def _concat_segments(segments: Sequence[Path], destination: Path, *, fps: float, size: int) -> None:
    if len(segments) < 2:
        raise PipelineError("a Task 33 sequence must contain at least two segments")
    # Every normalized segment is independently H.264/yuv420p with the same
    # geometry and frame rate.  Stream-copy concat preserves its decoded RGB
    # frames, allowing the verifier to compare actual encoded Input/Target
    # segments to the source-segment digests below without trusting a declared
    # metadata permutation.
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".ffconcat", delete=False) as handle:
        concat_list = Path(handle.name)
        for segment in segments:
            resolved = Path(segment).resolve().as_posix().replace("'", r"'\\''")
            handle.write(f"file '{resolved}'\n")
    try:
        _run(
            [
                "ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                "-i", str(concat_list), "-map", "0:v:0", "-an", "-c", "copy",
                "-movflags", "+faststart", str(destination),
            ]
        )
    finally:
        concat_list.unlink(missing_ok=True)
    stream = _video_stream(destination)
    if int(stream.get("width", 0)) != size or int(stream.get("height", 0)) != size:
        raise PipelineError(f"concat output has unexpected dimensions: {destination}")
    if abs(_frame_rate(stream, path=destination) - fps) > 0.02:
        raise PipelineError(f"concat output has unexpected frame rate: {destination}")


def _read_exact(stream: Any, byte_count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = byte_count
    while remaining:
        chunk = stream.read(min(1024 * 1024, remaining))
        if not chunk:
            raise PipelineError("decoded video ended before its declared segment boundary")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _decoded_segment_digests(path: Path, frame_counts: Sequence[int]) -> list[dict[str, Any]]:
    """Hash actual decoded RGB frames for each known concatenation segment.

    This deliberately operates on the finished MP4, not the metadata order or
    prompt.  The frame counts are measured from normalized segments at write
    time; the produced Input and Target must decode into those exact visual
    segment identities in their independently declared physical order.
    """
    if not frame_counts or any(isinstance(count, bool) or not isinstance(count, int) or count < 1 for count in frame_counts):
        raise PipelineError("decoded segment evidence requires positive frame counts")
    media = _media_item(path)
    frame_bytes = int(media["width"]) * int(media["height"]) * 3
    process = subprocess.Popen(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.stdout is None or process.stderr is None:
        raise PipelineError(f"cannot decode RGB frames from {path}")
    result: list[dict[str, Any]] = []
    try:
        for frame_count in frame_counts:
            digest = hashlib.sha256()
            remaining = frame_count * frame_bytes
            while remaining:
                chunk = _read_exact(process.stdout, min(1024 * 1024, remaining))
                digest.update(chunk)
                remaining -= len(chunk)
            result.append({"num_frames": frame_count, "decoded_rgb24_sha256": digest.hexdigest()})
        if process.stdout.read(1):
            raise PipelineError(f"decoded frame count exceeds declared segment total in {path}")
    finally:
        process.stdout.close()
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    process.stderr.close()
    return_code = process.wait()
    if return_code:
        raise PipelineError(f"RGB decode failed for {path}: {stderr[-1000:]}")
    return result


def _source_segment_evidence(segments: Sequence[Path]) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for source_index, segment in enumerate(segments):
        media = _media_item(segment)
        digest = _decoded_segment_digests(segment, [int(media["num_frames"])])[0]
        evidence.append({
            "source_index_zero_based": source_index,
            "num_frames": digest["num_frames"],
            "decoded_rgb24_sha256": digest["decoded_rgb24_sha256"],
        })
    return evidence


def _inside(root: Path, candidate: Path) -> Path:
    root = root.resolve()
    candidate = candidate.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PipelineError(f"path escapes configured root: {candidate}") from exc
    return candidate


def _extract_member(archive_path: Path, member_name: str, destination: Path) -> None:
    try:
        with tarfile.open(archive_path, "r:gz") as handle:
            member = handle.getmember(member_name)
            if not member.isfile():
                raise PipelineError(f"archive member is not a file: {member_name}")
            source = handle.extractfile(member)
            if source is None:
                raise PipelineError(f"cannot open archive member: {member_name}")
            with source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
    except (OSError, tarfile.TarError) as exc:
        raise PipelineError(f"cannot extract {member_name} from {archive_path}: {exc}") from exc
    if not destination.is_file() or not destination.stat().st_size:
        raise PipelineError(f"extracted member is empty: {member_name}")


def _permutation(
    candidate_id: str,
    count: int,
    *,
    source_combination_occurrence_index_zero_based: int = 0,
    source_combination_total_annotation_rows: int = 1,
) -> list[int]:
    if source_combination_total_annotation_rows < 1 or not (
        0 <= source_combination_occurrence_index_zero_based < source_combination_total_annotation_rows
    ):
        raise PipelineError("source-combination occurrence metadata is invalid")
    if source_combination_total_annotation_rows > 1:
        # Five L1 Task 1/2/3 annotation rows can name the same ordered clip
        # combination.  They remain separate samples, so assign each a unique
        # deterministic non-identity input permutation instead of allowing
        # independent PRNG draws to collide.
        available_permutations = math.factorial(count) - 1
        if source_combination_total_annotation_rows > available_permutations:
            raise PipelineError(
                f"cannot assign {source_combination_total_annotation_rows} distinct non-identity permutations to {count} clips"
            )
        rank = source_combination_occurrence_index_zero_based + 1  # rank zero is the identity.
        available = list(range(count))
        order: list[int] = []
        for remaining in range(count, 0, -1):
            block_size = math.factorial(remaining - 1)
            choice, rank = divmod(rank, block_size)
            order.append(available.pop(choice))
        return order
    order = list(range(count))
    seed = int(hashlib.sha256((SCHEMA_VERSION + candidate_id).encode("utf-8")).hexdigest()[:16], 16)
    random.Random(seed).shuffle(order)
    if order == list(range(count)):
        order = order[1:] + order[:1]
    return order


def _target_order(actions: Sequence[str], input_order: Sequence[int]) -> list[int]:
    """Resolve repeated actions by the stable, model-visible input order.

    The prompt declares the action labels at each target position. For repeated
    labels (for example ``A -> B -> A -> B``), action text alone cannot name
    a particular source instance. The fixed task-wide convention is therefore
    a stable action reorder: among clips sharing a label, retain their relative
    order in the shuffled input video. The tie break is visible to the model
    and does not rely on annotation-only source order.
    """
    if len(actions) != len(input_order) or sorted(input_order) != list(range(len(actions))):
        raise PipelineError("target order requires a complete input permutation")
    queues: dict[str, list[int]] = {}
    for source_index in input_order:
        queues.setdefault(actions[source_index], []).append(source_index)
    positions = {action: 0 for action in queues}
    target: list[int] = []
    for action in actions:
        position = positions.get(action)
        if position is None or position >= len(queues[action]):
            raise PipelineError(f"cannot resolve action occurrence {action!r}")
        target.append(queues[action][position])
        positions[action] = position + 1
    if sorted(target) != list(range(len(actions))):
        raise PipelineError("target order is not a complete permutation")
    return target


def build_prompt(actions: Sequence[str]) -> str:
    if len(actions) < 2:
        raise PipelineError("prompt requires at least two actions")
    sequence = "; then ".join(actions)
    return (
        "The video clips are shuffled. Reorder them to produce a video with this exact action sequence: "
        f"first {sequence}. Use every provided clip exactly once. Do not add, remove, duplicate, "
        "trim, or alter any clip. If an action appears more than once, keep those clips in the same "
        "relative order in which they appear in the input video."
    )


def _metadata(
    candidate: Mapping[str, Any],
    input_order: Sequence[int],
    target_order: Sequence[int],
    *,
    input_media: Mapping[str, Any],
    target_media: Mapping[str, Any],
    source_segment_evidence: Sequence[Mapping[str, Any]],
    pipeline_commit: str,
) -> dict[str, Any]:
    actions = list(candidate["action_order"])
    videos = list(candidate["source_video_order"])
    target_input_positions = [input_order.index(source_index) + 1 for source_index in target_order]
    source_annotation = candidate["source"]
    source = {
        "dataset": "VECTOR / Kinetics-700-2020 validation",
        "split": str(candidate.get("split", "raw_validation")),
        "sample_id": str(candidate["candidate_id"]),
        "uri": f"{RAW_PREFIX}/annotations/vector-master-d34a247/kinetics_jsonl/{source_annotation['annotation_file']}#L{source_annotation['annotation_line']}",
    }
    task = {"id": TASK_ID, "name": TASK_SLUG, "modality": "v2v"}
    optional = {
        "sequence": {
            "action_order": actions,
            "source_video_order": videos,
            "input_order_source_indices_zero_based": list(input_order),
            "target_order_source_indices_zero_based": list(target_order),
            "target_order_input_positions_one_based": target_input_positions,
            "decoded_source_segments": [dict(row) for row in source_segment_evidence],
        },
        "source_annotation": {
            "vector_commit": ANNOTATION_COMMIT,
            "annotation_file": source_annotation["annotation_file"],
            "annotation_line": source_annotation["annotation_line"],
            "source_subtask": source_annotation["source_subtask"],
            "combination_id": source_annotation["combination_id"],
            "action_order_field": candidate["action_order_field"],
            "source_combination_occurrence_index_zero_based": candidate.get(
                "source_combination_occurrence_index_zero_based", 0
            ),
            "source_combination_total_annotation_rows": candidate.get(
                "source_combination_total_annotation_rows", 1
            ),
        },
    }
    return {
        "schema_version": "1.2",
        "sample_id": str(candidate["sample_name"]),
        "task": task,
        "source": source,
        "media": {"input": dict(input_media), "target": dict(target_media)},
        "pipeline": {
            "name": TASK_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": sample_fingerprint(task, source, optional)},
    }


def generate_dataset(
    manifest_path: Path,
    archive_index_path: Path,
    options: GenerateOptions,
) -> dict[str, Any]:
    """Extract only clips named by a bounded manifest and write local samples."""
    candidates = read_candidate_manifest(manifest_path)
    archive_index = read_archive_index(archive_index_path)
    archives_root = Path(options.archives_root).resolve()
    if not archives_root.is_dir():
        raise PipelineError(f"archives root does not exist: {archives_root}")
    if options.sample_indices is not None:
        if options.sample_indices[-1] >= len(candidates):
            raise PipelineError(
                f"sample index {options.sample_indices[-1]} exceeds the {len(candidates)}-candidate manifest"
            )
        selected = [candidates[index] for index in options.sample_indices]
    else:
        selected = candidates if options.num_samples is None else candidates[: options.num_samples]
    dataset_root = Path(options.output_root) / FINAL_DATASET_DIR
    rejected: list[dict[str, Any]] = []
    written = skipped = 0
    for candidate in selected:
        sample_name = str(candidate["sample_name"])
        sample_dir = dataset_root / sample_name
        if sample_dir.exists():
            try:
                verify_sample(
                    sample_dir,
                    expected_fps=options.output_fps,
                    expected_size=options.output_size,
                    expected_commit=options.pipeline_commit,
                )
            except (OSError, PipelineError, ValidationError) as exc:
                rejected.append({"sample_name": sample_name, "reason": "existing_sample_invalid", "detail": str(exc)})
                if options.fail_fast:
                    break
                continue
            else:
                skipped += 1
                continue
        try:
            videos = list(candidate["source_video_order"])
            missing = [video for video in videos if video not in archive_index]
            if missing:
                raise PipelineError(f"videos missing from archive index: {missing}")
            with tempfile.TemporaryDirectory(prefix="task33-vector-") as temporary:
                temporary_root = Path(temporary)
                normalized: list[Path] = []
                for index, video in enumerate(videos):
                    location = archive_index[video]
                    archive = _inside(archives_root, archives_root / location["archive_relpath"])
                    if not archive.is_file():
                        raise PipelineError(f"indexed archive is not available locally: {archive}")
                    extracted = temporary_root / f"source-{index:02d}.mp4"
                    _extract_member(archive, location["member_name"], extracted)
                    normalised = temporary_root / f"segment-{index:02d}.mp4"
                    _normalise_segment(extracted, normalised, fps=options.output_fps, size=options.output_size)
                    normalized.append(normalised)
                source_segment_evidence = _source_segment_evidence(normalized)
                input_order = _permutation(
                    str(candidate["candidate_id"]),
                    len(normalized),
                    source_combination_occurrence_index_zero_based=int(
                        candidate.get("source_combination_occurrence_index_zero_based", 0)
                    ),
                    source_combination_total_annotation_rows=int(
                        candidate.get("source_combination_total_annotation_rows", 1)
                    ),
                )
                target_order = _target_order(candidate["action_order"], input_order)
                input_video = temporary_root / "input_video.mp4"
                target_video = temporary_root / "target_video.mp4"
                _concat_segments([normalized[index] for index in input_order], input_video, fps=options.output_fps, size=options.output_size)
                _concat_segments([normalized[index] for index in target_order], target_video, fps=options.output_fps, size=options.output_size)
                metadata = _metadata(
                    candidate,
                    input_order,
                    target_order,
                    input_media=_media_item(input_video),
                    target_media=_media_item(target_video),
                    source_segment_evidence=source_segment_evidence,
                    pipeline_commit=options.pipeline_commit,
                )
                write_sample(TaskSample(TASK_ID, build_prompt(candidate["action_order"]), input_video, target_video, metadata), sample_dir)
                verify_sample(
                    sample_dir,
                    expected_fps=options.output_fps,
                    expected_size=options.output_size,
                    expected_commit=options.pipeline_commit,
                )
                written += 1
        except (OSError, PipelineError, ValidationError, FileExistsError) as exc:
            rejected.append({"sample_name": sample_name, "candidate_id": candidate["candidate_id"], "reason": "generation_failed", "detail": str(exc)})
            if options.fail_fast:
                break
    if options.rejections_path is not None:
        _write_jsonl(options.rejections_path, rejected)
    return {
        "task_id": TASK_ID,
        "selected": len(selected),
        "requested_num_samples": options.num_samples,
        "requested_sample_indices": None if options.sample_indices is None else list(options.sample_indices),
        "written": written,
        "skipped": skipped,
        "rejected": len(rejected),
        "dataset_root": str(dataset_root),
        "rejections_path": None if options.rejections_path is None else str(options.rejections_path),
    }


def verify_sample(
    sample_dir: Path,
    *,
    expected_fps: float | None = None,
    expected_size: int | None = None,
    expected_commit: str | None = None,
) -> None:
    """Verify media plus the explicit-order semantic contract."""
    validate_sample(
        sample_dir,
        exact=True,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    sample_dir = Path(sample_dir)
    metadata = _read_json(sample_dir / "metadata.json")
    task = metadata.get("task")
    if not isinstance(task, dict) or task.get("id") != TASK_ID or task.get("name") != TASK_SLUG:
        raise PipelineError(f"wrong Task 33 metadata identity in {sample_dir}")
    optional = metadata.get("optional")
    if not isinstance(optional, dict):
        raise PipelineError(f"missing optional metadata in {sample_dir}")
    sequence = optional.get("sequence")
    if not isinstance(sequence, dict):
        raise PipelineError(f"missing sequence metadata in {sample_dir}")
    actions = _require_string_list(sequence.get("action_order"), field="metadata.sequence.action_order")
    videos = _require_string_list(sequence.get("source_video_order"), field="metadata.sequence.source_video_order")
    input_order = sequence.get("input_order_source_indices_zero_based")
    target_order = sequence.get("target_order_source_indices_zero_based")
    target_positions = sequence.get("target_order_input_positions_one_based")
    decoded_source_segments = sequence.get("decoded_source_segments")
    if len(actions) != len(videos) or len(set(videos)) != len(videos):
        raise PipelineError(f"invalid action/video mapping in {sample_dir}")
    if not isinstance(input_order, list) or sorted(input_order) != list(range(len(videos))):
        raise PipelineError(f"input order is not a permutation in {sample_dir}")
    if input_order == list(range(len(videos))):
        raise PipelineError(f"input order must be non-identity in {sample_dir}")
    if not isinstance(target_order, list) or sorted(target_order) != list(range(len(videos))):
        raise PipelineError(f"target order is not a permutation in {sample_dir}")
    expected_target_order = _target_order(actions, input_order)
    if target_order != expected_target_order:
        raise PipelineError(f"target order does not follow the stable repeated-action rule in {sample_dir}")
    expected_positions = [input_order.index(index) + 1 for index in target_order]
    if target_positions != expected_positions:
        raise PipelineError(f"target input positions do not match the target order in {sample_dir}")
    if not isinstance(decoded_source_segments, list) or len(decoded_source_segments) != len(videos):
        raise PipelineError(f"missing decoded source-segment evidence in {sample_dir}")
    expected_digests: list[dict[str, Any]] = []
    for source_index, row in enumerate(decoded_source_segments):
        if not isinstance(row, dict) or row.get("source_index_zero_based") != source_index:
            raise PipelineError(f"decoded source-segment indexes are malformed in {sample_dir}")
        frame_count = row.get("num_frames")
        digest = row.get("decoded_rgb24_sha256")
        if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1:
            raise PipelineError(f"decoded source-segment frame count is malformed in {sample_dir}")
        if not isinstance(digest, str) or len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise PipelineError(f"decoded source-segment digest is malformed in {sample_dir}")
        expected_digests.append({"num_frames": frame_count, "decoded_rgb24_sha256": digest})
    observed_input = _decoded_segment_digests(
        sample_dir / "input_video.mp4", [expected_digests[index]["num_frames"] for index in input_order]
    )
    observed_target = _decoded_segment_digests(
        sample_dir / "target_video.mp4", [expected_digests[index]["num_frames"] for index in target_order]
    )
    if observed_input != [expected_digests[index] for index in input_order]:
        raise PipelineError(f"decoded Input segment identities/order do not match metadata in {sample_dir}")
    if observed_target != [expected_digests[index] for index in target_order]:
        raise PipelineError(f"decoded Target segment identities/order do not match metadata in {sample_dir}")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
    expected_prompt = build_prompt(actions) + "\n"
    if prompt != expected_prompt:
        raise PipelineError(f"prompt bytes do not match the deterministic task template in {sample_dir}")
    media = metadata.get("media")
    if not isinstance(media, dict):
        raise PipelineError(f"missing media metadata in {sample_dir}")
    if not isinstance(media.get("input"), dict) or not isinstance(media.get("target"), dict):
        raise PipelineError(f"missing input/target media metadata in {sample_dir}")
    if expected_size is None:
        expected_size = int(media["input"]["width"])
    if expected_fps is None:
        expected_fps = float(media["input"]["fps"])
    for role, name in (("input", "input_video.mp4"), ("target", "target_video.mp4")):
        actual = _media_item(sample_dir / name)
        if actual != media[role]:
            raise PipelineError(f"media metadata does not match {name} in {sample_dir}")
        if actual["width"] != expected_size or actual["height"] != expected_size:
            raise PipelineError(f"unexpected dimensions in {sample_dir / name}")
        if abs(float(actual["fps"]) - expected_fps) > 0.02:
            raise PipelineError(f"unexpected FPS in {sample_dir / name}: {actual['fps']}")


def verify_dataset(
    dataset_root: Path,
    *,
    expected_commit: str,
    expected_sample_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    dataset_root = Path(dataset_root)
    if not dataset_root.is_dir():
        raise PipelineError(f"dataset root does not exist: {dataset_root}")
    unexpected_files = sorted(path.name for path in dataset_root.iterdir() if not path.is_dir())
    if unexpected_files:
        raise PipelineError(f"dataset root contains unexpected files: {unexpected_files}")
    samples = sorted(path for path in dataset_root.iterdir() if path.is_dir())
    if not samples:
        raise PipelineError(f"dataset root contains no samples: {dataset_root}")
    if expected_sample_indices is None:
        sample_indices = list(range(len(samples)))
    else:
        sample_indices = list(expected_sample_indices)
        if (
            not sample_indices
            or sample_indices != sorted(set(sample_indices))
            or any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in sample_indices)
        ):
            raise PipelineError("expected sample indices must be non-empty, unique, sorted non-negative integers")
        if len(sample_indices) != len(samples):
            raise PipelineError("expected sample index count does not match the dataset")
    expected_names = [f"{TASK_NAME}_{index:09d}" for index in sample_indices]
    observed_names = [sample.name for sample in samples]
    if observed_names != expected_names:
        raise PipelineError("dataset sample IDs are not continuous deterministic first-N IDs")
    fingerprints: set[str] = set()
    source_ids: set[str] = set()
    source_combinations: set[tuple[str, ...]] = set()
    for sample in samples:
        verify_sample(sample, expected_commit=expected_commit)
        metadata = _read_json(sample / "metadata.json")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints:
            raise PipelineError(f"duplicate sample fingerprint: {fingerprint}")
        if source_id in source_ids:
            raise PipelineError(f"duplicate source candidate ID: {source_id}")
        fingerprints.add(fingerprint)
        source_ids.add(source_id)
        source_combinations.add(
            tuple(metadata["optional"]["sequence"]["source_video_order"])
        )
    return {
        "task_id": TASK_ID,
        "dataset_root": str(dataset_root),
        "expected_pipeline_commit": expected_commit,
        "samples_verified": len(samples),
        "sample_indices": sample_indices,
        "unique_fingerprints": len(fingerprints),
        "unique_source_candidate_ids": len(source_ids),
        "unique_source_video_combinations": len(source_combinations),
    }

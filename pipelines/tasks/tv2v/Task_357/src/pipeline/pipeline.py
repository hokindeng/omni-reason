"""Build aligned corrupted/clean videos from a sealed multi-branch BSCV inventory."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.base import TaskSample, probe_video, validate_sample, write_sample
from .config import (
    DATASET_NAME,
    ENCODE_CRF,
    ENCODE_PRESET,
    FULL_INVENTORY_SCOPE,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PRESENTATION_FPS,
    PROMPT,
    SOURCE_MANIFEST_SCHEMA,
    TASK_ID,
    TASK_NAME,
)

NUMBERED_FRAME_RE = re.compile(r"^(\d{5})\.(jpg|png|npz)$")
BRANCH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
PSNR_RE = re.compile(r"average:([0-9.]+)")


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    branch_id: str
    split: str
    source_uri: str
    sequence: str
    frame_count: int
    input_frames: tuple[Path, ...]
    target_frames: tuple[Path, ...]
    mask_frames: tuple[Path, ...]
    motion_vectors: tuple[Path, ...]
    frame_type_available: bool


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_relative(value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field} must remain inside its declared root")
    return path


def _require_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{field} must be a lowercase SHA-256")
    return value


def _load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != SOURCE_MANIFEST_SCHEMA
    ):
        raise ValueError(f"source manifest must use {SOURCE_MANIFEST_SCHEMA}")
    if manifest.get("inventory_scope") not in {
        "gate-b-public-subset",
        FULL_INVENTORY_SCOPE,
    }:
        raise ValueError("source manifest inventory_scope is invalid")
    if not isinstance(manifest.get("archives"), list) or not manifest["archives"]:
        raise ValueError("source manifest archives must be non-empty")
    if not isinstance(manifest.get("branches"), list) or not manifest["branches"]:
        raise ValueError("source manifest branches must be non-empty")
    return manifest


def _verify_archives(
    manifest: dict[str, Any], raw_root: Path, verify_raw_sha: bool
) -> dict[str, str]:
    archive_uris: dict[str, str] = {}
    for index, record in enumerate(manifest["archives"]):
        if not isinstance(record, dict):
            raise ValueError(f"archives[{index}] must be an object")
        relative = _safe_relative(
            record.get("path"), f"archives[{index}].path"
        ).as_posix()
        uri = record.get("uri")
        size = record.get("bytes")
        digest = _require_sha256(record.get("sha256"), f"archives[{index}].sha256")
        if relative in archive_uris:
            raise ValueError(f"duplicate archive path: {relative}")
        if not isinstance(uri, str) or not uri.startswith("s3://"):
            raise ValueError(f"archives[{index}].uri must use s3://")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f"archives[{index}].bytes must be positive")
        archive_uris[relative] = uri
        if verify_raw_sha:
            archive = raw_root / relative
            if not archive.is_file() or archive.stat().st_size != size:
                raise ValueError(f"Raw archive byte count mismatch: {relative}")
            if sha256_file(archive) != digest:
                raise ValueError(f"Raw archive SHA-256 mismatch: {relative}")
    return archive_uris


def _ordered_files(directory: Path, suffix: str) -> tuple[Path, ...]:
    if not directory.is_dir():
        raise ValueError(f"missing source directory: {directory}")
    paths = tuple(
        sorted(
            (path for path in directory.iterdir() if path.suffix.lower() == suffix),
            key=lambda path: path.name.encode("utf-8"),
        )
    )
    if not paths:
        raise ValueError(f"empty source directory: {directory}")
    return paths


def _validate_numbered_names(paths: tuple[Path, ...], sequence: str, role: str) -> None:
    observed: list[int] = []
    for path in paths:
        match = NUMBERED_FRAME_RE.fullmatch(path.name)
        if not match:
            raise ValueError(
                f"non-canonical {role} frame name for {sequence}: {path.name}"
            )
        observed.append(int(match.group(1)))
    if observed != list(range(len(paths))):
        raise ValueError(f"non-contiguous {role} frame order for {sequence}")


def _sequence_directories(root: Path) -> set[str]:
    if not root.is_dir():
        raise ValueError(f"missing source directory: {root}")
    return {path.name for path in root.iterdir() if path.is_dir()}


def _declared_counts(branch_root: Path, index_file: Any) -> dict[str, int] | None:
    if index_file is None:
        return None
    path = branch_root / _safe_relative(index_file, "branch.index_file")
    declared = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(declared, dict) or not declared:
        raise ValueError("branch index must be a non-empty object")
    if any(not isinstance(key, str) or not key for key in declared):
        raise ValueError("branch index sequence IDs must be non-empty strings")
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value <= 0
        for value in declared.values()
    ):
        raise ValueError("branch index frame counts must be positive integers")
    return declared


def _inventory_branch(
    extracted_root: Path,
    branch: dict[str, Any],
    archive_uris: dict[str, str],
) -> list[Candidate]:
    branch_id = branch.get("id")
    split = branch.get("split")
    if not isinstance(branch_id, str) or not BRANCH_ID_RE.fullmatch(branch_id):
        raise ValueError("branch.id is invalid")
    if not isinstance(split, str) or not split:
        raise ValueError(f"branch.split is invalid: {branch_id}")
    archive_path = _safe_relative(
        branch.get("archive"), f"branch[{branch_id}].archive"
    ).as_posix()
    if archive_path not in archive_uris:
        raise ValueError(f"branch references undeclared archive: {archive_path}")
    branch_root = extracted_root / _safe_relative(
        branch.get("root"), f"branch[{branch_id}].root"
    )
    input_root = branch_root / _safe_relative(
        branch.get("input_dir"), f"branch[{branch_id}].input_dir"
    )
    target_root = branch_root / _safe_relative(
        branch.get("target_dir"), f"branch[{branch_id}].target_dir"
    )
    input_sequences = _sequence_directories(input_root)
    target_sequences = _sequence_directories(target_root)
    if not input_sequences or input_sequences != target_sequences:
        raise ValueError(f"Input/Target sequence sets disagree for branch {branch_id}")
    declared = _declared_counts(branch_root, branch.get("index_file"))
    if declared is not None and set(declared) != input_sequences:
        raise ValueError(
            f"branch index and sequence directories disagree for {branch_id}"
        )

    mask_root = None
    if branch.get("mask_dir") is not None:
        mask_root = branch_root / _safe_relative(
            branch["mask_dir"], f"branch[{branch_id}].mask_dir"
        )
        if _sequence_directories(mask_root) != input_sequences:
            raise ValueError(f"mask sequence set disagrees for branch {branch_id}")
    motion_root = None
    if branch.get("motion_vector_dir") is not None:
        motion_root = branch_root / _safe_relative(
            branch["motion_vector_dir"], f"branch[{branch_id}].motion_vector_dir"
        )
        if _sequence_directories(motion_root) != input_sequences:
            raise ValueError(
                f"motion-vector sequence set disagrees for branch {branch_id}"
            )
    frame_type_available = False
    if branch.get("frame_type_file") is not None:
        frame_type = branch_root / _safe_relative(
            branch["frame_type_file"], f"branch[{branch_id}].frame_type_file"
        )
        if not frame_type.is_file() or frame_type.stat().st_size == 0:
            raise ValueError(
                f"frame-type metadata is missing or empty for branch {branch_id}"
            )
        frame_type_available = True

    candidates: list[Candidate] = []
    for sequence in sorted(input_sequences, key=lambda value: value.encode("utf-8")):
        input_frames = _ordered_files(input_root / sequence, ".jpg")
        target_frames = _ordered_files(target_root / sequence, ".jpg")
        mask_frames = _ordered_files(mask_root / sequence, ".png") if mask_root else ()
        motion_vectors = (
            _ordered_files(motion_root / sequence, ".npz") if motion_root else ()
        )
        _validate_numbered_names(input_frames, sequence, "Input")
        _validate_numbered_names(target_frames, sequence, "Target")
        if mask_frames:
            _validate_numbered_names(mask_frames, sequence, "mask")
        if motion_vectors:
            _validate_numbered_names(motion_vectors, sequence, "motion-vector")
        counts = {len(input_frames), len(target_frames)}
        if mask_frames:
            counts.add(len(mask_frames))
        if motion_vectors:
            counts.add(len(motion_vectors))
        if declared is not None:
            counts.add(declared[sequence])
        if len(counts) != 1:
            raise ValueError(f"paired source count mismatch for {branch_id}/{sequence}")
        candidates.append(
            Candidate(
                ordinal=-1,
                branch_id=branch_id,
                split=split,
                source_uri=archive_uris[archive_path],
                sequence=sequence,
                frame_count=len(input_frames),
                input_frames=input_frames,
                target_frames=target_frames,
                mask_frames=mask_frames,
                motion_vectors=motion_vectors,
                frame_type_available=frame_type_available,
            )
        )
    return candidates


def inventory(
    extracted_root: Path,
    raw_root: Path,
    manifest_json: Path,
    *,
    verify_raw_sha: bool = True,
) -> tuple[dict[str, Any], list[Candidate]]:
    manifest = _load_manifest(manifest_json)
    archive_uris = _verify_archives(manifest, raw_root, verify_raw_sha)
    branches = manifest["branches"]
    branch_ids = [branch.get("id") for branch in branches if isinstance(branch, dict)]
    if len(branch_ids) != len(branches) or len(branch_ids) != len(set(branch_ids)):
        raise ValueError("source manifest branch IDs must be unique")
    unordered: list[Candidate] = []
    for branch in sorted(branches, key=lambda value: value["id"].encode("utf-8")):
        unordered.extend(_inventory_branch(extracted_root, branch, archive_uris))
    candidates = [
        Candidate(
            ordinal=ordinal,
            **{
                key: value
                for key, value in candidate.__dict__.items()
                if key != "ordinal"
            },
        )
        for ordinal, candidate in enumerate(unordered)
    ]
    if not candidates:
        raise ValueError("complete source inventory is empty")
    return manifest, candidates


def select_candidate_ordinals(
    count: int,
    generation_scope: str,
    ordinals: list[int] | None,
    num_samples: int | None,
    shard_count: int = 1,
    shard_index: int = 0,
) -> list[int]:
    if generation_scope not in {"validation", "full"}:
        raise ValueError("generation_scope must be validation or full")
    if generation_scope == "full" and (ordinals is not None or num_samples is not None):
        raise ValueError("Full generation forbids sample caps and sparse selections")
    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError("shard_index must be in [0, shard_count)")
    if generation_scope != "full" and (shard_count != 1 or shard_index != 0):
        raise ValueError("sharding is supported only for Full generation")
    if generation_scope == "full":
        return list(range(shard_index, count, shard_count))
    selected = (
        ordinals
        if ordinals is not None
        else list(range(min(count, num_samples if num_samples is not None else count)))
    )
    if len(selected) != len(set(selected)) or any(
        value < 0 or value >= count for value in selected
    ):
        raise ValueError("candidate ordinals must be unique and in range")
    return selected


def _encode(frame_pattern: Path, output: Path, frame_count: int) -> None:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        str(PRESENTATION_FPS),
        "-start_number",
        "0",
        "-i",
        str(frame_pattern),
        "-frames:v",
        str(frame_count),
        "-an",
        "-vf",
        "scale=in_range=pc:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        ENCODE_PRESET,
        "-crf",
        str(ENCODE_CRF),
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-threads",
        "1",
        "-g",
        str(frame_count),
        "-keyint_min",
        str(frame_count),
        "-sc_threshold",
        "0",
        "-movflags",
        "+faststart",
        "-video_track_timescale",
        "90000",
        "-map_metadata",
        "-1",
        str(output),
    ]
    subprocess.run(command, check=True)


def decoded_psnr(input_video: Path, target_video: Path) -> float:
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(input_video),
            "-i",
            str(target_video),
            "-lavfi",
            "psnr",
            "-f",
            "null",
            "-",
        ],
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise ValueError("ffmpeg decoded-frame comparison failed")
    matches = PSNR_RE.findall(result.stderr)
    if not matches:
        raise ValueError("decoded-frame PSNR was not reported")
    value = float(matches[-1])
    if value <= 0 or value == float("inf"):
        raise ValueError(
            "Input and Target must be visibly non-identical decoded videos"
        )
    return value


def validate_task_sample(directory: Path, expected_commit: str) -> dict[str, Any]:
    metadata = validate_sample(directory, expected_commit)
    for role in ("input", "target"):
        probe = probe_video(directory / f"{role}_video.mp4")
        if probe["codec"] != "h264" or probe["pixel_format"] != "yuv420p":
            raise ValueError(f"{role} must be browser-safe H.264 yuv420p")
    observed_psnr = decoded_psnr(
        directory / "input_video.mp4", directory / "target_video.mp4"
    )
    declared_psnr = float(metadata["optional"]["decoded_input_target_psnr_db"])
    if abs(observed_psnr - declared_psnr) > 1e-6:
        raise ValueError("decoded Input/Target PSNR differs from metadata")
    return metadata


def source_inventory(
    candidates: list[Candidate],
    manifest: dict[str, Any],
    manifest_json: Path,
) -> dict[str, Any]:
    rows = [
        {
            "ordinal": candidate.ordinal,
            "branch_id": candidate.branch_id,
            "split": candidate.split,
            "source_uri": candidate.source_uri,
            "sequence": candidate.sequence,
            "frame_count": candidate.frame_count,
            "input_first": candidate.input_frames[0].name,
            "input_last": candidate.input_frames[-1].name,
            "target_first": candidate.target_frames[0].name,
            "target_last": candidate.target_frames[-1].name,
            "mask_count": len(candidate.mask_frames),
            "motion_vector_count": len(candidate.motion_vectors),
            "frame_type_available": candidate.frame_type_available,
        }
        for candidate in candidates
    ]
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema_version": "task357-source-inventory/2",
        "dataset": DATASET_NAME,
        "inventory_scope": manifest["inventory_scope"],
        "source_manifest_sha256": sha256_file(manifest_json),
        "archive_count": len(manifest["archives"]),
        "branch_count": len(manifest["branches"]),
        "candidate_count": len(rows),
        "frame_count": sum(row["frame_count"] for row in rows),
        "candidate_inventory_sha256": hashlib.sha256(canonical).hexdigest(),
        "candidates": rows,
    }


def generate(
    extracted_root: Path,
    raw_root: Path,
    source_manifest_json: Path,
    output_root: Path,
    commit: str,
    generation_scope: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    shard_count: int = 1,
    shard_index: int = 0,
    inventory_json: Path | None = None,
    verify_raw_sha: bool = True,
) -> dict[str, Any]:
    manifest, candidates = inventory(
        extracted_root,
        raw_root,
        source_manifest_json,
        verify_raw_sha=verify_raw_sha,
    )
    if (
        generation_scope == "full"
        and manifest["inventory_scope"] != FULL_INVENTORY_SCOPE
    ):
        raise ValueError(
            "Full generation requires a complete-upstream-release Raw manifest"
        )
    source_report = source_inventory(candidates, manifest, source_manifest_json)
    if inventory_json is not None:
        inventory_json.parent.mkdir(parents=True, exist_ok=True)
        inventory_json.write_text(
            json.dumps(source_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    selected = select_candidate_ordinals(
        len(candidates),
        generation_scope,
        ordinals,
        num_samples,
        shard_count,
        shard_index,
    )
    written = skipped = 0
    metrics: list[dict[str, Any]] = []
    for ordinal in selected:
        candidate = candidates[ordinal]
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
        source = {
            "dataset": DATASET_NAME,
            "split": candidate.split,
            "sample_id": f"{candidate.branch_id}/{candidate.sequence}",
            "uri": candidate.source_uri,
        }
        stable_optional = {
            "source_branch": candidate.branch_id,
            "source_sequence": candidate.sequence,
            "source_frame_count": candidate.frame_count,
            "presentation_fps": PRESENTATION_FPS,
            "source_timestamps_available": False,
            "corruption_mask_frame_count": len(candidate.mask_frames),
            "motion_vector_frame_count": len(candidate.motion_vectors),
            "frame_type_metadata_available": candidate.frame_type_available,
        }
        destination = output_root / sample_id
        if destination.exists():
            metadata = validate_task_sample(destination, commit)
            if metadata["task"] != task or metadata["source"] != source:
                raise ValueError(f"existing sample identity collision: {sample_id}")
            if {
                key: metadata["optional"].get(key) for key in stable_optional
            } != stable_optional:
                raise ValueError(f"existing source facts drifted: {sample_id}")
            if set(metadata["optional"]) != set(stable_optional) | {
                "decoded_input_target_psnr_db"
            }:
                raise ValueError(f"existing optional metadata drifted: {sample_id}")
            if (destination / "prompt.txt").read_text(
                encoding="utf-8"
            ) != PROMPT + "\n":
                raise ValueError(f"existing Prompt collision: {sample_id}")
            psnr = float(metadata["optional"]["decoded_input_target_psnr_db"])
            metrics.append(
                {
                    "ordinal": ordinal,
                    "sample_id": sample_id,
                    "branch_id": candidate.branch_id,
                    "sequence": candidate.sequence,
                    "frame_count": candidate.frame_count,
                    "decoded_psnr_db": psnr,
                }
            )
            skipped += 1
            continue
        with tempfile.TemporaryDirectory(prefix="task357-") as temporary_name:
            temporary = Path(temporary_name)
            _encode(
                candidate.input_frames[0].parent / "%05d.jpg",
                temporary / "input_video.mp4",
                candidate.frame_count,
            )
            _encode(
                candidate.target_frames[0].parent / "%05d.jpg",
                temporary / "target_video.mp4",
                candidate.frame_count,
            )
            psnr = decoded_psnr(
                temporary / "input_video.mp4", temporary / "target_video.mp4"
            )
            optional = dict(stable_optional)
            optional["decoded_input_target_psnr_db"] = round(psnr, 6)
            sample = TaskSample(
                sample_id=sample_id,
                input_video=temporary / "input_video.mp4",
                target_video=temporary / "target_video.mp4",
                prompt=PROMPT,
                task=task,
                source=source,
                pipeline={
                    "name": PIPELINE_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": commit,
                },
                optional=optional,
            )
            status, destination = write_sample(sample, output_root)
            validate_task_sample(destination, commit)
            metrics.append(
                {
                    "ordinal": ordinal,
                    "sample_id": sample_id,
                    "branch_id": candidate.branch_id,
                    "sequence": candidate.sequence,
                    "frame_count": candidate.frame_count,
                    "decoded_psnr_db": round(psnr, 6),
                }
            )
            if status == "written":
                written += 1
            else:
                skipped += 1
    return {
        "generation_scope": generation_scope,
        "inventory_scope": source_report["inventory_scope"],
        "archive_count": source_report["archive_count"],
        "branch_count": source_report["branch_count"],
        "candidate_count": len(candidates),
        "candidate_frame_count": source_report["frame_count"],
        "inventory_sha256": source_report["candidate_inventory_sha256"],
        "selected_count": len(selected),
        "shard_count": shard_count,
        "shard_index": shard_index,
        "written": written,
        "skipped": skipped,
        "metrics": metrics,
    }

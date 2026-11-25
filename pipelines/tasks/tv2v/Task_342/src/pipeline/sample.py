"""Create immutable, frame-bounded four-file Task 342 samples."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    DATASET_NAME,
    FROZEN_ALIGNMENT_EXCLUSIONS,
    MAX_CLIP_FRAMES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_ARCHIVE_URI,
    SAMPLE_ID_SEGMENT_STRIDE,
    TARGET_CLIP_FRAMES,
    TASK_ID,
    TASK_NAME,
)
from .media import (
    MediaInfo,
    assert_pair_aligned,
    metadata_media,
    normalize,
    normalize_window,
    probe,
    sha256_file,
)


@dataclass(frozen=True)
class SegmentWindow:
    index: int
    count: int
    start_frame: int
    end_frame_exclusive: int


def sample_id(candidate_ordinal: int, segment_index: int = 0) -> str:
    if candidate_ordinal < 0 or segment_index < 0:
        raise ValueError("candidate ordinal and segment index must be non-negative")
    if segment_index >= SAMPLE_ID_SEGMENT_STRIDE:
        raise ValueError("source video requires too many segments for the frozen sample-ID stride")
    logical_ordinal = candidate_ordinal * SAMPLE_ID_SEGMENT_STRIDE + segment_index
    return f"{TASK_ID}_{TASK_NAME}_{logical_ordinal:09d}"


def frozen_alignment_exclusion(
    candidate_ordinal: int, candidate: dict[str, Any]
) -> str | None:
    expected_key = FROZEN_ALIGNMENT_EXCLUSIONS.get(candidate_ordinal)
    if expected_key is None:
        return None
    if candidate.get("pairing_key") != expected_key:
        raise ValueError(
            f"frozen alignment exclusion {candidate_ordinal} no longer binds "
            f"{expected_key!r}"
        )
    return "publisher-fps-truncation-28-vs-28999-over-1000"


def audit_frozen_alignment_exclusion(
    *,
    archive: Path,
    candidate: dict[str, Any],
    candidate_ordinal: int,
    output_root: Path,
) -> dict[str, Any]:
    reason = frozen_alignment_exclusion(candidate_ordinal, candidate)
    if reason is None:
        raise ValueError(f"candidate {candidate_ordinal} is not a frozen exclusion")
    workspace = Path(
        tempfile.mkdtemp(prefix=f".excluded-{candidate_ordinal:09d}.", dir=output_root)
    )
    try:
        raw_input = workspace / "raw_input.mp4"
        raw_target = workspace / "raw_target.mp4"
        with zipfile.ZipFile(archive) as handle:
            _extract(handle, candidate["source_member"], raw_input)
            _extract(handle, candidate["target_member"], raw_target)
        input_info = probe(raw_input)
        target_info = probe(raw_target)
        if (
            input_info.width,
            input_info.height,
            input_info.num_frames,
            input_info.fps_fraction,
            input_info.codec,
            input_info.pixel_format,
        ) != (
            target_info.width,
            target_info.height,
            target_info.num_frames,
            "28/1",
            "mpeg4",
            "yuv420p",
        ):
            raise ValueError(
                f"excluded input signature drifted for candidate {candidate_ordinal}"
            )
        if (
            target_info.fps_fraction,
            target_info.codec,
            target_info.pixel_format,
        ) != ("28999/1000", "h264", "yuv420p"):
            raise ValueError(
                f"excluded target signature drifted for candidate {candidate_ordinal}"
            )
        return {
            "candidate_ordinal": candidate_ordinal,
            "pairing_key": candidate["pairing_key"],
            "reason": reason,
            "input_fps_fraction": input_info.fps_fraction,
            "target_fps_fraction": target_info.fps_fraction,
            "num_frames": input_info.num_frames,
            "verified": True,
        }
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def segment_windows(info: MediaInfo) -> list[SegmentWindow]:
    count = max(1, math.ceil(info.num_frames / MAX_CLIP_FRAMES))
    if count >= SAMPLE_ID_SEGMENT_STRIDE:
        raise ValueError("source video requires too many segments for the frozen sample-ID stride")
    base, remainder = divmod(info.num_frames, count)
    windows: list[SegmentWindow] = []
    start = 0
    for index in range(count):
        length = base + (1 if index < remainder else 0)
        end = start + length
        windows.append(
            SegmentWindow(
                index=index,
                count=count,
                start_frame=start,
                end_frame_exclusive=end,
            )
        )
        start = end
    if start != info.num_frames:
        raise AssertionError("segment plan does not cover the complete source timeline")
    return windows


def _extract(handle: zipfile.ZipFile, member: str, destination: Path) -> None:
    with handle.open(member) as source, destination.open("xb") as target:
        shutil.copyfileobj(source, target, length=4 * 1024 * 1024)


def _write_segment(
    *,
    raw_input: Path,
    raw_target: Path,
    input_full_info: MediaInfo,
    target_full_info: MediaInfo,
    inventory: dict[str, Any],
    candidate: dict[str, Any],
    candidate_ordinal: int,
    window: SegmentWindow,
    output_root: Path,
    commit: str,
) -> dict[str, Any]:
    identifier = sample_id(candidate_ordinal, window.index)
    final_directory = output_root / identifier
    if final_directory.exists():
        raise FileExistsError(f"refusing to overwrite sample directory {final_directory}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{identifier}.", dir=output_root))
    try:
        input_path = temporary / "input_video.mp4"
        target_path = temporary / "target_video.mp4"
        if window.count == 1:
            input_info, input_mode = normalize(
                raw_input, input_path, source_info=input_full_info
            )
            target_info, target_mode = normalize(
                raw_target, target_path, source_info=target_full_info
            )
        else:
            input_info, input_mode = normalize_window(
                raw_input,
                input_path,
                start_frame=window.start_frame,
                end_frame_exclusive=window.end_frame_exclusive,
                source_info=input_full_info,
            )
            target_info, target_mode = normalize_window(
                raw_target,
                target_path,
                start_frame=window.start_frame,
                end_frame_exclusive=window.end_frame_exclusive,
                source_info=target_full_info,
            )
        assert_pair_aligned(input_info, target_info)
        input_digest = sha256_file(input_path)
        target_digest = sha256_file(target_path)
        if input_digest == target_digest:
            raise ValueError("input and target output bytes are identical")

        (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        optional = {
            "archive_sha256": inventory["archive_sha256"],
            "source_inventory_sha256": inventory["inventory_sha256"],
            "candidate_ordinal": candidate_ordinal,
            "pairing_key": candidate["pairing_key"],
            "segment_index": window.index,
            "segment_count": window.count,
            "source_start_frame": window.start_frame,
            "source_end_frame_exclusive": window.end_frame_exclusive,
            "source_total_frames": input_full_info.num_frames,
            "target_clip_frames": TARGET_CLIP_FRAMES,
            "max_clip_frames": MAX_CLIP_FRAMES,
            "source_member": candidate["source_member"],
            "target_member": candidate["target_member"],
            "source_member_crc32": candidate["source_crc32"],
            "target_member_crc32": candidate["target_crc32"],
            "source_member_bytes": candidate["source_bytes"],
            "target_member_bytes": candidate["target_bytes"],
            "input_sha256": input_digest,
            "target_sha256": target_digest,
            "input_normalization": input_mode,
            "target_normalization": target_mode,
            "fps_fraction": input_info.fps_fraction,
        }
        source_window_id = (
            f"{candidate['pairing_key']}#frames="
            f"{window.start_frame}:{window.end_frame_exclusive}"
        )
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": identifier,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": DATASET_NAME,
                "split": candidate["split"],
                "sample_id": source_window_id,
                "uri": f"{RAW_ARCHIVE_URI}#{candidate['source_member']}",
            },
            "media": {
                "input": metadata_media(input_info, "input"),
                "target": metadata_media(target_info, "target"),
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=identifier,
            expected_commit=commit,
            require_1_2=True,
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        observed = {path.name for path in temporary.iterdir()}
        required = {"input_video.mp4", "prompt.txt", "target_video.mp4", "metadata.json"}
        if observed != required:
            raise ValueError(f"sample files differ from exact four-file contract: {observed}")
        temporary.rename(final_directory)
        return {
            "sample_id": identifier,
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            "input_sha256": input_digest,
            "target_sha256": target_digest,
        }
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def create_candidate_samples(
    *,
    archive: Path,
    inventory: dict[str, Any],
    candidate: dict[str, Any],
    candidate_ordinal: int,
    output_root: Path,
    commit: str,
    existing_segment_indexes: set[int] | None = None,
) -> dict[str, int]:
    existing = existing_segment_indexes or set()
    output_root.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix=f".source-{candidate_ordinal:09d}.", dir=output_root))
    try:
        raw_input = workspace / "raw_input.mp4"
        raw_target = workspace / "raw_target.mp4"
        with zipfile.ZipFile(archive) as handle:
            _extract(handle, candidate["source_member"], raw_input)
            _extract(handle, candidate["target_member"], raw_target)
        input_full_info = probe(raw_input)
        target_full_info = probe(raw_target)
        assert_pair_aligned(input_full_info, target_full_info)
        windows = segment_windows(input_full_info)
        expected_indexes = {window.index for window in windows}
        if not existing <= expected_indexes:
            raise ValueError(
                f"existing segment indexes for candidate {candidate_ordinal} do not match source"
            )
        generated = 0
        for window in windows:
            if window.index in existing:
                continue
            _write_segment(
                raw_input=raw_input,
                raw_target=raw_target,
                input_full_info=input_full_info,
                target_full_info=target_full_info,
                inventory=inventory,
                candidate=candidate,
                candidate_ordinal=candidate_ordinal,
                window=window,
                output_root=output_root,
                commit=commit,
            )
            generated += 1
        return {"segment_count": len(windows), "generated": generated}
    finally:
        shutil.rmtree(workspace, ignore_errors=True)

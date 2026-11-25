"""Formal EventKitchen RV2V census and canonical 81-frame sample builder."""

from __future__ import annotations

import json
import hashlib
import re
import shutil
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from core.base import compute_sample_fingerprint, validate_metadata
from .event_stream import EventStream
from .contract import (
    DATASET,
    DOI,
    FRAME_COUNT,
    LICENSE,
    PIPELINE_VERSION,
    PROMPT,
    TASK_ID,
    TASK_NAME,
    build_alignment,
    build_sequence_window_census,
    canonical_json,
    census_digest,
    depth_raw_sha256,
    frozen_contract,
    media_role_bindings,
    prompt_bytes,
    prompt_digest,
    read_timestamp_csv,
    render_depth_frame,
    render_event_frame,
    sha256_bytes,
)
from .media import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    decode_video_indices,
    encode_timestamped_frames,
    media_metadata,
    resize_rgb,
    scan_depth_invalid_ratios,
    scan_rgb_motion_scores,
    sha256_file,
)
from .official_contract import (
    archive_activity_for_toolkit,
    assert_window_is_not_defective,
    defect_intervals_us,
    official_split,
    toolkit_identity,
    validate_depth_roster_member,
)


TASK_ID_PATTERN = re.compile(r"^Task_[0-9]+$")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
SAMPLE_ENTRIES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference",
}


@dataclass(frozen=True)
class SequenceSource:
    session: str
    activity: str
    archive_activity: str
    split: str
    archive_filename: str
    archive_file_uuid: str
    archive_bytes: int
    archive_publisher_md5: str
    member_receipts: tuple[dict[str, Any], ...]
    depth_video: Path
    depth_timestamps: Path
    rgb_video: Path
    rgb_timestamps: Path
    left_event: Path

    @property
    def sequence_key(self) -> str:
        return f"{self.session}/{self.activity}"


def sequence_source_from_extracted_root(
    *,
    extraction_root: str | Path,
    session: str,
    activity: str,
    archive_activity: str | None = None,
    split: str,
    archive_filename: str,
    archive_file_uuid: str,
    archive_bytes: int,
    archive_publisher_md5: str,
    member_receipts: Sequence[dict[str, Any]],
) -> SequenceSource:
    if split != official_split(session):
        raise ValueError(f"source split differs from publisher split: {session}: {split}")
    validate_depth_roster_member(session, activity)
    expected_archive_activity = archive_activity_for_toolkit(session, activity)
    if archive_activity is None:
        archive_activity = expected_archive_activity
    if archive_activity != expected_archive_activity:
        raise ValueError(
            "archive activity differs from the frozen toolkit-to-Raw mapping: "
            f"{session}/{activity} -> {archive_activity} != {expected_archive_activity}"
        )
    root = Path(extraction_root) / session / archive_activity / "dataset"
    rgb_candidates = [
        path
        for path in (
            root / "DRGB" / "DRGB_h264.mp4",
            root / "DRGB" / "DRGB.mp4",
            root / "DRGB" / "DRGB.avi",
        )
        if path.is_file()
    ]
    if len(rgb_candidates) != 1:
        raise FileNotFoundError(
            f"expected exactly one supported publisher DRGB video under {root}, found {rgb_candidates}"
        )
    paths = {
        "depth_video": root / "DEPTH" / "DEPTH.avi",
        "depth_timestamps": root / "DEPTH" / "DEPTH_timestamp.csv",
        "rgb_video": rgb_candidates[0],
        "rgb_timestamps": root / "DRGB" / "DRGB_timestamp.csv",
        "left_event": root / "LeftEvent" / "LeftEvent.hdf5",
    }
    absent = [str(path) for path in paths.values() if not path.is_file()]
    if absent:
        raise FileNotFoundError(f"sparse EventKitchen extraction is incomplete: {absent}")
    return SequenceSource(
        session=session,
        activity=activity,
        archive_activity=archive_activity,
        split=split,
        archive_filename=archive_filename,
        archive_file_uuid=archive_file_uuid,
        archive_bytes=archive_bytes,
        archive_publisher_md5=archive_publisher_md5,
        member_receipts=tuple(member_receipts),
        **paths,
    )


def _source_paths_by_member(source: SequenceSource) -> dict[str, Path]:
    prefix = f"{source.session}/{source.archive_activity}/dataset"
    return {
        f"{prefix}/DEPTH/DEPTH.avi": source.depth_video,
        f"{prefix}/DEPTH/DEPTH_timestamp.csv": source.depth_timestamps,
        f"{prefix}/DRGB/{source.rgb_video.name}": source.rgb_video,
        f"{prefix}/DRGB/DRGB_timestamp.csv": source.rgb_timestamps,
        f"{prefix}/LeftEvent/LeftEvent.hdf5": source.left_event,
    }


def verify_sequence_source(source: SequenceSource) -> list[dict[str, Any]]:
    """Re-hash all five extracted publisher members before census or generation."""
    paths = _source_paths_by_member(source)
    receipts = {str(item.get("member")): item for item in source.member_receipts}
    if len(receipts) != 5 or set(receipts) != set(paths):
        raise ValueError("source receipt/member paths are not the exact five-member contract")
    verified: list[dict[str, Any]] = []
    for member in sorted(paths):
        path = paths[member]
        receipt = receipts[member]
        expected_size = int(receipt["uncompressed_size"])
        if not path.is_file() or path.is_symlink() or path.stat().st_size != expected_size:
            raise ValueError(f"source member byte size drift: {member}")
        sha256 = hashlib.sha256()
        crc32 = 0
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(64 << 20), b""):
                sha256.update(chunk)
                crc32 = zlib.crc32(chunk, crc32)
        digest = sha256.hexdigest()
        if digest != receipt["sha256"]:
            raise ValueError(f"source member SHA-256 drift: {member}")
        crc32_hex = f"{crc32 & 0xFFFFFFFF:08x}"
        if crc32_hex != receipt["central_directory_crc32"]:
            raise ValueError(f"source member CRC-32 drift: {member}")
        verified.append(
            {
                "path": member,
                "central_directory_crc32": crc32_hex,
                "compressed_bytes": int(receipt["compressed_size"]),
                "uncompressed_bytes": expected_size,
                "uncompressed_sha256": digest,
            }
        )
    return verified


def build_sequence_census(source: SequenceSource) -> dict[str, Any]:
    """Decode one real sequence once and enumerate every truthful 81-frame window."""
    verified_members = verify_sequence_source(source)
    depth_records = read_timestamp_csv(source.depth_timestamps)
    rgb_records = read_timestamp_csv(source.rgb_timestamps)
    depth_invalid = scan_depth_invalid_ratios(source.depth_video)
    rgb_motion = scan_rgb_motion_scores(source.rgb_video)
    if len(depth_records) != len(depth_invalid):
        raise ValueError(
            f"DEPTH video/timestamp bijection failed for {source.sequence_key}: "
            f"{len(depth_invalid)} != {len(depth_records)}"
        )
    if len(rgb_records) != len(rgb_motion):
        raise ValueError(
            f"DRGB video/timestamp bijection failed for {source.sequence_key}: "
            f"{len(rgb_motion)} != {len(rgb_records)}"
        )
    depth_us = [item.timestamp_us for item in depth_records]
    rgb_us = [item.timestamp_us for item in rgb_records]
    with EventStream(source.left_event) as events:
        event_counts = events.counts_for_depth_clock(depth_us)
        event_start_us = events.start_us
        event_end_us_exclusive = events.end_us_exclusive
    windows = build_sequence_window_census(
        sequence_key=source.sequence_key,
        depth_timestamps_us=depth_us,
        rgb_timestamps_us=rgb_us,
        event_counts=event_counts,
        event_start_us=event_start_us,
        event_end_us_exclusive=event_end_us_exclusive,
        depth_invalid_ratios=depth_invalid,
        rgb_motion_scores=rgb_motion,
        defect_intervals_us=defect_intervals_us(source.session, source.activity),
    )
    return {
        "schema": "eventkitchen-sequence-census/1",
        "dataset": DATASET,
        "doi": DOI,
        "revision": 2,
        "sequence_key": source.sequence_key,
        "session": source.session,
        "activity": source.activity,
        "archive_member_activity": source.archive_activity,
        "archive_member_root": f"{source.session}/{source.archive_activity}",
        "split": source.split,
        "publisher_toolkit": toolkit_identity(),
        "publisher_defect_intervals_us": [
            list(item) for item in defect_intervals_us(source.session, source.activity)
        ],
        "source_members": verified_members,
        "source_frame_counts": {
            "depth": len(depth_records),
            "drgb": len(rgb_records),
        },
        "event_span_us": [event_start_us, event_end_us_exclusive],
        "valid_window_count": len(windows),
        "windows_sha256": census_digest(windows),
        "windows": [asdict(item) for item in windows],
    }


def _sample_id(task_id: str, sample_number: int) -> str:
    if not TASK_ID_PATTERN.fullmatch(task_id) or task_id != TASK_ID:
        raise ValueError(f"formal generation requires trusted-registry identity {TASK_ID}")
    if not 1 <= sample_number <= 999_999_999:
        raise ValueError("sample number is outside the canonical nine-digit range")
    return f"{task_id}_{TASK_NAME}_{sample_number:09d}"


def _metadata_fingerprint(metadata: dict[str, Any]) -> str:
    return compute_sample_fingerprint(metadata)


def _verify_complete_existing(sample_root: Path, *, sample_id: str, commit: str) -> dict[str, Any]:
    if {item.name for item in sample_root.iterdir()} != SAMPLE_ENTRIES:
        raise FileExistsError(f"partial or foreign create-only collision: {sample_root}")
    if (sample_root / "prompt.txt").read_bytes() != prompt_bytes():
        raise FileExistsError(f"existing prompt differs: {sample_root}")
    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("sample_id") != sample_id or metadata.get("pipeline", {}).get("commit") != commit:
        raise FileExistsError(f"existing sample identity/commit differs: {sample_root}")
    media_hashes = metadata.get("optional", {}).get("media_sha256", {})
    expected_paths = {
        "input": sample_root / "input_video.mp4",
        "target": sample_root / "target_video.mp4",
        "reference": sample_root / "reference" / "reference_video.mp4",
    }
    for role, path in expected_paths.items():
        if not path.is_file() or sha256_file(path) != media_hashes.get(role):
            raise FileExistsError(f"existing {role} media differs: {sample_root}")
    reference_asset = metadata.get("reference", {}).get("assets", [{}])[0]
    if reference_asset.get("sha256") != media_hashes.get("reference"):
        raise FileExistsError(f"existing Reference fingerprint differs: {sample_root}")
    if metadata.get("identity", {}).get("sample_fingerprint") != _metadata_fingerprint(metadata):
        raise FileExistsError(f"existing Metadata fingerprint differs: {sample_root}")
    return {"sample_id": sample_id, "resumed_verified_existing": True}


def conditioning_frames(
    rgb_frames: list[np.ndarray], event_frames: list[np.ndarray]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Route real RGB to Input and rendered real events to Reference, without synthesis."""
    if len(rgb_frames) != FRAME_COUNT or len(event_frames) != FRAME_COUNT:
        raise ValueError("Input and Reference must each contain exactly 81 real frames")
    return rgb_frames, event_frames


def build_sample(
    *,
    source: SequenceSource,
    depth_start_index: int,
    task_id: str,
    sample_number: int,
    builder_commit: str,
    output_root: str | Path,
    coverage_strata: Sequence[str],
    census_sha256: str,
    ffmpeg: str | Path = "ffmpeg",
) -> dict[str, Any]:
    """Create or exact-verify one canonical RV2V Validation sample."""
    if not COMMIT_PATTERN.fullmatch(builder_commit):
        raise ValueError("builder commit must be one full lowercase commit SHA")
    sample_id = _sample_id(task_id, sample_number)
    sample_root = Path(output_root) / sample_id
    if sample_root.exists():
        if not sample_root.is_dir() or sample_root.is_symlink():
            raise FileExistsError(f"non-directory create-only collision: {sample_root}")
        return _verify_complete_existing(sample_root, sample_id=sample_id, commit=builder_commit)
    sample_root.mkdir(parents=True, exist_ok=False)
    reference_root = sample_root / "reference"
    reference_root.mkdir()
    metadata_path = sample_root / "metadata.json"
    try:
        verified_members = verify_sequence_source(source)
        depth_records = read_timestamp_csv(source.depth_timestamps)
        rgb_records = read_timestamp_csv(source.rgb_timestamps)
        with EventStream(source.left_event) as events:
            alignment = build_alignment(
                depth_records,
                rgb_records,
                depth_start_index=depth_start_index,
                event_start_us=events.start_us,
                event_end_us=events.end_us_exclusive,
            )
            depth_indices = [row.depth_index for row in alignment]
            rgb_indices = [row.rgb_index for row in alignment]
            assert_window_is_not_defective(
                source.session,
                source.activity,
                first_target_us=alignment[0].depth_timestamp_us,
                last_target_us=alignment[-1].depth_timestamp_us,
            )
            depth_frames = decode_video_indices(source.depth_video, depth_indices, depth=True)
            rgb_frames = decode_video_indices(source.rgb_video, rgb_indices, depth=False)
            event_frames: list[np.ndarray] = []
            event_membership: list[dict[str, Any]] = []
            for row in alignment:
                event_slice = events.slice(row.event_start_us, row.event_end_us_exclusive)
                event_times = event_slice["t"]
                if event_times.size and int(event_times[-1]) >= row.depth_timestamp_us:
                    raise AssertionError(f"future-event leakage in frame {row.frame_number}")
                rendered = render_event_frame(
                    event_slice["x"], event_slice["y"], event_slice["p"]
                )
                event_frames.append(resize_rgb(rendered))
                event_membership.append(
                    {
                        "frame_number": row.frame_number,
                        "event_count": int(event_times.size),
                        "first_event_timestamp_us": int(event_times[0]) if event_times.size else None,
                        "last_event_timestamp_us": int(event_times[-1]) if event_times.size else None,
                        "start_us_inclusive": row.event_start_us,
                        "end_us_exclusive": row.event_end_us_exclusive,
                        "no_future_event": not event_times.size or int(event_times[-1]) < row.depth_timestamp_us,
                    }
                )
        # Independent array-level membership proof uses selected timestamps only.
        for item, row in zip(event_membership, alignment):
            if not item["no_future_event"] or item["end_us_exclusive"] != row.depth_timestamp_us:
                raise AssertionError("event/depth frame bijection failed")

        input_frames, reference_frames = conditioning_frames(
            [resize_rgb(frame) for frame in rgb_frames], event_frames
        )
        target_frames: list[np.ndarray] = []
        depth_facts: list[dict[str, Any]] = []
        for row, depth in zip(alignment, depth_frames):
            rendered, facts = render_depth_frame(depth)
            target_frames.append(resize_rgb(rendered))
            depth_facts.append({"frame_number": row.frame_number, "depth_index": row.depth_index, **facts})

        timestamps_us = [row.depth_timestamp_us for row in alignment]
        input_path = sample_root / "input_video.mp4"
        target_path = sample_root / "target_video.mp4"
        reference_path = reference_root / "reference_video.mp4"
        input_probe = encode_timestamped_frames(input_frames, timestamps_us, input_path, ffmpeg=ffmpeg)
        target_probe = encode_timestamped_frames(target_frames, timestamps_us, target_path, ffmpeg=ffmpeg)
        reference_probe = encode_timestamped_frames(reference_frames, timestamps_us, reference_path, ffmpeg=ffmpeg)
        media_hashes = {
            "input": sha256_file(input_path),
            "target": sha256_file(target_path),
            "reference": sha256_file(reference_path),
        }
        reference_asset = {
            "path": "reference/reference_video.mp4",
            "mime_type": "video/mp4",
            "bytes": reference_path.stat().st_size,
            "sha256": media_hashes["reference"],
            "properties": {
                "width": int(reference_probe["width"]),
                "height": int(reference_probe["height"]),
                "fps": media_metadata(reference_probe, filename="unused", timestamps_us=timestamps_us)["fps"],
                "num_frames": int(reference_probe["nb_read_frames"]),
            },
        }
        optional = {
            "media_roles": media_role_bindings(),
            "source_identity": {
                "doi": DOI,
                "revision": 2,
                "license": LICENSE,
                "archive_filename": source.archive_filename,
                "archive_file_uuid": source.archive_file_uuid,
                "archive_bytes": source.archive_bytes,
                "archive_publisher_md5": source.archive_publisher_md5,
                "members": verified_members,
                "sequence": source.sequence_key,
                "toolkit_activity": source.activity,
                "archive_member_activity": source.archive_activity,
                "archive_member_root": f"{source.session}/{source.archive_activity}",
                "publisher_toolkit": toolkit_identity(),
                "publisher_defect_intervals_us": [
                    list(item) for item in defect_intervals_us(source.session, source.activity)
                ],
            },
            "clock_and_alignment": {
                "clock": "publisher DEPTH global timestamp",
                "rows": [asdict(row) for row in alignment],
                "event_membership": event_membership,
                "max_abs_rgb_join_offset_us": max(abs(row.rgb_join_offset_us) for row in alignment),
            },
            "measured_depth": {
                "facts": depth_facts,
                "all_decoded_dtype_uint16": all(frame.dtype == np.uint16 for frame in depth_frames),
                "raw_frame_sha256_bijection": [depth_raw_sha256(frame) for frame in depth_frames],
            },
            "render_contract": frozen_contract(),
            "prompt_sha256": prompt_digest(),
            "reference_fingerprint": sha256_bytes(canonical_json([reference_asset])),
            "media_sha256": media_hashes,
            "coverage": {
                "strata": sorted(set(coverage_strata)),
                "sequence_census_sha256": census_sha256,
            },
            "builder_commit": builder_commit,
        }
        metadata: dict[str, Any] = {
            "schema_version": "1.0",
            "sample_id": sample_id,
            "task": {"id": task_id, "name": TASK_NAME, "modality": "rv2v"},
            "source": {
                "dataset": DATASET,
                "split": source.split,
                "sample_id": f"{source.sequence_key}/depth-{depth_start_index:09d}",
                "uri": f"generator://eventkitchen/v2/{source.sequence_key}/depth-{depth_start_index:09d}",
            },
            "media": {
                "input": media_metadata(input_probe, filename="input_video.mp4", timestamps_us=timestamps_us),
                "target": media_metadata(target_probe, filename="target_video.mp4", timestamps_us=timestamps_us),
            },
            "reference": {"directory": "reference", "assets": [reference_asset]},
            "pipeline": {
                "name": TASK_NAME,
                "version": PIPELINE_VERSION,
                "commit": builder_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = _metadata_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=sample_id,
            expected_commit=builder_commit,
        )
        with (sample_root / "prompt.txt").open("xb") as handle:
            handle.write(prompt_bytes())
        with metadata_path.open("x", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        return {
            "sample_id": sample_id,
            "resumed_verified_existing": False,
            "metadata_sha256": sha256_file(metadata_path),
            "media_sha256": media_hashes,
        }
    except BaseException:
        # This process created the directory and Metadata is committed last; an
        # incomplete attempt has no identity.  Remove only that exact new root.
        if not metadata_path.exists():
            shutil.rmtree(sample_root)
        raise

"""Pinned Task 171 Raw reuse and deterministic Task 296 window inventory."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import boto3

from . import config
from .velocity import anchor_indices

_SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}


@dataclass(frozen=True)
class Candidate:
    index: int
    structural_index: int
    split: str
    sequence: str
    view: str
    view_index: int
    video_name: str
    video_key: str
    video_uri: str
    video_version_id: str
    video_sha256: str
    video_bytes: int
    annotation_member: str
    annotation_frames: int
    common_frames: int
    partition_count: int
    partition_index: int
    window_start_frame: int
    window_end_frame_exclusive: int

    @property
    def sample_id(self) -> str:
        return config.sample_id(self.index)

    @property
    def window_frames(self) -> int:
        return self.window_end_frame_exclusive - self.window_start_frame

    @property
    def anchors(self) -> tuple[int, ...]:
        return anchor_indices(self.window_frames)

    @property
    def source_sample_id(self) -> str:
        return (
            f"{self.video_name}#frames="
            f"{self.window_start_frame:06d}:{self.window_end_frame_exclusive:06d}"
        )


@dataclass(frozen=True)
class Inventory:
    candidates: tuple[Candidate, ...]
    structural_window_count: int
    admitted_source_frames: int
    structural_manifest_sha256: str
    candidates_by_split: dict[str, int]
    source_exclusion_counts: dict[str, int]
    window_length_counts: dict[int, int]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_local_artifact(path: Path, *, expected_bytes: int, expected_sha256: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != expected_bytes:
        raise ValueError(
            f"artifact byte count mismatch for {path.name}: "
            f"expected {expected_bytes}, got {path.stat().st_size}"
        )
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(
            f"artifact SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {observed}"
        )
    return path


def make_s3_client(profile: str | None = None):
    session = boto3.Session(profile_name=profile, region_name=config.AWS_REGION)
    return session.client("s3", region_name=config.AWS_REGION)


def download_exact_artifact(
    client,
    *,
    key: str,
    version_id: str,
    expected_bytes: int,
    expected_sha256: str,
    destination: Path,
) -> Path:
    destination = Path(destination)
    if destination.exists():
        return verify_local_artifact(
            destination,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}.partial")
    if partial.exists():
        partial.unlink()
    response = client.get_object(
        Bucket=config.S3_BUCKET,
        Key=key,
        VersionId=version_id,
        ChecksumMode="ENABLED",
    )
    expected_checksum = base64.b64encode(bytes.fromhex(expected_sha256)).decode("ascii")
    if (
        response.get("VersionId") != version_id
        or int(response["ContentLength"]) != expected_bytes
        or response.get("ChecksumSHA256") != expected_checksum
    ):
        raise RuntimeError(f"S3 identity mismatch for {key}")
    digest = hashlib.sha256()
    written = 0
    try:
        with partial.open("xb") as handle:
            body = response["Body"]
            for chunk in iter(lambda: body.read(8 << 20), b""):
                handle.write(chunk)
                digest.update(chunk)
                written += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        if written != expected_bytes or digest.hexdigest() != expected_sha256:
            raise RuntimeError(f"downloaded artifact failed local verification: {key}")
        partial.replace(destination)
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise
    return destination


def resolve_pairing_audit(*, client, cache_root: Path, local_path: Path | None) -> Path:
    if local_path is not None:
        return verify_local_artifact(
            local_path,
            expected_bytes=config.PAIRING_AUDIT_BYTES,
            expected_sha256=config.PAIRING_AUDIT_SHA256,
        )
    return download_exact_artifact(
        client,
        key=config.PAIRING_AUDIT_KEY,
        version_id=config.PAIRING_AUDIT_VERSION_ID,
        expected_bytes=config.PAIRING_AUDIT_BYTES,
        expected_sha256=config.PAIRING_AUDIT_SHA256,
        destination=Path(cache_root) / "manifests" / "full_pairing_audit.json",
    )


def resolve_source_video(
    candidate: Candidate,
    *,
    client,
    cache_root: Path,
    local_video_root: Path | None,
) -> Path:
    if local_video_root is not None:
        return verify_local_artifact(
            Path(local_video_root) / candidate.video_name,
            expected_bytes=candidate.video_bytes,
            expected_sha256=candidate.video_sha256,
        )
    return download_exact_artifact(
        client,
        key=candidate.video_key,
        version_id=candidate.video_version_id,
        expected_bytes=candidate.video_bytes,
        expected_sha256=candidate.video_sha256,
        destination=Path(cache_root) / "videos" / candidate.video_name,
    )


def balanced_bounds(frame_count: int) -> list[tuple[int, int]]:
    if frame_count < config.TARGET_FRAMES:
        raise ValueError(f"source has fewer than {config.TARGET_FRAMES} frames")
    partition_count = max(1, (frame_count + config.TARGET_FRAMES // 2) // config.TARGET_FRAMES)
    base, longer_count = divmod(frame_count, partition_count)
    bounds: list[tuple[int, int]] = []
    start = 0
    for length in [base + 1] * longer_count + [base] * (partition_count - longer_count):
        bounds.append((start, start + length))
        start += length
    if start != frame_count:
        raise RuntimeError("balanced partition did not cover the complete source axis")
    return bounds


def _record_sort_key(record: dict[str, Any]) -> tuple[int, str, int]:
    source = record["source"]
    return (
        _SPLIT_ORDER[source["split"]],
        source["sequence"],
        int(record["annotation"]["view_index"]),
    )


def _manifest_row(candidate: Candidate) -> dict[str, Any]:
    return {
        "index": candidate.index,
        "split": candidate.split,
        "sequence": candidate.sequence,
        "view": candidate.view,
        "video_key": candidate.video_key,
        "video_version_id": candidate.video_version_id,
        "video_sha256": candidate.video_sha256,
        "annotation_member": candidate.annotation_member,
        "common_frames": candidate.common_frames,
        "partition_count": candidate.partition_count,
        "partition_index": candidate.partition_index,
        "window_start_frame": candidate.window_start_frame,
        "window_end_frame_exclusive": candidate.window_end_frame_exclusive,
        "anchor_stride": config.ANCHOR_STRIDE,
        "anchor_indices": list(candidate.anchors),
    }


def build_inventory(pairing_audit_path: Path) -> Inventory:
    payload = json.loads(Path(pairing_audit_path).read_text(encoding="utf-8"))
    records = payload.get("records")
    if payload.get("schema") != "task171-aist-full-pairing-audit/1":
        raise ValueError("unexpected Task 171 pairing-audit schema")
    if payload.get("result") != "PASS_TECHNICAL_SOURCE_AUDIT_WITH_EXPLICIT_EXCLUSIONS":
        raise ValueError("Task 171 pairing audit is not a source PASS")
    if not isinstance(records, list) or len(records) != config.EXPECTED_PAIR_COUNT:
        raise ValueError("Task 171 pairing audit record count changed")
    observed_order = [_record_sort_key(record) for record in records]
    if observed_order != sorted(observed_order):
        raise ValueError("Task 171 pairing records are not canonically ordered")

    candidates: list[Candidate] = []
    manifest_digest = hashlib.sha256()
    admitted_pairs = 0
    source_frames = 0
    split_counts: Counter[str] = Counter()
    length_counts: Counter[int] = Counter()
    dispositions: Counter[str] = Counter()
    for record in records:
        disposition = record.get("disposition")
        dispositions[disposition] += 1
        if disposition != "TECHNICALLY_ADMITTED":
            continue
        admitted_pairs += 1
        source = record["source"]
        raw = record["raw"]
        annotation = record["annotation"]
        view_index = int(annotation["view_index"])
        expected_view = f"c{view_index + 1:02d}"
        expected_video = source["sequence"].replace("cAll", expected_view) + ".mp4"
        if source["view"] != expected_view or source["video"] != expected_video:
            raise ValueError("Task 171 sequence/view/video mapping changed")
        if raw["key"] != f"{config.VIDEO_PREFIX}/{expected_video}":
            raise ValueError("source video key is outside the pinned Task 171 Raw prefix")
        common_frames = int(record["frame_axis"]["common_frames"])
        if common_frames > int(annotation["frames"]):
            raise ValueError("common frame axis exceeds the paired annotation axis")
        source_frames += common_frames
        bounds = balanced_bounds(common_frames)
        for partition_index, (start, end) in enumerate(bounds):
            index = len(candidates)
            candidate = Candidate(
                index=index,
                structural_index=index,
                split=source["split"],
                sequence=source["sequence"],
                view=source["view"],
                view_index=view_index,
                video_name=source["video"],
                video_key=raw["key"],
                video_uri=raw["uri"],
                video_version_id=raw["version_id"],
                video_sha256=raw["sha256"],
                video_bytes=int(raw["bytes"]),
                annotation_member=annotation["member"],
                annotation_frames=int(annotation["frames"]),
                common_frames=common_frames,
                partition_count=len(bounds),
                partition_index=partition_index,
                window_start_frame=start,
                window_end_frame_exclusive=end,
            )
            encoded = json.dumps(_manifest_row(candidate), sort_keys=True, separators=(",", ":"))
            manifest_digest.update((encoded + "\n").encode("utf-8"))
            candidates.append(candidate)
            split_counts[candidate.split] += 1
            length_counts[candidate.window_frames] += 1

    digest = manifest_digest.hexdigest()
    expected_dispositions = {
        "EXCLUDED_SOURCE_HTTP_404": 2,
        "EXCLUDED_UNEXPECTED_GEOMETRY": 1,
        "TECHNICALLY_ADMITTED": config.EXPECTED_ADMITTED_PAIR_COUNT,
    }
    if dict(dispositions) != expected_dispositions:
        raise ValueError(f"Task 171 source dispositions changed: {dict(dispositions)}")
    if admitted_pairs != config.EXPECTED_ADMITTED_PAIR_COUNT:
        raise ValueError("admitted Task 171 source-pair count changed")
    if len(candidates) != config.EXPECTED_CANDIDATE_COUNT:
        raise ValueError(f"balanced window count changed: {len(candidates)}")
    if source_frames != config.EXPECTED_SOURCE_FRAMES:
        raise ValueError("admitted Task 171 source-frame count changed")
    if sum(length * count for length, count in length_counts.items()) != source_frames:
        raise ValueError("balanced windows do not cover admitted source frames exactly once")
    if (min(length_counts), max(length_counts)) != config.EXPECTED_WINDOW_LENGTH_RANGE:
        raise ValueError("balanced window length range changed")
    if dict(split_counts) != config.EXPECTED_CANDIDATES_BY_SPLIT:
        raise ValueError(f"candidate split counts changed: {dict(split_counts)}")
    if config.EXPECTED_INVENTORY_SHA256 and digest != config.EXPECTED_INVENTORY_SHA256:
        raise ValueError(
            "structural inventory digest changed: "
            f"expected {config.EXPECTED_INVENTORY_SHA256}, got {digest}"
        )
    return Inventory(
        candidates=tuple(candidates),
        structural_window_count=len(candidates),
        admitted_source_frames=source_frames,
        structural_manifest_sha256=digest,
        candidates_by_split=dict(split_counts),
        source_exclusion_counts={
            key: value for key, value in dispositions.items() if key != "TECHNICALLY_ADMITTED"
        },
        window_length_counts=dict(sorted(length_counts.items())),
    )


def load_selection(path: Path, candidates: tuple[Candidate, ...]) -> list[Candidate]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = payload.get("candidates")
    if payload.get("schema") != "task296-gate-b-selection/3" or not isinstance(entries, list):
        raise ValueError("invalid Task 296 Gate B selection schema")
    if payload.get("workflow") != "engineering-workflow/3.5.0":
        raise ValueError("selection does not bind Workflow 3.5")
    if payload.get("task_id") != config.TASK_ID or payload.get("task_name") != config.TASK_NAME:
        raise ValueError("selection does not bind the canonical Task 296 identity")
    if payload.get("inventory_sha256") != config.EXPECTED_INVENTORY_SHA256:
        raise ValueError("selection does not bind the frozen Task 296 inventory")
    if payload.get("human_evaluator_login") != "human-reviewer":
        raise ValueError("selection does not bind the designated Human Evaluator")
    selected: list[Candidate] = []
    seen: set[int] = set()
    for entry in entries:
        index = entry.get("candidate_index")
        if not isinstance(index, int) or index < 0 or index >= len(candidates) or index in seen:
            raise ValueError("selection candidate_index is invalid or duplicated")
        seen.add(index)
        candidate = candidates[index]
        expected = {
            "sample_id": candidate.sample_id,
            "structural_index": candidate.structural_index,
            "split": candidate.split,
            "sequence": candidate.sequence,
            "view": candidate.view,
            "window_start_frame": candidate.window_start_frame,
            "window_end_frame_exclusive": candidate.window_end_frame_exclusive,
        }
        for key, value in expected.items():
            if entry.get(key) != value:
                raise ValueError(f"selection disagrees with candidate {index}: {key}")
        if not isinstance(entry.get("selection_reason"), str) or not entry["selection_reason"]:
            raise ValueError("selection entry requires selection_reason")
        strata = entry.get("strata")
        cues = entry.get("viewing_cues")
        if not isinstance(strata, list) or not strata or not all(isinstance(x, str) and x for x in strata):
            raise ValueError("selection entry requires non-empty string strata")
        if not isinstance(cues, list) or not 1 <= len(cues) <= 3 or not all(isinstance(x, str) and x for x in cues):
            raise ValueError("selection entry requires one to three viewing cues")
        selected.append(candidate)
    if len(selected) != 7:
        raise ValueError("Task 296 Gate B selection must contain exactly seven candidates")
    return selected


def select_candidates(
    candidates: tuple[Candidate, ...],
    *,
    num_samples: int | None,
    candidate_indices: Iterable[int] | None,
    selection_file: Path | None,
) -> list[Candidate]:
    modes = sum(value is not None for value in (num_samples, candidate_indices, selection_file))
    if modes > 1:
        raise ValueError("use only one of num_samples, candidate_indices, or selection_file")
    if num_samples is not None:
        if num_samples < 1 or num_samples > len(candidates):
            raise ValueError(f"num_samples must be in [1, {len(candidates)}]")
        return list(candidates[:num_samples])
    if candidate_indices is not None:
        indices = list(candidate_indices)
        if len(indices) != len(set(indices)):
            raise ValueError("candidate indices must be unique")
        if any(index < 0 or index >= len(candidates) for index in indices):
            raise ValueError("candidate index is outside the frozen range")
        return [candidates[index] for index in sorted(indices)]
    if selection_file is not None:
        return load_selection(selection_file, candidates)
    return list(candidates)

"""Pinned Raw artifact access and deterministic Task_171 candidate enumeration."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import boto3

from . import config

_SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}


@dataclass(frozen=True)
class Candidate:
    index: int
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
    window_start_frame: int
    window_end_frame_exclusive: int

    @property
    def sample_id(self) -> str:
        return config.sample_id(self.index)

    @property
    def source_sample_id(self) -> str:
        start = self.window_start_frame
        end = self.window_end_frame_exclusive
        return f"{self.video_name}#frames={start:06d}:{end:06d}"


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
    observed_bytes = path.stat().st_size
    if observed_bytes != expected_bytes:
        raise ValueError(
            f"artifact byte count mismatch for {path.name}: "
            f"expected {expected_bytes}, got {observed_bytes}"
        )
    observed_sha256 = sha256_file(path)
    if observed_sha256 != expected_sha256:
        raise ValueError(
            f"artifact SHA-256 mismatch for {path.name}: "
            f"expected {expected_sha256}, got {observed_sha256}"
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
    """Download one exact S3 version into a checksum-verified local cache."""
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
    if response.get("VersionId") != version_id:
        raise RuntimeError(f"S3 returned the wrong VersionId for {key}")
    if int(response["ContentLength"]) != expected_bytes:
        raise RuntimeError(f"S3 returned the wrong byte count for {key}")
    expected_checksum_b64 = base64.b64encode(bytes.fromhex(expected_sha256)).decode("ascii")
    if response.get("ChecksumSHA256") != expected_checksum_b64:
        raise RuntimeError(f"S3 returned the wrong service checksum for {key}")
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


def resolve_pairing_audit(
    *,
    client,
    cache_root: Path,
    local_path: Path | None,
) -> Path:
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


def resolve_keypoints_archive(
    *,
    client,
    cache_root: Path,
    local_path: Path | None,
) -> Path:
    if local_path is not None:
        return verify_local_artifact(
            local_path,
            expected_bytes=config.KEYPOINTS_BYTES,
            expected_sha256=config.KEYPOINTS_SHA256,
        )
    return download_exact_artifact(
        client,
        key=config.KEYPOINTS_KEY,
        version_id=config.KEYPOINTS_VERSION_ID,
        expected_bytes=config.KEYPOINTS_BYTES,
        expected_sha256=config.KEYPOINTS_SHA256,
        destination=Path(cache_root) / "annotations" / "keypoints2d.zip",
    )


def resolve_source_video(
    candidate: Candidate,
    *,
    client,
    cache_root: Path,
    local_video_root: Path | None,
) -> Path:
    if local_video_root is not None:
        path = Path(local_video_root) / candidate.video_name
        return verify_local_artifact(
            path,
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


def _record_sort_key(record: dict[str, Any]) -> tuple[int, str, int]:
    source = record["source"]
    return (
        _SPLIT_ORDER[source["split"]],
        source["sequence"],
        int(record["annotation"]["view_index"]),
    )


def enumerate_candidates(pairing_audit_path: Path) -> list[Candidate]:
    """Expand the pinned full pairing audit into the canonical 77,495 windows."""
    payload = json.loads(Path(pairing_audit_path).read_text(encoding="utf-8"))
    records = payload.get("records")
    summary = payload.get("summary", {})
    if payload.get("schema") != "task171-aist-full-pairing-audit/1":
        raise ValueError("unexpected Task_171 full-pairing audit schema")
    if payload.get("result") != "PASS_TECHNICAL_SOURCE_AUDIT_WITH_EXPLICIT_EXCLUSIONS":
        raise ValueError("the Task_171 full-pairing audit is not a source PASS")
    if not isinstance(records, list) or len(records) != config.EXPECTED_PAIR_COUNT:
        raise ValueError("the Task_171 pairing audit does not contain 12,672 pair records")
    observed_order = [_record_sort_key(record) for record in records]
    if observed_order != sorted(observed_order):
        raise ValueError("pairing records are not in the frozen split/sequence/view order")

    candidates: list[Candidate] = []
    admitted_pairs = 0
    dispositions: dict[str, int] = {}
    for record in records:
        disposition = record.get("disposition")
        dispositions[disposition] = dispositions.get(disposition, 0) + 1
        if disposition != "TECHNICALLY_ADMITTED":
            continue
        admitted_pairs += 1
        source = record["source"]
        annotation = record["annotation"]
        raw = record["raw"]
        axis = record["frame_axis"]
        view_index = int(annotation["view_index"])
        expected_view = f"c{view_index + 1:02d}"
        if source["view"] != expected_view:
            raise ValueError("pairing audit view and view_index disagree")
        expected_video_name = source["sequence"].replace("cAll", expected_view) + ".mp4"
        if source["video"] != expected_video_name:
            raise ValueError("pairing audit sequence/view/video mapping disagrees")
        if raw["key"] != f"{config.VIDEO_PREFIX}/{expected_video_name}":
            raise ValueError("pairing audit Raw video key is outside the frozen prefix")
        window_count = int(axis["full_120_windows_technically_admitted"])
        common_frames = int(axis["common_frames"])
        if window_count < 1 or window_count * config.WINDOW_FRAMES > common_frames:
            raise ValueError("pairing audit contains an invalid complete-window count")
        for window_index in range(window_count):
            start = window_index * config.WINDOW_FRAMES
            candidates.append(
                Candidate(
                    index=len(candidates),
                    split=source["split"],
                    sequence=source["sequence"],
                    view=source["view"],
                    view_index=view_index,
                    video_name=expected_video_name,
                    video_key=raw["key"],
                    video_uri=raw["uri"],
                    video_version_id=raw["version_id"],
                    video_sha256=raw["sha256"],
                    video_bytes=int(raw["bytes"]),
                    annotation_member=annotation["member"],
                    annotation_frames=int(axis["annotation_frames"]),
                    common_frames=common_frames,
                    window_start_frame=start,
                    window_end_frame_exclusive=start + config.WINDOW_FRAMES,
                )
            )

    if admitted_pairs != config.EXPECTED_ADMITTED_PAIR_COUNT:
        raise ValueError("pairing audit admitted-pair count changed")
    if len(candidates) != config.EXPECTED_CANDIDATE_COUNT:
        raise ValueError("pairing audit candidate count changed")
    if int(summary.get("technical_full_120_window_capacity", -1)) != len(candidates):
        raise ValueError("pairing audit summary disagrees with expanded candidates")
    if dispositions != {
        "EXCLUDED_SOURCE_HTTP_404": 2,
        "EXCLUDED_UNEXPECTED_GEOMETRY": 1,
        "TECHNICALLY_ADMITTED": config.EXPECTED_ADMITTED_PAIR_COUNT,
    }:
        raise ValueError("pairing-audit exclusion disposition changed")
    return candidates


def load_selection(path: Path, candidates: list[Candidate]) -> list[Candidate]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = payload.get("candidates")
    if payload.get("schema") != "task171-gate-b-selection/1" or not isinstance(entries, list):
        raise ValueError("invalid Task_171 Gate B selection schema")
    selected: list[Candidate] = []
    seen: set[int] = set()
    for entry in entries:
        index = entry.get("candidate_index")
        if not isinstance(index, int) or index < 0 or index >= len(candidates):
            raise ValueError("selection candidate_index is invalid")
        if index in seen:
            raise ValueError("selection candidate_index values must be unique")
        seen.add(index)
        candidate = candidates[index]
        expected = {
            "sample_id": candidate.sample_id,
            "split": candidate.split,
            "sequence": candidate.sequence,
            "view": candidate.view,
            "window_start_frame": candidate.window_start_frame,
            "window_end_frame_exclusive": candidate.window_end_frame_exclusive,
        }
        for key, value in expected.items():
            if entry.get(key) != value:
                raise ValueError(f"selection entry disagrees with candidate {index}: {key}")
        if not isinstance(entry.get("selection_reason"), str) or not entry["selection_reason"]:
            raise ValueError("selection entry must include a selection_reason")
        strata = entry.get("strata")
        cues = entry.get("viewing_cues")
        if not isinstance(strata, list) or not strata or not all(isinstance(x, str) for x in strata):
            raise ValueError("selection entry must contain non-empty string strata")
        if (
            not isinstance(cues, list)
            or not 1 <= len(cues) <= 3
            or not all(isinstance(x, str) and x for x in cues)
        ):
            raise ValueError("selection entry must contain one to three viewing cues")
        selected.append(candidate)
    if not selected:
        raise ValueError("Task_171 Gate B selection is empty")
    return selected


def select_candidates(
    candidates: list[Candidate],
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
        return candidates[:num_samples]
    if candidate_indices is not None:
        indices = list(candidate_indices)
        if len(indices) != len(set(indices)):
            raise ValueError("candidate indices must be unique")
        if any(index < 0 or index >= len(candidates) for index in indices):
            raise ValueError("candidate index is outside the frozen candidate range")
        return [candidates[index] for index in sorted(indices)]
    if selection_file is not None:
        return load_selection(selection_file, candidates)
    return candidates

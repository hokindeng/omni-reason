"""Exact Task_171 Raw reuse and deterministic Task_507 candidate enumeration."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3

from . import config

_SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}

# Eight distinct AIST++ views and difficult motions inherited from Task_171's audited Gate B set.
GATE_B_INDICES = (12_328, 16_908, 48_183, 49_467, 50_179, 55_269, 55_435, 64_155)


def full_candidate_indices() -> tuple[int, ...]:
    """Return the frozen 10k Full subset, retaining the immutable prefix already written."""
    prefix_count = config.FULL_EXISTING_PREFIX_COUNT
    remaining_count = config.FULL_SAMPLE_COUNT - prefix_count
    population_start = prefix_count
    population_size = config.EXPECTED_CANDIDATE_COUNT - population_start
    if (
        not 0
        <= prefix_count
        <= config.FULL_SAMPLE_COUNT
        <= config.EXPECTED_CANDIDATE_COUNT
    ):
        raise ValueError("invalid frozen Full sample counts")
    spread = tuple(
        population_start + ((2 * offset + 1) * population_size) // (2 * remaining_count)
        for offset in range(remaining_count)
    )
    chosen = tuple(range(prefix_count)) + spread
    if len(chosen) != config.FULL_SAMPLE_COUNT or len(set(chosen)) != len(chosen):
        raise RuntimeError("frozen Full selection is not unique and complete")
    return chosen


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    sequence: str
    view: str
    video_name: str
    video_key: str
    video_uri: str
    video_version_id: str
    video_sha256: str
    video_bytes: int
    window_start_frame: int
    window_end_frame_exclusive: int

    @property
    def sample_id(self) -> str:
        return config.sample_id(self.index)

    @property
    def source_sample_id(self) -> str:
        return (
            f"{self.video_name}#frames="
            f"{self.window_start_frame:06d}:{self.window_end_frame_exclusive:06d}"
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_s3_client():
    return boto3.client("s3", region_name=config.AWS_REGION)


def download_exact(
    client,
    *,
    key: str,
    version_id: str,
    expected_bytes: int,
    expected_sha256: str,
    destination: Path,
) -> Path:
    destination = Path(destination)
    if destination.is_file():
        if (
            destination.stat().st_size != expected_bytes
            or sha256_file(destination) != expected_sha256
        ):
            raise ValueError(f"cached object identity mismatch: {destination}")
        return destination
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
        raise RuntimeError(f"S3 VersionId drift for {key}")
    if int(response["ContentLength"]) != expected_bytes:
        raise RuntimeError(f"S3 byte-count drift for {key}")
    expected_b64 = base64.b64encode(bytes.fromhex(expected_sha256)).decode("ascii")
    if response.get("ChecksumSHA256") != expected_b64:
        raise RuntimeError(f"S3 service checksum drift for {key}")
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
            raise RuntimeError(f"downloaded object identity mismatch: {key}")
        partial.replace(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return destination


def resolve_pairing_audit(client, cache_root: Path) -> Path:
    return download_exact(
        client,
        key=config.PAIRING_AUDIT_KEY,
        version_id=config.PAIRING_AUDIT_VERSION_ID,
        expected_bytes=config.PAIRING_AUDIT_BYTES,
        expected_sha256=config.PAIRING_AUDIT_SHA256,
        destination=Path(cache_root) / "manifests" / "task171_full_pairing_audit.json",
    )


def resolve_source_video(client, candidate: Candidate, cache_root: Path) -> Path:
    return download_exact(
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
    payload = json.loads(Path(pairing_audit_path).read_text(encoding="utf-8"))
    records = payload.get("records")
    if payload.get("schema") != "task171-aist-full-pairing-audit/1":
        raise ValueError("unexpected Task_171 pairing-audit schema")
    if not isinstance(records, list) or len(records) != config.EXPECTED_PAIR_COUNT:
        raise ValueError("Task_171 pairing-audit record count drift")
    if [_record_sort_key(r) for r in records] != sorted(
        _record_sort_key(r) for r in records
    ):
        raise ValueError("Task_171 pairing-audit order drift")

    candidates: list[Candidate] = []
    admitted_pairs = 0
    for record in records:
        if record.get("disposition") != "TECHNICALLY_ADMITTED":
            continue
        admitted_pairs += 1
        source, annotation, raw, axis = (
            record["source"],
            record["annotation"],
            record["raw"],
            record["frame_axis"],
        )
        view_index = int(annotation["view_index"])
        view = f"c{view_index + 1:02d}"
        video_name = source["sequence"].replace("cAll", view) + ".mp4"
        if source["view"] != view or source["video"] != video_name:
            raise ValueError("Task_171 sequence/view/video identity drift")
        if raw["key"] != f"{config.VIDEO_PREFIX}/{video_name}":
            raise ValueError("Task_171 Raw key escaped the frozen source prefix")
        for window_index in range(int(axis["full_120_windows_technically_admitted"])):
            start = window_index * config.SOURCE_WINDOW_FRAMES
            candidates.append(
                Candidate(
                    index=len(candidates),
                    split=source["split"],
                    sequence=source["sequence"],
                    view=view,
                    video_name=video_name,
                    video_key=raw["key"],
                    video_uri=raw["uri"],
                    video_version_id=raw["version_id"],
                    video_sha256=raw["sha256"],
                    video_bytes=int(raw["bytes"]),
                    window_start_frame=start,
                    window_end_frame_exclusive=start + config.SOURCE_WINDOW_FRAMES,
                )
            )
    if admitted_pairs != config.EXPECTED_ADMITTED_PAIR_COUNT:
        raise ValueError("Task_171 admitted-pair count drift")
    if len(candidates) != config.EXPECTED_CANDIDATE_COUNT:
        raise ValueError("Task_171 complete-window capacity drift")
    return candidates


def select_candidates(
    candidates: list[Candidate],
    *,
    gate_b: bool = False,
    full: bool = False,
    indices: Iterable[int] | None = None,
) -> list[Candidate]:
    if sum((gate_b, full, indices is not None)) != 1:
        raise ValueError("select exactly one of gate_b, full, or explicit indices")
    chosen = (
        GATE_B_INDICES
        if gate_b
        else full_candidate_indices()
        if full
        else tuple(indices or ())
    )
    if len(set(chosen)) != len(chosen):
        raise ValueError("candidate indices must be unique")
    if any(index < 0 or index >= len(candidates) for index in chosen):
        raise ValueError("candidate index outside frozen capacity")
    return [candidates[index] for index in chosen]

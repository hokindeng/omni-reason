"""FineGym v1.1 parsing, deterministic candidate identity, and Raw staging."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

from .config import (
    DATASET_NAME,
    EXPECTED_CANDIDATES,
    EXPECTED_ELEMENT_LABELS,
    EXPECTED_ELIGIBLE_SUBACTIONS,
    EXPECTED_SOURCE_VIDEOS,
    EXPECTED_TRAIN_ROWS,
    MIRROR_DATASET,
    MIRROR_REVISION,
    PROMPT_TEMPLATE,
    RAW_BUCKET,
    RAW_MANIFEST_DIGEST,
    RAW_MANIFEST_KEY,
    RAW_MANIFEST_VERSION_ID,
    TASK_ID,
    TASK_NAME,
)


CLIP_ID = re.compile(
    r"^(?P<video>.+)_(?P<event>E_[0-9]+_[0-9]+)_(?P<segment>A_[0-9]+_[0-9]+)$"
)
CATEGORY = re.compile(
    r"^Clabel:\s*(?P<label>[0-9]+);\s*set:\s*(?P<set>[0-9]+);"
    r"\s*Glabel:\s*(?P<global>[0-9]+);\s*(?P<name>.+)$"
)
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_categories(payload: bytes) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for line_number, line in enumerate(payload.decode("utf-8").splitlines(), 1):
        match = CATEGORY.fullmatch(line)
        if match is None:
            raise ValueError(f"invalid Gym288 category line {line_number}")
        label = int(match.group("label"))
        if label in result:
            raise ValueError(f"duplicate Gym288 category label {label}")
        result[label] = {
            "class_label": label,
            "set_id": int(match.group("set")),
            "global_label": int(match.group("global")),
            "element_name": match.group("name").strip(),
        }
    if set(result) != set(range(288)):
        raise ValueError("Gym288 category table must contain labels 0..287")
    return result


def _phase_ranges(value: Any, *, clip_id: str) -> list[list[float]]:
    if not isinstance(value, list) or len(value) not in (2, 3):
        raise ValueError(f"{clip_id}: phase annotations must have two or three stages")
    result: list[list[float]] = []
    for index, pair in enumerate(value):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or isinstance(pair[0], bool)
            or isinstance(pair[1], bool)
            or not isinstance(pair[0], (int, float))
            or not isinstance(pair[1], (int, float))
        ):
            raise ValueError(f"{clip_id}: invalid phase range {index}")
        start, end = float(pair[0]), float(pair[1])
        if start < 0 or end <= start:
            raise ValueError(f"{clip_id}: non-positive phase range {index}")
        if result and abs(result[-1][1] - start) > 1e-6:
            raise ValueError(f"{clip_id}: non-contiguous phase boundary {index}")
        result.append([start, end])
    return result


def derive_eligible_subactions(
    annotation_payload: bytes,
    train_payload: bytes,
    categories_payload: bytes,
    *,
    enforce_frozen_counts: bool = True,
) -> list[dict[str, Any]]:
    annotations = json.loads(annotation_payload)
    categories = parse_categories(categories_payload)
    rows = train_payload.decode("utf-8").splitlines()
    if enforce_frozen_counts and len(rows) != EXPECTED_TRAIN_ROWS:
        raise ValueError("Gym288 training-row count drift")
    eligible: list[dict[str, Any]] = []
    seen: set[str] = set()
    for train_line_index, line in enumerate(rows):
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            raise ValueError(f"invalid Gym288 train row {train_line_index}")
        clip_id, label_text = parts
        match = CLIP_ID.fullmatch(clip_id)
        if match is None:
            raise ValueError(f"invalid FineGym clip ID: {clip_id}")
        try:
            label = int(label_text)
            event = annotations[match.group("video")][match.group("event")]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"unresolved FineGym train row: {clip_id}") from error
        segments = event.get("segments")
        if not isinstance(segments, dict):
            continue
        segment = segments.get(match.group("segment"))
        if not isinstance(segment, dict) or int(segment.get("stages", 0)) < 2:
            continue
        phases = _phase_ranges(segment.get("timestamps"), clip_id=clip_id)
        if len(phases) != int(segment["stages"]):
            raise ValueError(f"{clip_id}: stages and timestamps disagree")
        if int(event.get("event", -1)) != 1:
            raise ValueError(f"{clip_id}: multi-stage element is not vault")
        category = categories.get(label)
        if category is None or category["set_id"] != 1:
            raise ValueError(f"{clip_id}: multi-stage label is not a vault category")
        if clip_id in seen:
            raise ValueError(f"duplicate eligible clip ID: {clip_id}")
        seen.add(clip_id)
        eligible.append(
            {
                "train_line_index": train_line_index,
                "clip_id": clip_id,
                "source_video_id": match.group("video"),
                "event_id": match.group("event"),
                "segment_id": match.group("segment"),
                "event_code": 1,
                "class_label": label,
                "global_label": category["global_label"],
                "element_name": category["element_name"],
                "stage_count": len(phases),
                "phase_ranges_seconds": phases,
            }
        )
    if enforce_frozen_counts:
        if len(eligible) != EXPECTED_ELIGIBLE_SUBACTIONS:
            raise ValueError("eligible multi-stage sub-action count drift")
        if sum(item["stage_count"] - 1 for item in eligible) != EXPECTED_CANDIDATES:
            raise ValueError("expanded phase-boundary candidate count drift")
        if len({item["class_label"] for item in eligible}) != EXPECTED_ELEMENT_LABELS:
            raise ValueError("eligible element-label coverage drift")
        if len({item["source_video_id"] for item in eligible}) != EXPECTED_SOURCE_VIDEOS:
            raise ValueError("eligible source-video coverage drift")
    return eligible


def validate_manifest(payload: dict[str, Any], *, expected_digest: str) -> None:
    if payload.get("schema_version") != "task498-raw-source-manifest/1":
        raise ValueError("unexpected Task_498 Raw manifest schema")
    digest = payload.get("manifest_digest_sha256")
    if digest != expected_digest or not isinstance(digest, str) or not HEX64.fullmatch(digest):
        raise ValueError("Task_498 Raw manifest digest drift")
    unsigned = dict(payload)
    unsigned.pop("manifest_digest_sha256", None)
    if sha256_bytes(canonical_bytes(unsigned)) != digest:
        raise ValueError("Task_498 Raw manifest logical digest mismatch")
    source = payload.get("source")
    if not isinstance(source, dict) or source.get("mirror_revision") != MIRROR_REVISION:
        raise ValueError("Task_498 Raw source revision drift")
    counts = payload.get("counts")
    expected_counts = {
        "annotation_objects": 5,
        "eligible_subactions": EXPECTED_ELIGIBLE_SUBACTIONS,
        "phase_boundary_candidates": EXPECTED_CANDIDATES,
        "element_labels": EXPECTED_ELEMENT_LABELS,
        "source_videos": EXPECTED_SOURCE_VIDEOS,
    }
    if not isinstance(counts, dict) or any(counts.get(k) != v for k, v in expected_counts.items()):
        raise ValueError("Task_498 Raw manifest census drift")
    clips = payload.get("clips")
    eligible = payload.get("eligible_subactions")
    if not isinstance(clips, list) or len(clips) != EXPECTED_ELIGIBLE_SUBACTIONS:
        raise ValueError("Task_498 Raw manifest clip list drift")
    if not isinstance(eligible, list) or len(eligible) != EXPECTED_ELIGIBLE_SUBACTIONS:
        raise ValueError("Task_498 Raw manifest eligible list drift")
    for record in payload.get("annotations", []) + clips:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("key"), str)
            or not record["key"].startswith("raw/taxonomy/Task_498_")
            or not isinstance(record.get("version_id"), str)
            or not record["version_id"]
            or not isinstance(record.get("bytes"), int)
            or record["bytes"] <= 0
            or not isinstance(record.get("sha256"), str)
            or not HEX64.fullmatch(record["sha256"])
        ):
            raise ValueError("Task_498 Raw object identity is invalid")


def load_raw_manifest(s3: Any) -> dict[str, Any]:
    if not HEX64.fullmatch(RAW_MANIFEST_DIGEST):
        raise ValueError("Task_498 Raw manifest digest has not been pinned")
    if RAW_MANIFEST_VERSION_ID.startswith("__PENDING"):
        raise ValueError("Task_498 Raw manifest VersionId has not been pinned")
    response = s3.get_object(
        Bucket=RAW_BUCKET,
        Key=RAW_MANIFEST_KEY,
        VersionId=RAW_MANIFEST_VERSION_ID,
    )
    payload = json.loads(response["Body"].read())
    validate_manifest(payload, expected_digest=RAW_MANIFEST_DIGEST)
    return payload


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    clip_id: str
    source_video_id: str
    event_id: str
    segment_id: str
    train_line_index: int
    class_label: int
    global_label: int
    element_name: str
    stage_count: int
    phase_ranges_seconds: tuple[tuple[float, float], ...]
    boundary_after_stage: int
    clip_record: dict[str, Any]

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"

    @property
    def prompt(self) -> str:
        return PROMPT_TEMPLATE.format(element_name=self.element_name)

    @property
    def boundary_seconds(self) -> float:
        return float(
            Decimal(str(self.boundary_event_seconds))
            - Decimal(str(self.phase_ranges_seconds[0][0]))
        )

    @property
    def boundary_event_seconds(self) -> float:
        return self.phase_ranges_seconds[self.boundary_after_stage - 1][1]

    @property
    def local_phase_ranges_seconds(self) -> tuple[tuple[float, float], ...]:
        start = Decimal(str(self.phase_ranges_seconds[0][0]))
        return tuple(
            (
                float(Decimal(str(left)) - start),
                float(Decimal(str(right)) - start),
            )
            for left, right in self.phase_ranges_seconds
        )

    @property
    def source_uri(self) -> str:
        version = quote(self.clip_record["version_id"], safe="")
        return f"s3://{RAW_BUCKET}/{self.clip_record['key']}?versionId={version}"

    @property
    def source_sample_id(self) -> str:
        return self.clip_id


def candidates_from_manifest(payload: dict[str, Any]) -> list[Candidate]:
    validate_manifest(payload, expected_digest=payload.get("manifest_digest_sha256", ""))
    clips = {item["clip_id"]: item for item in payload["clips"]}
    result: list[Candidate] = []
    for item in payload["eligible_subactions"]:
        phases = tuple((float(pair[0]), float(pair[1])) for pair in item["phase_ranges_seconds"])
        if item["clip_id"] not in clips:
            raise ValueError(f"eligible clip missing Raw identity: {item['clip_id']}")
        for boundary_after_stage in range(1, int(item["stage_count"])):
            result.append(
                Candidate(
                    ordinal=len(result),
                    clip_id=item["clip_id"],
                    source_video_id=item["source_video_id"],
                    event_id=item["event_id"],
                    segment_id=item["segment_id"],
                    train_line_index=int(item["train_line_index"]),
                    class_label=int(item["class_label"]),
                    global_label=int(item["global_label"]),
                    element_name=item["element_name"],
                    stage_count=int(item["stage_count"]),
                    phase_ranges_seconds=phases,
                    boundary_after_stage=boundary_after_stage,
                    clip_record=clips[item["clip_id"]],
                )
            )
    if len(result) != EXPECTED_CANDIDATES:
        raise ValueError("Task_498 candidate expansion drift")
    return result


def select_candidates(
    candidates: list[Candidate],
    *,
    num_samples: int | None = None,
    selectors: Iterable[int] | None = None,
) -> list[Candidate]:
    if num_samples is not None and selectors is not None:
        raise ValueError("num_samples and selectors are mutually exclusive")
    if num_samples is not None:
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
            raise ValueError("num_samples must be a positive integer")
        if num_samples > len(candidates):
            raise ValueError("num_samples exceeds the frozen candidate population")
        return candidates[:num_samples]
    if selectors is None:
        return candidates
    requested = list(selectors)
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("selectors must be unique and non-empty")
    by_ordinal = {item.ordinal: item for item in candidates}
    if any(value not in by_ordinal for value in requested):
        raise ValueError("selectors contain an unknown candidate ordinal")
    return [by_ordinal[value] for value in requested]


def boundary_frame(boundary_seconds: float, fps: float) -> int:
    if boundary_seconds <= 0 or fps <= 0:
        raise ValueError("boundary seconds and fps must be positive")
    value = Decimal(str(boundary_seconds)) * Decimal(str(fps))
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _download_exact_version(record: dict[str, Any], destination: Path, s3: Any) -> None:
    response = s3.get_object(
        Bucket=RAW_BUCKET,
        Key=record["key"],
        VersionId=record["version_id"],
    )
    digest = hashlib.sha256()
    total = 0
    with destination.open("xb") as handle, response["Body"] as body:
        for block in iter(lambda: body.read(8 * 1024 * 1024), b""):
            handle.write(block)
            digest.update(block)
            total += len(block)
    if total != record["bytes"] or digest.hexdigest() != record["sha256"]:
        raise ValueError(f"exact-version Raw readback mismatch: {record['key']}")


def stage_clip(candidate: Candidate, cache_root: Path, s3: Any) -> Path:
    cache_root.mkdir(parents=True, exist_ok=True)
    record = candidate.clip_record
    destination = cache_root / f"{record['sha256']}.mp4"
    if destination.exists():
        if not destination.is_file() or destination.stat().st_size != record["bytes"]:
            raise ValueError("staged source size drift")
        if sha256_file(destination) != record["sha256"]:
            raise ValueError("staged source SHA-256 drift")
        return destination
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{record['sha256'][:12]}-", suffix=".partial", dir=cache_root
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    temporary.unlink()
    try:
        _download_exact_version(record, temporary, s3)
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.stat().st_size != record["bytes"] or sha256_file(destination) != record["sha256"]:
                raise ValueError("concurrent staged source differs") from None
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def source_summary(payload: dict[str, Any]) -> dict[str, Any]:
    candidates = candidates_from_manifest(payload)
    return {
        "dataset": DATASET_NAME,
        "mirror_dataset": MIRROR_DATASET,
        "mirror_revision": MIRROR_REVISION,
        "eligible_subactions": len(payload["eligible_subactions"]),
        "phase_boundary_candidates": len(candidates),
        "source_videos": len({item.source_video_id for item in candidates}),
        "element_labels": len({item.class_label for item in candidates}),
    }

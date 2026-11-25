"""Revision-bound source inventory and deterministic sample catalog."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .config import DEFAULT_CONFIG, PipelineConfig


INVENTORY_SCHEMA = "task372-tartanground-inventory/1"
MOTION_ORDER = {"omni": 0, "diff": 1, "anymal": 2}
TRAJECTORY_RE = re.compile(r"^P(\d{4})$")


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def balanced_segment_ranges(
    frame_count: int,
    *,
    minimum: int = DEFAULT_CONFIG.minimum_segment_frames,
    maximum: int = DEFAULT_CONFIG.maximum_segment_frames,
) -> tuple[tuple[int, int], ...]:
    """Cover a trajectory exactly once with balanced 5--10 second clips."""
    if frame_count < minimum:
        return ()
    segment_count = math.ceil(frame_count / maximum)
    base, remainder = divmod(frame_count, segment_count)
    if base < minimum or base > maximum or base + bool(remainder) > maximum:
        raise ValueError(
            f"cannot balance {frame_count} frames into [{minimum}, {maximum}]"
        )
    result: list[tuple[int, int]] = []
    start = 0
    for index in range(segment_count):
        length = base + (1 if index < remainder else 0)
        result.append((start, start + length))
        start += length
    if start != frame_count:
        raise AssertionError("balanced segment coverage drift")
    return tuple(result)


def source_sort_key(row: dict[str, Any]) -> tuple[str, int, int, str]:
    motion = str(row["motion"])
    trajectory = str(row["trajectory"])
    match = TRAJECTORY_RE.fullmatch(trajectory)
    if motion not in MOTION_ORDER or match is None:
        raise ValueError(f"invalid TartanGround source identity: {motion}/{trajectory}")
    return (
        str(row["environment"]),
        MOTION_ORDER[motion],
        int(match.group(1)),
        trajectory,
    )


def _require_archive(archive: Any, *, modality: str, require_raw: bool) -> None:
    if not isinstance(archive, dict):
        raise ValueError(f"{modality} archive record is missing")
    for name in ("path", "bytes", "sha256", "git_blob_oid"):
        if not archive.get(name):
            raise ValueError(f"{modality} archive lacks {name}")
    path = str(archive["path"])
    if not path.endswith(f"/{modality}_lcam_front.zip"):
        raise ValueError(f"wrong {modality} archive path")
    if not isinstance(archive["bytes"], int) or archive["bytes"] <= 0:
        raise ValueError(f"invalid {modality} archive byte count")
    if not re.fullmatch(r"[0-9a-f]{64}", str(archive["sha256"])):
        raise ValueError(f"invalid {modality} LFS SHA-256")
    if require_raw:
        raw = archive.get("raw_s3")
        if not isinstance(raw, dict):
            raise ValueError(f"formal inventory lacks {modality} Raw identity")
        if not all(raw.get(name) for name in ("uri", "version_id", "etag", "sha256")):
            raise ValueError(f"formal inventory has incomplete {modality} Raw identity")
        if raw["sha256"] != archive["sha256"]:
            raise ValueError(f"{modality} Raw SHA-256 differs from frozen upstream")


def build_inventory(
    rows: Sequence[dict[str, Any]],
    *,
    complete_population: bool,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    ordered = sorted((dict(row) for row in rows), key=source_sort_key)
    seen: set[str] = set()
    candidate_index = 0
    for row in ordered:
        source_id = f"{row['environment']}/Data_{row['motion']}/{row['trajectory']}"
        if row.get("source_id") != source_id or source_id in seen:
            raise ValueError(f"duplicate or inconsistent source identity: {source_id}")
        seen.add(source_id)
        _require_archive(row.get("archives", {}).get("image"), modality="image", require_raw=False)
        _require_archive(row.get("archives", {}).get("depth"), modality="depth", require_raw=False)
        frame_count = row.get("paired_frame_count")
        first_frame_id = row.get("first_frame_id")
        last_frame_id = row.get("last_frame_id")
        if (
            not isinstance(frame_count, int)
            or not isinstance(first_frame_id, int)
            or not isinstance(last_frame_id, int)
            or frame_count <= 0
            or first_frame_id < 0
            or last_frame_id - first_frame_id + 1 != frame_count
        ):
            raise ValueError(f"source {source_id} paired frame count drift")
        segments = balanced_segment_ranges(
            frame_count,
            minimum=config.minimum_segment_frames,
            maximum=config.maximum_segment_frames,
        )
        row["candidate_start_index"] = candidate_index
        row["segment_count"] = len(segments)
        row["excluded"] = len(segments) == 0
        row["exclusion_reason"] = "fewer-than-50-paired-frames" if not segments else ""
        candidate_index += len(segments)
    inventory: dict[str, Any] = {
        "schema": INVENTORY_SCHEMA,
        "complete_population": complete_population,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": config.modality,
        },
        "upstream": {
            "repository": config.upstream_repository,
            "revision": config.upstream_revision,
            "toolkit_repository": config.toolkit_repository,
            "toolkit_revision": config.toolkit_revision,
        },
        "config_sha256": config.digest(),
        "environment_count": len({row["environment"] for row in ordered}),
        "trajectory_count": len(ordered),
        "archive_count": len(ordered) * 2,
        "source_bytes": sum(
            int(row["archives"][kind]["bytes"])
            for row in ordered
            for kind in ("image", "depth")
        ),
        "paired_frame_count": sum(int(row["paired_frame_count"]) for row in ordered),
        "included_trajectory_count": sum(not row["excluded"] for row in ordered),
        "excluded_trajectory_count": sum(row["excluded"] for row in ordered),
        "candidate_count": candidate_index,
        "sources": ordered,
        "inventory_digest": "",
    }
    inventory["inventory_digest"] = canonical_sha256(
        {key: value for key, value in inventory.items() if key != "inventory_digest"}
    )
    return inventory


def validate_inventory(
    inventory: dict[str, Any],
    *,
    require_complete: bool,
    require_raw_identity: bool,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    config.validate()
    if inventory.get("schema") != INVENTORY_SCHEMA:
        raise ValueError("unsupported Task 372 inventory schema")
    observed = inventory.get("inventory_digest")
    expected = canonical_sha256(
        {key: value for key, value in inventory.items() if key != "inventory_digest"}
    )
    if observed != expected:
        raise ValueError("Task 372 inventory digest mismatch")
    if inventory.get("config_sha256") != config.digest():
        raise ValueError("Task 372 inventory/config mismatch")
    rebuilt = build_inventory(
        inventory.get("sources", []),
        complete_population=bool(inventory.get("complete_population")),
        config=config,
    )
    for name in (
        "complete_population",
        "environment_count",
        "trajectory_count",
        "archive_count",
        "source_bytes",
        "paired_frame_count",
        "included_trajectory_count",
        "excluded_trajectory_count",
        "candidate_count",
    ):
        if inventory.get(name) != rebuilt[name]:
            raise ValueError(f"Task 372 inventory field drift: {name}")
    if require_complete:
        expected_tuple = (
            config.expected_environment_count,
            config.expected_trajectory_count,
            config.expected_archive_count,
            config.expected_source_bytes,
        )
        observed_tuple = (
            inventory["environment_count"],
            inventory["trajectory_count"],
            inventory["archive_count"],
            inventory["source_bytes"],
        )
        if not inventory.get("complete_population") or observed_tuple != expected_tuple:
            raise ValueError("formal generation requires the complete frozen population")
    if require_raw_identity:
        for row in inventory["sources"]:
            for modality in ("image", "depth"):
                _require_archive(
                    row["archives"][modality],
                    modality=modality,
                    require_raw=True,
                )


def load_inventory(
    path: str | Path,
    *,
    require_complete: bool = False,
    require_raw_identity: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    inventory = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_inventory(
        inventory,
        require_complete=require_complete,
        require_raw_identity=require_raw_identity,
        config=config,
    )
    return inventory


@dataclass(frozen=True)
class Candidate:
    candidate_index: int
    segment_index: int
    frame_start: int
    frame_end_exclusive: int
    source_row: dict[str, Any]

    @property
    def sample_id(self) -> str:
        return (
            "Task_372_tartanground_front_rgb_to_fixed_scale_depth_colormap_"
            f"{self.candidate_index:09d}"
        )

    @property
    def num_frames(self) -> int:
        return self.frame_end_exclusive - self.frame_start

    @property
    def frame_ids(self) -> tuple[int, ...]:
        source_start = int(self.source_row["first_frame_id"])
        return tuple(
            range(
                source_start + self.frame_start,
                source_start + self.frame_end_exclusive,
            )
        )

    @property
    def source_id(self) -> str:
        return str(self.source_row["source_id"])

    def source_uri(self, config: PipelineConfig = DEFAULT_CONFIG) -> str:
        first, last = self.frame_ids[0], self.frame_ids[-1]
        return f"{config.raw_s3_prefix}{self.source_id}/#frames={first:06d}..{last:06d}"

    def local_archive_path(self, raw_root: str | Path, modality: str) -> Path:
        relative = PurePosixPath(self.source_row["archives"][modality]["path"])
        return Path(raw_root).joinpath(*relative.parts)


def catalog(
    inventory: dict[str, Any],
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> list[Candidate]:
    validate_inventory(
        inventory,
        require_complete=False,
        require_raw_identity=False,
        config=config,
    )
    result: list[Candidate] = []
    for row in inventory["sources"]:
        ranges = balanced_segment_ranges(
            int(row["paired_frame_count"]),
            minimum=config.minimum_segment_frames,
            maximum=config.maximum_segment_frames,
        )
        base = int(row["candidate_start_index"])
        for segment_index, (start, end) in enumerate(ranges):
            result.append(
                Candidate(
                    candidate_index=base + segment_index,
                    segment_index=segment_index,
                    frame_start=start,
                    frame_end_exclusive=end,
                    source_row=row,
                )
            )
    if [item.candidate_index for item in result] != list(range(len(result))):
        raise ValueError("candidate inventory is not continuous and zero-based")
    if len(result) != int(inventory["candidate_count"]):
        raise ValueError("candidate count does not match inventory")
    return result


def select_candidates(
    candidates: Sequence[Candidate],
    *,
    num_samples: int | None,
    candidate_indices: Sequence[int] | None,
) -> list[Candidate]:
    if num_samples is not None and candidate_indices is not None:
        raise ValueError("--num-samples and --candidate-indices are mutually exclusive")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        return list(candidates[:num_samples])
    if candidate_indices is None:
        return list(candidates)
    if list(candidate_indices) != sorted(set(candidate_indices)):
        raise ValueError("--candidate-indices must be unique and strictly increasing")
    lookup = {candidate.candidate_index: candidate for candidate in candidates}
    try:
        return [lookup[index] for index in candidate_indices]
    except KeyError as error:
        raise ValueError(f"candidate index outside inventory: {error.args[0]}") from error

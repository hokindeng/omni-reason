"""Revision-bound census and deterministic Task 374 sample catalog."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from .config import DEFAULT_CONFIG, PipelineConfig


CENSUS_SCHEMA = "task374-census-and-inventory/1"
SPLIT_ORDER = ("train", "val", "test")
PRIMARY_COUNTS = {"train": 8_000, "val": 1_000, "test": 1_000}
RESERVE_COUNTS = {"train": 1_600, "val": 200, "test": 200}
GLOBAL_OFFSETS = {"train": 0, "val": 8_000, "test": 9_000}
IDENTITY_RE = re.compile(r"^([^/]+)/Data_(omni|diff|anymal)/(P\d{4})$")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_window(row: dict[str, Any], *, split: str, role: str) -> None:
    if row.get("split") != split or row.get("role") != role:
        raise ValueError("window split/role drift")
    match = IDENTITY_RE.fullmatch(str(row.get("identity", "")))
    if match is None:
        raise ValueError(f"invalid source identity: {row.get('identity')}")
    if (
        not isinstance(row.get("split_ordinal"), int)
        or not isinstance(row.get("start_frame"), int)
        or not isinstance(row.get("end_frame"), int)
        or row["start_frame"] < 0
        or row["end_frame"] - row["start_frame"] + 1 != 40
        or row["start_frame"] % 20 != 0
        or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("sample_key", "")))
    ):
        raise ValueError(f"invalid frozen window: {row}")


def validate_census(
    census: dict[str, Any], *, config: PipelineConfig = DEFAULT_CONFIG
) -> None:
    config.validate()
    if census.get("schema_version") != CENSUS_SCHEMA:
        raise ValueError("unsupported Task 374 census schema")
    if census.get("dataset_revision") != config.upstream_revision:
        raise ValueError("TartanGround revision drift")
    release = census.get("release", {})
    if (
        release.get("environment_count"),
        release.get("trajectory_count"),
        release.get("front_rgb_frames"),
        release.get("stride20_windows"),
    ) != (63, 878, 1_444_926, 70_910):
        raise ValueError("downloadable TartanGround release census drift")
    selected = census.get("selected", {})
    if (
        selected.get("environment_count"),
        selected.get("trajectory_count"),
        selected.get("primary_windows"),
        selected.get("reserve_windows"),
        selected.get("estimated_archive_bytes"),
    ) != (63, 78, 10_000, 2_000, 239_703_854_819):
        raise ValueError("Task 374 frozen inventory drift")

    inventory_rows = census.get("archive_inventory")
    if not isinstance(inventory_rows, list) or len(inventory_rows) != 78:
        raise ValueError("Task 374 archive inventory must contain 78 trajectories")
    inventory = {str(row.get("identity")): row for row in inventory_rows}
    if len(inventory) != 78:
        raise ValueError("duplicate archive identity")

    environment_splits: dict[str, str] = {}
    for split in SPLIT_ORDER:
        rows = census.get("windows", {}).get(split)
        if not isinstance(rows, list):
            raise ValueError(f"missing {split} windows")
        primary = [row for row in rows if row.get("role") == "primary"]
        reserve = [row for row in rows if row.get("role") == "reserve"]
        if len(primary) != PRIMARY_COUNTS[split] or len(reserve) != RESERVE_COUNTS[split]:
            raise ValueError(f"{split} primary/reserve count drift")
        if [row["split_ordinal"] for row in primary] != list(range(len(primary))):
            raise ValueError(f"{split} primary ordinals drift")
        if [row["split_ordinal"] for row in reserve] != list(
            range(len(primary), len(primary) + len(reserve))
        ):
            raise ValueError(f"{split} reserve ordinals drift")
        for role, group in (("primary", primary), ("reserve", reserve)):
            for row in group:
                _validate_window(row, split=split, role=role)
                identity = str(row["identity"])
                if identity not in inventory or inventory[identity].get("split") != split:
                    raise ValueError("window/archive split binding drift")
                environment = identity.split("/", 1)[0]
                previous = environment_splits.setdefault(environment, split)
                if previous != split:
                    raise ValueError("environment crosses splits")
    if len(environment_splits) != 63:
        raise ValueError("environment coverage drift")


def load_census(
    path: str | Path, *, config: PipelineConfig = DEFAULT_CONFIG
) -> dict[str, Any]:
    census = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_census(census, config=config)
    census["_file_sha256"] = file_sha256(path)
    return census


@dataclass(frozen=True)
class Candidate:
    candidate_index: int
    split: str
    primary_row: dict[str, Any]
    source_row: dict[str, Any]
    archive_row: dict[str, Any]
    census_sha256: str
    replacement_rank: int | None = None

    @property
    def sample_id(self) -> str:
        return (
            "Task_374_temporal_disocclusion_region_visualization_"
            f"{self.candidate_index:09d}"
        )

    @property
    def source_identity(self) -> str:
        return str(self.source_row["identity"])

    @property
    def primary_identity(self) -> str:
        return str(self.primary_row["identity"])

    @property
    def start_frame(self) -> int:
        return int(self.source_row["start_frame"])

    @property
    def end_frame(self) -> int:
        return int(self.source_row["end_frame"])

    @property
    def frame_ids(self) -> tuple[int, ...]:
        return tuple(range(self.start_frame, self.end_frame + 1))

    @property
    def replacement_used(self) -> bool:
        return self.replacement_rank is not None

    def with_replacement(
        self, reserve_row: dict[str, Any], archive_row: dict[str, Any], rank: int
    ) -> "Candidate":
        if reserve_row.get("split") != self.split or reserve_row.get("role") != "reserve":
            raise ValueError("replacement must be a frozen reserve in the same split")
        return replace(
            self,
            source_row=reserve_row,
            archive_row=archive_row,
            replacement_rank=rank,
        )

    def source_uri(self, config: PipelineConfig = DEFAULT_CONFIG) -> str:
        return (
            f"{config.raw_s3_prefix}{self.source_identity}/"
            f"#frames={self.start_frame:06d}..{self.end_frame:06d}"
        )

    def local_archive_path(self, raw_root: str | Path, modality: str) -> Path:
        relative = PurePosixPath(str(self.archive_row["paths"][modality]))
        return Path(raw_root).joinpath(*relative.parts)


def catalogs(
    census: dict[str, Any], *, config: PipelineConfig = DEFAULT_CONFIG
) -> tuple[list[Candidate], dict[str, list[dict[str, Any]]]]:
    validate_census(census, config=config)
    inventory = {row["identity"]: row for row in census["archive_inventory"]}
    digest = str(census.get("_file_sha256") or canonical_sha256(census))
    primary: list[Candidate] = []
    reserves: dict[str, list[dict[str, Any]]] = {}
    for split in SPLIT_ORDER:
        rows = census["windows"][split]
        split_primary = [row for row in rows if row["role"] == "primary"]
        reserves[split] = [row for row in rows if row["role"] == "reserve"]
        for row in split_primary:
            primary.append(
                Candidate(
                    candidate_index=GLOBAL_OFFSETS[split] + int(row["split_ordinal"]),
                    split=split,
                    primary_row=row,
                    source_row=row,
                    archive_row=inventory[row["identity"]],
                    census_sha256=digest,
                )
            )
    if [candidate.candidate_index for candidate in primary] != list(range(10_000)):
        raise ValueError("Task 374 primary catalog must be continuous and zero-based")
    return primary, reserves


def select_candidates(
    candidates: Sequence[Candidate],
    *,
    num_samples: int | None,
    candidate_indices: Sequence[int] | None,
) -> list[Candidate]:
    if num_samples is not None and candidate_indices is not None:
        raise ValueError("--num-samples and --candidate-indices are mutually exclusive")
    if num_samples is not None:
        if num_samples < 0 or num_samples > len(candidates):
            raise ValueError("--num-samples outside frozen primary catalog")
        return list(candidates[:num_samples])
    if candidate_indices is None:
        return list(candidates)
    indices = list(candidate_indices)
    if indices != sorted(set(indices)):
        raise ValueError("candidate indices must be unique and strictly increasing")
    lookup = {candidate.candidate_index: candidate for candidate in candidates}
    try:
        return [lookup[index] for index in indices]
    except KeyError as error:
        raise ValueError(f"candidate index outside frozen primary catalog: {error.args[0]}") from error

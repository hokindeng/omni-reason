"""Deterministic indexing and selective extraction of the pinned ZIP release."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from .config import ARCHIVES, EXPECTED_CANDIDATES, ArchiveSpec

SYNTHETIC_SUFFIXES = {
    "rgb": "_rgb.mp4",
    "red2": "_red2.mp4",
    "meta": "_meta.json",
    "pos": "_pos.json",
    "edge": "_edge_data.json",
}


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    archive: ArchiveSpec
    source_key: str
    members: dict[str, str]
    friction_coefficient: float | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _base_for_member(name: str, suffix: str) -> str | None:
    basename = PurePosixPath(name).name
    return basename[: -len(suffix)] if basename.endswith(suffix) else None


def _member_map(names: Iterable[str], suffix: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for name in names:
        base = _base_for_member(name, suffix)
        if base is not None:
            if base in result:
                raise ValueError(f"duplicate source member for {base!r}")
            result[base] = name
    return result


def _real_labels(archive: zipfile.ZipFile) -> tuple[str, dict[str, float]]:
    label_members = [
        name for name in archive.namelist()
        if PurePosixPath(name).name == "bounce_analysis_results.json"
    ]
    if len(label_members) != 1:
        raise ValueError(f"expected one real-label JSON, found {len(label_members)}")
    raw = json.loads(archive.read(label_members[0]))
    labels: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(value, dict) or "gt_restitution" not in value:
            raise ValueError(f"missing historical gt_restitution for {key}")
        labels[str(key)] = float(value["gt_restitution"])
    return label_members[0], labels


def candidates_for_archive(path: Path, spec: ArchiveSpec) -> list[Candidate]:
    with zipfile.ZipFile(path) as archive:
        names = [info.filename for info in archive.infolist() if not info.is_dir()]
        if len(names) != spec.member_count:
            raise ValueError(
                f"{spec.filename}: expected {spec.member_count} members, found {len(names)}"
            )
        rgb = _member_map(names, "_rgb.mp4")
        red2 = _member_map(names, "_red2.mp4")
        if spec.kind == "synthetic":
            maps = {
                key: _member_map(names, suffix)
                for key, suffix in SYNTHETIC_SUFFIXES.items()
            }
            expected_counts = {
                "rgb": spec.rgb_count,
                "red2": spec.red2_count,
                "meta": spec.metadata_count,
                "pos": spec.position_count,
                "edge": spec.edge_count,
            }
            observed_counts = {key: len(value) for key, value in maps.items()}
            if observed_counts != expected_counts:
                raise ValueError(
                    f"{spec.filename}: role counts differ: {observed_counts}"
                )
            eligible = set.intersection(*(set(values) for values in maps.values()))
            records = [
                Candidate(-1, spec, key, {kind: values[key] for kind, values in maps.items()})
                for key in sorted(eligible)
            ]
        else:
            label_member, labels = _real_labels(archive)
            if len(rgb) != spec.rgb_count or len(red2) != spec.red2_count:
                raise ValueError(f"{spec.filename}: real RGB/red2 counts differ")
            if len(labels) != spec.label_count:
                raise ValueError(
                    f"{spec.filename}: expected {spec.label_count} real label rows, found {len(labels)}"
                )
            eligible = set(rgb) & set(red2) & set(labels)
            records = [
                Candidate(
                    -1, spec, key,
                    {"rgb": rgb[key], "red2": red2[key], "labels": label_member},
                    labels[key],
                )
                for key in sorted(eligible)
            ]
    if len(records) != spec.eligible_count:
        raise ValueError(
            f"{spec.filename}: expected {spec.eligible_count} candidates, found {len(records)}"
        )
    return records


def validate_archive(path: Path, spec: ArchiveSpec, full_hash: bool = True) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != spec.size:
        raise ValueError(f"{spec.filename}: byte size does not match frozen revision")
    if full_hash and sha256_file(path) != spec.sha256:
        raise ValueError(f"{spec.filename}: SHA-256 does not match frozen revision")


def discover_candidates(raw_root: Path, verify_hashes: bool = True) -> list[Candidate]:
    records: list[Candidate] = []
    for spec in ARCHIVES:
        path = raw_root / spec.filename
        validate_archive(path, spec, verify_hashes)
        records.extend(candidates_for_archive(path, spec))
    result = [
        Candidate(index, row.archive, row.source_key, row.members, row.friction_coefficient)
        for index, row in enumerate(records)
    ]
    if len(result) != EXPECTED_CANDIDATES:
        raise ValueError(f"expected {EXPECTED_CANDIDATES} candidates, found {len(result)}")
    return result


def select_ordinals(total: int, ordinals: list[int] | None, limit: int | None) -> list[int]:
    if ordinals is not None and limit is not None:
        raise ValueError("ordinals and limit are mutually exclusive")
    selected = list(range(total)) if ordinals is None else list(ordinals)
    if len(set(selected)) != len(selected):
        raise ValueError("ordinals must be unique")
    if any(value < 0 or value >= total for value in selected):
        raise ValueError("ordinal outside candidate range")
    return selected[:limit] if limit is not None else selected


def extract_candidate(candidate: Candidate, raw_root: Path, destination: Path) -> dict[str, Path]:
    archive_path = raw_root / candidate.archive.filename
    destination.mkdir(parents=True, exist_ok=False)
    outputs: dict[str, Path] = {}
    with zipfile.ZipFile(archive_path) as archive:
        for role, member in candidate.members.items():
            suffix = PurePosixPath(member).suffix or ".bin"
            output = destination / f"{role}{suffix}"
            with archive.open(member) as source, output.open("xb") as target:
                shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
            outputs[role] = output
    return outputs


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def find_numeric(value: Any, names: tuple[str, ...]) -> float:
    if isinstance(value, dict):
        for name in names:
            candidate = value.get(name)
            if isinstance(candidate, (int, float)):
                return float(candidate)
        for child in value.values():
            try:
                return find_numeric(child, names)
            except (KeyError, TypeError, ValueError):
                pass
    elif isinstance(value, list):
        for child in value:
            try:
                return find_numeric(child, names)
            except (KeyError, TypeError, ValueError):
                pass
    raise KeyError(f"none of {names!r} found")

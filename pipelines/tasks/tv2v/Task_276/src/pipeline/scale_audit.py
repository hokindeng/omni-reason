"""Complete 330-sample audit and deterministic Gate B scale selection."""

from __future__ import annotations

import hashlib
import json
import stat
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping

from .config import EXPECTED_RECORDS, VITEX_EXPECTED_RECORDS, VTE_EXPECTED_RECORDS
from .media import probe_video
from .pipeline import _secure_regular_file, _stable_sha256, metadata_for, prompt_for, sample_id


def _canonical_digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _metadata_media_matches(path: Path, expected: dict[str, Any]) -> bool:
    observed = probe_video(path)
    return (
        observed.width == expected["width"]
        and observed.height == expected["height"]
        and observed.fps == Fraction(str(expected["fps"]))
        and observed.frames == expected["num_frames"]
        and not observed.has_audio
    )


def audit_scale(
    output_root: Path, records: Iterable[dict[str, Any]], expected_commit: str
) -> dict[str, Any]:
    """Fail closed unless the complete source-neutral output is internally exact."""
    record_rows = list(records)
    if len(record_rows) != EXPECTED_RECORDS:
        raise ValueError(f"scale audit requires exactly {EXPECTED_RECORDS} records")
    output_mode = output_root.lstat().st_mode
    if stat.S_ISLNK(output_mode) or not stat.S_ISDIR(output_mode):
        raise ValueError("scale output root must be a real directory, not a symlink")
    expected_directories = {sample_id(int(record["ordinal"])) for record in record_rows}
    actual_entries = {path.name for path in output_root.iterdir()}
    if actual_entries != expected_directories:
        raise ValueError("scale output directory identity mismatch")

    sample_ids: list[str] = []
    fingerprints: list[str] = []
    source_identities: list[tuple[str, str]] = []
    total_bytes = 0
    expected_files = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    for record in record_rows:
        identifier = sample_id(int(record["ordinal"]))
        destination = output_root / identifier
        destination_mode = destination.lstat().st_mode
        if stat.S_ISLNK(destination_mode) or not stat.S_ISDIR(destination_mode):
            raise ValueError(f"sample directory must not be a symlink: {identifier}")
        entries = tuple(destination.iterdir())
        files = {path.name for path in entries}
        if files != expected_files:
            raise ValueError(f"four-file contract mismatch: {identifier}")
        for path in entries:
            _secure_regular_file(destination, path, f"audit sample {path.name}")
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        expected_metadata = metadata_for(record, expected_commit)
        if metadata != expected_metadata:
            raise ValueError(f"Metadata mismatch: {identifier}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != prompt_for(record) + "\n":
            raise ValueError(f"Prompt mismatch: {identifier}")
        if _stable_sha256(destination, destination / "input_video.mp4", "audit Input") != record["input_sha256"]:
            raise ValueError(f"Input hash mismatch: {identifier}")
        if _stable_sha256(destination, destination / "target_video.mp4", "audit Target") != record["target_sha256"]:
            raise ValueError(f"Target hash mismatch: {identifier}")
        for role in ("input", "target"):
            if not _metadata_media_matches(destination / f"{role}_video.mp4", metadata["media"][role]):
                raise ValueError(f"media Metadata mismatch: {identifier} {role}")
        sample_ids.append(identifier)
        fingerprints.append(metadata["identity"]["sample_fingerprint"])
        source_identities.append((record["source_kind"], record["source_id"]))
        total_bytes += sum((destination / name).stat().st_size for name in expected_files)

    source_counts = Counter(record["source_kind"] for record in record_rows)
    if source_counts != {"vitex": VITEX_EXPECTED_RECORDS, "vte-bench": VTE_EXPECTED_RECORDS}:
        raise ValueError("scale source distribution mismatch")
    duplicate_sample_ids = sorted(key for key, count in Counter(sample_ids).items() if count > 1)
    duplicate_fingerprints = sorted(key for key, count in Counter(fingerprints).items() if count > 1)
    duplicate_sources = sorted(key for key, count in Counter(source_identities).items() if count > 1)
    if duplicate_sample_ids or duplicate_fingerprints or duplicate_sources:
        raise ValueError("scale identity uniqueness failure")
    report: dict[str, Any] = {
        "result": "PASS",
        "sample_count": len(sample_ids),
        "object_count": len(sample_ids) * 4,
        "byte_count": total_bytes,
        "source_counts": dict(source_counts),
        "duplicate_sample_ids": duplicate_sample_ids,
        "duplicate_fingerprints": duplicate_fingerprints,
        "duplicate_source_identities": duplicate_sources,
        "producing_commit": expected_commit,
    }
    report["report_sha256"] = _canonical_digest(report)
    return report


def _text_length_risk(record: Mapping[str, Any]) -> str:
    length = len(record["target_text"])
    if length <= 8:
        return "short"
    if length <= 20:
        return "medium"
    return "long"


def _selection_key(record: Mapping[str, Any]) -> tuple[str, int]:
    digest = _canonical_digest(
        {
            "source_kind": record["source_kind"],
            "source_id": record["source_id"],
            "input_sha256": record["input_sha256"],
        }
    )
    return digest, int(record["ordinal"])


def select_gate_b_scale_records(
    records: Iterable[dict[str, Any]],
    vte_visual_profiles: Mapping[tuple[str, str], Mapping[str, str]],
) -> tuple[dict[str, Any], ...]:
    """Select four records per source with complete text and visual risk coverage."""
    rows = tuple(records)
    selected: list[dict[str, Any]] = []
    for source_kind in ("vitex", "vte-bench"):
        source_candidates = tuple(record for record in rows if record.get("source_kind") == source_kind)
        profile_by_identity: dict[tuple[str, str], Mapping[str, str]] = {}
        candidates: list[dict[str, Any]] = []
        for record in source_candidates:
            if source_kind == "vte-bench":
                profile = vte_visual_profiles.get((record["source_id"], record["input_sha256"]))
            else:
                profile = record.get("gate_b_profile")
            if not isinstance(profile, Mapping) or set(profile) != {
                "scene",
                "motion",
                "text_layout",
                "style",
            } or any(not isinstance(value, str) or not value for value in profile.values()):
                continue
            candidates.append(record)
            profile_by_identity[(record["source_id"], record["input_sha256"])] = profile
        if len(candidates) < 4:
            raise ValueError(
                f"insufficient {source_kind} byte-bound visual profile candidates"
            )
        chosen: list[dict[str, Any]] = []
        for risk in ("short", "medium", "long"):
            risk_rows = [record for record in candidates if _text_length_risk(record) == risk]
            if not risk_rows:
                raise ValueError(f"missing {source_kind} {risk} text-length coverage")
            chosen.append(min(risk_rows, key=_selection_key))
        remaining = [record for record in candidates if record not in chosen]
        if not remaining:
            raise ValueError(f"missing {source_kind} additional layout/style candidate")
        chosen.append(min(remaining, key=_selection_key))
        for record in chosen:
            if record["source_text"] == record["target_text"]:
                raise ValueError("Gate B selection requires unequal source/target text")
            profile = profile_by_identity[(record["source_id"], record["input_sha256"])]
            selected.append(
                {
                    "ordinal": record["ordinal"],
                    "source_kind": source_kind,
                    "source_id": record["source_id"],
                    "source_text": record["source_text"],
                    "target_text": record["target_text"],
                    "input_sha256": record["input_sha256"],
                    "text_length_risk": _text_length_risk(record),
                    "visual_profile": dict(profile),
                    "selection_reason": f"{source_kind} {_text_length_risk(record)} text and visual-risk coverage",
                }
            )
    for dimension in ("scene", "motion", "text_layout", "style"):
        if len({row["visual_profile"][dimension] for row in selected}) != len(selected):
            raise ValueError(f"Gate B selection lacks distinct {dimension} coverage")
    return tuple(selected)

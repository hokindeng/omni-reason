"""Load the sealed inventory and extract exactly the Gate B source payload."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.archive_inventory import (
    EXPECTED_SHORT_SEQUENCES,
    EXPECTED_SPLIT_ELIGIBLE_SEQUENCES,
    EXPECTED_SPLIT_SEQUENCES,
    EXPECTED_SPLIT_WINDOWS,
    InventoryEntry,
    ROLE_TREE,
    SAFE_SEQUENCE,
    select_gate_b,
)
from src.config import (
    DATASET_USE_BOUNDARY,
    FRAMES_PER_SAMPLE,
    SOURCE_ARCHIVE_SHA256,
)
from src.source import FRAME_NAME, SPLITS

SCHEMA = "task301-candidate-inventory/1"


def _validate_entry(entry: InventoryEntry) -> None:
    if entry.split not in SPLITS:
        raise ValueError("candidate inventory split is invalid")
    if (
        not isinstance(entry.sequence, str)
        or not SAFE_SEQUENCE.fullmatch(entry.sequence)
    ):
        raise ValueError("candidate inventory sequence is unsafe")
    if not isinstance(entry.frame_start, int):
        raise ValueError("candidate inventory frame start is invalid")
    if not isinstance(entry.frame_end_exclusive, int):
        raise ValueError("candidate inventory frame end is invalid")
    if len(entry.frame_names) != FRAMES_PER_SAMPLE:
        raise ValueError("candidate inventory frame count drift")
    numbers: list[int] = []
    for name in entry.frame_names:
        match = FRAME_NAME.fullmatch(name) if isinstance(name, str) else None
        if match is None:
            raise ValueError("candidate inventory frame name is invalid")
        numbers.append(int(match.group(1)))
    expected = list(range(entry.frame_start, entry.frame_end_exclusive))
    if numbers != expected or len(expected) != FRAMES_PER_SAMPLE:
        raise ValueError("candidate inventory frame window drift")


def load_inventory(
    path: Path,
    *,
    enforce_official_counts: bool = True,
) -> tuple[list[InventoryEntry], list[InventoryEntry], str]:
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA:
        raise ValueError("candidate inventory schema drift")
    if payload.get("frames_per_sample") != FRAMES_PER_SAMPLE:
        raise ValueError("candidate inventory frame policy drift")
    if payload.get("dataset_use_boundary") != DATASET_USE_BOUNDARY:
        raise ValueError("candidate inventory dataset-use boundary drift")
    if (
        enforce_official_counts
        and payload.get("source_sequence_counts") != EXPECTED_SPLIT_SEQUENCES
    ):
        raise ValueError("candidate inventory source sequence counts drift")
    if (
        enforce_official_counts
        and payload.get("eligible_sequence_counts")
        != EXPECTED_SPLIT_ELIGIBLE_SEQUENCES
    ):
        raise ValueError("candidate inventory eligible sequence counts drift")
    expected_short = [
        {"split": split, "sequence": sequence, "frame_count": frame_count}
        for split in SPLITS
        for sequence, frame_count in EXPECTED_SHORT_SEQUENCES[split].items()
    ]
    if (
        enforce_official_counts
        and payload.get("rejected_short_sequences") != expected_short
    ):
        raise ValueError("candidate inventory short sequence inventory drift")
    source_sha = payload.get("source_archive_sha256")
    if source_sha != SOURCE_ARCHIVE_SHA256:
        raise ValueError("candidate inventory source SHA-256 drift")
    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ValueError("candidate inventory entries are empty")
    entries: list[InventoryEntry] = []
    for raw in raw_entries:
        entry = InventoryEntry(
            ordinal=raw["ordinal"],
            split=raw["split"],
            sequence=raw["sequence"],
            frame_start=raw["frame_start"],
            frame_end_exclusive=raw["frame_end_exclusive"],
            frame_names=tuple(raw["frame_names"]),
        )
        _validate_entry(entry)
        if raw.get("sample_id") != entry.sample_id:
            raise ValueError("candidate inventory sample ID drift")
        if raw.get("source_sample_id") != entry.source_sample_id:
            raise ValueError("candidate inventory source sample ID drift")
        entries.append(entry)
    if [entry.ordinal for entry in entries] != list(range(1, len(entries) + 1)):
        raise ValueError("candidate inventory ordinals are not contiguous")
    if payload.get("candidate_count") != len(entries):
        raise ValueError("candidate inventory count drift")
    observed_sequence_counts = {
        split: len({entry.sequence for entry in entries if entry.split == split})
        for split in SPLITS
    }
    if (
        enforce_official_counts
        and observed_sequence_counts != EXPECTED_SPLIT_ELIGIBLE_SEQUENCES
    ):
        raise ValueError(
            f"candidate inventory sequence counts drift: "
            f"{observed_sequence_counts}"
        )
    observed_window_counts = {
        split: sum(entry.split == split for entry in entries)
        for split in SPLITS
    }
    if (
        enforce_official_counts
        and observed_window_counts != EXPECTED_SPLIT_WINDOWS
    ):
        raise ValueError(
            f"candidate inventory window counts drift: {observed_window_counts}"
        )
    by_id = {entry.sample_id: entry for entry in entries}
    gate_ids = payload.get("gate_b_sample_ids")
    if not isinstance(gate_ids, list) or len(gate_ids) != 8:
        raise ValueError("Gate B inventory must bind exactly eight sample IDs")
    if (
        len(gate_ids) != len(set(gate_ids))
        or any(item not in by_id for item in gate_ids)
    ):
        raise ValueError("Gate B sample ID selection is invalid")
    expected_gate_ids = [
        entry.sample_id for entry in select_gate_b(entries)
    ]
    if gate_ids != expected_gate_ids:
        raise ValueError("Gate B selection is not the canonical first windows")
    selected = [by_id[item] for item in gate_ids]
    eligible_valid_sequences = {
        entry.sequence for entry in entries if entry.split == "valid"
    }
    if (
        any(entry.split != "valid" for entry in selected)
        or {entry.sequence for entry in selected} != eligible_valid_sequences
        or len(eligible_valid_sequences) != 7
    ):
        raise ValueError("Gate B must cover every eligible valid sequence")
    return entries, selected, source_sha


def required_members(
    selected: list[InventoryEntry], *, archive_root: str = "RealMCVSR"
) -> list[str]:
    members = [
        f"{archive_root}/{entry.split}/{tree}/{entry.sequence}/{name}"
        for entry in selected
        for tree in ROLE_TREE.values()
        for name in entry.frame_names
    ]
    if len(members) != len(set(members)):
        raise ValueError("Gate B source member selection contains duplicates")
    return sorted(members)


def extract_gate_b(
    archive: Path,
    output_root: Path,
    selected: list[InventoryEntry],
) -> Path:
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite Gate B source: {output_root}")
    temporary = output_root.with_name(f".{output_root.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"stale Gate B extraction state: {temporary}")
    members = required_members(selected)
    temporary.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            ["7z", "x", "-y", "-bd", f"-o{temporary}", str(archive), *members],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"7z Gate B extraction failed: {result.stderr.strip()}"
            )
        actual = sorted(
            path.relative_to(temporary).as_posix()
            for path in temporary.rglob("*")
            if path.is_file()
        )
        if actual != members:
            raise ValueError(
                f"Gate B extraction inventory drift: "
                f"expected={len(members)} actual={len(actual)}"
            )
        if any((temporary / member).stat().st_size <= 0 for member in members):
            raise ValueError("Gate B extraction contains an empty source frame")
        temporary.replace(output_root)
        return output_root / "RealMCVSR"
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

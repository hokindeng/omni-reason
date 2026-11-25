"""Create the stable full-dataset candidate identity from a 7z listing."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from src.config import (
    DATASET_USE_BOUNDARY,
    FRAMES_PER_SAMPLE,
    SOURCE_ARCHIVE_SHA256,
    TASK_ID,
    TASK_NAME,
)
from src.source import Candidate, SPLITS

ROLE_TREE = {
    "input": "LRx4/UW",
    "reference": "LRx2/W",
    "target": "HR/UW",
}
SAFE_SEQUENCE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
EXPECTED_SPLIT_FRAMES = {"train": 19_426, "valid": 1_141, "test": 2_540}
EXPECTED_SPLIT_SEQUENCES = {"train": 137, "valid": 8, "test": 16}
EXPECTED_SPLIT_ELIGIBLE_SEQUENCES = {"train": 133, "valid": 7, "test": 16}
EXPECTED_SPLIT_WINDOWS = {"train": 173, "valid": 9, "test": 24}
EXPECTED_SHORT_SEQUENCES = {
    "train": {"0044": 68, "0045": 78, "0083": 68, "0093": 73},
    "valid": {"0097": 80},
    "test": {},
}
PATH_PATTERN = re.compile(
    r"^(?:RealMCVSR/)?(train|valid|test)/"
    r"(LRx4/UW|LRx2/W|HR/UW)/([A-Za-z0-9][A-Za-z0-9._-]*)/"
    r"([0-9]{4}\.png)$"
)


@dataclass(frozen=True)
class InventoryEntry:
    ordinal: int
    split: str
    sequence: str
    frame_start: int
    frame_end_exclusive: int
    frame_names: tuple[str, ...]

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"

    @property
    def source_sample_id(self) -> str:
        return (
            f"{self.split}/{self.sequence}/"
            f"{self.frame_start:04d}-{self.frame_end_exclusive:04d}"
        )


def list_split_archive(archive: Path) -> str:
    result = subprocess.run(
        ["7z", "l", "-slt", str(archive)],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"7z listing failed: {result.stderr.strip()}")
    return result.stdout


def listed_paths(text: str) -> list[str]:
    paths: list[str] = []
    for block in re.split(r"\r?\n[ \t]*\r?\n", text):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            key, separator, value = line.partition(" = ")
            if separator:
                fields[key] = value.strip()
        path = fields.get("Path")
        if path is not None and fields.get("Folder") != "+":
            paths.append(path)
    if len(paths) != len(set(paths)):
        raise ValueError("archive listing contains duplicate paths")
    return paths


def build_inventory(
    paths: Iterable[str],
    *,
    frames_per_sample: int = FRAMES_PER_SAMPLE,
    enforce_official_counts: bool = True,
) -> list[InventoryEntry]:
    if frames_per_sample <= 0:
        raise ValueError("frames_per_sample must be positive")
    roles: dict[str, set[tuple[str, str, str]]] = {
        role: set() for role in ROLE_TREE
    }
    tree_to_role = {tree: role for role, tree in ROLE_TREE.items()}
    for path in paths:
        normalized = path.lstrip("./")
        match = PATH_PATTERN.fullmatch(normalized)
        if match is None:
            if any(f"/{tree}/" in f"/{normalized}" for tree in tree_to_role):
                raise ValueError(f"unexpected entry in admitted source tree: {path}")
            continue
        split, tree, sequence, filename = match.groups()
        key = (split, sequence, filename)
        role = tree_to_role[tree]
        if key in roles[role]:
            raise ValueError(f"duplicate logical source frame: {path}")
        roles[role].add(key)
    if not roles["input"] or not (
        roles["input"] == roles["reference"] == roles["target"]
    ):
        counts = {role: len(values) for role, values in roles.items()}
        raise ValueError(f"synchronized archive inventories differ: {counts}")

    by_sequence: dict[tuple[str, str], list[str]] = {}
    for split, sequence, filename in roles["input"]:
        by_sequence.setdefault((split, sequence), []).append(filename)
    observed_split_counts = {
        split: sum(
            len(names)
            for (entry_split, _), names in by_sequence.items()
            if entry_split == split
        )
        for split in SPLITS
    }
    if enforce_official_counts and observed_split_counts != EXPECTED_SPLIT_FRAMES:
        raise ValueError(
            f"official split frame counts drift: {observed_split_counts}"
        )

    observed_sequence_counts = {
        split: len([
            1 for entry_split, _ in by_sequence if entry_split == split
        ])
        for split in SPLITS
    }
    if enforce_official_counts and observed_sequence_counts != EXPECTED_SPLIT_SEQUENCES:
        raise ValueError(
            f"official split sequence counts drift: {observed_sequence_counts}"
        )

    observed_short_sequences = {
        split: {
            sequence: len(names)
            for (entry_split, sequence), names in sorted(by_sequence.items())
            if entry_split == split and len(names) < frames_per_sample
        }
        for split in SPLITS
    }
    if (
        enforce_official_counts
        and observed_short_sequences != EXPECTED_SHORT_SEQUENCES
    ):
        raise ValueError(
            f"official short sequence inventory drift: {observed_short_sequences}"
        )

    entries: list[InventoryEntry] = []
    for split in SPLITS:
        sequences = sorted(
            sequence
            for entry_split, sequence in by_sequence
            if entry_split == split
        )
        for sequence in sequences:
            names = sorted(by_sequence[(split, sequence)])
            numbers = [int(Path(name).stem) for name in names]
            if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
                raise ValueError(
                    f"archive sequence is not contiguous: {split}/{sequence}"
                )
            for offset in range(0, len(names) - frames_per_sample + 1,
                                frames_per_sample):
                window = tuple(names[offset:offset + frames_per_sample])
                entries.append(
                    InventoryEntry(
                        ordinal=len(entries) + 1,
                        split=split,
                        sequence=sequence,
                        frame_start=int(Path(window[0]).stem),
                        frame_end_exclusive=int(Path(window[-1]).stem) + 1,
                        frame_names=window,
                    )
                )
    if not entries:
        raise ValueError("archive inventory produced no complete windows")
    observed_window_counts = {
        split: sum(entry.split == split for entry in entries)
        for split in SPLITS
    }
    observed_eligible_sequences = {
        split: len({
            entry.sequence for entry in entries if entry.split == split
        })
        for split in SPLITS
    }
    if (
        enforce_official_counts
        and observed_eligible_sequences != EXPECTED_SPLIT_ELIGIBLE_SEQUENCES
    ):
        raise ValueError(
            f"official eligible sequence counts drift: {observed_eligible_sequences}"
        )
    if enforce_official_counts and observed_window_counts != EXPECTED_SPLIT_WINDOWS:
        raise ValueError(
            f"official split window counts drift: {observed_window_counts}"
        )
    return entries


def select_gate_b(entries: list[InventoryEntry]) -> list[InventoryEntry]:
    valid_entries = [entry for entry in entries if entry.split == "valid"]
    valid_sequences = sorted({entry.sequence for entry in valid_entries})
    if len(valid_entries) != EXPECTED_SPLIT_WINDOWS["valid"]:
        raise ValueError(
            f"formal Validation eligible-window count drift: {len(valid_entries)}"
        )
    if len(valid_sequences) != EXPECTED_SPLIT_ELIGIBLE_SEQUENCES["valid"]:
        raise ValueError(
            f"formal Validation eligible-sequence count drift: {len(valid_sequences)}"
        )
    selected = valid_entries[:8]
    if len(selected) != 8 or {
        entry.sequence for entry in selected
    } != set(valid_sequences):
        raise ValueError("formal Validation does not cover every eligible sequence")
    return selected


def materialize(entry: InventoryEntry, dataset_root: Path) -> Candidate:
    def paths(role: str) -> tuple[Path, ...]:
        root = dataset_root / entry.split / ROLE_TREE[role] / entry.sequence
        result = tuple(root / name for name in entry.frame_names)
        if any(not path.is_file() or path.stat().st_size <= 0 for path in result):
            raise ValueError(f"selected {role} source payload is incomplete")
        return result

    return Candidate(
        ordinal=entry.ordinal,
        split=entry.split,
        sequence=entry.sequence,
        frame_start=entry.frame_start,
        frame_end_exclusive=entry.frame_end_exclusive,
        input_frames=paths("input"),
        reference_frames=paths("reference"),
        target_frames=paths("target"),
    )


def write_manifest(
    path: Path,
    entries: list[InventoryEntry],
    selected: list[InventoryEntry],
    source_archive_sha256: str,
) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite manifest: {path}")
    if source_archive_sha256 != SOURCE_ARCHIVE_SHA256:
        raise ValueError("source archive SHA-256 drift")
    payload = {
        "schema_version": "task301-candidate-inventory/1",
        "source_archive_sha256": source_archive_sha256,
        "dataset_use_boundary": DATASET_USE_BOUNDARY,
        "frames_per_sample": FRAMES_PER_SAMPLE,
        "source_sequence_counts": EXPECTED_SPLIT_SEQUENCES,
        "eligible_sequence_counts": EXPECTED_SPLIT_ELIGIBLE_SEQUENCES,
        "rejected_short_sequences": [
            {"split": split, "sequence": sequence, "frame_count": frame_count}
            for split in SPLITS
            for sequence, frame_count in EXPECTED_SHORT_SEQUENCES[split].items()
        ],
        "candidate_count": len(entries),
        "gate_b_sample_ids": [entry.sample_id for entry in selected],
        "entries": [
            {**asdict(entry), "sample_id": entry.sample_id,
             "source_sample_id": entry.source_sample_id}
            for entry in entries
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

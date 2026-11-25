"""Fail-closed SDSD/DID pair and 60-frame window inventory.

This module performs no pixel modification and no cloud write. It establishes deterministic
source pairing, split membership, consecutive frame runs, candidate windows, and exclusions before
the more expensive decode/alignment/privacy audits.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

from .config import (
    DID_TEST_LIST_SHA256,
    DID_TEST_LIST_URL,
    DID_TRAIN_LIST_SHA256,
    DID_TRAIN_LIST_URL,
    SDSD_OFFICIAL_TEST_PAIRS,
    STRIDE_FRAMES,
    WINDOW_FRAMES,
)

_DID_MEMBER = re.compile(
    r"^(?P<role>input|GT)/(?P<pair>video(?P<pair_number>\d+))/"
    r"(?P<frame>\d+)\.(?P<extension>jpe?g)$",
    re.IGNORECASE,
)
_SDSD_MEMBER = re.compile(
    r"^(?P<subset>indoor|outdoor)/(?P<role>input|LQ|GT)/"
    r"(?P<pair>pair\d+)/(?P<frame>\d+)\.(?P<extension>png|jpe?g)$",
    re.IGNORECASE,
)
_IMAGE_NAME = re.compile(r"^(?P<frame>\d+)\.(?P<extension>png|jpe?g)$", re.IGNORECASE)
_PAIR_NAME = re.compile(r"^pair(?P<number>\d+)$", re.IGNORECASE)
_VIDEO_NAME = re.compile(r"^video(?P<number>\d+)$", re.IGNORECASE)


def _natural_identity(value: str) -> tuple[str, int, str]:
    pair_match = _PAIR_NAME.fullmatch(value)
    if pair_match:
        return ("pair", int(pair_match.group("number")), value.lower())
    video_match = _VIDEO_NAME.fullmatch(value)
    if video_match:
        return ("video", int(video_match.group("number")), value.lower())
    return (value.lower(), -1, value)


def _frame_number(name: str) -> int:
    match = _IMAGE_NAME.fullmatch(PurePosixPath(name).name)
    if match is None:
        raise ValueError(f"not a supported numeric image member: {name}")
    return int(match.group("frame"))


@dataclass(frozen=True)
class CandidateWindow:
    dataset: str
    stratum: str
    split: str
    pair_id: str
    input_start_frame: int
    input_end_frame: int
    target_start_frame: int
    target_end_frame: int
    input_frame_names: tuple[str, ...]
    target_frame_names: tuple[str, ...]

    @property
    def stable_key(self) -> str:
        return (
            f"{self.dataset}/{self.stratum}/{self.split}/{self.pair_id}/"
            f"start-{self.input_start_frame:06d}"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "stable_key": self.stable_key,
            "dataset": self.dataset,
            "stratum": self.stratum,
            "split": self.split,
            "pair_id": self.pair_id,
            "input_start_frame": self.input_start_frame,
            "input_end_frame": self.input_end_frame,
            "target_start_frame": self.target_start_frame,
            "target_end_frame": self.target_end_frame,
            "num_frames": len(self.input_frame_names),
            "first_input_frame_name": self.input_frame_names[0],
            "last_input_frame_name": self.input_frame_names[-1],
            "first_target_frame_name": self.target_frame_names[0],
            "last_target_frame_name": self.target_frame_names[-1],
        }


@dataclass(frozen=True)
class SequenceRecord:
    dataset: str
    stratum: str
    split: str
    pair_id: str
    input_members: tuple[str, ...]
    target_members: tuple[str, ...]
    exclusion_reason: str | None = None

    @property
    def stable_key(self) -> str:
        return f"{self.dataset}/{self.stratum}/{self.split}/{self.pair_id}"

    @property
    def frame_count(self) -> int:
        return len(self.input_members)

    def windows(self) -> tuple[CandidateWindow, ...]:
        if self.exclusion_reason is not None:
            return ()
        output: list[CandidateWindow] = []
        paired_runs: list[list[tuple[str, str]]] = []
        current: list[tuple[str, str]] = []
        prior_input: int | None = None
        prior_target: int | None = None
        if len(self.input_members) != len(self.target_members):
            raise ValueError(
                f"accepted sequence has unequal role lengths: {self.stable_key}"
            )
        for input_name, target_name in zip(self.input_members, self.target_members):
            input_number = _frame_number(input_name)
            target_number = _frame_number(target_name)
            if prior_input is None or (
                input_number == prior_input + 1 and target_number == prior_target + 1
            ):
                current.append((input_name, target_name))
            else:
                paired_runs.append(current)
                current = [(input_name, target_name)]
            prior_input = input_number
            prior_target = target_number
        if current:
            paired_runs.append(current)
        for run in paired_runs:
            for offset in range(0, len(run) - WINDOW_FRAMES + 1, STRIDE_FRAMES):
                pairs = run[offset : offset + WINDOW_FRAMES]
                input_names = tuple(pair[0] for pair in pairs)
                target_names = tuple(pair[1] for pair in pairs)
                output.append(
                    CandidateWindow(
                        dataset=self.dataset,
                        stratum=self.stratum,
                        split=self.split,
                        pair_id=self.pair_id,
                        input_start_frame=_frame_number(input_names[0]),
                        input_end_frame=_frame_number(input_names[-1]),
                        target_start_frame=_frame_number(target_names[0]),
                        target_end_frame=_frame_number(target_names[-1]),
                        input_frame_names=input_names,
                        target_frame_names=target_names,
                    )
                )
        return tuple(output)

    def to_dict(self) -> dict[str, object]:
        windows = self.windows()
        return {
            "stable_key": self.stable_key,
            "dataset": self.dataset,
            "stratum": self.stratum,
            "split": self.split,
            "pair_id": self.pair_id,
            "paired_frames": self.frame_count,
            "candidate_windows": len(windows),
            "frames_outside_complete_windows": self.frame_count
            - len(windows) * WINDOW_FRAMES,
            "exclusion_reason": self.exclusion_reason,
        }


@dataclass(frozen=True)
class Inventory:
    sequences: tuple[SequenceRecord, ...]

    @property
    def candidates(self) -> tuple[CandidateWindow, ...]:
        candidates = tuple(
            window for sequence in self.sequences for window in sequence.windows()
        )
        stable_keys = [candidate.stable_key for candidate in candidates]
        if len(stable_keys) != len(set(stable_keys)):
            raise ValueError("duplicate candidate window identity")
        return candidates

    def to_dict(self) -> dict[str, object]:
        groups: dict[tuple[str, str, str], list[SequenceRecord]] = {}
        for sequence in self.sequences:
            groups.setdefault(
                (sequence.dataset, sequence.stratum, sequence.split), []
            ).append(sequence)
        summaries: list[dict[str, object]] = []
        for (dataset, stratum, split), sequences in sorted(groups.items()):
            accepted = [item for item in sequences if item.exclusion_reason is None]
            excluded = [item for item in sequences if item.exclusion_reason is not None]
            windows = [window for item in accepted for window in item.windows()]
            summaries.append(
                {
                    "dataset": dataset,
                    "stratum": stratum,
                    "split": split,
                    "sequence_count": len(sequences),
                    "accepted_sequence_count": len(accepted),
                    "excluded_sequence_count": len(excluded),
                    "accepted_paired_frames": sum(
                        item.frame_count for item in accepted
                    ),
                    "candidate_windows": len(windows),
                    "frames_outside_complete_windows": sum(
                        item.frame_count for item in accepted
                    )
                    - len(windows) * WINDOW_FRAMES,
                }
            )
        excluded = [
            sequence.to_dict()
            for sequence in self.sequences
            if sequence.exclusion_reason is not None
        ]
        candidates = self.candidates
        return {
            "schema_version": "task-135-two-source-inventory/1",
            "window_length_frames": WINDOW_FRAMES,
            "stride_frames": STRIDE_FRAMES,
            "sequence_count": len(self.sequences),
            "accepted_sequence_count": sum(
                sequence.exclusion_reason is None for sequence in self.sequences
            ),
            "excluded_sequence_count": len(excluded),
            "candidate_window_count_before_quality_exclusions": len(candidates),
            "summaries": summaries,
            "exclusions": excluded,
            "candidates": [candidate.to_dict() for candidate in candidates],
        }


def _load_bytes(path_or_url: str) -> bytes:
    if path_or_url.startswith(("https://", "http://")):
        with urllib.request.urlopen(path_or_url, timeout=60) as response:
            return response.read()
    return Path(path_or_url).read_bytes()


def _manifest_ids(
    payload: bytes, *, expected_sha256: str, label: str
) -> frozenset[str]:
    observed = hashlib.sha256(payload).hexdigest()
    if observed != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, observed {observed}"
        )
    values = [
        line.strip()
        for line in payload.decode("utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(values) != len(set(values)):
        raise ValueError(f"{label} contains duplicate IDs")
    if not values or any(_VIDEO_NAME.fullmatch(value) is None for value in values):
        raise ValueError(f"{label} contains an invalid DID video ID")
    return frozenset(values)


def load_official_did_splits(
    train_path_or_url: str = DID_TRAIN_LIST_URL,
    test_path_or_url: str = DID_TEST_LIST_URL,
) -> tuple[frozenset[str], frozenset[str]]:
    train_ids = _manifest_ids(
        _load_bytes(train_path_or_url),
        expected_sha256=DID_TRAIN_LIST_SHA256,
        label="DID train list",
    )
    test_ids = _manifest_ids(
        _load_bytes(test_path_or_url),
        expected_sha256=DID_TEST_LIST_SHA256,
        label="DID test list",
    )
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(
            f"DID train/test overlap: {sorted(overlap, key=_natural_identity)}"
        )
    return train_ids, test_ids


def _paired_sequence(
    *,
    dataset: str,
    stratum: str,
    split: str,
    pair_id: str,
    input_members: dict[str, str],
    target_members: dict[str, str],
    exclusion_reason: str | None = None,
) -> SequenceRecord:
    input_names = set(input_members)
    target_names = set(target_members)
    reason = exclusion_reason
    if input_names != target_names:
        reason = (
            "missing_partner_frames:"
            f"input_only={len(input_names - target_names)},"
            f"target_only={len(target_names - input_names)}"
        )
    ordered_names = tuple(
        sorted(input_names & target_names, key=lambda item: (_frame_number(item), item))
    )
    return SequenceRecord(
        dataset=dataset,
        stratum=stratum,
        split=split,
        pair_id=pair_id,
        input_members=tuple(input_members[name] for name in ordered_names),
        target_members=tuple(target_members[name] for name in ordered_names),
        exclusion_reason=reason,
    )


def _ordinal_paired_sequence(
    *,
    dataset: str,
    stratum: str,
    split: str,
    pair_id: str,
    input_members: dict[str, str],
    target_members: dict[str, str],
    exclusion_reason: str | None = None,
) -> SequenceRecord:
    reason = exclusion_reason
    if len(input_members) != len(target_members):
        reason = (
            "ordinal_pair_count_mismatch:"
            f"input={len(input_members)},target={len(target_members)}"
        )
    ordered_input = tuple(
        input_members[name]
        for name in sorted(input_members, key=lambda item: (_frame_number(item), item))
    )
    ordered_target = tuple(
        target_members[name]
        for name in sorted(target_members, key=lambda item: (_frame_number(item), item))
    )
    return SequenceRecord(
        dataset=dataset,
        stratum=stratum,
        split=split,
        pair_id=pair_id,
        input_members=ordered_input,
        target_members=ordered_target,
        exclusion_reason=reason,
    )


def discover_did_zip(
    archive_path: Path,
    train_ids: frozenset[str],
    test_ids: frozenset[str],
) -> tuple[SequenceRecord, ...]:
    grouped: dict[str, dict[str, dict[str, str]]] = {}
    with zipfile.ZipFile(archive_path) as archive:
        members = [item.filename for item in archive.infolist() if not item.is_dir()]
        if len(members) != len(set(members)):
            raise ValueError("DID ZIP contains duplicate member names")
        for member in members:
            match = _DID_MEMBER.fullmatch(member)
            if match is None:
                continue
            role = "input" if match.group("role").lower() == "input" else "target"
            pair_id = match.group("pair").lower()
            frame_name = PurePosixPath(member).name.lower()
            role_members = grouped.setdefault(pair_id, {"input": {}, "target": {}})[
                role
            ]
            if frame_name in role_members:
                raise ValueError(f"duplicate DID {role} frame: {pair_id}/{frame_name}")
            role_members[frame_name] = member
    records: list[SequenceRecord] = []
    for pair_id in sorted(grouped, key=_natural_identity):
        if pair_id in train_ids:
            split = "train"
            reason = None
        elif pair_id in test_ids:
            split = "test"
            reason = None
        else:
            split = "unlisted"
            reason = "unresolved_official_split"
        records.append(
            _paired_sequence(
                dataset="DID",
                stratum="did",
                split=split,
                pair_id=pair_id,
                input_members=grouped[pair_id]["input"],
                target_members=grouped[pair_id]["target"],
                exclusion_reason=reason,
            )
        )
    return tuple(records)


def discover_sdsd_member_names(
    subset: str,
    member_names: Iterable[str],
    *,
    archive_identity: str,
) -> tuple[SequenceRecord, ...]:
    if subset not in SDSD_OFFICIAL_TEST_PAIRS:
        raise ValueError(f"unsupported SDSD subset: {subset}")
    grouped: dict[str, dict[str, dict[str, str]]] = {}
    seen_members: set[str] = set()
    input_role_names: set[str] = set()
    for member in member_names:
        match = _SDSD_MEMBER.fullmatch(member)
        if match is None:
            continue
        if match.group("subset").lower() != subset:
            raise ValueError(
                f"SDSD {subset} archive contains another subset member: {member}"
            )
        normalized_member = member.lower()
        if normalized_member in seen_members:
            raise ValueError(f"duplicate SDSD archive member: {member}")
        seen_members.add(normalized_member)
        upstream_role = match.group("role").lower()
        role = "target" if upstream_role == "gt" else "input"
        if role == "input":
            input_role_names.add(upstream_role)
        pair_id = match.group("pair").lower()
        frame_name = PurePosixPath(member).name.lower()
        role_members = grouped.setdefault(pair_id, {"input": {}, "target": {}})[role]
        if frame_name in role_members:
            raise ValueError(f"duplicate SDSD {role} frame: {pair_id}/{frame_name}")
        role_members[frame_name] = f"{archive_identity}#{member}"
    if len(input_role_names) != 1:
        raise ValueError(
            f"SDSD {subset} archive must have exactly one input role (LQ or input), "
            f"observed {sorted(input_role_names)}"
        )
    records: list[SequenceRecord] = []
    for pair_id in sorted(grouped, key=_natural_identity):
        split = "test" if pair_id in SDSD_OFFICIAL_TEST_PAIRS[subset] else "train"
        records.append(
            _ordinal_paired_sequence(
                dataset="SDSD",
                stratum=subset,
                split=split,
                pair_id=pair_id,
                input_members=grouped[pair_id]["input"],
                target_members=grouped[pair_id]["target"],
            )
        )
    return tuple(records)


def _seven_zip_member_names(archive_path: Path, seven_zip: str) -> tuple[str, ...]:
    result = subprocess.run(
        [seven_zip, "l", "-slt", str(archive_path)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
    )
    names = []
    for line in result.stdout.splitlines():
        if not line.startswith("Path = "):
            continue
        name = line.removeprefix("Path = ")
        if _SDSD_MEMBER.fullmatch(name):
            names.append(name)
    if not names:
        raise ValueError(
            f"7-Zip listing contains no SDSD media members: {archive_path}"
        )
    return tuple(names)


def discover_sdsd_archives(
    indoor_archive: Path,
    outdoor_archive: Path,
    *,
    seven_zip: str = "7z",
) -> tuple[SequenceRecord, ...]:
    records: list[SequenceRecord] = []
    for subset, archive_path in (
        ("indoor", indoor_archive),
        ("outdoor", outdoor_archive),
    ):
        names = _seven_zip_member_names(archive_path, seven_zip)
        records.extend(
            discover_sdsd_member_names(
                subset,
                names,
                archive_identity=f"SDSD/{subset}/{archive_path.name}",
            )
        )
    return tuple(records)


def _directory_members(directory: Path, source_root: Path) -> dict[str, str]:
    members: dict[str, str] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or _IMAGE_NAME.fullmatch(path.name) is None:
            continue
        key = path.name.lower()
        if key in members:
            raise ValueError(
                f"duplicate case-insensitive frame name under {directory}: {path.name}"
            )
        members[key] = f"SDSD/{path.relative_to(source_root).as_posix()}"
    return members


def _pair_directories(directory: Path) -> dict[str, Path]:
    pairs: dict[str, Path] = {}
    for path in directory.iterdir():
        if not path.is_dir():
            continue
        key = path.name.lower()
        if _PAIR_NAME.fullmatch(key) is None:
            continue
        if key in pairs:
            raise ValueError(
                f"duplicate case-insensitive pair directory under {directory}: {path.name}"
            )
        pairs[key] = path
    return pairs


def discover_sdsd_root(root: Path) -> tuple[SequenceRecord, ...]:
    records: list[SequenceRecord] = []
    for subset in ("indoor", "outdoor"):
        subset_root = root / subset
        target_root = subset_root / "GT"
        input_candidates = [
            path
            for path in (subset_root / "LQ", subset_root / "input")
            if path.is_dir()
        ]
        if not target_root.is_dir():
            raise ValueError(f"missing SDSD target directory: {target_root}")
        if len(input_candidates) != 1:
            raise ValueError(
                f"SDSD {subset} must have exactly one input role directory (LQ or input)"
            )
        input_root = input_candidates[0]
        input_pairs = _pair_directories(input_root)
        target_pairs = _pair_directories(target_root)
        all_pairs = sorted(set(input_pairs) | set(target_pairs), key=_natural_identity)
        for pair_id in all_pairs:
            missing_role = None
            if pair_id not in input_pairs:
                missing_role = "missing_input_pair_directory"
            elif pair_id not in target_pairs:
                missing_role = "missing_target_pair_directory"
            input_members = (
                _directory_members(input_pairs[pair_id], root)
                if pair_id in input_pairs
                else {}
            )
            target_members = (
                _directory_members(target_pairs[pair_id], root)
                if pair_id in target_pairs
                else {}
            )
            split = (
                "test"
                if pair_id.lower() in SDSD_OFFICIAL_TEST_PAIRS[subset]
                else "train"
            )
            records.append(
                _ordinal_paired_sequence(
                    dataset="SDSD",
                    stratum=subset,
                    split=split,
                    pair_id=pair_id.lower(),
                    input_members=input_members,
                    target_members=target_members,
                    exclusion_reason=missing_role,
                )
            )
    return tuple(records)


def build_inventory(sequence_groups: Iterable[Iterable[SequenceRecord]]) -> Inventory:
    sequences = tuple(
        sorted(
            (sequence for group in sequence_groups for sequence in group),
            key=lambda item: (
                {"SDSD": 0, "DID": 1}.get(item.dataset, 99),
                item.stratum,
                {"train": 0, "test": 1, "unlisted": 2}.get(item.split, 99),
                _natural_identity(item.pair_id),
            ),
        )
    )
    identities = [sequence.stable_key for sequence in sequences]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate source sequence identity")
    return Inventory(sequences)


def write_inventory(inventory: Inventory, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(inventory.to_dict(), indent=2, ensure_ascii=False) + "\n"
    if output.exists():
        observed = output.read_text(encoding="utf-8")
        if observed != payload:
            raise FileExistsError(
                f"refusing to overwrite different inventory: {output}"
            )
        return
    output.write_text(payload, encoding="utf-8")

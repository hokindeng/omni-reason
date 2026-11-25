from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    DATASET_NAME,
    FULL_SAMPLE_COUNT,
    INSTANCE_TORRENT_INFOHASH,
    LICENSE,
    RGB_TORRENT_INFOHASH,
    TASK_ID,
    TASK_NAME,
    TRAIL_HISTORY_FRAMES,
)

INVENTORY_SCHEMA = "task660-phav-rgb-instance-source-inventory/4"
ELIGIBILITY_SCHEMA = "task660-phav-motion-trail-source-eligibility/1"
ELIGIBILITY_CRITERIA = [
    "nonzero_human_pixels",
    "nonzero_outline_pixels",
    "nonzero_visible_causal_trail_pixels",
]
ELIGIBILITY_REASONS = {
    "no_human_pixels",
    "no_outline_pixels",
    "no_visible_trail_pixels",
}
FRAME_PATTERNS = {
    "rgb": re.compile(r"^img_([0-9]+)\.jpg$"),
    "instance": re.compile(r"^instancegt_([0-9]+)\.png$"),
}


def usable_frame_ids(role_ids: dict[str, set[str]], context: str) -> set[str]:
    rgb = role_ids["rgb"]
    instance = role_ids["instance"]
    if not rgb or rgb != instance:
        sizes = {role: len(values) for role, values in role_ids.items()}
        raise ValueError(f"Unpaired PHAV RGB/instance modalities in {context}: {sizes}")
    numeric = sorted(int(value) for value in rgb)
    if numeric != list(range(numeric[0], numeric[0] + len(numeric))):
        raise ValueError(f"Non-contiguous frame IDs in {context}")
    return rgb


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


@dataclass(frozen=True)
class Candidate:
    index: int
    source_id: str
    split: str
    relative_directory: str
    action_label: str
    expected_num_frames: int
    source_group: str

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def stable_key(self) -> str:
        return self.source_id


@dataclass(frozen=True)
class FrameSet:
    frame_ids: tuple[str, ...]
    rgb: tuple[Path, ...]
    instance: tuple[Path, ...]

    @property
    def num_frames(self) -> int:
        return len(self.frame_ids)


class PHAVSource:
    def __init__(
        self,
        source_root: Path,
        inventory_path: Path,
        *,
        expected_inventory_sha256: str | None = None,
        formal: bool = False,
    ):
        self.source_root = source_root
        self.inventory_path = inventory_path
        self.expected_inventory_sha256 = expected_inventory_sha256
        self.formal = formal
        self.inventory_sha256 = file_sha256(inventory_path)
        if (
            expected_inventory_sha256 is not None
            and self.inventory_sha256 != expected_inventory_sha256
        ):
            raise ValueError(
                "Source inventory SHA-256 mismatch: expected "
                f"{expected_inventory_sha256}, got {self.inventory_sha256}"
            )
        self.document = json.loads(inventory_path.read_text(encoding="utf-8"))

    def inventory(self) -> tuple[Candidate, ...]:
        document = self.document
        if not isinstance(document, dict):
            raise ValueError("Source inventory must be a JSON object")
        if document.get("schema") != INVENTORY_SCHEMA:
            raise ValueError(f"Source inventory schema must be {INVENTORY_SCHEMA}")
        if document.get("dataset") != DATASET_NAME:
            raise ValueError(f"Source inventory dataset must be {DATASET_NAME}")
        if document.get("license") != LICENSE:
            raise ValueError(f"Source inventory license must be {LICENSE}")
        eligibility = document.get("source_eligibility")
        if not isinstance(eligibility, dict) or set(eligibility) != {
            "schema",
            "criteria",
            "history_frames",
            "excluded_clips",
        }:
            raise ValueError("Source inventory must bind source eligibility")
        if eligibility["schema"] != ELIGIBILITY_SCHEMA:
            raise ValueError("Unexpected source-eligibility schema")
        if eligibility["criteria"] != ELIGIBILITY_CRITERIA:
            raise ValueError("Unexpected source-eligibility criteria")
        if eligibility["history_frames"] != TRAIL_HISTORY_FRAMES:
            raise ValueError("Source eligibility must use the 15-frame history")
        excluded = eligibility["excluded_clips"]
        if not isinstance(excluded, list):
            raise ValueError("Source eligibility excluded_clips must be a list")
        excluded_ids: list[str] = []
        for position, item in enumerate(excluded):
            if not isinstance(item, dict) or set(item) != {"reason", "source_id"}:
                raise ValueError(
                    f"source_eligibility.excluded_clips[{position}] is invalid"
                )
            if not isinstance(item["source_id"], str) or not item["source_id"]:
                raise ValueError("Excluded source_id must be non-empty")
            if item["reason"] not in ELIGIBILITY_REASONS:
                raise ValueError("Unexpected source-eligibility exclusion reason")
            excluded_ids.append(item["source_id"])
        if excluded_ids != sorted(excluded_ids) or len(excluded_ids) != len(
            set(excluded_ids)
        ):
            raise ValueError("Excluded source IDs must be unique and sorted")
        if self.formal:
            expected_torrents = {
                "rgb_infohash": RGB_TORRENT_INFOHASH,
                "instance_infohash": INSTANCE_TORRENT_INFOHASH,
            }
            if document.get("source_torrents") != expected_torrents:
                raise ValueError(
                    "Formal source inventory must bind the RGB and instance PHAV torrents"
                )
            acquisitions = document.get("source_acquisitions")
            if not isinstance(acquisitions, dict) or set(acquisitions) != {
                "retained_rgb_semantic_flow",
                "instance_extension",
            }:
                raise ValueError("Formal source inventory must bind both acquisitions")
            retained = acquisitions["retained_rgb_semantic_flow"]
            extension = acquisitions["instance_extension"]
            required = {"schema", "manifest_sha256", "group_ids", "archive_count"}
            if not isinstance(retained, dict) or set(retained) != required:
                raise ValueError("Invalid retained source-acquisition binding")
            if not isinstance(extension, dict) or set(extension) != required | {
                "modalities"
            }:
                raise ValueError("Invalid instance source-acquisition binding")
            if retained["schema"] != "task660-phav-selective-acquisition/1":
                raise ValueError("Unexpected retained source-acquisition schema")
            if extension["schema"] != "task660-phav-selective-acquisition/2":
                raise ValueError("Unexpected instance source-acquisition schema")
            for label, acquisition in (
                ("retained", retained),
                ("instance", extension),
            ):
                digest = acquisition["manifest_sha256"]
                if not isinstance(digest, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", digest
                ):
                    raise ValueError(f"Invalid {label} acquisition manifest SHA-256")
                if not isinstance(acquisition["group_ids"], list) or not all(
                    isinstance(value, str) and value
                    for value in acquisition["group_ids"]
                ):
                    raise ValueError(f"Invalid {label} acquisition group IDs")
                if not isinstance(acquisition["archive_count"], int) or isinstance(
                    acquisition["archive_count"], bool
                ):
                    raise ValueError(f"Invalid {label} acquisition archive count")
            if retained["archive_count"] != 3 * len(retained["group_ids"]):
                raise ValueError("Retained acquisition must bind three archives per group")
            if extension["modalities"] != ["instance"]:
                raise ValueError("Instance acquisition must contain only instance archives")
            if extension["archive_count"] != len(extension["group_ids"]):
                raise ValueError("Instance acquisition must bind one archive per group")
            if retained["group_ids"] != extension["group_ids"]:
                raise ValueError("Retained and instance acquisition groups must match")
        clips = document.get("clips")
        if not isinstance(clips, list) or not clips:
            raise ValueError("Source inventory clips must be a non-empty list")

        normalized: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        seen_directories: set[str] = set()
        for position, item in enumerate(clips):
            if not isinstance(item, dict):
                raise ValueError(f"clips[{position}] must be an object")
            required = {
                "source_id",
                "split",
                "relative_directory",
                "action_label",
                "expected_num_frames",
                "source_group",
            }
            if set(item) != required:
                raise ValueError(
                    f"clips[{position}] must contain exactly {sorted(required)}"
                )
            source_id = item["source_id"]
            relative_directory = item["relative_directory"]
            if not isinstance(source_id, str) or not source_id:
                raise ValueError(f"clips[{position}].source_id must be non-empty")
            if source_id in seen_ids:
                raise ValueError(f"Duplicate source_id: {source_id}")
            seen_ids.add(source_id)
            if not isinstance(relative_directory, str) or not relative_directory:
                raise ValueError(
                    f"clips[{position}].relative_directory must be non-empty"
                )
            relative = Path(relative_directory)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe source relative directory: {relative_directory}")
            if relative.as_posix() != relative_directory:
                raise ValueError(
                    f"Non-canonical source relative directory: {relative_directory}"
                )
            if relative_directory in seen_directories:
                raise ValueError(
                    f"Duplicate source relative directory: {relative_directory}"
                )
            seen_directories.add(relative_directory)
            for field in ("split", "action_label", "source_group"):
                if not isinstance(item[field], str) or not item[field]:
                    raise ValueError(f"clips[{position}].{field} must be non-empty")
            frame_count = item["expected_num_frames"]
            if not isinstance(frame_count, int) or isinstance(frame_count, bool):
                raise ValueError(
                    f"clips[{position}].expected_num_frames must be an integer"
                )
            if frame_count < 2:
                raise ValueError(
                    f"clips[{position}].expected_num_frames must be at least 2"
                )
            normalized.append(item)

        overlap = seen_ids & set(excluded_ids)
        if overlap:
            raise ValueError(
                f"Eligible clips overlap source-eligibility exclusions: {sorted(overlap)}"
            )

        if self.formal and len(normalized) < FULL_SAMPLE_COUNT:
            raise ValueError(
                f"Formal source inventory needs at least {FULL_SAMPLE_COUNT} clips, "
                f"got {len(normalized)}"
            )
        if self.formal and any(
            item["action_label"] == "unknown" or item["source_group"] == "extracted"
            for item in normalized
        ):
            raise ValueError(
                "Formal source inventory requires verified action labels and source groups"
            )
        if self.formal:
            observed_groups = sorted(
                {
                    item["source_group"].removeprefix("batch_")
                    for item in normalized
                },
                key=lambda value: (int(value), value),
            )
            retained_groups = document["source_acquisitions"][
                "retained_rgb_semantic_flow"
            ]["group_ids"]
            if retained_groups != observed_groups:
                raise ValueError(
                    "Formal source inventory groups do not match acquisition binding"
                )

        ordered = sorted(
            normalized,
            key=lambda item: (
                hashlib.sha256(item["source_id"].encode("utf-8")).hexdigest(),
                item["source_id"],
            ),
        )
        return tuple(
            Candidate(
                index=index,
                source_id=item["source_id"],
                split=item["split"],
                relative_directory=item["relative_directory"],
                action_label=item["action_label"],
                expected_num_frames=item["expected_num_frames"],
                source_group=item["source_group"],
            )
            for index, item in enumerate(ordered)
        )

    def frame_set(self, candidate: Candidate) -> FrameSet:
        directory = self.source_root / candidate.relative_directory
        if not directory.is_dir():
            raise FileNotFoundError(f"PHAV clip directory not found: {directory}")

        matches: dict[str, dict[str, Path]] = {role: {} for role in FRAME_PATTERNS}
        for path in directory.iterdir():
            if not path.is_file():
                continue
            for role, pattern in FRAME_PATTERNS.items():
                match = pattern.fullmatch(path.name)
                if match is None:
                    continue
                frame_id = match.group(1)
                if frame_id in matches[role]:
                    raise ValueError(
                        f"Duplicate {role} frame ID {frame_id}: {directory}"
                    )
                matches[role][frame_id] = path
                break

        usable = usable_frame_ids(
            {role: set(paths) for role, paths in matches.items()}, candidate.source_id
        )
        frame_ids = tuple(sorted(usable, key=lambda value: (int(value), value)))
        if len(frame_ids) != candidate.expected_num_frames:
            raise ValueError(
                f"Frame count mismatch for {candidate.source_id}: expected "
                f"{candidate.expected_num_frames}, got {len(frame_ids)}"
            )
        return FrameSet(
            frame_ids=frame_ids,
            rgb=tuple(matches["rgb"][value] for value in frame_ids),
            instance=tuple(matches["instance"][value] for value in frame_ids),
        )

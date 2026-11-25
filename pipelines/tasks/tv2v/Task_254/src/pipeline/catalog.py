"""Deterministic ARKitScenes sequence census and sample catalog."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from PIL import Image

from .config import DEFAULT_CONFIG, PipelineConfig

INVENTORY_SCHEMA = "task254-arkitscenes-inventory/1"
SPLIT_ORDER = {"Training": 0, "Validation": 1}


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def timestamp_from_stem(stem: str, *, video_id: str) -> float:
    prefix = f"{video_id}_"
    if not stem.startswith(prefix):
        raise ValueError(f"frame stem {stem!r} does not begin with {prefix!r}")
    value = float(stem[len(prefix) :])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid ARKitScenes timestamp in {stem!r}")
    return value


def balanced_segment_ranges(
    frame_count: int,
    *,
    minimum: int = DEFAULT_CONFIG.minimum_segment_frames,
    maximum: int = DEFAULT_CONFIG.maximum_segment_frames,
) -> tuple[tuple[int, int], ...]:
    """Cover one sequence exactly once using balanced 5--10 second clips."""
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


def locate_frames_dir(raw_root: str | Path, split: str, video_id: str) -> Path:
    root = Path(raw_root)
    candidates = (
        root / split / video_id / f"{video_id}_frames",
        root / "3dod" / split / video_id / f"{video_id}_frames",
        root / video_id / f"{video_id}_frames",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"cannot locate official extracted frames for {split}/{video_id} under {root}"
    )


def frame_stems(frames_dir: Path, folder: str, suffix: str) -> tuple[str, ...]:
    directory = frames_dir / folder
    if not directory.is_dir():
        raise FileNotFoundError(f"missing ARKitScenes asset directory: {directory}")
    stems = tuple(sorted(path.stem for path in directory.glob(f"*{suffix}")))
    if not stems:
        raise ValueError(f"no {suffix} assets in {directory}")
    return stems


def pair_manifest_sha256(stems: Sequence[str]) -> str:
    return _canonical_sha256(list(stems))


def scan_extracted_sequence(
    raw_root: str | Path,
    *,
    split: str,
    video_id: str,
    inspect_all_geometry: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    if split not in SPLIT_ORDER:
        raise ValueError(f"unsupported ARKitScenes split: {split}")
    frames_dir = locate_frames_dir(raw_root, split, video_id)
    rgb = frame_stems(frames_dir, "lowres_wide", ".png")
    depth = frame_stems(frames_dir, "lowres_depth", ".png")
    intrinsics = frame_stems(frames_dir, "lowres_wide_intrinsics", ".pincam")
    rgb_set, depth_set, intrinsics_set = set(rgb), set(depth), set(intrinsics)
    paired = tuple(
        sorted(
            rgb_set & depth_set & intrinsics_set,
            key=lambda stem: (timestamp_from_stem(stem, video_id=video_id), stem),
        )
    )
    timestamps = [timestamp_from_stem(stem, video_id=video_id) for stem in paired]
    if len(timestamps) < 2 or any(left >= right for left, right in pairwise(timestamps)):
        raise ValueError(f"{split}/{video_id} has non-increasing paired timestamps")
    deltas = [right - left for left, right in pairwise(timestamps)]
    geometry_stems = paired if inspect_all_geometry else (paired[0], paired[-1])
    for stem in geometry_stems:
        with Image.open(frames_dir / "lowres_wide" / f"{stem}.png") as image:
            if image.size != (config.width, config.height) or image.mode != "RGB":
                raise ValueError(f"unexpected RGB image contract for {split}/{stem}")
        with Image.open(frames_dir / "lowres_depth" / f"{stem}.png") as image:
            if image.size != (config.width, config.height) or image.mode != "I;16":
                raise ValueError(f"unexpected depth image contract for {split}/{stem}")
    segments = balanced_segment_ranges(
        len(paired),
        minimum=config.minimum_segment_frames,
        maximum=config.maximum_segment_frames,
    )
    return {
        "split": split,
        "video_id": video_id,
        "rgb_frame_count": len(rgb),
        "depth_frame_count": len(depth),
        "intrinsics_frame_count": len(intrinsics),
        "paired_frame_count": len(paired),
        "rgb_pair_completeness": len(paired) / len(rgb),
        "depth_pair_completeness": len(paired) / len(depth),
        "intrinsics_pair_completeness": len(paired) / len(intrinsics),
        "rgb_only_count": len(rgb_set - depth_set),
        "depth_only_count": len(depth_set - rgb_set),
        "intrinsics_only_count": len(intrinsics_set - rgb_set - depth_set),
        "first_frame_stem": paired[0],
        "last_frame_stem": paired[-1],
        "first_timestamp_s": timestamps[0],
        "last_timestamp_s": timestamps[-1],
        "median_delta_s": statistics.median(deltas),
        "derived_median_fps": 1.0 / statistics.median(deltas),
        "pair_manifest_sha256": pair_manifest_sha256(paired),
        "segment_count": len(segments),
    }


def sequence_sort_key(row: dict[str, Any]) -> tuple[int, int, str]:
    split = str(row["split"])
    if split not in SPLIT_ORDER:
        raise ValueError(f"unsupported inventory split: {split}")
    video_id = str(row["video_id"])
    return SPLIT_ORDER[split], int(video_id), video_id


def build_inventory(
    sequence_rows: Iterable[dict[str, Any]],
    *,
    complete_population: bool,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    rows = sorted((dict(row) for row in sequence_rows), key=sequence_sort_key)
    seen: set[tuple[str, str]] = set()
    candidate_index = 0
    for row in rows:
        key = (str(row["split"]), str(row["video_id"]))
        if key in seen:
            raise ValueError(f"duplicate sequence inventory row: {key}")
        seen.add(key)
        if not all(
            float(row[name]) == 1.0
            for name in (
                "rgb_pair_completeness",
                "depth_pair_completeness",
                "intrinsics_pair_completeness",
            )
        ):
            raise ValueError(f"incomplete RGB/depth/intrinsics pairing in {key}")
        segments = balanced_segment_ranges(
            int(row["paired_frame_count"]),
            minimum=config.minimum_segment_frames,
            maximum=config.maximum_segment_frames,
        )
        if int(row["segment_count"]) != len(segments):
            raise ValueError(f"segment count drift in {key}")
        row["candidate_start_index"] = candidate_index
        candidate_index += len(segments)
    split_counts = {
        split: sum(row["split"] == split for row in rows) for split in SPLIT_ORDER
    }
    if complete_population and (
        len(rows) != config.source_sequence_count
        or split_counts != {
            "Training": config.source_training_count,
            "Validation": config.source_validation_count,
        }
    ):
        raise ValueError(
            "complete ARKitScenes inventory must contain 4,498 Training and 549 Validation rows"
        )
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
            "split_csv_sha256": config.upstream_split_csv_sha256,
        },
        "config_sha256": config.digest(),
        "sequence_count": len(rows),
        "split_sequence_counts": split_counts,
        "paired_frame_count": sum(int(row["paired_frame_count"]) for row in rows),
        "candidate_count": candidate_index,
        "sequences": rows,
        "inventory_digest": "",
    }
    inventory["inventory_digest"] = _canonical_sha256(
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
        raise ValueError("unsupported Task 254 inventory schema")
    observed_digest = inventory.get("inventory_digest")
    expected_digest = _canonical_sha256(
        {key: value for key, value in inventory.items() if key != "inventory_digest"}
    )
    if observed_digest != expected_digest:
        raise ValueError("Task 254 inventory digest mismatch")
    if inventory.get("config_sha256") != config.digest():
        raise ValueError("Task 254 inventory/config mismatch")
    rebuilt = build_inventory(
        inventory.get("sequences", []),
        complete_population=bool(inventory.get("complete_population")),
        config=config,
    )
    for name in (
        "complete_population",
        "sequence_count",
        "split_sequence_counts",
        "paired_frame_count",
        "candidate_count",
    ):
        if rebuilt[name] != inventory.get(name):
            raise ValueError(f"Task 254 inventory field drift: {name}")
    if require_complete and not inventory.get("complete_population"):
        raise ValueError("formal generation requires the complete 5,047-sequence inventory")
    if require_raw_identity:
        for row in inventory["sequences"]:
            archive = row.get("source_archive")
            if not isinstance(archive, dict) or not all(
                archive.get(name) for name in ("bytes", "sha256", "etag", "version_id")
            ):
                raise ValueError(
                    f"formal inventory lacks versioned Raw identity for {row['split']}/{row['video_id']}"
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
    split: str
    video_id: str
    segment_index: int
    frame_start: int
    frame_end_exclusive: int
    sequence_row: dict[str, Any]
    raw_root: Path

    @property
    def sample_id(self) -> str:
        return f"Task_254_depth_map_video_rendering_{self.candidate_index:09d}"

    @property
    def num_frames(self) -> int:
        return self.frame_end_exclusive - self.frame_start

    @property
    def frames_dir(self) -> Path:
        return locate_frames_dir(self.raw_root, self.split, self.video_id)

    def paired_stems(self) -> tuple[str, ...]:
        rgb = frame_stems(self.frames_dir, "lowres_wide", ".png")
        depth = frame_stems(self.frames_dir, "lowres_depth", ".png")
        intrinsics = frame_stems(self.frames_dir, "lowres_wide_intrinsics", ".pincam")
        if set(rgb) != set(depth) or set(rgb) != set(intrinsics):
            raise ValueError(f"source pairing drift for {self.split}/{self.video_id}")
        ordered = tuple(
            sorted(
                rgb,
                key=lambda stem: (
                    timestamp_from_stem(stem, video_id=self.video_id),
                    stem,
                ),
            )
        )
        if pair_manifest_sha256(ordered) != self.sequence_row["pair_manifest_sha256"]:
            raise ValueError(f"source pair manifest drift for {self.split}/{self.video_id}")
        return ordered[self.frame_start : self.frame_end_exclusive]

    def source_uri(self, config: PipelineConfig = DEFAULT_CONFIG) -> str:
        stems = self.paired_stems()
        return (
            f"{config.raw_s3_prefix}{self.split}/{self.video_id}.zip"
            f"#frames={stems[0]}..{stems[-1]}"
        )


def catalog(
    inventory: dict[str, Any],
    *,
    raw_root: str | Path,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> list[Candidate]:
    validate_inventory(
        inventory,
        require_complete=False,
        require_raw_identity=False,
        config=config,
    )
    root = Path(raw_root)
    result: list[Candidate] = []
    for row in inventory["sequences"]:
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
                    split=str(row["split"]),
                    video_id=str(row["video_id"]),
                    segment_index=segment_index,
                    frame_start=start,
                    frame_end_exclusive=end,
                    sequence_row=row,
                    raw_root=root,
                )
            )
    if len(result) != int(inventory["candidate_count"]):
        raise ValueError("candidate catalog count does not match inventory")
    if [item.candidate_index for item in result] != list(range(len(result))):
        raise ValueError("candidate inventory is not continuous and zero-based")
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
    if not candidate_indices:
        raise ValueError("--candidate-indices cannot be empty")
    if list(candidate_indices) != sorted(set(candidate_indices)):
        raise ValueError("--candidate-indices must be unique and strictly increasing")
    by_index = {candidate.candidate_index: candidate for candidate in candidates}
    try:
        return [by_index[index] for index in candidate_indices]
    except KeyError as error:
        raise ValueError(f"candidate index outside inventory: {error.args[0]}") from error

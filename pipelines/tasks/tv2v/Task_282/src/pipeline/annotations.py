"""Official EPIC-KITCHENS-100 parsing and deterministic Task 282 census."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import ActionClip, Candidate

ANNOTATION_FILES = {
    "train": "EPIC_100_train.csv",
    "validation": "EPIC_100_validation.csv",
    "test": "EPIC_100_test_timestamps.csv",
}
VIDEO_INFO_FILE = "EPIC_100_video_info.csv"
EXPECTED_SHA256 = {
    "train": "a3a7ef2e397bd8af12bd0496b09d61b1f2c1f3f6e1726fa86af50a27f4855e87",
    "validation": "35f7932ba0a1127a96cac215a98d35398946f343e3cea9ad6688ed17eee9d75d",
    "test": "51760182029740428560d42661d1ac238d8b8878f442412d7ee268732d9af612",
    "video_info": "75fd040f6662cb407b4ca2eed4811ca94df280a1aba00b6bf8a5cd286deff382",
}
EXPECTED_SOURCE_ROWS = {"train": 67_217, "validation": 9_668, "test": 13_092}
EXPECTED_ELIGIBLE_ROWS = dict(EXPECTED_SOURCE_ROWS)
EXPECTED_VIDEO_CANDIDATES = {"train": 495, "validation": 138, "test": 67}
SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}


@dataclass(frozen=True)
class VideoManifestEntry:
    video_id: str
    duration_seconds: float
    fps: float
    width: int
    height: int


@dataclass(frozen=True)
class Action:
    split: str
    narration_id: str
    participant_id: str
    video_id: str
    narration_timestamp: str | None
    start_timestamp: str
    stop_timestamp: str
    start_seconds: float
    stop_seconds: float
    start_frame: int
    stop_frame: int
    narration: str | None
    verb: str | None
    verb_class: int | None
    noun: str | None
    noun_class: int | None
    all_nouns: tuple[str, ...]
    all_noun_classes: tuple[int, ...]


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def parse_timestamp(value: str, *, field: str) -> float:
    if not isinstance(value, str):
        raise TypeError(f"{field}: expected HH:MM:SS(.sss)")
    parts = value.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"{field}: expected HH:MM:SS(.sss)")
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
    except ValueError as exc:
        raise ValueError(f"{field}: invalid timestamp {value!r}") from exc
    if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError(f"{field}: out-of-range timestamp {value!r}")
    return hours * 3600.0 + minutes * 60.0 + seconds


def _required_text(row: Mapping[str, str], key: str, *, context: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: missing {key}")
    return value.strip()


def _required_int(row: Mapping[str, str], key: str, *, context: str) -> int:
    value = _required_text(row, key, context=context)
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{context}: {key} is not an integer") from exc


def _optional_int(row: Mapping[str, str], key: str, *, context: str) -> int | None:
    value = row.get(key)
    if value is None or not value.strip():
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{context}: {key} is not an integer") from exc


def _literal_tuple(
    value: str | None,
    *,
    item_type: type,
    context: str,
) -> tuple[Any, ...]:
    if value is None or not value.strip():
        return ()
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"{context}: invalid list literal") from exc
    if not isinstance(parsed, (list, tuple)) or not all(
        isinstance(item, item_type) for item in parsed
    ):
        raise ValueError(f"{context}: expected a list of {item_type.__name__}")
    return tuple(parsed)


def read_video_manifest(path: str | Path) -> dict[str, VideoManifestEntry]:
    source = Path(path)
    records: dict[str, VideoManifestEntry] = {}
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"video_id", "duration", "fps", "resolution"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{source.name}: missing video manifest columns")
        for line_number, row in enumerate(reader, 2):
            context = f"{source.name}:{line_number}"
            video_id = _required_text(row, "video_id", context=context)
            if Path(video_id).name != video_id or video_id in records:
                raise ValueError(f"{context}: unsafe or duplicate video_id")
            try:
                duration = float(row["duration"])
                fps = float(row["fps"])
                width_text, height_text = row["resolution"].lower().split("x")
                width, height = int(width_text), int(height_text)
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"{context}: invalid video properties") from exc
            if not all(
                math.isfinite(value) and value > 0
                for value in (duration, fps, width, height)
            ):
                raise ValueError(f"{context}: non-positive video properties")
            records[video_id] = VideoManifestEntry(
                video_id=video_id,
                duration_seconds=duration,
                fps=fps,
                width=width,
                height=height,
            )
    if len(records) != 700:
        raise ValueError(
            f"video manifest must contain exactly 700 rows, got {len(records)}"
        )
    return records


def read_actions(path: str | Path, split: str) -> tuple[Action, ...]:
    if split not in SPLIT_ORDER:
        raise ValueError(f"unsupported split {split!r}")
    source = Path(path)
    records: list[Action] = []
    seen: set[str] = set()
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        common = {
            "narration_id",
            "participant_id",
            "video_id",
            "narration_timestamp",
            "start_timestamp",
            "stop_timestamp",
            "start_frame",
            "stop_frame",
        }
        labels = {
            "narration",
            "verb",
            "verb_class",
            "noun",
            "noun_class",
            "all_nouns",
            "all_noun_classes",
        }
        required = common | (labels if split != "test" else set())
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{source.name}: missing annotation columns")
        for line_number, row in enumerate(reader, 2):
            context = f"{source.name}:{line_number}"
            narration_id = _required_text(row, "narration_id", context=context)
            participant_id = _required_text(row, "participant_id", context=context)
            video_id = _required_text(row, "video_id", context=context)
            if (
                Path(video_id).name != video_id
                or not video_id.startswith(participant_id + "_")
                or not narration_id.startswith(video_id + "_")
                or narration_id in seen
            ):
                raise ValueError(f"{context}: inconsistent or duplicate IDs")
            seen.add(narration_id)
            start_timestamp = _required_text(row, "start_timestamp", context=context)
            stop_timestamp = _required_text(row, "stop_timestamp", context=context)
            start_seconds = parse_timestamp(
                start_timestamp, field=f"{context}.start_timestamp"
            )
            stop_seconds = parse_timestamp(
                stop_timestamp, field=f"{context}.stop_timestamp"
            )
            start_frame = _required_int(row, "start_frame", context=context)
            stop_frame = _required_int(row, "stop_frame", context=context)
            if (
                stop_seconds <= start_seconds
                or start_frame < 0
                or stop_frame <= start_frame
            ):
                raise ValueError(f"{context}: invalid action interval")
            narration = row.get("narration", "").strip() or None
            verb = row.get("verb", "").strip() or None
            noun = row.get("noun", "").strip() or None
            verb_class = _optional_int(row, "verb_class", context=context)
            noun_class = _optional_int(row, "noun_class", context=context)
            if split != "test" and any(
                value is None
                for value in (narration, verb, noun, verb_class, noun_class)
            ):
                raise ValueError(f"{context}: labelled split has incomplete labels")
            all_nouns = _literal_tuple(
                row.get("all_nouns"),
                item_type=str,
                context=f"{context}.all_nouns",
            )
            all_noun_classes = _literal_tuple(
                row.get("all_noun_classes"),
                item_type=int,
                context=f"{context}.all_noun_classes",
            )
            if len(all_nouns) != len(all_noun_classes):
                raise ValueError(f"{context}: all_nouns/class lengths differ")
            records.append(
                Action(
                    split=split,
                    narration_id=narration_id,
                    participant_id=participant_id,
                    video_id=video_id,
                    narration_timestamp=(
                        row.get("narration_timestamp", "").strip() or None
                    ),
                    start_timestamp=start_timestamp,
                    stop_timestamp=stop_timestamp,
                    start_seconds=start_seconds,
                    stop_seconds=stop_seconds,
                    start_frame=start_frame,
                    stop_frame=stop_frame,
                    narration=narration,
                    verb=verb,
                    verb_class=verb_class,
                    noun=noun,
                    noun_class=noun_class,
                    all_nouns=all_nouns,
                    all_noun_classes=all_noun_classes,
                )
            )
    if len(records) != EXPECTED_SOURCE_ROWS[split]:
        raise ValueError(
            f"{source.name}: expected {EXPECTED_SOURCE_ROWS[split]} rows, got "
            f"{len(records)}"
        )
    return tuple(records)


def _validate_hashes(annotations_root: Path) -> dict[str, str]:
    observed = {
        split: sha256_file(annotations_root / filename)
        for split, filename in ANNOTATION_FILES.items()
    }
    observed["video_info"] = sha256_file(annotations_root / VIDEO_INFO_FILE)
    if observed != EXPECTED_SHA256:
        raise ValueError(
            "official annotation SHA-256 drift: "
            f"expected {EXPECTED_SHA256}, got {observed}"
        )
    return observed


def _eligible_reason(
    action: Action,
    video: VideoManifestEntry | None,
    config: PipelineConfig,
) -> str | None:
    if video is None:
        return "source_video_missing_from_manifest"
    if action.start_seconds < 0:
        return "negative_action_start"
    if action.stop_seconds > video.duration_seconds + config.manifest_tolerance_seconds:
        return "target_outside_manifest_duration"
    return None


def _action_clip_from_action(action: Action) -> ActionClip:
    if any(
        value is None
        for value in (
            action.narration,
            action.verb,
            action.verb_class,
            action.noun,
            action.noun_class,
        )
    ):
        raise ValueError("formal train/validation action is missing labels")
    return ActionClip(
        narration_id=action.narration_id,
        narration_timestamp=action.narration_timestamp,
        start_timestamp=action.start_timestamp,
        stop_timestamp=action.stop_timestamp,
        start_seconds=action.start_seconds,
        stop_seconds=action.stop_seconds,
        start_frame=action.start_frame,
        stop_frame=action.stop_frame,
        narration=str(action.narration),
        verb=str(action.verb),
        verb_class=int(action.verb_class),
        noun=str(action.noun),
        noun_class=int(action.noun_class),
        all_nouns=action.all_nouns,
        all_noun_classes=action.all_noun_classes,
    )


def _window_for_action(
    action: Action,
    *,
    video: VideoManifestEntry,
    config: PipelineConfig,
) -> tuple[float, float, str, str, float, int, float, float]:
    """Return one fixed-81-frame window ending at the retained clip segment."""
    clip_duration = action.stop_seconds - action.start_seconds
    clip_frames = max(1, round(clip_duration * config.output_fps))
    retained_frames = min(clip_frames, config.maximum_retained_clip_frames)
    if clip_frames <= config.maximum_retained_clip_frames:
        retention_policy = "complete-clip"
        retained_stop = action.stop_seconds
        retained_duration = clip_duration
    else:
        retention_policy = "first-40-normalized-frames"
        retained_duration = retained_frames / config.output_fps
        retained_stop = action.start_seconds + retained_duration

    before_frames = config.input_frames - retained_frames
    if before_frames <= 0:
        raise ValueError("Task 282 retained clip segment must be shorter than Input")
    padded_duration = retained_duration + before_frames / config.output_fps
    window_start = action.start_seconds - before_frames / config.output_fps
    window_stop = retained_stop
    source_limit = max(video.duration_seconds, action.stop_seconds)
    policy = "pre-action-context-to-81"
    if padded_duration > source_limit + config.manifest_tolerance_seconds:
        raise ValueError(
            f"{action.narration_id}: source video is too short for 81-frame padding"
        )
    if window_start < 0:
        window_start = 0.0
        window_stop = padded_duration
        policy = "source-start-shifted-context-to-81"
    if (
        window_start < -1e-9
        or window_start > action.start_seconds
        or window_stop < retained_stop - 1e-9
        or window_stop > source_limit + config.manifest_tolerance_seconds
        or round((window_stop - window_start) * config.output_fps)
        != config.input_frames
    ):
        raise ValueError(f"{action.narration_id}: invalid 81-frame padded window")
    window_start = max(0.0, window_start)
    return (
        window_start,
        window_stop,
        policy,
        retention_policy,
        retained_stop,
        retained_frames,
        action.start_seconds - window_start,
        window_stop - retained_stop,
    )


def _candidate_from_action(
    action: Action,
    *,
    index: int,
    clip_index_in_video: int,
    video: VideoManifestEntry,
    annotation_sha256: str,
    video_info_sha256: str,
    config: PipelineConfig,
) -> Candidate:
    (
        window_start_seconds,
        window_stop_seconds,
        window_start_policy,
        clip_retention_policy,
        retained_clip_stop_seconds,
        retained_action_frames,
        padding_before_seconds,
        padding_after_seconds,
    ) = _window_for_action(action, video=video, config=config)
    return Candidate(
        index=index,
        split=action.split,
        participant_id=action.participant_id,
        video_id=action.video_id,
        clip_index_in_video=clip_index_in_video,
        window_start_seconds=window_start_seconds,
        window_stop_seconds=window_stop_seconds,
        window_start_policy=window_start_policy,
        clip_retention_policy=clip_retention_policy,
        retained_clip_stop_seconds=retained_clip_stop_seconds,
        retained_action_frames=retained_action_frames,
        padding_before_seconds=padding_before_seconds,
        padding_after_seconds=padding_after_seconds,
        action_clip=_action_clip_from_action(action),
        manifest_duration_seconds=video.duration_seconds,
        manifest_fps=video.fps,
        manifest_width=video.width,
        manifest_height=video.height,
        annotation_file=ANNOTATION_FILES[action.split],
        annotation_sha256=annotation_sha256,
        video_info_sha256=video_info_sha256,
    )


def build_candidate_inventory(
    annotations_root: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config.validate()
    root = Path(annotations_root)
    hashes = _validate_hashes(root)
    videos = read_video_manifest(root / VIDEO_INFO_FILE)
    accepted_actions: dict[str, list[Action]] = {split: [] for split in SPLIT_ORDER}
    rejections: list[dict[str, Any]] = []
    missing_narration_timestamps: Counter[str] = Counter()
    for split in SPLIT_ORDER:
        for action in read_actions(root / ANNOTATION_FILES[split], split):
            if action.narration_timestamp is None:
                missing_narration_timestamps[split] += 1
            video = videos.get(action.video_id)
            reason = _eligible_reason(action, video, config)
            if reason is not None:
                rejections.append(
                    {
                        "split": split,
                        "narration_id": action.narration_id,
                        "video_id": action.video_id,
                        "start_seconds": action.start_seconds,
                        "stop_seconds": action.stop_seconds,
                        "reason": reason,
                    }
                )
                continue
            accepted_actions[split].append(action)

    eligible_counts = {split: len(values) for split, values in accepted_actions.items()}
    if eligible_counts != EXPECTED_ELIGIBLE_ROWS:
        raise ValueError(
            "eligible census drift: "
            f"expected {EXPECTED_ELIGIBLE_ROWS}, got {eligible_counts}"
        )
    if rejections:
        raise ValueError(
            f"Task 282 expects zero annotation rejections, got {rejections[:3]}"
        )

    grouped: dict[tuple[str, str], list[Action]] = defaultdict(list)
    for split in ("train", "validation"):
        for action in accepted_actions[split]:
            grouped[(split, action.video_id)].append(action)
    candidate_groups = sorted(
        grouped.items(),
        key=lambda item: (SPLIT_ORDER[item[0][0]], item[0][1]),
    )
    candidates = []
    for (split, video_id), actions in candidate_groups:
        ordered = sorted(
            actions,
            key=lambda item: (item.start_seconds, item.narration_id),
        )
        for clip_index_in_video, action in enumerate(ordered):
            candidates.append(
                _candidate_from_action(
                    action,
                    index=len(candidates),
                    clip_index_in_video=clip_index_in_video,
                    video=videos[video_id],
                    annotation_sha256=hashes[split],
                    video_info_sha256=hashes["video_info"],
                    config=config,
                )
            )
    if len(candidates) != config.expected_full_candidates:
        raise ValueError("formal candidate count differs from frozen Full count")

    accepted_unique_videos = {
        split: len({action.video_id for action in values})
        for split, values in accepted_actions.items()
    }
    if accepted_unique_videos != EXPECTED_VIDEO_CANDIDATES:
        raise ValueError(
            "original-video census drift: "
            f"expected {EXPECTED_VIDEO_CANDIDATES}, got {accepted_unique_videos}"
        )
    rejected_by_split = Counter(row["split"] for row in rejections)
    annotated_action_hours = {
        split: math.fsum(
            action.stop_seconds - action.start_seconds for action in values
        )
        / 3600.0
        for split, values in accepted_actions.items()
    }
    source_video_hours = {
        split: math.fsum(
            videos[video_id].duration_seconds
            for video_id in sorted({action.video_id for action in values})
        )
        / 3600.0
        for split, values in accepted_actions.items()
    }
    inventory: dict[str, Any] = {
        "schema_version": "task282-candidate-inventory/4",
        "task": {"id": config.task_id, "name": config.task_name, "modality": "v2v"},
        "source": {
            "dataset": config.source_dataset,
            "raw_s3_prefix": config.raw_s3_prefix,
            "raw_object_count": 747,
            "raw_bytes": 1_247_146_212_313,
            "source_video_count": len(videos),
            "source_video_bytes": 1_247_065_800_755,
            "annotation_sha256": hashes,
        },
        "selection": {
            "config": config.manifest_dict(),
            "source_rows_by_split": dict(EXPECTED_SOURCE_ROWS),
            "eligible_rows_by_split": eligible_counts,
            "formal_splits": ["train", "validation"],
            "held_out_splits": ["test"],
            "candidate_unit": "one official labelled action clip",
            "source_window_policy": {
                "clip_at_or_below_40_frames": (
                    "retain the complete clip and prepend real source-video context"
                ),
                "clip_above_40_frames": (
                    "retain the first 40 normalized clip frames and prepend real "
                    "source-video context"
                ),
                "source_start_boundary": (
                    "shift unavailable pre-action context after the retained segment "
                    "so the Input still uses 81 real source frames"
                ),
            },
            "formal_candidate_count": len(candidates),
            "formal_action_clip_count": sum(
                candidate.action_clip_count for candidate in candidates
            ),
            "rejected_count": len(rejections),
            "rejected_by_split": dict(rejected_by_split),
            "rejection_reasons": dict(Counter(row["reason"] for row in rejections)),
            "accepted_unique_videos_by_split": accepted_unique_videos,
            "missing_optional_narration_timestamp_by_split": {
                split: missing_narration_timestamps[split] for split in SPLIT_ORDER
            },
            "annotated_action_clip_hours_by_split": annotated_action_hours,
            "original_source_video_hours_by_split": source_video_hours,
            "input_window_hours_by_split": {
                split: math.fsum(
                    candidate.input_duration_seconds
                    for candidate in candidates
                    if candidate.split == split
                )
                / 3600.0
                for split in ("train", "validation")
            },
            "target_output_hours_by_split": {
                split: math.fsum(
                    candidate.output_duration_seconds(config)
                    for candidate in candidates
                    if candidate.split == split
                )
                / 3600.0
                for split in ("train", "validation")
            },
            "complete_clip_count_by_split": {
                split: sum(
                    candidate.normalized_action_frame_count(config)
                    <= config.maximum_retained_clip_frames
                    for candidate in candidates
                    if candidate.split == split
                )
                for split in ("train", "validation")
            },
            "first_40_clip_frames_count_by_split": {
                split: sum(
                    candidate.normalized_action_frame_count(config)
                    > config.maximum_retained_clip_frames
                    for candidate in candidates
                    if candidate.split == split
                )
                for split in ("train", "validation")
            },
            "source_start_shift_count_by_split": {
                split: sum(
                    candidate.window_start_policy
                    == "source-start-shifted-context-to-81"
                    for candidate in candidates
                    if candidate.split == split
                )
                for split in ("train", "validation")
            },
            "deterministic_order": [
                "split:train-before-validation",
                "video_id:lexical",
                "start_seconds:numeric",
                "narration_id:lexical",
            ],
        },
        "candidates": [candidate.inventory_record() for candidate in candidates],
    }
    inventory["candidate_inventory_sha256"] = canonical_sha256(inventory)
    return inventory, rejections


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    dict(row),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
            count += 1
    return count


def load_candidate_inventory(
    path: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], list[Candidate]]:
    config.validate()
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("candidate inventory must be a JSON object")
    digest = value.get("candidate_inventory_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("candidate inventory is missing its SHA-256")
    digest_input = dict(value)
    digest_input.pop("candidate_inventory_sha256")
    if canonical_sha256(digest_input) != digest:
        raise ValueError("candidate inventory SHA-256 mismatch")
    if value.get("schema_version") != "task282-candidate-inventory/4":
        raise ValueError("unsupported candidate inventory schema")
    if value.get("task") != {
        "id": config.task_id,
        "name": config.task_name,
        "modality": "v2v",
    }:
        raise ValueError("candidate inventory task identity mismatch")
    selection = value.get("selection")
    if (
        not isinstance(selection, dict)
        or selection.get("config") != config.manifest_dict()
    ):
        raise ValueError("candidate inventory configuration mismatch")
    raw_candidates = value.get("candidates")
    if not isinstance(raw_candidates, list):
        raise TypeError("candidate inventory candidates must be a list")
    candidates = [Candidate.from_record(item) for item in raw_candidates]
    if len(candidates) != config.expected_full_candidates:
        raise ValueError("candidate inventory does not contain the frozen Full census")
    if [candidate.index for candidate in candidates] != list(range(len(candidates))):
        raise ValueError("candidate inventory indexes are not continuous")
    expected_order = sorted(
        candidates,
        key=lambda item: (
            SPLIT_ORDER[item.split],
            item.video_id,
            item.action_clip.start_seconds,
            item.action_clip.narration_id,
        ),
    )
    if candidates != expected_order:
        raise ValueError("candidate inventory order is not canonical")
    split_counts = Counter(candidate.split for candidate in candidates)
    if split_counts != Counter(
        {
            "train": config.expected_train_candidates,
            "validation": config.expected_validation_candidates,
        }
    ):
        raise ValueError("candidate inventory split counts differ from frozen census")
    action_clip_count = sum(candidate.action_clip_count for candidate in candidates)
    if (
        action_clip_count != config.expected_full_action_clips
        or action_clip_count != len(candidates)
    ):
        raise ValueError("candidate inventory action-clip count differs from census")
    for candidate in candidates:
        clip_frames = candidate.normalized_action_frame_count(config)
        input_frames = candidate.normalized_input_frame_count(config)
        retained_frames = min(clip_frames, config.maximum_retained_clip_frames)
        if input_frames != config.input_frames:
            raise ValueError("candidate Input is not exactly 81 normalized frames")
        if candidate.retained_action_frames != retained_frames:
            raise ValueError("candidate retained clip frame count is inconsistent")
        expected_retention = (
            "complete-clip"
            if clip_frames <= config.maximum_retained_clip_frames
            else "first-40-normalized-frames"
        )
        expected_retained_stop = (
            candidate.action_clip.stop_seconds
            if expected_retention == "complete-clip"
            else candidate.action_clip.start_seconds
            + config.maximum_retained_clip_frames / config.output_fps
        )
        if (
            candidate.clip_retention_policy != expected_retention
            or abs(candidate.retained_clip_stop_seconds - expected_retained_stop) > 1e-6
        ):
            raise ValueError("candidate clip retention policy is inconsistent")
        expected_before_frames = config.input_frames - retained_frames
        if candidate.window_start_policy == "pre-action-context-to-81":
            if (
                abs(
                    candidate.padding_before_seconds * config.output_fps
                    - expected_before_frames
                )
                > 1e-6
                or abs(candidate.padding_after_seconds) > 1e-6
            ):
                raise ValueError("candidate pre-action padding is inconsistent")
        elif (
            candidate.window_start_seconds != 0.0
            or abs(
                (candidate.padding_before_seconds + candidate.padding_after_seconds)
                * config.output_fps
                - expected_before_frames
            )
            > 1e-6
        ):
            raise ValueError("candidate source-start shift is inconsistent")
    inventory_summary = dict(value)
    inventory_summary.pop("candidates")
    return inventory_summary, candidates

"""Safe ABot action-package parsing and frame-aligned Prompt construction."""

from __future__ import annotations

import json
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from . import config


TAR_MEMBERS = (
    "action.json",
    "caption.json",
    "sparse/0/cameras.txt",
    "sparse/0/images.txt",
    "sparse/0/points3D.txt",
)


@dataclass(frozen=True)
class ActionEpisode:
    fps: float
    original_fps: float
    sample_stride: int
    total_frames: int
    start_frame_index: int
    end_frame_index: int
    control_scheme: str
    masks: tuple[tuple[str, ...], ...]
    timestamps: tuple[float, ...]


def _safe_member_name(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts


def load_action_episode(path: Path) -> ActionEpisode:
    """Read action.json without extracting the untrusted TAR package."""
    with tarfile.open(path, "r:*") as archive:
        regular = []
        for member in archive.getmembers():
            if not _safe_member_name(member.name) or not member.isfile():
                raise ValueError(f"unsafe or non-regular TAR member: {member.name}")
            regular.append(member.name)
        if tuple(sorted(regular)) != tuple(sorted(TAR_MEMBERS)):
            raise ValueError("annotations.tar does not match the five-member allowlist")
        handle = archive.extractfile("action.json")
        if handle is None:
            raise ValueError("action.json is unreadable")
        value = json.load(handle)

    required = {
        "fps",
        "original_fps",
        "sample_stride",
        "total_frames",
        "start_frame_index",
        "end_frame_index",
        "control_scheme",
        "frames",
    }
    if not required.issubset(value):
        raise ValueError("action.json is missing required sequence fields")
    frames = value["frames"]
    if not isinstance(frames, list):
        raise ValueError("action.json frames must be an array")
    masks: list[tuple[str, ...]] = []
    timestamps: list[float] = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict) or not isinstance(frame.get("keys"), dict):
            raise ValueError(f"frame {index} has no keys mapping")
        unknown = set(frame["keys"]) - set(config.CONTROL_ORDER)
        if unknown:
            raise ValueError(f"frame {index} has unknown controls: {sorted(unknown)}")
        masks.append(
            tuple(
                key
                for key in config.CONTROL_ORDER
                if bool(frame["keys"].get(key, False))
            )
        )
        timestamps.append(float(frame["timestamp"]))

    result = ActionEpisode(
        fps=float(value["fps"]),
        original_fps=float(value["original_fps"]),
        sample_stride=int(value["sample_stride"]),
        total_frames=int(value["total_frames"]),
        start_frame_index=int(value["start_frame_index"]),
        end_frame_index=int(value["end_frame_index"]),
        control_scheme=str(value["control_scheme"]),
        masks=tuple(masks),
        timestamps=tuple(timestamps),
    )
    if result.fps != config.FPS or result.original_fps != config.FPS:
        raise ValueError("Task 278 requires native 30 fps ABot episodes")
    if result.sample_stride != 1:
        raise ValueError("Task 278 requires sample_stride=1")
    if result.control_scheme != config.EXPECTED_CONTROL_SCHEME:
        raise ValueError("unexpected ABot control scheme")
    if result.total_frames != len(result.masks):
        raise ValueError("action total_frames disagrees with frames array")
    if result.end_frame_index - result.start_frame_index != result.total_frames:
        raise ValueError("action source frame span disagrees with total_frames")
    if result.timestamps:
        origin = result.timestamps[0]
        error = max(
            abs((timestamp - origin) - index / result.fps)
            for index, timestamp in enumerate(result.timestamps)
        )
        if error > 0.00005:
            raise ValueError(f"action timestamps exceed alignment tolerance: {error}")
    return result


def action_category(masks: Iterable[tuple[str, ...]]) -> str:
    union = set().union(*(set(mask) for mask in masks))
    if union & config.LOCOMOTION_KEYS and union & config.ROTATION_KEYS:
        return "combined"
    if union & config.LOCOMOTION_KEYS:
        return "locomotion"
    if union & config.ROTATION_KEYS:
        return "rotation"
    return "other"


def dominant_keys(masks: Iterable[tuple[str, ...]]) -> tuple[str, ...]:
    counts = Counter(masks)
    if not counts:
        return ()
    return min(counts, key=lambda mask: (-counts[mask], mask))


def action_rle(masks: tuple[tuple[str, ...], ...]) -> list[dict[str, Any]]:
    if not masks:
        raise ValueError("cannot encode an empty action timeline")
    segments: list[dict[str, Any]] = []
    start = 0
    previous = masks[0]
    for index in range(1, len(masks)):
        if masks[index] != previous:
            segments.append(
                {
                    "start_frame": start,
                    "end_frame_exclusive": index,
                    "keys": list(previous),
                }
            )
            start = index
            previous = masks[index]
    segments.append(
        {
            "start_frame": start,
            "end_frame_exclusive": len(masks),
            "keys": list(previous),
        }
    )
    return segments


def describe_controls(keys: tuple[str, ...]) -> str:
    if not keys:
        return "no movement or camera-look control is active"
    try:
        descriptions = [config.CONTROL_DESCRIPTIONS[key] for key in keys]
    except KeyError as error:
        raise ValueError(
            f"Prompt has no model-visible meaning for control {error.args[0]}"
        ) from error
    if len(descriptions) == 1:
        return descriptions[0]
    if len(descriptions) == 2:
        return f"{descriptions[0]} and {descriptions[1]}"
    return f"{', '.join(descriptions[:-1])}, and {descriptions[-1]}"


def describe_control_labels(keys: tuple[str, ...]) -> str:
    """Return compact natural-language control names for model-visible Prompts."""
    try:
        labels = [config.CONTROL_DESCRIPTIONS[key].replace(" ", "-") for key in keys]
    except KeyError as error:
        raise ValueError(
            f"Prompt has no model-visible meaning for control {error.args[0]}"
        ) from error
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return f"{', '.join(labels[:-1])}, and {labels[-1]}"


def prompt_for_interval(
    masks: tuple[tuple[str, ...], ...],
    *,
    freeze_start: int,
    freeze_end: int,
) -> str:
    if len(masks) != config.WINDOW_FRAMES:
        raise ValueError("Prompt action timeline must contain exactly 81 frames")
    if not 0 < freeze_start < freeze_end < config.WINDOW_FRAMES:
        raise ValueError("Prompt frozen interval is outside the 81-frame timeline")
    interval_masks = masks[freeze_start:freeze_end]
    if not interval_masks or not all(interval_masks):
        raise ValueError("Prompt frozen interval must have active controls throughout")

    interval_end = freeze_end - 1
    header = (
        f"{config.PROMPT_INTERVAL_PREFIX}{freeze_start:02d}-{interval_end:02d}, "
        "inclusive."
    )
    segments = action_rle(interval_masks)
    if len(segments) == 1:
        segment_keys = tuple(str(key) for key in segments[0]["keys"])
        key_code = "+".join(segment_keys)
        control_label = "control is" if len(segment_keys) == 1 else "controls are"
        key_label = "key" if len(segment_keys) == 1 else "keys"
        controls = describe_control_labels(segment_keys)
        instruction = (
            f"During this interval, the {controls} {control_label} held "
            f"({key_label}: {key_code}), so restore "
            "the missing character, camera, and scene motion."
        )
    else:
        clauses: list[str] = []
        for segment in segments:
            left = freeze_start + int(segment["start_frame"])
            right = freeze_start + int(segment["end_frame_exclusive"]) - 1
            segment_keys = tuple(str(key) for key in segment["keys"])
            key_code = "+".join(segment_keys)
            control_label = (
                "control is" if len(segment_keys) == 1 else "controls are"
            )
            key_label = "key" if len(segment_keys) == 1 else "keys"
            description = describe_control_labels(segment_keys)
            clauses.append(
                f"frames {left:02d}-{right:02d}: the {description} {control_label} "
                f"held ({key_label}: {key_code})"
            )
        instruction = (
            "Use these intended controls during the interval: "
            + "; ".join(clauses)
            + ". Restore the missing character, camera, and scene motion."
        )
    return f"{header} {instruction} {config.PROMPT_PRESERVATION}\n"

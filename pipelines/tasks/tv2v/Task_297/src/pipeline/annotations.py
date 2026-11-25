"""Build and validate the HD-EPIC Task 297 candidate inventory."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .config import (
    ANNOTATION_COMMIT,
    CANDIDATE_SCHEMA,
    MAX_FRAMES,
    MIN_CONTEXT_AFTER,
    MIN_CONTEXT_BEFORE,
    MIN_FRAMES,
    RAW_PREFIX,
    TARGET_FRAMES,
    TASK_ID,
    TASK_NAME,
)
from .models import Candidate


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_digest(value: dict[str, Any], digest_field: str) -> str:
    payload = dict(value)
    payload.pop(digest_field, None)
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def read_frame_counts(path: Path) -> dict[str, int]:
    result: dict[str, int] = {}
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        parts = raw.split()
        if len(parts) != 2 or not parts[0].endswith(".mp4"):
            raise ValueError(f"invalid frames.txt row {line_number}: {raw!r}")
        video_id = parts[0][:-4]
        count = int(parts[1])
        if count <= 0 or video_id in result:
            raise ValueError(f"invalid or duplicate frame count for {video_id}")
        result[video_id] = count
    if not result:
        raise ValueError("frames.txt is empty")
    return result


def _close3(left: Iterable[float], right: Iterable[float], tolerance: float = 1e-7) -> bool:
    a = tuple(float(x) for x in left)
    b = tuple(float(x) for x in right)
    return len(a) == len(b) == 3 and all(abs(x - y) <= tolerance for x, y in zip(a, b))


def select_window(
    primed_frame: int,
    interaction_frame: int,
    source_num_frames: int,
) -> tuple[int, int]:
    if not (0 <= primed_frame <= interaction_frame < source_num_frames):
        raise ValueError("invalid priming/interaction frame order")
    core = interaction_frame - primed_frame + 1
    minimum = core + MIN_CONTEXT_BEFORE + MIN_CONTEXT_AFTER
    if minimum > MAX_FRAMES:
        raise ValueError("long-priming")
    length = min(MAX_FRAMES, max(MIN_FRAMES, TARGET_FRAMES, minimum))
    extra = length - minimum
    before = MIN_CONTEXT_BEFORE + (extra + 1) // 2
    after = MIN_CONTEXT_AFTER + extra // 2
    start = primed_frame - before
    end = interaction_frame + after
    if start < 0:
        end += -start
        start = 0
    if end >= source_num_frames:
        start -= end - source_num_frames + 1
        end = source_num_frames - 1
    if start < 0 or end >= source_num_frames or end - start + 1 != length:
        raise ValueError("source-boundary")
    if primed_frame - start < MIN_CONTEXT_BEFORE:
        raise ValueError("insufficient-before-context")
    if end - interaction_frame < MIN_CONTEXT_AFTER:
        raise ValueError("insufficient-after-context")
    return start, end


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_zip_json(archive: zipfile.ZipFile, member: str) -> dict[str, Any]:
    with archive.open(member) as handle:
        return json.load(handle)


def _numeric_object_id(value: str) -> tuple[int, str]:
    try:
        return (int(value), value)
    except ValueError:
        return (2**63 - 1, value)


def has_interaction_hand(record: Any) -> bool:
    """Return whether the publisher supplies a renderable hand at the event frame."""
    return isinstance(record, dict) and any(side in record for side in ("left", "right"))


def build_inventory(
    *,
    annotations_root: Path,
    frames_file: Path,
    hand_contours_zip: Path,
    endpoint_masks_zip: Path,
    selected_videos: set[str] | None = None,
) -> dict[str, Any]:
    priming = _load_json(annotations_root / "eye-gaze-priming/priming_info.json")
    associations = _load_json(
        annotations_root / "scene-and-object-movements/assoc_info.json"
    )
    mask_info = _load_json(
        annotations_root / "scene-and-object-movements/mask_info.json"
    )
    frame_counts = read_frame_counts(frames_file)
    reasons: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    provisional: list[dict[str, Any]] = []

    def reject(reason: str, identity: str) -> None:
        reasons[reason] += 1
        if len(examples[reason]) < 10:
            examples[reason].append(identity)

    with zipfile.ZipFile(hand_contours_zip) as hand_zip, zipfile.ZipFile(
        endpoint_masks_zip
    ) as endpoint_zip:
        hand_members = set(hand_zip.namelist())
        endpoint_members = set(endpoint_zip.namelist())
        for video_id in sorted(priming):
            if selected_videos is not None and video_id not in selected_videos:
                continue
            participant_id = video_id.split("-", 1)[0]
            hand_member = f"contours_preds/{video_id}.json"
            if video_id not in frame_counts:
                reject("missing-video-frame-count", video_id)
                continue
            if hand_member not in hand_members:
                reject("missing-hand-json", video_id)
                continue
            video_masks = mask_info.get(video_id, {})
            video_associations = associations.get(video_id, {})
            endpoint_owner: dict[str, tuple[str, str, str]] = {}
            for association_id in sorted(video_associations):
                association = video_associations[association_id]
                for track in sorted(
                    association.get("tracks", []),
                    key=lambda item: str(item.get("track_id", "")),
                ):
                    track_id = str(track.get("track_id", ""))
                    for mask_id in track.get("masks", []):
                        owner = (
                            association_id,
                            str(association.get("name", "")).strip(),
                            track_id,
                        )
                        if mask_id in endpoint_owner and endpoint_owner[mask_id] != owner:
                            raise ValueError(f"endpoint mask has multiple owners: {mask_id}")
                        endpoint_owner[mask_id] = owner

            hand_data = _load_zip_json(hand_zip, hand_member)
            for object_id in sorted(priming[video_id], key=_numeric_object_id):
                object_record = priming[video_id][object_id]
                for event_type, event_name in (("start", "pickup"), ("end", "placement")):
                    identity = f"{video_id}:{object_id}:{event_type}"
                    event = object_record.get(event_type)
                    if not isinstance(event, dict):
                        reject("missing-event", identity)
                        continue
                    stats = event.get("prime_stats")
                    if not isinstance(stats, dict):
                        reject("missing-prime-stats", identity)
                        continue
                    primed_frame = int(stats.get("frame_primed", -999))
                    if primed_frame < 0:
                        reject(f"publisher-prime-status-{primed_frame}", identity)
                        continue
                    interaction_frame = int(event.get("frame", -1))
                    if primed_frame > interaction_frame:
                        reject("priming-after-interaction", identity)
                        continue
                    event_location = event.get("3d_location")
                    if not isinstance(event_location, list) or len(event_location) != 3:
                        reject("missing-event-location", identity)
                        continue
                    matches = [
                        mask_id
                        for mask_id, info in video_masks.items()
                        if int(info.get("frame_number", -1)) == interaction_frame
                        and isinstance(info.get("3d_location"), list)
                        and _close3(info["3d_location"], event_location)
                    ]
                    if len(matches) != 1:
                        reject(f"endpoint-join-count-{len(matches)}", identity)
                        continue
                    endpoint_mask_id = matches[0]
                    if endpoint_mask_id not in endpoint_owner:
                        reject("endpoint-without-association", identity)
                        continue
                    association_id, object_name, track_id = endpoint_owner[endpoint_mask_id]
                    if not object_name:
                        reject("empty-object-name", identity)
                        continue
                    endpoint = video_masks[endpoint_mask_id]
                    bbox = endpoint.get("bbox")
                    if (
                        not isinstance(bbox, list)
                        or len(bbox) != 4
                        or not all(math.isfinite(float(value)) for value in bbox)
                        or float(bbox[0]) >= float(bbox[2])
                        or float(bbox[1]) >= float(bbox[3])
                    ):
                        reject("invalid-endpoint-bbox", identity)
                        continue
                    endpoint_member = f"masks/{video_id}/{endpoint_mask_id}.png"
                    if endpoint_member not in endpoint_members:
                        reject("missing-endpoint-png", identity)
                        continue
                    try:
                        start, end = select_window(
                            primed_frame,
                            interaction_frame,
                            frame_counts[video_id],
                        )
                    except ValueError as error:
                        reject(str(error), identity)
                        continue
                    selected_keys = [str(frame) for frame in range(start, end + 1)]
                    if any(key not in hand_data for key in selected_keys):
                        reject("missing-hand-frame-record", identity)
                        continue
                    if not has_interaction_hand(hand_data[str(interaction_frame)]):
                        reject("missing-interaction-hand-mask", identity)
                        continue
                    left = sum("left" in hand_data[key] for key in selected_keys)
                    right = sum("right" in hand_data[key] for key in selected_keys)
                    any_hand = sum(bool(hand_data[key]) for key in selected_keys)
                    gaze_point = stats.get("gaze_point")
                    if not isinstance(gaze_point, list) or len(gaze_point) != 3:
                        reject("missing-gaze-point-3d", identity)
                        continue
                    prime_gap = float(stats.get("prime_gap", float("nan")))
                    if not math.isfinite(prime_gap) or prime_gap < 0:
                        reject("invalid-prime-gap", identity)
                        continue
                    provisional.append(
                        {
                            "video_id": video_id,
                            "participant_id": participant_id,
                            "priming_object_id": str(object_id),
                            "event_type": event_type,
                            "event_name": event_name,
                            "interaction_frame": interaction_frame,
                            "primed_frame": primed_frame,
                            "prime_gap_seconds": prime_gap,
                            "association_id": association_id,
                            "object_name": object_name,
                            "track_id": track_id,
                            "endpoint_mask_id": endpoint_mask_id,
                            "endpoint_bbox": tuple(float(value) for value in bbox),
                            "endpoint_fixture": endpoint.get("fixture"),
                            "endpoint_3d_location": tuple(float(value) for value in event_location),
                            "gaze_point_3d": tuple(float(value) for value in gaze_point),
                            "window_start_frame": start,
                            "window_end_frame": end,
                            "num_frames": end - start + 1,
                            "source_video_num_frames": frame_counts[video_id],
                            "hand_frames_present": end - start + 1,
                            "left_hand_frames": left,
                            "right_hand_frames": right,
                            "any_hand_frames": any_hand,
                            "hand_contours_member": hand_member,
                            "endpoint_mask_member": endpoint_member,
                            "source_video_uri": (
                                f"{RAW_PREFIX}publisher-release/Videos/"
                                f"{participant_id}/{video_id}.mp4"
                            ),
                        }
                    )

    event_order = {"start": 0, "end": 1}
    provisional.sort(
        key=lambda item: (
            item["video_id"].encode("utf-8"),
            item["interaction_frame"],
            event_order[item["event_type"]],
            _numeric_object_id(item["priming_object_id"]),
            item["association_id"],
            item["track_id"],
            item["endpoint_mask_id"],
        )
    )
    candidates = [
        Candidate(index=index, **item).to_dict()
        for index, item in enumerate(provisional)
    ]
    inventory: dict[str, Any] = {
        "schema_version": CANDIDATE_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "source": {
            "dataset": "HD-EPIC",
            "annotation_commit": ANNOTATION_COMMIT,
            "raw_prefix": RAW_PREFIX,
        },
        "policy": {
            "target_frames": TARGET_FRAMES,
            "minimum_frames": MIN_FRAMES,
            "maximum_frames": MAX_FRAMES,
            "minimum_context_before": MIN_CONTEXT_BEFORE,
            "minimum_context_after": MIN_CONTEXT_AFTER,
            "padding": "real-source-frames-only",
            "endpoint_rendering": "exact-annotated-frame-only",
            "interaction_hand_evidence": "publisher-left-or-right-mask-required",
        },
        "summary": {
            "candidate_count": len(candidates),
            "video_count": len({item["video_id"] for item in candidates}),
            "participant_count": len({item["participant_id"] for item in candidates}),
            "pickup_count": sum(item["event_type"] == "start" for item in candidates),
            "placement_count": sum(item["event_type"] == "end" for item in candidates),
            "excluded_event_count": sum(reasons.values()),
            "exclusions": dict(sorted(reasons.items())),
            "exclusion_examples": dict(sorted(examples.items())),
        },
        "candidates": candidates,
        "inventory_digest": "",
    }
    inventory["inventory_digest"] = content_digest(inventory, "inventory_digest")
    return inventory


def write_inventory(inventory: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_inventory(path: Path) -> tuple[dict[str, Any], list[Candidate]]:
    inventory = _load_json(path)
    if inventory.get("schema_version") != CANDIDATE_SCHEMA:
        raise ValueError("unsupported candidate inventory schema")
    if inventory.get("task") != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("candidate inventory task identity mismatch")
    observed = inventory.get("inventory_digest")
    expected = content_digest(inventory, "inventory_digest")
    if observed != expected:
        raise ValueError("candidate inventory digest mismatch")
    raw = inventory.get("candidates")
    if not isinstance(raw, list):
        raise ValueError("candidate inventory candidates must be a list")
    candidates = [Candidate.from_dict(item) for item in raw]
    if [item.index for item in candidates] != list(range(len(candidates))):
        raise ValueError("candidate indexes must be continuous and ordered")
    if len({item.source_sample_id for item in candidates}) != len(candidates):
        raise ValueError("candidate source identities are not unique")
    return inventory, candidates

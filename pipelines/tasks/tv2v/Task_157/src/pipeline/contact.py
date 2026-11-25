"""Stable-anchor contact derivation for VISOR dense interpolations.

VISOR dense masks do not contain per-frame hand-object relations.  This module
therefore accepts only intervals whose adjacent sparse anchors have exactly the
same effective state for both hands.  A propagated positive relation is usable
only when at least one component of its referenced semantic entity remains
adjacent to the relevant hand mask in every frame.  Rendering then includes all
visible components of that entity; it does not guess an unsupported instance ID.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable
import zipfile

import ijson
import numpy as np
from PIL import Image, ImageDraw

from .config import (
    AUDIT_MIDPOINT_WEIGHT_MULTIPLIER,
    AUDIT_SELECTION_SEED,
    DILATION_ITERATIONS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
)

_FRAME_RE = re.compile(r"_frame_(\d+)\.(?:jpg|png)$", re.IGNORECASE)
_GLOVE_NAMES = frozenset(
    {"oven glove", "gloves", "rubber glove", "left glove", "right glove", "glove"}
)
_INVALID = frozenset({None, "none-of-the-above", "inconclusive"})
_NOT_CONTACT = frozenset({"hand-not-in-contact", "glove-not-in-contact"})


@dataclass(frozen=True)
class SemanticEntity:
    class_id: int
    name: str


@dataclass(frozen=True)
class HandState:
    kind: str
    contact: SemanticEntity | None = None
    on_hand_gloves: tuple[SemanticEntity, ...] = ()
    reason: str | None = None


@dataclass
class IntervalAssessment:
    video_id: str
    interpolation_id: str
    start_frame: int
    end_frame: int
    frame_count: int
    subsequence: str | None
    left_state: HandState
    right_state: HandState
    eligible: bool
    rejection_reasons: list[str] = field(default_factory=list)
    frame_adjacency: dict[int, bool] = field(default_factory=dict)
    frame_entity_components: dict[int, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def frame_number(name: str) -> int:
    match = _FRAME_RE.search(name)
    if not match:
        raise ValueError(f"Cannot parse VISOR frame number from {name!r}")
    return int(match.group(1))


def load_json(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.endswith(".json")]
            if len(members) != 1:
                raise ValueError(f"Expected one JSON member in {path}, found {len(members)}")
            with archive.open(members[0]) as binary, io.TextIOWrapper(
                binary, encoding="utf-8"
            ) as text:
                return json.load(text)
    return json.loads(path.read_text(encoding="utf-8"))


def iter_dense_interpolations(path: Path) -> Iterable[list[dict[str, Any]]]:
    """Stream one complete released interpolation at a time from a dense ZIP."""

    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".json")]
        if len(members) != 1:
            raise ValueError(f"Expected one JSON member in {path}, found {len(members)}")
        with archive.open(members[0]) as stream:
            current_id: str | None = None
            current: list[dict[str, Any]] = []
            seen: set[str] = set()
            for frame in ijson.items(
                stream, "video_annotations.item", use_float=True
            ):
                interpolation_id = str(frame["image"]["interpolation"])
                if current_id is None:
                    current_id = interpolation_id
                elif interpolation_id != current_id:
                    if interpolation_id in seen:
                        raise ValueError(
                            f"dense interpolation is not contiguous in {path}: "
                            f"{interpolation_id}"
                        )
                    seen.add(current_id)
                    yield current
                    current_id = interpolation_id
                    current = []
                current.append(frame)
            if current:
                yield current


def load_dense_interpolation(path: Path, interpolation_id: str) -> dict[str, Any]:
    for frames in iter_dense_interpolations(path):
        observed = str(frames[0]["image"]["interpolation"])
        if observed == interpolation_id:
            return {"video_annotations": frames}
    raise ValueError(f"dense interpolation not found: {interpolation_id}")


def _hand_annotation(annotations: list[dict[str, Any]], side: str) -> dict[str, Any] | None:
    found = [item for item in annotations if item.get("name") == f"{side} hand"]
    if len(found) > 1:
        raise ValueError(f"Multiple {side}-hand entities at one sparse anchor")
    return found[0] if found else None


def _hand_named_on_glove(glove: dict[str, Any], side: str) -> bool:
    value = glove.get("on_which_hand")
    if isinstance(value, str):
        return f"{side} hand" in value
    if isinstance(value, list):
        return f"{side} hand" in value
    return False


def resolve_hand_state(frame: dict[str, Any], side: str) -> HandState:
    """Resolve direct or on-hand-glove contact into one comparable semantic state."""

    annotations = frame["annotations"]
    by_id = {item["id"]: item for item in annotations}
    hand = _hand_annotation(annotations, side)
    if hand is None:
        return HandState("absent")

    reference = hand.get("in_contact_object")
    if reference in _INVALID:
        return HandState("invalid", reason=f"{side} hand has {reference!r} relation")
    if reference in _NOT_CONTACT:
        return HandState("not-contact")

    entity = by_id.get(reference)
    if entity is None:
        return HandState("invalid", reason=f"{side} hand references missing entity {reference!r}")

    gloves: list[SemanticEntity] = []
    visited: set[str] = set()
    while entity.get("name") in _GLOVE_NAMES and _hand_named_on_glove(entity, side):
        entity_id = entity["id"]
        if entity_id in visited:
            return HandState("invalid", reason=f"{side} glove relation cycle")
        visited.add(entity_id)
        gloves.append(SemanticEntity(int(entity["class_id"]), str(entity["name"])))
        reference = entity.get("in_contact_object")
        if reference in _INVALID:
            return HandState("invalid", reason=f"{side} on-hand glove has {reference!r} relation")
        if reference in _NOT_CONTACT:
            return HandState("not-contact", on_hand_gloves=tuple(gloves))
        entity = by_id.get(reference)
        if entity is None:
            return HandState("invalid", reason=f"{side} glove references missing entity {reference!r}")

    return HandState(
        "contact",
        contact=SemanticEntity(int(entity["class_id"]), str(entity["name"])),
        on_hand_gloves=tuple(gloves),
    )


def _segments(entity: dict[str, Any]) -> list[list[tuple[float, float]]]:
    result: list[list[tuple[float, float]]] = []
    for segment in entity.get("segments", []):
        if len(segment) >= 3:
            result.append([(float(x), float(y)) for x, y in segment])
    return result


def rasterize(segments: Iterable[list[tuple[float, float]]]) -> np.ndarray:
    image = Image.new("1", (FRAME_WIDTH, FRAME_HEIGHT), 0)
    draw = ImageDraw.Draw(image)
    for polygon in segments:
        draw.polygon(polygon, fill=1)
    return np.array(image, dtype=np.uint8, copy=True)


def dilate_cross(mask: np.ndarray, iterations: int = DILATION_ITERATIONS) -> np.ndarray:
    current = mask.astype(bool, copy=True)
    for _ in range(iterations):
        padded = np.pad(current, 1, mode="constant")
        current = (
            padded[1:-1, 1:-1]
            | padded[:-2, 1:-1]
            | padded[2:, 1:-1]
            | padded[1:-1, :-2]
            | padded[1:-1, 2:]
        )
    return current


def _matching_entities(
    annotations: list[dict[str, Any]], semantic: SemanticEntity
) -> list[dict[str, Any]]:
    return [
        item
        for item in annotations
        if int(item.get("class_id", -1)) == semantic.class_id and item.get("name") == semantic.name
    ]


def _effective_hand_mask(
    annotations: list[dict[str, Any]], side: str, state: HandState
) -> np.ndarray | None:
    hand = _hand_annotation(annotations, side)
    if hand is None:
        return None
    mask = rasterize(_segments(hand))
    for glove in state.on_hand_gloves:
        glove_entities = _matching_entities(annotations, glove)
        if not glove_entities:
            return None
        glove_segments = [segment for entity in glove_entities for segment in _segments(entity)]
        adjacent: list[list[tuple[float, float]]] = []
        hand_dilated = dilate_cross(mask)
        for component in glove_segments:
            component_mask = rasterize([component])
            if np.any(hand_dilated & dilate_cross(component_mask)):
                adjacent.append(component)
        if not adjacent:
            return None
        mask |= rasterize(adjacent)
    return mask


def adjacent_object_mask(
    annotations: list[dict[str, Any]], hand_mask: np.ndarray, semantic: SemanticEntity
) -> np.ndarray | None:
    """Select only semantic-object components adjacent under the official HOS rule."""

    entities = _matching_entities(annotations, semantic)
    if not entities:
        return None
    hand_dilated = dilate_cross(hand_mask)
    selected: list[list[tuple[float, float]]] = []
    for entity in entities:
        for component in _segments(entity):
            component_mask = rasterize([component])
            if np.any(hand_dilated & dilate_cross(component_mask)):
                selected.append(component)
    return rasterize(selected) if selected else None


def semantic_entity_mask(
    annotations: list[dict[str, Any]], semantic: SemanticEntity
) -> np.ndarray | None:
    """Return every visible component of the referenced VISOR semantic entity."""

    entities = _matching_entities(annotations, semantic)
    if not entities:
        return None
    segments = [component for entity in entities for component in _segments(entity)]
    return rasterize(segments) if segments else None


def derive_frame_masks(
    annotations: list[dict[str, Any]], left_state: HandState, right_state: HandState
) -> dict[str, np.ndarray]:
    """Return the three frozen render layers for one accepted dense frame."""

    shape = (FRAME_HEIGHT, FRAME_WIDTH)
    object_mask = np.zeros(shape, dtype=np.uint8)
    hand_masks: dict[str, np.ndarray] = {}
    for side, state in (("left", left_state), ("right", right_state)):
        hand_mask = _effective_hand_mask(annotations, side, state)
        if hand_mask is None:
            hand_mask = np.zeros(shape, dtype=np.uint8)
        hand_masks[side] = hand_mask
        if state.kind == "contact" and state.contact is not None and np.any(hand_mask):
            adjacent = adjacent_object_mask(annotations, hand_mask, state.contact)
            if adjacent is None:
                raise ValueError(f"Accepted frame lost {side}-hand object adjacency")
            entity_mask = semantic_entity_mask(annotations, state.contact)
            if entity_mask is None:
                raise ValueError(f"Accepted frame lost {side}-hand semantic entity")
            object_mask |= entity_mask
    return {
        "object": object_mask,
        "left_hand": hand_masks["left"],
        "right_hand": hand_masks["right"],
    }


def _dense_intervals(dense_frames: list[dict[str, Any]]) -> dict[tuple[int, int], list[dict[str, Any]]]:
    """Rebuild interval boundaries deterministically from each interpolation's frames.

    This reproduces the non-missing-anchor part of the official correction script
    without its in-place mutation or random entity keys.  P02_01 and P03_14 need
    additional sparse-anchor insertion and are excluded by the source inventory.
    """

    by_interpolation: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for frame in dense_frames:
        image = frame["image"]
        key = (str(image["video"]), str(image["interpolation"]))
        by_interpolation.setdefault(key, []).append(frame)
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for frames in by_interpolation.values():
        frames.sort(key=lambda item: frame_number(item["image"]["name"]))
        key = (
            frame_number(frames[0]["image"]["name"]),
            frame_number(frames[-1]["image"]["name"]),
        )
        if key in grouped:
            raise ValueError(f"multiple dense interpolations share anchor pair {key}")
        grouped[key] = frames
    return grouped


def assess_intervals(sparse: dict[str, Any], dense: dict[str, Any]) -> list[IntervalAssessment]:
    sparse_frames = sorted(
        sparse["video_annotations"], key=lambda item: frame_number(item["image"]["name"])
    )
    dense_by_anchors = _dense_intervals(dense["video_annotations"])
    assessments: list[IntervalAssessment] = []

    for start, end in zip(sparse_frames, sparse_frames[1:]):
        start_number = frame_number(start["image"]["name"])
        end_number = frame_number(end["image"]["name"])
        dense_frames = dense_by_anchors.get((start_number, end_number))
        if dense_frames is None:
            continue
        video_id = str(start["image"]["video"])
        interpolation_id = str(dense_frames[0]["image"]["interpolation"])
        left_start = resolve_hand_state(start, "left")
        right_start = resolve_hand_state(start, "right")
        left_end = resolve_hand_state(end, "left")
        right_end = resolve_hand_state(end, "right")
        reasons: list[str] = []

        if start["image"].get("subsequence") != end["image"].get("subsequence"):
            reasons.append("crosses_subsequence_boundary")
        if left_start != left_end or right_start != right_end:
            reasons.append("sparse_anchor_contact_state_flip")
        if left_start.kind == "invalid" or right_start.kind == "invalid":
            reasons.append("invalid_sparse_anchor_relation")

        assessment = IntervalAssessment(
            video_id=video_id,
            interpolation_id=interpolation_id,
            start_frame=start_number,
            end_frame=end_number,
            frame_count=len(dense_frames),
            subsequence=start["image"].get("subsequence"),
            left_state=left_start,
            right_state=right_start,
            eligible=False,
            rejection_reasons=reasons,
        )
        dense_numbers = [frame_number(item["image"]["name"]) for item in dense_frames]
        if dense_numbers != list(range(start_number, end_number + 1)):
            reasons.append("dense_frame_sequence_not_contiguous")
        if reasons:
            assessments.append(assessment)
            continue

        for dense_frame in dense_frames:
            number = frame_number(dense_frame["image"]["name"])
            annotations = dense_frame["annotations"]
            frame_ok = True
            active_semantics: set[SemanticEntity] = set()
            for side, state in (("left", left_start), ("right", right_start)):
                if state.kind != "contact":
                    continue
                if state.contact is not None:
                    active_semantics.add(state.contact)
                hand_mask = _effective_hand_mask(annotations, side, state)
                if hand_mask is None or state.contact is None:
                    frame_ok = False
                    break
                if adjacent_object_mask(annotations, hand_mask, state.contact) is None:
                    frame_ok = False
                    break
            assessment.frame_adjacency[number] = frame_ok
            assessment.frame_entity_components[number] = sum(
                len(_segments(entity))
                for semantic in active_semantics
                for entity in _matching_entities(annotations, semantic)
            )

        if assessment.frame_adjacency and not all(assessment.frame_adjacency.values()):
            reasons.append("dense_contact_track_or_adjacency_missing")
        if len(assessment.frame_adjacency) != len(dense_frames):
            reasons.append("dense_frame_assessment_incomplete")
        assessment.eligible = not reasons
        assessments.append(assessment)

    return assessments


def assess_intervals_file(
    sparse: dict[str, Any], dense_path: Path
) -> list[IntervalAssessment]:
    """Assess a dense release without materializing its full JSON in memory."""

    sparse_frames = sorted(
        sparse["video_annotations"],
        key=lambda item: frame_number(item["image"]["name"]),
    )
    sparse_pairs = {
        (
            frame_number(start["image"]["name"]),
            frame_number(end["image"]["name"]),
        ): (start, end)
        for start, end in zip(sparse_frames, sparse_frames[1:])
    }
    assessments: list[IntervalAssessment] = []
    seen_pairs: set[tuple[int, int]] = set()
    for dense_frames in iter_dense_interpolations(dense_path):
        numbers = [frame_number(item["image"]["name"]) for item in dense_frames]
        pair = (min(numbers), max(numbers))
        if pair in seen_pairs:
            raise ValueError(f"multiple dense interpolations share anchor pair {pair}")
        seen_pairs.add(pair)
        sparse_pair = sparse_pairs.get(pair)
        if sparse_pair is None:
            continue
        result = assess_intervals(
            {"video_annotations": list(sparse_pair)},
            {"video_annotations": dense_frames},
        )
        if len(result) != 1:
            raise ValueError(f"failed to assess dense anchor pair {pair}")
        assessments.append(result[0])
    return sorted(
        assessments,
        key=lambda item: (item.start_frame, item.interpolation_id),
    )


def weighted_audit_sample(
    assessments: list[IntervalAssessment], sample_size: int, seed: str = AUDIT_SELECTION_SEED
) -> list[dict[str, Any]]:
    """Select frames reproducibly, with greater probability near anchor midpoints."""

    ranked: list[tuple[float, dict[str, Any]]] = []
    for interval in assessments:
        if not interval.eligible:
            continue
        span = max(interval.end_frame - interval.start_frame, 1)
        for number in sorted(interval.frame_adjacency):
            # Sparse anchors are direct annotations.  The audit targets the derived
            # interior, where interpolation error is largest.
            if number in (interval.start_frame, interval.end_frame):
                continue
            position = (number - interval.start_frame) / span
            midpoint = 1.0 - abs(2.0 * position - 1.0)
            weight = 1.0 + AUDIT_MIDPOINT_WEIGHT_MULTIPLIER * midpoint
            digest = hashlib.sha256(
                f"{seed}|{interval.video_id}|{interval.interpolation_id}|{number}".encode("utf-8")
            ).digest()
            uniform = (int.from_bytes(digest[:8], "big") + 1) / ((1 << 64) + 1)
            score = -math.log(uniform) / weight
            ranked.append(
                (
                    score,
                    {
                        "video_id": interval.video_id,
                        "interpolation_id": interval.interpolation_id,
                        "frame_number": number,
                        "anchor_start": interval.start_frame,
                        "anchor_end": interval.end_frame,
                        "normalized_anchor_position": round(position, 8),
                        "midpoint_weight": round(weight, 8),
                    },
                )
            )
    if len(ranked) < sample_size:
        raise ValueError(f"Only {len(ranked)} eligible frames are available; need {sample_size}")
    return [item for _, item in sorted(ranked, key=lambda pair: pair[0])[:sample_size]]

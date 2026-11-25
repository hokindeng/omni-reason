"""Deterministic risk-stratified Gate B selection for Task 297."""

from __future__ import annotations

import hashlib
import json
import statistics
from typing import Any, Callable

from .models import Candidate, is_internal_object_label


def _bbox_area(candidate: Candidate) -> float:
    x0, y0, x1, y1 = candidate.endpoint_bbox
    return (x1 - x0) * (y1 - y0)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def select_validation_candidates(
    candidates: list[Candidate],
    inventory_digest: str,
) -> dict[str, Any]:
    """Select eight unique source-backed risk cases from eligible candidates."""
    if len(candidates) < 8:
        raise ValueError("at least eight candidates are required")
    selected: list[tuple[str, str, Candidate]] = []
    selected_indexes: set[int] = set()

    def choose(
        stratum: str,
        rationale: str,
        eligible: Callable[[Candidate], bool],
        score: Callable[[Candidate], tuple[Any, ...]],
        *,
        diversify: bool = False,
    ) -> None:
        options = [
            candidate
            for candidate in candidates
            if candidate.index not in selected_indexes and eligible(candidate)
        ]
        if not options:
            raise ValueError(f"no unused candidate for validation stratum {stratum}")
        used_participants = {item.participant_id for _, _, item in selected}
        candidate = min(
            options,
            key=lambda item: (
                *((item.participant_id in used_participants,) if diversify else ()),
                *score(item),
                item.index,
            ),
        )
        selected.append((stratum, rationale, candidate))
        selected_indexes.add(candidate.index)

    choose(
        "source-boundary",
        "window shifted against a recording boundary",
        lambda item: (
            item.window_start_frame == 0
            or item.window_end_frame == item.source_video_num_frames - 1
        ),
        lambda item: (item.num_frames,),
    )
    choose(
        "lowest-hand-coverage",
        "lowest eligible publisher hand coverage with event-frame evidence",
        lambda item: True,
        lambda item: (
            item.any_hand_frames,
            item.left_hand_frames + item.right_hand_frames,
        ),
    )
    choose(
        "smallest-endpoint",
        "small endpoint-mask and legibility pressure",
        lambda item: True,
        lambda item: (_bbox_area(item),),
    )
    choose(
        "largest-endpoint",
        "large endpoint-mask and overlay-occlusion pressure",
        lambda item: True,
        lambda item: (-_bbox_area(item),),
    )
    largest_endpoint = selected[-1][2]
    choose(
        "maximum-window-pickup",
        "96-frame pickup with the longest retained priming core",
        lambda item: item.event_type == "start" and item.num_frames == 96,
        lambda item: (-item.prime_gap_seconds,),
        diversify=True,
    )
    choose(
        "maximum-window-placement",
        "96-frame placement with the longest retained priming core",
        lambda item: item.event_type == "end" and item.num_frames == 96,
        lambda item: (-item.prime_gap_seconds,),
        diversify=True,
    )

    areas = [_bbox_area(item) for item in candidates]
    median_area = statistics.median(areas)
    median_gap = statistics.median(item.prime_gap_seconds for item in candidates)

    def typical_score(item: Candidate) -> tuple[float, float, int]:
        return (
            abs(_bbox_area(item) - median_area),
            abs(item.prime_gap_seconds - median_gap),
            -item.any_hand_frames,
        )

    choose(
        "adjacent-associated-object",
        "nearest later event in the same recording with a different source association",
        lambda item: (
            item.video_id == largest_endpoint.video_id
            and item.association_id != largest_endpoint.association_id
            and item.object_name != largest_endpoint.object_name
            and item.interaction_frame > largest_endpoint.interaction_frame
            and item.window_start_frame <= largest_endpoint.window_end_frame
        ),
        lambda item: (item.interaction_frame - largest_endpoint.interaction_frame,),
    )
    choose(
        "internal-label-regression",
        "exact Gate C defect when available; otherwise an internal-label fallback",
        lambda item: is_internal_object_label(item.object_name),
        lambda item: (item.index != 4167, *typical_score(item)),
    )

    output: dict[str, Any] = {
        "schema_version": "task297-validation-selection/1",
        "candidate_inventory_digest": inventory_digest,
        "selection_count": len(selected),
        "selections": [
            {
                "stratum": stratum,
                "rationale": rationale,
                "sample_index": candidate.index,
                "sample_id": candidate.sample_id,
                "video_id": candidate.video_id,
                "participant_id": candidate.participant_id,
                "event_name": candidate.event_name,
                "object_name": candidate.object_name,
                "num_frames": candidate.num_frames,
                "primed_frame": candidate.primed_frame,
                "interaction_frame": candidate.interaction_frame,
                "any_hand_frames": candidate.any_hand_frames,
                "endpoint_bbox_area": round(_bbox_area(candidate), 5),
            }
            for stratum, rationale, candidate in selected
        ],
        "selection_digest": "",
    }
    payload = dict(output)
    payload.pop("selection_digest")
    output["selection_digest"] = hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()
    return output

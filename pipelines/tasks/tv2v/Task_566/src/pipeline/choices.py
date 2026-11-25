"""Deterministic multiple-choice construction for Task 566."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .config import CHOICE_POLICY, OPTION_LABELS, normalize_caption


def _source_sample_id(record: dict[str, Any]) -> str:
    return f"{record['video_id']}@{record['source_start']}..{record['source_end']}"


def _stable_rank(correct: dict[str, Any], candidate: dict[str, Any]) -> str:
    payload = "\0".join(
        [
            CHOICE_POLICY,
            _source_sample_id(correct),
            _source_sample_id(candidate),
            normalize_caption(candidate["caption"]),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_choice_set(
    candidates: list[dict[str, Any]], ordinal: int
) -> dict[str, Any]:
    """Choose three stable, length-near negatives and one exact correct caption."""

    if ordinal < 0 or ordinal >= len(candidates):
        raise ValueError("choice ordinal is outside the candidate inventory")
    if len(candidates) < len(OPTION_LABELS):
        raise ValueError("choice construction requires at least four candidates")
    correct = candidates[ordinal]
    correct_caption = normalize_caption(correct["caption"])
    correct_source = _source_sample_id(correct)
    pool: list[tuple[int, str, dict[str, Any], str]] = []
    seen = {correct_caption}
    for candidate in candidates:
        if candidate["ordinal"] == ordinal or _source_sample_id(candidate) == correct_source:
            continue
        caption = normalize_caption(candidate["caption"])
        if caption in seen:
            continue
        seen.add(caption)
        pool.append(
            (
                abs(len(caption) - len(correct_caption)),
                _stable_rank(correct, candidate),
                candidate,
                caption,
            )
        )
    pool.sort(key=lambda item: (item[0], item[1]))
    if len(pool) < len(OPTION_LABELS) - 1:
        raise ValueError("not enough unique distractor captions")
    selected = pool[: len(OPTION_LABELS) - 1]
    correct_index = ordinal % len(OPTION_LABELS)
    options: list[dict[str, Any]] = []
    distractor_index = 0
    for index, label in enumerate(OPTION_LABELS):
        if index == correct_index:
            record = correct
            caption = correct_caption
            is_correct = True
        else:
            _, _, record, caption = selected[distractor_index]
            distractor_index += 1
            is_correct = False
        options.append(
            {
                "label": label,
                "text": caption,
                "caption_sha256": hashlib.sha256(
                    caption.encode("utf-8")
                ).hexdigest(),
                "source_ordinal": record["ordinal"],
                "source_sample_id": _source_sample_id(record),
                "is_correct": is_correct,
            }
        )
    canonical = json.dumps(
        options, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "policy": CHOICE_POLICY,
        "options": options,
        "correct_option_label": OPTION_LABELS[correct_index],
        "choice_set_sha256": hashlib.sha256(canonical).hexdigest(),
    }

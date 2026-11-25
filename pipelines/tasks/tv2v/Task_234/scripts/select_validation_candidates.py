#!/usr/bin/env python3
"""Select deterministic annotation-risk candidates for Task 234 Gate B."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.models import Candidate  # noqa: E402
from src.pipeline.source import load_candidates  # noqa: E402


FROZEN_GATE_B_VIDEO_IDS = ("279", "107", "2", "4", "2479", "417", "5", "78496")
FROZEN_GATE_B_TARGETS = (
    "realized-fall-off-table",
    "matched-almost-fall-negative",
    "explicit-pretending",
    "failure-or-nonoccurrence",
    "realized-stack-collapse",
    "matched-stack-does-not-collapse",
    "ordinary-manipulation",
    "second-realized-fall-source-diversity",
)


def strata(candidate: Candidate) -> set[str]:
    text = candidate.official_template.lower()
    result = {f"split-{candidate.split}"}
    if text.startswith("pretending") or "pretending" in text:
        result.add("explicit-pretending")
    failure_tokens = (
        "failing",
        "trying but failing",
        "nothing happens",
        "does not fit",
        "doesn't stick",
    )
    if any(token in text for token in failure_tokens):
        result.add("failure-or-nonoccurrence")
    if "almost falls off but doesn't" in text:
        result.add("matched-almost-fall-negative")
    if any(token in text for token in ("falls", "falling", "falls off", "falls down")):
        result.add("fall-consequence")
    consequence_tokens = (
        "collapses",
        "spilling",
        "overflows",
        "breaks",
        "tearing into two",
    )
    if any(token in text for token in consequence_tokens):
        result.add("irreversible-consequence")
    if len(result) == 1:
        result.add("ordinary-manipulation")
    return result


def _matches(candidate: Candidate, selector: str) -> bool:
    text = candidate.official_template.lower()
    if selector == "realized-fall-off-table":
        return "pushing [something] so that it falls off the table" in text
    if selector == "matched-almost-fall-negative":
        return "pushing [something] so that it almost falls off but doesn't" in text
    if selector == "explicit-pretending":
        return text.startswith("pretending")
    if selector == "failure-or-nonoccurrence":
        return any(
            token in text
            for token in ("failing", "nothing happens", "does not fit", "doesn't stick")
        )
    if selector == "realized-stack-collapse":
        return "poking a stack of [something] so the stack collapses" in text
    if selector == "matched-stack-does-not-collapse":
        return "poking a stack of [something] without the stack collapsing" in text
    if selector == "ordinary-manipulation":
        return "moving [something] down" == text
    if selector == "second-realized-fall-source-diversity":
        return "pushing [something] so that it falls off the table" in text
    raise ValueError(f"unknown selector: {selector}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete-source", action="store_true")
    args = parser.parse_args()
    inventory, candidates = load_candidates(
        args.raw_root,
        require_complete_source=args.require_complete_source,
        require_videos=False,
    )
    by_video_id = {candidate.video_id: candidate for candidate in candidates}
    selected: list[Candidate] = []
    covered: set[str] = set()
    for video_id, target in zip(
        FROZEN_GATE_B_VIDEO_IDS, FROZEN_GATE_B_TARGETS, strict=True
    ):
        candidate = by_video_id.get(video_id)
        if candidate is None:
            raise ValueError(f"frozen Gate B video ID is absent: {video_id}")
        if not _matches(candidate, target):
            raise ValueError(
                f"frozen Gate B video {video_id} no longer matches stratum {target}"
            )
        selected.append(candidate)
        covered.update(strata(candidate))
        covered.add(target)
    value = {
        "schema_version": "task234-gate-b-selection-proposal/1",
        "source_inventory_sha256": inventory["candidate_inventory_sha256"],
        "target_strata": list(FROZEN_GATE_B_TARGETS),
        "covered_strata": sorted(covered),
        "samples": [
            {**candidate.inventory_record(), "strata": sorted(strata(candidate))}
            for candidate in selected
        ],
        "status": (
            "PASS"
            if all(target in covered for target in FROZEN_GATE_B_TARGETS)
            else "FAIL"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(value, ensure_ascii=False, sort_keys=True))
    return 0 if value["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

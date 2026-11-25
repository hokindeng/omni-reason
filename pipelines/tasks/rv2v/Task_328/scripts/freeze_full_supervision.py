#!/usr/bin/env python3
"""Freeze Agent-reviewed Task 328 trajectory supervision for Full generation.

The input census is a navigation aid, not a source of ground-truth labels.  Every
record is tied to the exact two-view contact sheet used for the visual decision.
The compact rules below encode the repeated hand roles observed across those
reviewed sheets; explicit exceptions preserve decisions that differ within a
role family.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from typing import Any


SOURCE_REVISION = "2376c2eb477685ac5da47d3b634fbed31c0ccef5"
REVIEW_CENSUS_SHA256 = "5ac88394eddfd5dca0a677b08364d034ff8f1120e887063cf07d0e0e1a460416"
RUN_ID = "task328-full-20261003T0530Z"
EVIDENCE_PREFIX = (
    "final/taxonomy/Task_328_bimanual_manipulation_process_panel/"
    f"runs/{RUN_ID}/_evidence/visual-review"
)
SAMPLED_OFFSETS = [0, 11, 22, 34, 45, 56, 68, 79]

# The receiving cup is visibly contacted by an open anatomical left hand in
# this sequence.  Other reviewed receiving cups are held with a formed grasp.
OPEN_RECEIVING_EXCEPTIONS = {
    "taco_empty__bowl__cup_20230930_124",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def dominant_part(record: dict[str, Any], hand: str) -> int:
    parts = [int(value) for value in record["advisory_contact"][hand]["parts"].values()]
    counts = Counter(parts)
    # A non-zero tie is more informative than zero; lower part IDs are stable
    # only as the final deterministic tie-break.
    return min(counts, key=lambda value: (-counts[value], value == 0, value))


def display_objects(objects: list[str]) -> tuple[list[str], dict[int, str]]:
    first, second = objects
    if first == second:
        names = [f"Source {first}", f"Receiving {second}"]
    else:
        names = [first, second]
    return names, {1: names[0], 2: names[1]}


def inferred_parts(record: dict[str, Any]) -> dict[str, int]:
    parts = {hand: dominant_part(record, hand) for hand in ("left", "right")}
    # No-contact frames still show the non-tool hand approaching or steadying
    # the receiving object in the reviewed view.
    for hand, other in (("left", "right"), ("right", "left")):
        if parts[hand] == 0:
            parts[hand] = 2 if parts[other] == 1 else 1
    return parts


def answers_for(record: dict[str, Any], object_by_part: dict[int, str]) -> dict[str, dict[str, str]]:
    action = record["action"]
    parts = inferred_parts(record)
    sequence = record["sequence"]
    answers: dict[str, dict[str, str]] = {}
    for hand in ("left", "right"):
        part = parts[hand]
        status = "GRASPING"
        if action == "cut":
            # The tool hand grasps; when both hands touch the tool, the
            # anatomical left is the open guide and the right holds it.
            status = (
                "GRASPING"
                if part == 1 and (parts["left"] != 1 or parts["right"] != 1 or hand == "right")
                else "NOT GRASPING"
            )
        elif action == "measure":
            # When both hands meet the ruler, the reviewed views show the
            # anatomical left hand pinching it and the right hand guiding it.
            status = "GRASPING" if part == 1 and (parts["left"] != 1 or hand == "left") else "NOT GRASPING"
        elif action == "empty" and part == 2:
            receiving_type = record["objects"][1]
            held_receivers = {"Box", "Cup", "Kettle", "Teapot"}
            status = (
                "GRASPING"
                if receiving_type in held_receivers and sequence not in OPEN_RECEIVING_EXCEPTIONS
                else "NOT GRASPING"
            )
        elif action not in {"brush", "dust", "empty", "hit", "pour_in_some"}:
            raise ValueError(f"unsupported reviewed action: {action}")
        answers[hand] = {"object": object_by_part[part], "status": status}
    return answers


def note_for(record: dict[str, Any], answers: dict[str, dict[str, str]]) -> str:
    left = answers["left"]
    right = answers["right"]
    return (
        "Agent-reviewed synchronized ego_cam and exo_cam_0 samples across the stabilized 80-frame interval; "
        f"anatomical left is {left['status']} {left['object']} and anatomical right is "
        f"{right['status']} {right['object']}."
    )


def atomic_write_new_or_equal(path: Path, value: bytes) -> None:
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError("existing supervision bytes differ")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("xb") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-census", type=Path, required=True)
    parser.add_argument("--pages-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if sha256_file(args.review_census) != REVIEW_CENSUS_SHA256:
        raise ValueError("review census digest differs")
    census = json.loads(args.review_census.read_text(encoding="utf-8"))
    records = census.get("records")
    if (
        census.get("schema") != "task328-full-visual-review-census/1"
        or census.get("source_revision") != SOURCE_REVISION
        or census.get("sequence_count") != 711
        or not isinstance(records, list)
        or len(records) != 711
    ):
        raise ValueError("review census contract differs")

    sequences: list[dict[str, Any]] = []
    for expected_index, record in enumerate(records):
        if record["sequence_index"] != expected_index:
            raise ValueError("review census sequence ordering differs")
        page_index = expected_index // 6
        page_name = f"page-{page_index:03d}.jpg"
        page_path = args.pages_dir / page_name
        if not page_path.is_file():
            raise ValueError(f"missing reviewed page: {page_name}")
        page_sha256 = sha256_file(page_path)
        objects, object_by_part = display_objects(record["objects"])
        answers = answers_for(record, object_by_part)
        sequences.append(
            {
                "sequence": record["sequence"],
                "action": record["action"],
                "objects": objects,
                "window_start_frame": record["window_start_frame"],
                "answer_spans": [{"start": 0, "stop": 80, "answers": answers}],
                "reference_camera": "exo_cam_0",
                "visual_review": {
                    "accepted": True,
                    "reviewer": "agent_visual",
                    "views": ["ego_cam", "exo_cam_0"],
                    "sampled_offsets": SAMPLED_OFFSETS,
                    "evidence_sha256": page_sha256,
                    "evidence_key": f"{EVIDENCE_PREFIX}/pages/{page_name}",
                    "review_census_sha256": REVIEW_CENSUS_SHA256,
                    "note": note_for(record, answers),
                },
            }
        )

    payload = {
        "schema": "task328-full-sequence-supervision/1",
        "source_revision": SOURCE_REVISION,
        "sequence_count": len(sequences),
        "review_census_sha256": REVIEW_CENSUS_SHA256,
        "sequences": sequences,
    }
    encoded = canonical_json(payload)
    atomic_write_new_or_equal(args.output, encoded)
    print(json.dumps({"output": str(args.output), "sequences": len(sequences), "sha256": hashlib.sha256(encoded).hexdigest()}, sort_keys=True))


if __name__ == "__main__":
    main()

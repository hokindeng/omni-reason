#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_SHA256,
    SOURCE_ARCHIVE_URI,
)
from src.pipeline.render import _class_state, _physical_id, build_frames  # noqa: E402
from src.pipeline.source import Candidate, inventory  # noqa: E402

_RENDER_AUDIT_CACHE: dict[int, dict[str, object]] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit the complete Task 348 PandaSet source and freeze Gate B selection"
    )
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--census-output", required=True, type=Path)
    parser.add_argument("--selection-output", required=True, type=Path)
    return parser.parse_args()


def _write_new(path: Path, value: object) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _frame_counts(path: Path) -> tuple[Counter[str], Counter[str], int, int, int]:
    frame = pd.read_pickle(path)
    seen: set[str] = set()
    states: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    relevant_rows = 0
    duplicate_rows = 0
    for _, row in frame.iterrows():
        class_state = _class_state(row)
        if class_state is None:
            continue
        relevant_rows += 1
        physical_id = _physical_id(row)
        if physical_id in seen:
            duplicate_rows += 1
            continue
        seen.add(physical_id)
        states[class_state] += 1
        labels[str(row["label"])] += 1
    return states, labels, relevant_rows, duplicate_rows, len(frame)


def _score(record: dict[str, object], keys: tuple[str, ...]) -> int:
    states = record["state_counts"]
    assert isinstance(states, dict)
    return sum(int(states.get(key, 0)) for key in keys)


def _visible_score(audit: dict[str, object], keys: tuple[str, ...]) -> int:
    states = audit["class_state_counts"]
    assert isinstance(states, dict)
    return sum(int(states.get(key, 0)) for key in keys)


def _render_audit(candidate: Candidate) -> dict[str, object]:
    if candidate.index in _RENDER_AUDIT_CACHE:
        return _RENDER_AUDIT_CACHE[candidate.index]
    _, _, audit = build_frames(candidate)
    result = audit.as_dict()
    _RENDER_AUDIT_CACHE[candidate.index] = result
    return result


def _ranked(
    records: list[dict[str, object]],
    keys: tuple[str, ...],
    *,
    split: str | None = None,
    reverse: bool = True,
) -> list[dict[str, object]]:
    eligible = [
        record for record in records if split is None or record["split"] == split
    ]
    return sorted(
        eligible,
        key=lambda record: (
            -_score(record, keys) if reverse else _score(record, keys),
            int(record["index"]),
        ),
    )


def _select_first_visible(
    records: list[dict[str, object]],
    candidates: dict[int, Candidate],
    keys: tuple[str, ...],
    selected: set[int],
    *,
    stratum: str,
    split: str | None = None,
    pool_size: int = 20,
) -> dict[str, object]:
    for record in _ranked(records, keys, split=split)[:pool_size]:
        index = int(record["index"])
        if index in selected:
            continue
        audit = _render_audit(candidates[index])
        visible = _visible_score(audit, keys)
        if visible > 0:
            selected.add(index)
            return {
                "stratum": stratum,
                "candidate": record,
                "render_audit": audit,
                "selection_rule": (
                    "highest raw annotation count, canonical-index tie break, first candidate "
                    "with a nonzero matching valid front-camera projection"
                ),
            }
    raise ValueError(f"No visible candidate found for required stratum {stratum}")


def _select_optional_visible(
    records: list[dict[str, object]],
    candidates: dict[int, Candidate],
    keys: tuple[str, ...],
    selected: set[int],
    *,
    stratum: str,
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    ranked = [record for record in _ranked(records, keys) if _score(record, keys) > 0]
    for record in ranked:
        index = int(record["index"])
        if index in selected:
            continue
        audit = _render_audit(candidates[index])
        if _visible_score(audit, keys) > 0:
            selected.add(index)
            return (
                {
                    "stratum": stratum,
                    "candidate": record,
                    "render_audit": audit,
                    "selection_rule": (
                        "highest raw annotation count, canonical-index tie break, first candidate "
                        "with a nonzero matching valid front-camera projection"
                    ),
                },
                None,
            )
    return (
        None,
        {
            "stratum": stratum,
            "reason": "no valid front-camera projection in any raw-positive candidate",
            "raw_positive_candidate_count": len(ranked),
            "raw_actor_frame_count": sum(_score(record, keys) for record in ranked),
        },
    )


def _select_extreme_visible(
    records: list[dict[str, object]],
    candidates: dict[int, Candidate],
    keys: tuple[str, ...],
    selected: set[int],
    *,
    stratum: str,
    split: str | None = None,
    smallest: bool = False,
    pool_size: int = 20,
) -> dict[str, object]:
    pool = _ranked(records, keys, split=split, reverse=not smallest)
    evaluated: list[tuple[int, int, dict[str, object], dict[str, object]]] = []
    for record in pool:
        index = int(record["index"])
        if index in selected:
            continue
        audit = _render_audit(candidates[index])
        visible = int(audit["drawn_actor_frames"])
        evaluated.append((visible, index, record, audit))
        if len(evaluated) >= pool_size:
            break
    if not evaluated:
        raise ValueError(f"No candidate found for required stratum {stratum}")
    visible, index, record, audit = (
        min(evaluated, key=lambda item: (item[0], item[1]))
        if smallest
        else max(evaluated, key=lambda item: (item[0], -item[1]))
    )
    selected.add(index)
    return {
        "stratum": stratum,
        "candidate": record,
        "render_audit": audit,
        "selection_rule": (
            f"{'minimum' if smallest else 'maximum'} visible actor-frame count among the first "
            f"{len(evaluated)} canonically tie-broken raw-count candidates"
        ),
        "visible_actor_frames": visible,
    }


def _select_pedestrian_negative(
    records: list[dict[str, object]],
    candidates: dict[int, Candidate],
    keys: tuple[str, ...],
    selected: set[int],
) -> dict[str, object]:
    eligible = sorted(
        (
            record
            for record in records
            if int(record["raw_all_cuboid_rows"]) > 0 and _score(record, keys) == 0
        ),
        key=lambda record: (-int(record["raw_all_cuboid_rows"]), int(record["index"])),
    )
    for record in eligible:
        index = int(record["index"])
        if index in selected:
            continue
        audit = _render_audit(candidates[index])
        if int(audit["drawn_actor_frames"]) != 0:
            raise AssertionError("pedestrian-negative candidate rendered a pedestrian")
        selected.add(index)
        return {
            "stratum": "pedestrian-negative-with-other-annotated-actors",
            "candidate": record,
            "render_audit": audit,
            "selection_rule": (
                "zero official pedestrian rows, then maximum all-cuboid annotation count, "
                "canonical-index tie break; Target must remain black despite other actors"
            ),
        }
    raise ValueError("No pedestrian-negative candidate with other annotated actors found")


def main() -> None:
    args = parse_args()
    candidates = inventory(args.raw_root)
    by_index = {candidate.index: candidate for candidate in candidates}
    frame_stats: dict[
        str, list[tuple[Counter[str], Counter[str], int, int, int]]
    ] = {}
    global_states: Counter[str] = Counter()
    global_labels: Counter[str] = Counter()
    relevant_rows = 0
    duplicate_rows = 0
    all_cuboid_rows = 0
    for sequence_number, sequence_id in enumerate(
        sorted({candidate.sequence_id for candidate in candidates}), start=1
    ):
        sequence_root = next(
            candidate.sequence_root
            for candidate in candidates
            if candidate.sequence_id == sequence_id
        )
        stats = []
        for frame_index in range(80):
            item = _frame_counts(
                sequence_root / "annotations" / "cuboids" / f"{frame_index:02d}.pkl.gz"
            )
            stats.append(item)
            global_states.update(item[0])
            global_labels.update(item[1])
            relevant_rows += item[2]
            duplicate_rows += item[3]
            all_cuboid_rows += item[4]
        frame_stats[sequence_id] = stats
        print(f"audited_sequence={sequence_number}/103 id={sequence_id}", flush=True)

    records: list[dict[str, object]] = []
    for candidate in candidates:
        states: Counter[str] = Counter()
        labels: Counter[str] = Counter()
        raw_rows = 0
        sibling_duplicates = 0
        raw_all_cuboids = 0
        for item in frame_stats[candidate.sequence_id][
            candidate.window_start : candidate.window_stop
        ]:
            states.update(item[0])
            labels.update(item[1])
            raw_rows += item[2]
            sibling_duplicates += item[3]
            raw_all_cuboids += item[4]
        records.append(
            {
                "index": candidate.index,
                "sample_id": candidate.sample_id,
                "sequence_id": candidate.sequence_id,
                "split": candidate.split,
                "window_start": candidate.window_start,
                "window_stop_exclusive": candidate.window_stop,
                "deduplicated_actor_frames": sum(states.values()),
                "raw_relevant_rows": raw_rows,
                "raw_all_cuboid_rows": raw_all_cuboids,
                "sibling_duplicate_rows": sibling_duplicates,
                "state_counts": dict(sorted(states.items())),
                "source_label_counts": dict(sorted(labels.items())),
            }
        )

    census = {
        "schema_version": "task348-source-census/1",
        "source": {
            "dataset": "PandaSet",
            "uri": SOURCE_ARCHIVE_URI,
            "archive_bytes": SOURCE_ARCHIVE_BYTES,
            "archive_sha256": SOURCE_ARCHIVE_SHA256,
            "sequence_count": 103,
            "frame_count": 8240,
        },
        "candidate_count": len(records),
        "split_candidate_counts": {
            split: sum(record["split"] == split for record in records)
            for split in ("train", "validation", "test")
        },
        "relevant_raw_rows": relevant_rows,
        "all_raw_cuboid_rows": all_cuboid_rows,
        "sibling_duplicate_rows": duplicate_rows,
        "deduplicated_state_counts": dict(sorted(global_states.items())),
        "deduplicated_source_label_counts": dict(sorted(global_labels.items())),
        "candidates": records,
    }
    census_bytes = (
        json.dumps(census, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode()
    census_sha256 = hashlib.sha256(census_bytes).hexdigest()

    any_state = tuple(sorted(global_states))
    selected: set[int] = set()
    lying_selection, lying_exclusion = _select_optional_visible(
        records,
        by_index,
        ("pedestrian:lying",),
        selected,
        stratum="rare-pedestrian-lying",
    )
    rare_pedestrian = lying_selection or _select_first_visible(
        records,
        by_index,
        ("pedestrian:sitting",),
        selected,
        stratum="rare-pedestrian-sitting-fallback-for-nonvisible-lying",
    )
    selections = [
        _select_first_visible(
            records,
            by_index,
            ("pedestrian:walking",),
            selected,
            stratum="pedestrian-walking",
        ),
        _select_first_visible(
            records,
            by_index,
            ("pedestrian:standing",),
            selected,
            stratum="pedestrian-standing",
        ),
        rare_pedestrian,
        _select_first_visible(
            records,
            by_index,
            any_state,
            selected,
            stratum="train-split-pedestrian",
            split="train",
        ),
        _select_first_visible(
            records,
            by_index,
            any_state,
            selected,
            stratum="validation-split-pedestrian",
            split="validation",
        ),
        _select_first_visible(
            records,
            by_index,
            any_state,
            selected,
            stratum="test-split-pedestrian",
            split="test",
        ),
        _select_extreme_visible(
            records,
            by_index,
            any_state,
            selected,
            stratum="dense-pedestrian",
        ),
        _select_pedestrian_negative(records, by_index, any_state, selected),
    ]
    selections.sort(key=lambda item: int(item["candidate"]["index"]))
    selection = {
        "schema_version": "task348-gate-b-selection/1",
        "source_census_sha256": census_sha256,
        "sample_count": len(selections),
        "candidate_indices": [int(item["candidate"]["index"]) for item in selections],
        "declared_exclusions": [lying_exclusion] if lying_exclusion is not None else [],
        "samples": selections,
    }
    _write_new(args.census_output, census)
    _write_new(args.selection_output, selection)
    print(
        json.dumps(
            {
                "candidate_count": len(records),
                "source_census_sha256": census_sha256,
                "selected_indices": selection["candidate_indices"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

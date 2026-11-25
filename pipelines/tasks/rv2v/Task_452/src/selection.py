"""Gate B selection and integrity checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import RAW_SHA256, RAW_URI, TASK_ID, TASK_NAME, VALIDATION_UNITS


def canonical_digest(value: dict[str, Any], excluded: str | None = None) -> str:
    payload = dict(value)
    if excluded:
        payload.pop(excluded, None)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def choose_gate_b(candidates: list[dict[str, object]], full_census: dict[str, object]) -> dict[str, object]:
    chosen: list[dict[str, object]] = []
    motifs: set[str] = set()
    orientations: set[str] = set()
    for record in candidates:
        motif = str(record["motif"])
        orientation = str(record["target"]["orientation"])
        improves = motif not in motifs or orientation not in orientations
        if improves:
            chosen.append(record)
            motifs.add(motif)
            orientations.add(orientation)
        if len(chosen) == VALIDATION_UNITS:
            break
    if len(chosen) < VALIDATION_UNITS:
        used = {int(item["ordinal"]) for item in chosen}
        chosen.extend(item for item in candidates if int(item["ordinal"]) not in used)
        chosen = chosen[:VALIDATION_UNITS]
    if len(chosen) != VALIDATION_UNITS:
        raise ValueError("not enough split-local validation pairs")
    value: dict[str, object] = {
        "schema_version": "task452-gate-b-selection/1",
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "raw": {"uri": RAW_URI, "sha256": RAW_SHA256},
        "expected_full_units": full_census["accepted_pair_count"],
        "full_pair_digest": full_census["full_pair_digest"],
        "selection_policy": (
            "first deterministic validation pairs that add motif or board-orientation "
            "coverage, then earliest remaining pairs"
        ),
        "formal_validation": chosen,
        "coverage": {
            "motifs": sorted({str(item["motif"]) for item in chosen}),
            "orientations": sorted({str(item["target"]["orientation"]) for item in chosen}),
            "rating_bands": sorted({f"{int(item['target']['rating']) // 400 * 400}-{int(item['target']['rating']) // 400 * 400 + 399}" for item in chosen}),
            "solution_plies": sorted({int(item["target"]["solution_plies"]) for item in chosen}),
        },
        "selection_sha256": "",
    }
    value["selection_sha256"] = canonical_digest(value, "selection_sha256")
    validate_selection(value)
    return value


def validate_selection(value: dict[str, Any]) -> None:
    records = value.get("formal_validation")
    if not isinstance(records, list) or len(records) != VALIDATION_UNITS:
        raise ValueError(f"formal_validation must contain {VALIDATION_UNITS} records")
    if value.get("selection_sha256") != canonical_digest(value, "selection_sha256"):
        raise ValueError("selection digest mismatch")
    identities: set[str] = set()
    games: set[str] = set()
    for record in records:
        if record["split"] != "validation":
            raise ValueError("formal Gate B pair must come from validation split")
        target = record["target"]
        reference = record["reference"]
        if target["puzzle_id"] == reference["puzzle_id"]:
            raise ValueError("self-reference pair")
        if target["presented_fen"] == reference["presented_fen"]:
            raise ValueError("duplicate presented position")
        if target["game_id"] == reference["game_id"]:
            raise ValueError("same-game pair")
        if target["motif"] != reference["motif"] or target["motif"] != record["motif"]:
            raise ValueError("motif mismatch")
        if int(record["rating_gap"]) > 100 or int(record["solution_ply_gap"]) > 2:
            raise ValueError("pair distance exceeds contract")
        for puzzle in (target, reference):
            puzzle_id = str(puzzle["puzzle_id"])
            if puzzle_id in identities:
                raise ValueError("PuzzleId reused across formal roles")
            identities.add(puzzle_id)
            game = str(puzzle["game_id"])
            if game in games:
                raise ValueError("source game reused across formal roles")
            games.add(game)
    if len(value["coverage"]["orientations"]) != 2:
        raise ValueError("formal selection must cover both board orientations")


def load_selection(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    validate_selection(value)
    return value

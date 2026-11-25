from __future__ import annotations

import re
from typing import Any


DIGEST = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_FIELDS = {
    "ordinal",
    "test_index",
    "pair_id",
    "source_id",
    "reference_id",
    "source_crop_sha256",
    "reference_crop_sha256",
}


def validate_selection_rows(selection: Any) -> list[dict[str, Any]]:
    """Validate a non-empty frozen selection without imposing Gate B's size."""
    if not isinstance(selection, dict):
        raise ValueError("selection must be an object")
    rows = selection.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError("selection.samples must be a non-empty list")

    ordinals: set[int] = set()
    pair_ids: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not REQUIRED_FIELDS.issubset(row):
            raise ValueError(f"selection row {index} is incomplete")
        ordinal = row["ordinal"]
        if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
            raise ValueError(f"selection row {index} has an invalid ordinal")
        if ordinal in ordinals:
            raise ValueError(f"selection contains duplicate ordinal {ordinal}")
        ordinals.add(ordinal)

        pair_id = row["pair_id"]
        if not isinstance(pair_id, str) or not pair_id:
            raise ValueError(f"selection row {index} has an invalid pair_id")
        if pair_id in pair_ids:
            raise ValueError(f"selection contains duplicate pair_id {pair_id}")
        pair_ids.add(pair_id)

        for field in ("source_id", "reference_id"):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"selection row {index} has an invalid {field}")
        for field in ("source_crop_sha256", "reference_crop_sha256"):
            if not isinstance(row[field], str) or not DIGEST.fullmatch(row[field]):
                raise ValueError(f"selection row {index} has an invalid {field}")
    return rows

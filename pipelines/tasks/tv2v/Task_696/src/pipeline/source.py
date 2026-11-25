from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .models import Candidate


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def load_candidates(inventory_path: Path, source_root: Path) -> tuple[dict, list[Candidate]]:
    payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "task696-candidate-inventory/1":
        raise ValueError("unsupported candidate inventory schema")
    expected = payload.get("inventory_digest")
    unsigned = dict(payload)
    unsigned.pop("inventory_digest", None)
    actual = hashlib.sha256(_canonical_json(unsigned)).hexdigest()
    if expected != actual:
        raise ValueError("candidate inventory digest mismatch")
    candidates = [Candidate.from_dict(row, source_root) for row in payload["candidates"]]
    if [row.index for row in candidates] != list(range(len(candidates))):
        raise ValueError("candidate indexes are not continuous")
    if len({row.sample_id for row in candidates}) != len(candidates):
        raise ValueError("duplicate sample id")
    if len({(row.recording_id, row.step_ordinal) for row in candidates}) != len(candidates):
        raise ValueError("duplicate source step")
    return payload, candidates

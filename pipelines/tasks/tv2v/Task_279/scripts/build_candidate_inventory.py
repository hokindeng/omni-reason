#!/usr/bin/env python3
"""Write the frozen Task 279 Pilot-1 candidate inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.models import CANDIDATES  # noqa: E402
from src.pipeline.selection import canonical_sha256, validate_privacy_selection  # noqa: E402
from src.pipeline.source import audit_source  # noqa: E402


def write_new(path: Path, value: object) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise FileExistsError(f"refusing inventory symlink: {path}")
    if path.exists():
        if path.read_text(encoding="utf-8") == payload:
            return
        raise FileExistsError(f"refusing to overwrite different inventory: {path}")
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-hdf5", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = audit_source(args.source_hdf5.resolve(), args.annotation.resolve())
    validate_privacy_selection(CANDIDATES)
    records = [candidate.inventory_record() for candidate in CANDIDATES]
    inventory = {
        "schema_version": "task279-candidate-inventory/1",
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": "v2v",
        },
        "scope": "single-episode-overlapping-local-preflight",
        "source_audit": source.safe_record(),
        "selection": {
            "episode_count": 1,
            "candidate_order": "frozen Pilot-1 risk-stratum order",
            "privacy_disposition": "one-episode manual screen only",
        },
        "expected_full_units": {
            "count": None,
            "derivation": (
                "pending multi-episode census and per-episode privacy disposition; "
                "the seven Pilot windows are not a Full-count derivation"
            ),
        },
        "formal_ready": False,
        "formal_blockers": [
            "complete-source-census-missing",
            "corpus-privacy-disposition-missing",
            "expected-full-unit-count-missing",
        ],
        "candidate_count": len(records),
        "candidates": records,
        "valid": True,
    }
    inventory["candidate_inventory_sha256"] = canonical_sha256(inventory)
    write_new(args.output.resolve(), inventory)
    print(json.dumps(inventory, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

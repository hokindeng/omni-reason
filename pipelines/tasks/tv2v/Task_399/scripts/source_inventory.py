#!/usr/bin/env python3
"""Build the finite procedural candidate inventory used by run manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.generator.config import (  # noqa: E402
    MAX_CANDIDATES,
    TASK_ID,
    TASK_NAME,
    candidate_config,
    canonical_config_digest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = []
    digest = hashlib.sha256()
    for candidate_index in range(MAX_CANDIDATES):
        config = candidate_config(candidate_index)
        item = {
            "candidate_index": candidate_index,
            "candidate_id": config.candidate_id,
            "sample_id": config.sample_id,
            "config_sha256": canonical_config_digest(config),
        }
        canonical = json.dumps(item, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest.update(canonical + b"\n")
        candidates.append(item)
    payload = {
        "schema": "task399-procedural-candidate-inventory/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "candidate_count": MAX_CANDIDATES,
        "order": "candidate_index ascending 0..9999",
        "candidates_sha256": digest.hexdigest(),
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = {key: value for key, value in payload.items() if key != "candidates"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

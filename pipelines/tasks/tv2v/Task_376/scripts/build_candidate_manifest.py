#!/usr/bin/env python3
"""Write the deterministic 5,752-window Task 376 candidate manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.candidates import build_candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = "".join(
        json.dumps(candidate.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        for candidate in build_candidates()
    ).encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(
        json.dumps(
            {
                "candidate_count": 5752,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "output": str(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

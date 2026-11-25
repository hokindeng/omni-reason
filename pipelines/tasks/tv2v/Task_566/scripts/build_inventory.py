#!/usr/bin/env python3
"""Build a version-bound candidate inventory from the retained Raw manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.source import build_inventory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--join", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--screening", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-unscreened-smoke", action="store_true")
    arguments = parser.parse_args()
    inventory = build_inventory(
        arguments.join,
        arguments.archive,
        screening_path=arguments.screening,
        allow_unscreened_smoke=arguments.allow_unscreened_smoke,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(arguments.output),
                "candidate_count": inventory["candidate_count"],
                "eligible_count": inventory["eligible_count"],
                "formal_eligible_count": inventory["formal_eligible_count"],
                "smoke_allows_unscreened": inventory["smoke_allows_unscreened"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

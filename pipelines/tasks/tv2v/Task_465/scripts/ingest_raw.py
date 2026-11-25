#!/usr/bin/env python3
"""Verify the pinned source-native JUMP census without mirroring TIFF payloads."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.inventory import load_candidates  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.receipt is not None and args.receipt.exists():
        raise FileExistsError("refusing to overwrite an existing census receipt")

    manifest, candidates = load_candidates()
    receipt = {
        "schema": "task465-raw-census-verification/2",
        "status": "PASS",
        **manifest,
        "first_source_id": candidates[0].source_id,
        "last_source_id": candidates[-1].source_id,
    }
    payload = json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

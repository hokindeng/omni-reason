#!/usr/bin/env python3
"""Build the bounded Full census and eight-unit Gate B selection."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.config import FULL_PAIR_CAP, RAW_BYTES, RAW_SHA256  # noqa: E402
from src.selection import choose_gate_b  # noqa: E402
from src.source import build_bounded_full, sha256_file  # noqa: E402


def write_exact(path: Path, value: dict[str, object]) -> None:
    encoded = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != encoded:
        raise ValueError(f"existing generated manifest differs: {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=FULL_PAIR_CAP)
    parser.add_argument("--census", type=Path, default=TASK_ROOT / "eval" / "2026-09-05_bounded-full-census.json")
    parser.add_argument("--selection", type=Path, default=TASK_ROOT / "design" / "gate_b_selection.json")
    args = parser.parse_args()
    if args.raw.stat().st_size != RAW_BYTES or sha256_file(args.raw) != RAW_SHA256:
        raise ValueError("local Raw file does not match frozen byte identity")
    census, candidates = build_bounded_full(args.raw, args.cap)
    if census["accepted_pair_count"] != args.cap:
        raise ValueError("source exhausted before bounded Full cap")
    selection = choose_gate_b(candidates, census)
    write_exact(args.census, census)
    write_exact(args.selection, selection)
    print(json.dumps({"census": census, "selection_sha256": selection["selection_sha256"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Freeze the complete Task 318 source census and sample roster."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.source import build_candidates, discover_flares, discover_sequences, sha256_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reds-root", type=Path, required=True)
    parser.add_argument("--flare-root", type=Path, required=True)
    parser.add_argument("--raw-source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    raw_manifest = json.loads(arguments.raw_source_manifest.read_text(encoding="utf-8"))
    manifest = build_candidates(
        discover_sequences(arguments.reds_root),
        discover_flares(arguments.flare_root),
        raw_manifest,
        sha256_file(arguments.raw_source_manifest),
    )
    if arguments.output.exists():
        existing = json.loads(arguments.output.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(f"refusing to overwrite different manifest: {arguments.output}")
    else:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({"output": str(arguments.output), "count": manifest["candidate_count"], "sha256": manifest["manifest_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

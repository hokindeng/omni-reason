#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOSITORY))

from src.pipeline.generator import generate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPOSITORY, check=True, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=REPOSITORY, check=True, capture_output=True, text=True).stdout
    if head != args.pipeline_commit:
        raise ValueError("pipeline commit must equal the checked-out exact head")
    if status:
        raise ValueError("formal generation requires a clean worktree")
    manifest = generate(args.raw_root, args.output_root, args.pipeline_commit)
    encoded = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if args.manifest:
        if args.manifest.exists():
            if args.manifest.read_text(encoding="utf-8") != encoded:
                raise FileExistsError("generation manifest exists with different bytes")
        else:
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

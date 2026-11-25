#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import generate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic Task 696 samples")
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--sample-index", action="append", type=int, default=[])
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--verify-decoded-frames", action="store_true")
    args = parser.parse_args()
    if not args.formal:
        raise SystemExit("formal generation requires --formal and a clean worktree")
    audit = generate(
        repository=REPOSITORY_ROOT,
        inventory=args.inventory,
        source_root=args.source_root,
        output_root=args.output_root,
        indexes=args.sample_index,
        num_samples=args.num_samples,
        formal=True,
        verify_decoded_frames=args.verify_decoded_frames,
    )
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "selected": audit["selected_count"], "audit": str(args.audit_output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

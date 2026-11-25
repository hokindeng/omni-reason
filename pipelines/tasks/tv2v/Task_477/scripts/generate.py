#!/usr/bin/env python3
"""Generate deterministic Task_477 samples from a frozen source selection."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
RUNTIME_ROOT = Path(os.environ.get("TASK477_RUNTIME_ROOT", "/opt/task477"))
sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit
from src.pipeline import GoesLightningPipeline, load_selection
from src.pipeline.selection import verify_local_raw


def repository_head() -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection",
        type=Path,
        default=TASK_ROOT / "verification/gate_b_selection.json",
    )
    parser.add_argument("--raw-root", type=Path, default=RUNTIME_ROOT / "raw")
    parser.add_argument(
        "--output-root", type=Path, default=RUNTIME_ROOT / "generated/cases"
    )
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--stage", choices=("local", "validation", "full"), default="local"
    )
    parser.add_argument("--expected-commit")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.audit_output is not None and args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.audit_output}")
    if args.stage in {"validation", "full"}:
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if args.expected_commit is not None and args.expected_commit != commit:
            raise SystemExit("--expected-commit differs from clean repository HEAD")
    else:
        commit = args.expected_commit or repository_head()
        if re.fullmatch(r"[0-9a-f]{40}", commit) is None or commit != repository_head():
            raise SystemExit("local expected commit must equal repository HEAD")
    selection = load_selection(args.selection)
    if args.num_samples is not None and args.num_samples > len(selection.samples):
        raise SystemExit("--num-samples exceeds the frozen selection")
    if args.stage == "validation":
        if selection.scope != "validation":
            raise SystemExit("formal Validation requires a Gate B selection")
        if args.num_samples is not None:
            raise SystemExit(
                "formal Validation must use the complete frozen eight-sample selection"
            )
    if args.stage == "full" and selection.scope != "full":
        raise SystemExit(
            "Full requires a complete content-QC-passing Full selection"
        )
    candidates = (
        selection.samples[: args.num_samples]
        if args.num_samples is not None
        else selection.samples
    )
    raw_audit = verify_local_raw(selection, args.raw_root, candidates)
    pipeline = GoesLightningPipeline(
        selection=selection,
        raw_root=args.raw_root,
        output_root=args.output_root,
        commit=commit,
    )
    audit = pipeline.generate(candidates, workers=args.workers)
    audit.update(
        {
            "stage": args.stage,
            "raw_audit": raw_audit,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "workers": args.workers,
        }
    )
    payload = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    if args.audit_output is not None:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(payload, encoding="utf-8", newline="\n")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

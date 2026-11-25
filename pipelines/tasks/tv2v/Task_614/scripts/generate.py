#!/usr/bin/env python3
"""Generate deterministic Task 614 canonical four-file samples."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline import GenerateOptions, PipelineError, generate_dataset  # noqa: E402


def current_commit() -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinal", action="append", type=int, default=[])
    parser.add_argument("--expected-commit")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    try:
        commit = resolve_clean_commit(REPOSITORY_ROOT) if args.formal else current_commit()
        if args.expected_commit is not None and commit != args.expected_commit:
            raise PipelineError("--expected-commit differs from the producing HEAD")
        summary = generate_dataset(
            args.manifest,
            GenerateOptions(
                raw_root=args.raw_root,
                output_root=args.output_root,
                expected_commit=commit,
                num_samples=args.num_samples,
                ordinals=tuple(args.ordinal),
                formal=args.formal,
            ),
        )
    except (OSError, ValueError, PipelineError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.audit_output is not None:
        if args.audit_output.exists():
            print(f"ERROR: refusing to overwrite {args.audit_output}", file=sys.stderr)
            return 1
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

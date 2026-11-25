#!/usr/bin/env python3
"""Audit a complete Task 276 330-sample local scale output."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from core.base import resolve_clean_commit  # noqa: E402
from pipeline.scale_audit import audit_scale  # noqa: E402
from pipeline.source import load_unified_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pipeline-commit")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("refusing to overwrite existing audit report")
    commit = resolve_clean_commit(REPOSITORY)
    if args.pipeline_commit is not None and args.pipeline_commit != commit:
        parser.error("--pipeline-commit must equal clean HEAD")
    report = audit_scale(args.output_root, load_unified_manifest(args.manifest), commit)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.report.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except FileExistsError:
        parser.error("refusing to overwrite existing audit report")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

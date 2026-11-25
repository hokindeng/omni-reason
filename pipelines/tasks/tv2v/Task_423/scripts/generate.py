#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import TaskPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Task423 foot-contact/slip visualizations")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("local", "validation", "full"), default="local")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--producing-commit")
    parser.add_argument("--audit-output", type=Path, required=True)
    args = parser.parse_args()
    audit = TaskPipeline(vars(args)).run()
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: audit[key] for key in ("stage", "candidate_count", "selected_count", "audit_sha256")}, indent=2))


if __name__ == "__main__":
    main()

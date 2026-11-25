#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.audit import audit_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit materialized Task 130 Gate B samples")
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-prefix", required=True)
    args = parser.parse_args()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    report = audit_samples(args.sample_root)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_head": head,
        "validation_prefix": args.validation_prefix,
        **report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(
        {
            "status": report["status"],
            "sample_count": report["sample_count"],
            "four_file_payload_objects": report["four_file_payload_objects"],
            "payload_bytes": report["payload_bytes"],
            "output": str(args.output),
        },
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.generator import generate_candidate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--source-uri-prefix", required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--adapter-contract", required=True, type=Path)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    adapter = json.loads(args.adapter_contract.read_text(encoding="utf-8"))
    results = []
    for candidate in selection["candidates"]:
        source_uri = (
            args.source_uri_prefix.rstrip("/")
            + "/"
            + candidate["sequence"]
            + "/"
        )
        results.append(
            generate_candidate(
                candidate=candidate,
                raw_root=args.raw_root,
                output_root=args.output_root,
                source_uri=source_uri,
                pipeline_commit=args.pipeline_commit,
                adapter_contract_sha256=adapter["adapter_contract_sha256"],
            )
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic Task 351 four-file samples")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source-root", type=Path)
    group.add_argument("--cache-root", type=Path)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = generate_dataset(
        manifest=args.manifest.resolve(), output_root=args.output_root.resolve(),
        num_samples=args.num_samples,
        source_root=args.source_root.resolve() if args.source_root else None,
        cache_root=args.cache_root.resolve() if args.cache_root else None,
        formal=args.formal, pipeline_commit=args.pipeline_commit,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()

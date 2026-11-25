#!/usr/bin/env python3
"""Audit existing output without generating, fixing or downloading media."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.audit import audit_output
from src.pipeline.pipeline import load_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--scope", choices=("validation", "full"), default="validation")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--commit", required=True)
    p.add_argument("--num-samples", type=int)
    p.add_argument("--report", required=True, type=Path)
    a = p.parse_args()
    if a.num_samples is not None and a.num_samples < 1:
        p.error("--num-samples must be positive")
    result = audit_output(load_manifest(a.manifest, a.scope), a.output, a.cache, a.commit, a.num_samples)
    with a.report.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

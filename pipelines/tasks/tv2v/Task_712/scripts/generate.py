"""Canonical local generation CLI. Uploads are separate trusted workflow steps."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.pipeline import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int)
    parser.add_argument(
        "--gate-b",
        action="store_true",
        help="Select eight distinct-source metric strata",
    )
    parser.add_argument("--raw-directory", type=Path, required=True)
    parser.add_argument("--provenance-directory", type=Path, required=True)
    parser.add_argument("--source-census", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if args.audit_output is not None and args.audit_output.exists():
        parser.error("Audit output must be a new file")
    import subprocess

    repository = Path(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    report = run(
        repository,
        args.raw_directory,
        args.provenance_directory,
        args.source_census,
        args.output_directory,
        args.num_samples,
        args.gate_b,
    )
    if args.audit_output is not None:
        with args.audit_output.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}))


if __name__ == "__main__":
    main()

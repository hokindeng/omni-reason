"""Generate the first N immutable paired-manifest candidates, or resume all."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from src.pipeline.pipeline import generate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(os.environ.get("HUMANVID_MANIFEST", "paired-raw.json")),
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(os.environ.get("HUMANVID_CACHE", "raw-cache")),
    )
    parser.add_argument(
        "--output", type=Path, default=Path(os.environ.get("HUMANVID_OUTPUT", "output"))
    )
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--publish-prefix", help="Exact content-addressed Gate B Validation S3 prefix"
    )
    args = parser.parse_args()
    if args.report and args.report.exists():
        raise FileExistsError("Use a fresh report path for each invocation")
    result = generate(args)
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

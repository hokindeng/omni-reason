"""Generate one version-bound Task 633 candidate on approved cloud compute."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline.task633 import generate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--app", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--source-version-id", required=True)
    parser.add_argument("--source-sha256", required=True)
    args = parser.parse_args()
    result = generate(args.archive, args.task_id, args.output_root, app=args.app,
                      commit=args.commit, source_uri=args.source_uri,
                      source_version_id=args.source_version_id,
                      expected_sha256=args.source_sha256)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

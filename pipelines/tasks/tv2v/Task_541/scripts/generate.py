from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.generator.generator import generate_sample  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("validation/task-541"))
    parser.add_argument("--num-samples", type=int, default=8)
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error("--num-samples must be positive")
    commit = __import__("subprocess").check_output(["git", "rev-parse", "HEAD"], cwd=ROOT.parent.parent.parent, text=True).strip()
    for index in range(args.num_samples):
        generate_sample(args.output, index, commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

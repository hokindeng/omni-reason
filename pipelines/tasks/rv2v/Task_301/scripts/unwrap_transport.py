#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.outer_transport import unwrap_transport


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer", required=True, type=Path)
    parser.add_argument("--parts-dir", required=True, type=Path)
    parser.add_argument(
        "--punch-source",
        action="store_true",
        help="free each CRC-verified payload from the outer sparse file",
    )
    args = parser.parse_args()
    result = unwrap_transport(
        args.outer, args.parts_dir, punch_source=args.punch_source
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

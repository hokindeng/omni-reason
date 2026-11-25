#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.auditor import audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Task_414 four-file/source-identity/media auditor")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--ffprobe", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.output_dir, json.loads(args.selection.read_text(encoding="utf-8")), args.ffprobe, args.expected_commit)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"status": result["status"], "sample_count": result["sample_count"], "four_file_payload_count": result["four_file_payload_count"]}))


if __name__ == "__main__":
    main()

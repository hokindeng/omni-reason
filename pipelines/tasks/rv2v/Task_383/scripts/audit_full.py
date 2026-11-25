#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOSITORY))

from core.base import audit_sample  # noqa: E402
from src.pipeline.config import TASK_PREFIX  # noqa: E402
from src.pipeline.full_design import validate_full_census  # noqa: E402


def audit_one(arguments: tuple[str, str, str]) -> dict[str, Any]:
    sample_root, commit, census_digest = arguments
    result = audit_sample(Path(sample_root), commit)
    metadata = json.loads((Path(sample_root) / "metadata.json").read_text(encoding="utf-8"))
    if metadata["optional"].get("full_census_sha256") != census_digest:
        raise ValueError("Full sample census identity drift")
    if metadata["optional"].get("review_only_validation") is not False:
        raise ValueError("Full sample is incorrectly marked review-only")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-root", type=Path, required=True)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    census = json.loads(args.census.read_text(encoding="utf-8"))
    validate_full_census(census)
    expected_ids = [f"{TASK_PREFIX}_{index:09d}" for index in range(census["sample_count"])]
    observed_ids = sorted(path.name for path in args.full_root.iterdir() if path.is_dir())
    if observed_ids != expected_ids:
        raise ValueError("Full sample inventory does not equal the sealed census")
    arguments = [(str(args.full_root / sample_id), args.pipeline_commit, census["census_digest"]) for sample_id in expected_ids]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(audit_one, arguments, chunksize=8))
    panels = Counter(item["correct_panel"] for item in records)
    if max(panels.values()) - min(panels.values()) > 1:
        raise ValueError("Full correct-panel balance drift")
    value = {
        "schema_version": "rv2v-task383-full-audit/1",
        "task": TASK_PREFIX,
        "pipeline_commit": args.pipeline_commit,
        "census_digest": census["census_digest"],
        "status": "PASS",
        "sample_count": len(records),
        "correct_panels": dict(sorted(panels.items())),
        "payload_object_count": sum(item["payload_object_count"] for item in records),
        "samples": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value[key] for key in value if key != "samples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

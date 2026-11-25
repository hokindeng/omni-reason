#!/usr/bin/env python3
"""Generate the first N deterministic, screened official QA candidates; safely resume existing output."""

import argparse
import json
import os
import pathlib
import sys

TASK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.config import PROJECT, REPOSITORY, check_runtime, load_config, sha256  # noqa: E402
from src.pipeline.pipeline import generate  # noqa: E402
from src.pipeline.source import load_candidates  # noqa: E402


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-samples", type=positive)
    p.add_argument(
        "--source-root",
        type=pathlib.Path,
        default=pathlib.Path(
            os.environ.get("TV2V_TASK506_SOURCE_ROOT", PROJECT / "source-intake")
        ),
    )
    p.add_argument(
        "--catalog",
        type=pathlib.Path,
        default=pathlib.Path(
            os.environ.get(
                "TV2V_TASK506_CATALOG", PROJECT / "source-intake/curation.json"
            )
        ),
    )
    p.add_argument(
        "--runtime",
        type=pathlib.Path,
        default=pathlib.Path(
            os.environ.get("TV2V_TASK506_RUNTIME", PROJECT / "runtime")
        ),
    )
    p.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path(
            os.environ.get("TV2V_TASK506_OUTPUT", PROJECT / "validation-local")
        ),
    )
    p.add_argument(
        "--state-root", type=pathlib.Path, default=PROJECT / "generation-state"
    )
    p.add_argument(
        "--inspect-candidates",
        action="store_true",
        help="read-only inventory; never emit formal samples",
    )
    a = p.parse_args()
    commit = None if a.inspect_candidates else resolve_clean_commit(REPOSITORY)
    cfg = load_config()
    candidates, exclusions, catalog = load_candidates(a.catalog, a.source_root, cfg)
    if a.inspect_candidates:
        print(
            json.dumps(
                {
                    "status": "CANDIDATE_INSPECTION_ONLY",
                    "candidates": len(candidates),
                    "sample_ids": [x["sample_id"] for x in candidates],
                    "exclusions": exclusions,
                    "catalog_sha256": sha256(a.catalog),
                },
                indent=2,
            )
        )
        return
    runtime = check_runtime(a.runtime)
    result, report = generate(
        candidates,
        a.source_root,
        a.output_dir,
        a.state_root,
        commit,
        cfg,
        runtime,
        sha256(TASK / "config/2026-09-08_task-config.proposed.json"),
        sha256(a.catalog),
        a.num_samples or len(candidates),
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "sample_count": result["sample_count"],
                "generated": result["generated"],
                "skipped": result["skipped"],
                "generation_run_id": result["generation_run_id"],
                "report": str(report),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

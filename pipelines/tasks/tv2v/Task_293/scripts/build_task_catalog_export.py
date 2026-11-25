#!/usr/bin/env python3
"""Build a digest-bound local Task 293 Task Catalog JSON export."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.manifests import ordered_json_bytes  # noqa: E402
from src.pipeline.task_catalog import build_task_catalog_export  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--upstream-relative-path", required=True)
    parser.add_argument("--expected-upstream-sha256", required=True)
    arguments = parser.parse_args(argv)
    result = build_task_catalog_export(
        arguments.workbook,
        upstream_relative_path=arguments.upstream_relative_path,
        expected_upstream_sha256=arguments.expected_upstream_sha256,
    )
    sys.stdout.buffer.write(ordered_json_bytes(result) + b"\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

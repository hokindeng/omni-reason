#!/usr/bin/env python3
"""Audit a private Task 293 acquisition receipt without downloading bytes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.intake import audit_acquisition_receipt  # noqa: E402


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--container-file", required=True)
    arguments = parser.parse_args(argv)
    audit = audit_acquisition_receipt(
        arguments.receipt,
        output_root=arguments.output_root,
        container_file=arguments.container_file,
    )
    print(
        json.dumps(
            audit.safe_record(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())

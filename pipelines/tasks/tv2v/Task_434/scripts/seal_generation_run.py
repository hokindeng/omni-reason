#!/usr/bin/env python3
"""Seal Task 434 local Gate B evidence after an exact-byte second pass."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    FROZEN_RAW_ACQUISITION_RECEIPT_SHA256,
    FROZEN_RAW_INVENTORY_SHA256,
)
from src.pipeline.run_manifest import (  # noqa: E402
    PrepublicationError,
    canonical_generation_invocation,
    capture_runtime_environment,
    compute_code_identity,
    seal_gate_b_prepublication,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def active_python_executable() -> str:
    """Keep the active venv entrypoint; resolving symlinks loses its site-packages."""
    if not sys.executable:
        raise PrepublicationError("the active Python interpreter path is missing")
    return str(Path(sys.executable).absolute())


def main() -> int:
    args = parse_args()
    if FROZEN_RAW_ACQUISITION_RECEIPT_SHA256 is None:
        raise SystemExit(
            "FROZEN_RAW_ACQUISITION_RECEIPT_SHA256 is unset; review and freeze "
            "the acquisition receipt before sealing Gate B"
        )
    if FROZEN_RAW_INVENTORY_SHA256 is None:
        raise SystemExit(
            "FROZEN_RAW_INVENTORY_SHA256 is unset; review and freeze the Raw "
            "inventory before sealing Gate B"
        )
    try:
        commit = resolve_clean_commit(ROOT)

        def require_same_clean_checkout() -> None:
            if resolve_clean_commit(ROOT) != commit:
                raise PrepublicationError(
                    "clean checkout HEAD changed during Gate B sealing"
                )

        invocation = canonical_generation_invocation(
            manifest_path=args.manifest,
            audit_path=args.audit_output,
            dataset_root=args.dataset_root,
            raw_inventory_path=args.raw_inventory,
            output_root=args.output_root,
            selection_path=args.selection,
            selection_sha256=args.selection_sha256,
            python_executable=active_python_executable(),
        )
        # This is intentionally a second complete pass.  The generator must
        # preflight all 10,437 candidates, re-render all eight selected cases,
        # and accept every existing file only by exact-byte resume.
        completed = subprocess.run(
            [
                invocation["python_executable"],
                invocation["entrypoint"],
                *invocation["arguments"],
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        require_same_clean_checkout()
        generation_result = json.loads(completed.stdout)
        result = seal_gate_b_prepublication(
            args.output,
            output_root=args.output_root,
            selection_path=args.selection,
            expected_selection_sha256=args.selection_sha256,
            generation_result=generation_result,
            code_identity=compute_code_identity(ROOT, commit),
            environment=capture_runtime_environment(ROOT / "requirements.txt"),
            invocation=invocation,
            precommit_check=require_same_clean_checkout,
        )
        require_same_clean_checkout()
    except (
        json.JSONDecodeError,
        OSError,
        PrepublicationError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

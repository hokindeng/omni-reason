#!/usr/bin/env python3
"""Build a sealed Task 305 inventory from already-staged local Raw archives."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.intake import build_formal_source_inventory


def _require_outside_repository(path: Path, *, field: str) -> Path:
    resolved = path.resolve()
    if resolved == REPOSITORY_ROOT or REPOSITORY_ROOT in resolved.parents:
        raise ValueError(f"{field} must stay outside the Git repository")
    return resolved


def _write_new_or_same(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise FileExistsError(f"refusing to write through a symlink: {path}")
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(
                f"refusing to overwrite a different source inventory: {path}"
            )
        return "verified-existing"
    with path.open("xb") as handle:
        handle.write(payload)
    return "created"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission-receipt", type=Path, required=True)
    parser.add_argument("--official-manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    raw_root = _require_outside_repository(args.raw_root, field="raw_root")
    output = _require_outside_repository(
        args.output if args.output is not None else raw_root / "source_inventory.json",
        field="output",
    )
    inventory = build_formal_source_inventory(
        args.admission_receipt.resolve(),
        args.official_manifest.resolve(),
        raw_root,
    )
    payload = (
        json.dumps(inventory, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    disposition = _write_new_or_same(output, payload)
    result = {
        "status": "ok",
        "output_disposition": disposition,
        "scene_count": len(inventory["scenes"]),
        "inventory_sha256": inventory["inventory_sha256"],
        "output": str(output),
        "external_service_mutations": False,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        FileNotFoundError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

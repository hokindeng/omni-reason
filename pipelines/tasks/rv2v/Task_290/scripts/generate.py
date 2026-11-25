#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import FULL_COMMIT  # noqa: E402
from core.git import resolve_clean_commit  # noqa: E402
from src.pipeline import generate  # noqa: E402
from src.pipeline.config import DEFAULT_ARCHIVE, DEFAULT_INVENTORY  # noqa: E402
from src.pipeline.selection import load_gate_b_selection  # noqa: E402
from src.pipeline.source import ensure_raw_archive  # noqa: E402


def _read_inventory_sha256(path: Path) -> str:
    digest_path = path.with_suffix(path.suffix + ".sha256")
    return digest_path.read_text(encoding="ascii").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--inventory-sha256")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--ordinals")
    selection.add_argument("--selection", type=Path)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--skip-archive-sha256", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--skip-decode", action="store_true")
    args = parser.parse_args()
    if args.skip_archive_sha256 and not args.allow_dirty:
        parser.error("--skip-archive-sha256 is limited to non-formal --allow-dirty checks")
    if args.skip_decode and not args.allow_dirty:
        parser.error("--skip-decode is limited to non-formal --allow-dirty checks")
    if args.allow_dirty:
        commit = args.pipeline_commit or subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        if not FULL_COMMIT.fullmatch(commit):
            parser.error("--pipeline-commit must be a full lowercase Git SHA")
    else:
        if args.pipeline_commit:
            parser.error("formal generation resolves the clean commit; omit --pipeline-commit")
        commit = resolve_clean_commit(ROOT)
    inventory_sha256 = args.inventory_sha256 or _read_inventory_sha256(args.inventory)
    selection_record = None
    if args.selection:
        selection_record = load_gate_b_selection(args.selection, inventory_sha256)
        ordinals = selection_record["candidate_ordinals"]
    else:
        ordinals = [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    if not args.archive.exists():
        if args.no_download:
            parser.error("archive is absent and --no-download was supplied")
        ensure_raw_archive(args.archive)
    result = generate(
        args.inventory,
        inventory_sha256,
        args.archive,
        args.output_dir,
        commit,
        num_samples=args.num_samples,
        ordinals=ordinals,
        verify_archive_sha256=not args.skip_archive_sha256,
        decode_media=not args.skip_decode,
    )
    if selection_record is not None:
        result["selection"] = selection_record
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

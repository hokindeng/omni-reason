#!/usr/bin/env python3
"""Deterministic selector and four-file generator with committed source bindings."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import resolve_clean_commit
from src.pipeline.config import ARCHIVES, SPLITS
from src.pipeline.generation import validate_runtime, write_window
from src.pipeline.source import (
    SourceError, archive_index, decode_json, load_formal_source, load_window,
    select_candidates, verified_archive,
)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-id", action="append", dest="sample_ids")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--raw-readback-receipt", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.full and (args.num_samples is not None or args.sample_ids is not None):
        parser.error("--full cannot be combined with a subset")
    if args.dry_run:
        inventory = decode_json(args.manifest.read_bytes())
        selected = select_candidates(inventory, count=args.num_samples, ids=args.sample_ids)
        print(json.dumps({"dry_run": True, "formal_generation": False, "selected_count": len(selected),
                          "sample_ids": [r["sample_id"] for r in selected], "selected": selected}, indent=2))
        return
    authority_path = ROOT / "source_manifests/source_authority.json"
    authority = decode_json(authority_path.read_bytes())
    if authority.get("status") != "SEALED":
        parser.error("formal source binding is UNSEALED: no verified Raw receipt or committed member inventory; no output written")
    if not all((args.output_root, args.archive_root, args.raw_readback_receipt)):
        parser.error("generation requires --output-root, --archive-root and --raw-readback-receipt")
    if not args.full and args.num_samples is None and args.sample_ids is None:
        parser.error("select a bounded subset, or explicitly pass --full")
    commit = resolve_clean_commit(ROOT)
    runtime = validate_runtime()
    inventory, bindings = load_formal_source(args.manifest, args.raw_readback_receipt, authority_path)
    selected = select_candidates(inventory, count=args.num_samples, ids=args.sample_ids)
    if not selected:
        parser.error("generation selection is empty")
    sequences = {(row["split"], row["sequence"]): row for row in inventory["sequences"]}
    if len(sequences) != 164:
        parser.error("source sequence census mismatch")
    if args.output_root.is_symlink():
        parser.error("output root must not be a symlink")
    args.output_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    reports = []
    try:
        for split in SPLITS:
            rows = [row for row in selected if row["split"] == split]
            if not rows:
                continue
            with verified_archive(args.archive_root / (split + ".zip"), *ARCHIVES[split]) as archive:
                index = archive_index(archive)
                for row in rows:
                    raw_jpegs, pitches, members = load_window(archive, index, row, sequences[split, row["sequence"]])
                    reports.append(write_window(args.output_root, row, raw_jpegs=raw_jpegs,
                                                pitches=pitches, source_frames=members,
                                                raw_binding=bindings[split], commit=commit))
                    print(json.dumps({"phase": "sample", **reports[-1]}), file=sys.stderr, flush=True)
    except (SourceError, ValueError, OSError) as error:
        parser.exit(1, str(error) + "\n")
    print(json.dumps({"status": "LOCAL_GENERATION_COMPLETE", "commit": commit,
                      "runtime": runtime, "samples": reports,
                      "written": sum(r["status"] == "written" for r in reports),
                      "skipped": sum(r["status"] == "skipped" for r in reports),
                      "s3_write_performed": False, "human_pass": False}, indent=2))


if __name__ == "__main__":
    main()

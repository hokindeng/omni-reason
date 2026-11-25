#!/usr/bin/env python3
"""Verify the frozen archive and extract exact Task 375 source members create-only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import (  # noqa: E402
    eligible_candidates,
    load_eligible_population,
    load_population_inventory,
    load_selection,
    load_source_manifest,
    verify_source_archive,
)


MEMBERS = ("trajectory.pkl", "action.pkl")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_create_only(path: Path, payload: bytes) -> str:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite a different report: {path}")
        return "verified-existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise
        return "verified-existing"
    return "written"


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract exact Task 375 VIMA source rows")
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=ROOT / "source_manifests" / "2026-09-01_vima-data.json",
    )
    parser.add_argument(
        "--population-inventory",
        type=Path,
        default=ROOT / "source_manifests" / "2026-09-01_vima-data-population.json.gz",
    )
    parser.add_argument(
        "--eligible-population",
        type=Path,
        default=(
            ROOT
            / "source_manifests"
            / "2026-09-03_vima-data-fresh-replay-eligible.json.gz"
        ),
    )
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.selection_file is not None and args.num_samples is not None:
        raise ValueError("selection-file and num-samples are mutually exclusive")
    if os.path.lexists(args.output_root):
        raise FileExistsError(f"create-only extraction root exists: {args.output_root}")
    if os.path.lexists(args.output):
        raise FileExistsError(f"create-only extraction report exists: {args.output}")
    try:
        args.output.resolve().relative_to(args.output_root.resolve())
    except ValueError:
        pass
    else:
        raise ValueError("source extraction report must be outside the extracted data root")

    archive_identity = verify_source_archive(args.source_archive)
    source_manifest = load_source_manifest(args.source_manifest)
    population_inventory = load_population_inventory(args.population_inventory)
    eligible_population = load_eligible_population(
        args.eligible_population,
        source_manifest=source_manifest,
        population_inventory=population_inventory,
    )
    candidates = (
        load_selection(args.selection_file, population_inventory, eligible_population)
        if args.selection_file is not None
        else eligible_candidates(eligible_population, args.num_samples)
    )
    complete_full = args.selection_file is None and args.num_samples is None
    if complete_full:
        members = [
            f"vima_v6/{family_row['name']}/*/{name}"
            for family_row in population_inventory["families"]
            for name in MEMBERS
        ]
    else:
        members = [
            f"vima_v6/{candidate['family']}/{candidate['trajectory_id']}/{name}"
            for candidate in candidates
            for name in MEMBERS
        ]

    temporary = args.output_root.parent / f".{args.output_root.name}.staging"
    if os.path.lexists(temporary):
        raise FileExistsError(f"temporary extraction collision: {temporary}")
    temporary.mkdir(parents=True)
    try:
        staged_root = temporary / "vima_v6"
        if members:
            subprocess.run(
                ["unzip", "-qq", str(args.source_archive), *members, "-d", str(temporary)],
                check=True,
            )
        else:
            staged_root.mkdir()
        if complete_full:
            for family_row in population_inventory["families"]:
                family_root = staged_root / family_row["name"]
                included = {
                    candidate["trajectory_id"]
                    for candidate in candidates
                    if candidate["family"] == family_row["name"]
                }
                for directory in family_root.iterdir():
                    if not directory.is_dir():
                        raise ValueError(f"unexpected archive entry: {directory}")
                    if directory.name not in included:
                        shutil.rmtree(directory)
        records = []
        for candidate in candidates:
            relative = Path(candidate["family"]) / candidate["trajectory_id"]
            directory = staged_root / relative
            if not directory.is_dir() or {path.name for path in directory.iterdir()} != set(MEMBERS):
                raise ValueError(f"archive row missing or contains unexpected files: {relative}")
            records.append(
                {
                    "family": candidate["family"],
                    "trajectory_id": candidate["trajectory_id"],
                    "population_ordinal": candidate["population_ordinal"],
                    "relative_directory": str(relative),
                    "member_sha256": {name: sha256(directory / name) for name in MEMBERS},
                }
            )
        os.replace(staged_root, args.output_root)
        temporary.rmdir()
    except Exception:
        # Preserve the deterministic staging tree for diagnosis and refuse a
        # later implicit retry instead of deleting evidence of the failure.
        raise

    report = {
        "schema": "task375-source-extraction/3",
        "archive": archive_identity,
        "source_population_inventory_sha256": sha256(args.population_inventory),
        "eligible_population_inventory_sha256": sha256(args.eligible_population),
        "eligible_population_inventory_digest": eligible_population["inventory_digest"],
        "output_root": str(args.output_root.resolve()),
        "record_count": len(records),
        "records": records,
    }
    disposition = write_create_only(
        args.output,
        json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "disposition": disposition,
                "record_count": len(records),
                "report_sha256": sha256(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

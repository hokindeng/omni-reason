#!/usr/bin/env python3
"""Compare two clean Task 375 Validation runs byte-for-byte."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import sha256_file, validate_sample  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    load_eligible_population,
    load_population_inventory,
    load_selection,
    load_source_manifest,
)


SCHEMA = "task375-rv2v-determinism/4"
PAYLOAD_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference/reference_image.png",
)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def inventory(
    root: Path, expected_ids: list[str], expected_commit: str
) -> list[dict[str, Any]]:
    entries = sorted(root.iterdir(), key=lambda path: path.name)
    if any(not path.is_dir() for path in entries):
        raise ValueError("Validation root contains an unexpected non-directory entry")
    if [path.name for path in entries] != expected_ids:
        raise ValueError("Validation root differs from the frozen Gate B selection")
    records: list[dict[str, Any]] = []
    for directory in entries:
        validate_sample(directory, expected_commit=expected_commit)
        files = {
            relative: {
                "bytes": (directory / relative).stat().st_size,
                "sha256": sha256_file(directory / relative),
            }
            for relative in PAYLOAD_FILES
        }
        records.append({"sample_id": directory.name, "files": files})
    return records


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


def load_invocation(path: Path, expected_output_root: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if set(value) != {"schema", "entrypoint", "arguments", "config"}:
        raise ValueError("generation invocation fields differ")
    if value["schema"] != "task375-generation-invocation/3":
        raise ValueError("generation invocation schema differs")
    arguments = value["arguments"]
    if not isinstance(arguments, list):
        raise ValueError("generation invocation arguments differ")
    for flag, expected in (
        ("--output-root", expected_output_root),
        ("--invocation-output", path),
    ):
        if arguments.count(flag) != 1:
            raise ValueError(f"generation invocation {flag} count differs")
        index = arguments.index(flag)
        if index + 1 >= len(arguments) or Path(arguments[index + 1]).resolve() != expected.resolve():
            raise ValueError(f"generation invocation {flag} path differs")
    if arguments.count("--formal") != 1 or arguments.count("--selection-file") != 1:
        raise ValueError("generation invocation is not a formal selection run")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--run-a-invocation", type=Path, required=True)
    parser.add_argument("--run-b-invocation", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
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
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_manifest = load_source_manifest(args.source_manifest)
    population = load_population_inventory(args.population_inventory)
    eligible_population = load_eligible_population(
        args.eligible_population,
        source_manifest=source_manifest,
        population_inventory=population,
    )
    selection = load_selection(args.selection, population, eligible_population)
    expected_ids = [record["sample_id"] for record in selection]
    run_a_invocation = load_invocation(args.run_a_invocation, args.run_a)
    run_b_invocation = load_invocation(args.run_b_invocation, args.run_b)
    if run_a_invocation["config"] != run_b_invocation["config"]:
        raise ValueError("Run A and Run B invocation configs differ")
    run_a = inventory(args.run_a, expected_ids, args.expected_commit)
    run_b = inventory(args.run_b, expected_ids, args.expected_commit)
    if run_a != run_b:
        raise ValueError("Run A and Run B payload inventories differ")
    inventory_sha256 = hashlib.sha256(canonical_bytes(run_a)).hexdigest()
    payload_bytes = sum(
        identity["bytes"]
        for sample in run_a
        for identity in sample["files"].values()
    )
    report = {
        "schema": SCHEMA,
        "producing_commit": args.expected_commit,
        "selection_file_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
        "sample_count": len(run_a),
        "payload_object_count": len(run_a) * len(PAYLOAD_FILES),
        "payload_bytes": payload_bytes,
        "run_a_invocation_sha256": hashlib.sha256(
            args.run_a_invocation.read_bytes()
        ).hexdigest(),
        "run_b_invocation_sha256": hashlib.sha256(
            args.run_b_invocation.read_bytes()
        ).hexdigest(),
        "invocation_config_sha256": hashlib.sha256(
            canonical_bytes(run_a_invocation["config"])
        ).hexdigest(),
        "run_a_inventory_sha256": inventory_sha256,
        "run_b_inventory_sha256": inventory_sha256,
        "run_a_equals_run_b": True,
        "records": run_a,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True).encode(
        "utf-8"
    ) + b"\n"
    disposition = write_create_only(args.output, payload)
    print(
        json.dumps(
            {
                "status": "PASS",
                "disposition": disposition,
                "sample_count": len(run_a),
                "payload_object_count": report["payload_object_count"],
                "inventory_sha256": inventory_sha256,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

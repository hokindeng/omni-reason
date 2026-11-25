#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    BASE_FPS,
    MAX_DURATION_SECONDS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    REFERENCE_HEIGHT,
    REFERENCE_WIDTH,
)
from src.pipeline.pipeline import (  # noqa: E402
    generate,
    load_eligible_population,
    load_population_inventory,
    load_selection,
    load_source_manifest,
    verify_locked_dependencies,
)


INVOCATION_SCHEMA = "task375-generation-invocation/3"
ENTRYPOINT = (
    "pipelines/not_ready/"
    "Task_375_prompt_conditioned_robot_subgoal_progress_visualization_data-pipeline/"
    "scripts/generate.py"
)
DEPENDENCY_LOCK = ROOT / "requirements.lock.txt"


def write_create_only(path: Path, payload: bytes) -> str:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite a different invocation: {path}")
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


def invocation_record(args: argparse.Namespace, arguments: list[str]) -> dict[str, Any]:
    if args.selection_file is None:
        raise ValueError("Gate B invocation recording requires --selection-file")
    source = load_source_manifest(args.source_manifest)
    population = load_population_inventory(args.population_inventory)
    eligible = load_eligible_population(
        args.eligible_population,
        source_manifest=source,
        population_inventory=population,
    )
    selection = load_selection(args.selection_file, population, eligible)
    archive = source["archive"]
    runtime = source["runtime_source"]
    dependency_versions = verify_locked_dependencies(DEPENDENCY_LOCK)
    return {
        "schema": INVOCATION_SCHEMA,
        "entrypoint": ENTRYPOINT,
        "arguments": arguments,
        "config": {
            "dataset": {
                "bytes": archive["bytes"],
                "sha256": archive["sha256"],
                "uri": archive["s3_uri"],
                "version_id": archive["version_id"],
            },
            "runtime": {
                "uri": runtime["s3_uri"],
                "version_id": runtime["version_id"],
                "bytes": runtime["bytes"],
                "sha256": runtime["sha256"],
                "commit": runtime["commit"],
            },
            "population_inventory_sha256": hashlib.sha256(
                args.population_inventory.read_bytes()
            ).hexdigest(),
            "eligible_population_inventory_sha256": hashlib.sha256(
                args.eligible_population.read_bytes()
            ).hexdigest(),
            "eligible_population_inventory_digest": eligible["inventory_digest"],
            "expected_full_units": eligible["eligible_units"],
            "source_extraction_report_sha256": hashlib.sha256(
                args.source_extraction_report.read_bytes()
            ).hexdigest(),
            "dependency_lock_sha256": hashlib.sha256(
                DEPENDENCY_LOCK.read_bytes()
            ).hexdigest(),
            "dependency_versions": dependency_versions,
            "destination_policy": "canonical-gate-b-prefix-from-generation-run-id",
            "formal_validation_sample_count": len(selection),
            "base_fps": BASE_FPS,
            "max_duration_seconds": MAX_DURATION_SECONDS,
            "frame_policy": "retain-all-native-captures",
            "main_resolution": [OUTPUT_WIDTH, OUTPUT_HEIGHT],
            "reference_resolution": [REFERENCE_WIDTH, REFERENCE_HEIGHT],
            "reference_asset": "reference/reference_image.png",
            "region": "us-east-2",
            "resume_policy": "verify-complete-skip-partial-reject",
            "selection_file_sha256": hashlib.sha256(
                args.selection_file.read_bytes()
            ).hexdigest(),
            "selection_ordinals": [
                record["population_ordinal"] for record in selection
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay real VIMA-Data into Task 375 RV2V samples")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--vima-bench-root", type=Path, required=True)
    parser.add_argument("--vima-bench-archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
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
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--source-extraction-report", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--allow-trusted-vima-pickle", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--commit")
    parser.add_argument("--invocation-output", type=Path)
    args = parser.parse_args()
    arguments = list(sys.argv[1:])
    if args.formal:
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if args.commit is not None and args.commit != commit:
            raise ValueError("explicit commit does not match clean formal checkout")
        if args.source_extraction_report is None:
            raise ValueError("formal generation requires --source-extraction-report")
    else:
        if args.commit is None:
            raise ValueError("non-formal generation requires --commit")
        commit = args.commit
    if args.formal and args.selection_file is not None and args.invocation_output is None:
        raise ValueError("formal Gate B generation requires --invocation-output")
    invocation_payload: bytes | None = None
    if args.invocation_output is not None:
        if not args.formal or args.selection_file is None:
            raise ValueError("--invocation-output is reserved for formal Gate B generation")
        invocation_payload = (
            json.dumps(
                invocation_record(args, arguments),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ).encode("utf-8")
            + b"\n"
        )
        if (
            args.invocation_output.exists()
            and args.invocation_output.read_bytes() != invocation_payload
        ):
            raise FileExistsError(
                f"refusing generation with a conflicting invocation: {args.invocation_output}"
            )
    records = generate(
        data_root=args.data_root,
        source_archive=args.source_archive,
        output_root=args.output_root,
        source_manifest_path=args.source_manifest,
        population_inventory_path=args.population_inventory,
        eligible_population_path=args.eligible_population,
        vima_bench_root=args.vima_bench_root,
        vima_bench_archive=args.vima_bench_archive,
        commit=commit,
        allow_trusted_vima_pickle=args.allow_trusted_vima_pickle,
        formal=args.formal,
        selection_path=args.selection_file,
        num_samples=args.num_samples,
        source_extraction_report_path=args.source_extraction_report,
    )
    invocation_disposition = None
    if args.invocation_output is not None:
        assert invocation_payload is not None
        invocation_disposition = write_create_only(
            args.invocation_output,
            invocation_payload,
        )
    print(
        json.dumps(
            {
                "count": len(records),
                "invocation_output": (
                    str(args.invocation_output) if args.invocation_output else None
                ),
                "invocation_disposition": invocation_disposition,
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

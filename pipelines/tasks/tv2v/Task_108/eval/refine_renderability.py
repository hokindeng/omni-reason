#!/usr/bin/env python3
"""Reproduce the historical v0.18.0-to-v0.19.0 monotonic refinement."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import PIPELINE_VERSION
from src.pipeline.generate import (
    RVM_MODEL_SHA256,
    candidate_config_paths,
    file_sha256,
    load_config,
    resolve_gt_path,
    validate_inputs,
)
from src.pipeline.pipeline import TaskPipeline
from src.pipeline.population import build_population_configs
from src.pipeline.renderability import (
    audit_candidate_renderability,
    build_report,
    classify_candidate_failure,
    validate_complete_renderability_report,
    write_report_atomic,
)


SOURCE_PIPELINE_VERSION = "0.18.0"
TARGET_PIPELINE_VERSION = "0.19.0"
REFINEMENT_SCHEMA = "task108-monotonic-renderability-refinement/1"


def main() -> None:
    if PIPELINE_VERSION != TARGET_PIPELINE_VERSION:
        raise RuntimeError(
            "This historical helper is valid only at the exact v0.19.0 implementation "
            f"(current pipeline version: {PIPELINE_VERSION}). Run the current renderer's "
            "complete from-scratch audit instead."
        )
    parser = argparse.ArgumentParser(
        description=(
            "Carry forward fail-closed v0.18.0 exclusions and recheck every prior "
            "pass with the camera-compensated current renderer"
        )
    )
    parser.add_argument("--population-audit", type=Path, required=True)
    parser.add_argument(
        "--source-renderability-audit",
        type=Path,
        required=True,
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PIPELINE_ROOT / "config")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    population_report = json.loads(
        args.population_audit.read_text(encoding="utf-8")
    )
    pinned_configs = [
        load_config(path) for path in candidate_config_paths(args.config)
    ]
    configs = build_population_configs(population_report, pinned_configs)
    source_report = json.loads(
        args.source_renderability_audit.read_text(encoding="utf-8")
    )
    validate_complete_renderability_report(
        source_report,
        population_audit=args.population_audit,
        population_report=population_report,
        configs=configs,
        expected_pipeline_version=SOURCE_PIPELINE_VERSION,
    )

    pipeline = TaskPipeline(
        {
            "raw_root": args.raw_root,
            "config": args.config,
            "local_only": True,
        }
    )
    pipeline.ensure_raw(pinned_configs[0])
    gt_path = resolve_gt_path(args.raw_root, "train")
    if (
        pipeline._sha256_file(gt_path)
        != population_report["groundtruth"]["sha256"]
    ):
        raise ValueError("Population audit ground-truth SHA-256 does not match Raw")

    source_by_number = {
        int(result["sample_number"]): result
        for result in source_report["results"]
    }
    results = [
        dict(result)
        for result in source_report["results"]
        if result["status"] == "failed"
    ]
    prior_passes = [
        config
        for config in configs
        if source_by_number[int(config["sample_number"])]["status"] == "passed"
    ]
    for index, config in enumerate(prior_passes, start=1):
        base = {
            "sample_number": int(config["sample_number"]),
            "candidate_id": config["candidate_id"],
            "sequence": config["sequence"],
            "track_id": int(config["track_id"]),
            "raw_frame_start": int(config["raw_frame_start"]),
        }
        try:
            pipeline.ensure_raw(config)
            validate_inputs(config, args.raw_root)
            checked = audit_candidate_renderability(config, args.raw_root)
        except Exception as exc:
            reason = classify_candidate_failure(exc)
            if reason is None:
                raise RuntimeError(
                    "Refinement encountered an infrastructure or contract error at "
                    f"sample {config['sample_number']}: {exc}"
                ) from exc
            result = {
                **base,
                "status": "failed",
                "reason": reason,
                "error": str(exc),
            }
        else:
            result = {
                **base,
                "status": "passed",
                **checked,
            }
        results.append(result)
        report = build_report(
            args.population_audit,
            population_report,
            configs,
            sorted(results, key=lambda item: int(item["sample_number"])),
        )
        report["refinement"] = {
            "schema": REFINEMENT_SCHEMA,
            "source_renderability_audit": {
                "sha256": file_sha256(args.source_renderability_audit),
                "pipeline_version": SOURCE_PIPELINE_VERSION,
                "passed": int(source_report["summary"]["passed"]),
                "failed": int(source_report["summary"]["failed"]),
            },
            "carried_forward_prior_failures": int(
                source_report["summary"]["failed"]
            ),
            "rechecked_prior_passes": index,
            "expected_prior_passes": len(prior_passes),
            "rule": (
                "v0.19.0 preserves every v0.18.0 fail-closed foreground check and "
                "adds deterministic adjacent-frame background registration plus "
                "camera-compensated geometry evidence"
            ),
        }
        write_report_atomic(args.output, report)
        print(
            f"REFINED {index}/{len(prior_passes)} "
            f"sample={config['sample_number']} status={result['status']} "
            f"reason={result.get('reason', 'passed')}"
        )

    final_report = json.loads(args.output.read_text(encoding="utf-8"))
    validate_complete_renderability_report(
        final_report,
        population_audit=args.population_audit,
        population_report=population_report,
        configs=configs,
    )
    if final_report["refinement"]["rechecked_prior_passes"] != len(
        prior_passes
    ):
        raise ValueError("Renderability refinement did not recheck every prior pass")
    print(json.dumps(final_report["summary"], indent=2))


if __name__ == "__main__":
    main()

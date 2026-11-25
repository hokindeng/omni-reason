#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.annotations import (  # noqa: E402
    DIRECTION_COORDINATE_CONVENTION,
    PROMPT_POLICY,
    SCHEMA_VERSION,
    load_annotations,
    seal_manifest,
    seal_record,
    validate_record,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Seal owner-agent-reviewed Task 298 annotations"
    )
    parser.add_argument("--records-json", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--sampling-policy", required=True)
    parser.add_argument("--inference-prompt-sha256", required=True)
    args = parser.parse_args()
    if args.output_json.exists():
        raise ValueError("refusing_to_overwrite_annotation_manifest")
    raw_records = json.loads(args.records_json.read_text(encoding="utf-8"))
    if not isinstance(raw_records, list) or not raw_records:
        raise ValueError("reviewed_annotation_records_missing")
    records = []
    for raw in raw_records:
        if not isinstance(raw, dict):
            raise ValueError("reviewed_annotation_record_not_object")
        unsealed = dict(raw)
        unsealed.pop("annotation_record_digest", None)
        record = seal_record(unsealed)
        validate_record(record)
        records.append(record)
    manifest = seal_manifest({
        "schema_version": SCHEMA_VERSION,
        "task": {
            "id": "Task_298",
            "name": "droid_language_conditioned_robot_task_completion",
        },
        "annotation_policy": {
            "prompt_policy": PROMPT_POLICY,
            "direction_coordinate_convention": DIRECTION_COORDINATE_CONVENTION,
            "model_id": args.model_id,
            "model_revision": args.model_revision,
            "sampling_policy": args.sampling_policy,
            "inference_prompt_sha256": args.inference_prompt_sha256,
            "review_policy": "owner_agent_dense_visual_review/v1",
            "reviewer_role": "owner_agent",
        },
        "records": records,
    })
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    load_annotations(args.output_json)
    print(json.dumps({
        "records": len(records),
        "manifest_digest": manifest["manifest_digest"],
        "output": str(args.output_json),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

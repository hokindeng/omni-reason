#!/usr/bin/env python3
"""Create and optionally publish a content-addressed Task 278 training selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))


def lowercase_sha256(value: str) -> str:
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise argparse.ArgumentTypeError("must be a lowercase SHA-256")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-ledger", type=Path, required=True)
    parser.add_argument("--feature-ledger", type=Path, required=True)
    parser.add_argument("--feature-ledger-sha256", type=lowercase_sha256, required=True)
    parser.add_argument("--feature-ledger-uri", required=True)
    parser.add_argument("--feature-ledger-version-id", required=True)
    parser.add_argument("--screening-policy-id", type=lowercase_sha256, required=True)
    parser.add_argument("--output-ledger", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-result", type=Path)
    parser.add_argument("--publish-s3", action="store_true")
    parser.add_argument("--aws-profile")
    args = parser.parse_args()

    from src.pipeline import config
    from src.pipeline.census_shards import publish_file_create_only
    from src.pipeline.sources import create_s3_client
    from src.pipeline.training_selection import (
        build_training_selection,
        canonical_jsonl_bytes,
        load_jsonl,
        sha256_file,
    )

    if args.output_ledger == args.output_manifest:
        parser.error("output ledger and manifest paths must be different")
    if args.publish_s3 and args.output_result is None:
        parser.error("--publish-s3 requires --output-result")
    candidate_rows = load_jsonl(
        args.candidate_ledger,
        expected_sha256=config.FULL_CENSUS_CANDIDATE_LEDGER_SHA256,
    )
    feature_rows = load_jsonl(
        args.feature_ledger,
        expected_sha256=args.feature_ledger_sha256,
    )
    manifest, selected = build_training_selection(
        candidate_rows,
        feature_rows,
        candidate_ledger_identity={
            "uri": config.FULL_CENSUS_CANDIDATE_LEDGER_URI,
            "sha256": config.FULL_CENSUS_CANDIDATE_LEDGER_SHA256,
            "version_id": config.FULL_CENSUS_CANDIDATE_LEDGER_VERSION_ID,
            "rows": config.EXPECTED_FULL_CANDIDATES,
        },
        feature_ledger_identity={
            "uri": args.feature_ledger_uri,
            "sha256": args.feature_ledger_sha256,
            "version_id": args.feature_ledger_version_id,
            "rows": len(feature_rows),
            "screening_policy_id": args.screening_policy_id,
        },
    )
    args.output_ledger.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.output_ledger.open("xb") as handle:
        handle.write(canonical_jsonl_bytes(selected))
    try:
        with args.output_manifest.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except BaseException:
        args.output_ledger.unlink()
        raise
    printable: dict[str, object] = manifest
    if args.publish_s3:
        client = create_s3_client(args.aws_profile)
        selection_root = (
            f"{config.TRAINING_SELECTION_S3_ROOT}/{manifest['selection_id']}"
        )
        publications = {
            "selected_ledger": publish_file_create_only(
                args.output_ledger,
                f"{selection_root}/{args.output_ledger.name}",
                client=client,
                content_type="application/x-ndjson",
            ),
            "manifest": publish_file_create_only(
                args.output_manifest,
                f"{selection_root}/{args.output_manifest.name}",
                client=client,
                content_type="application/json",
            ),
        }
        result = {
            "schema": "task278-training-selection-result/1",
            "task_id": config.TASK_ID,
            "selection_id": manifest["selection_id"],
            "screening_policy_id": args.screening_policy_id,
            "selected_candidate_count": manifest["counts"][
                "selected_candidate_count"
            ],
            "selected_ledger_sha256": sha256_file(args.output_ledger),
            "selection_manifest_sha256": sha256_file(args.output_manifest),
            "published_artifacts": publications,
            "result": "PASS",
        }
        result["result_id"] = hashlib.sha256(
            json.dumps(
                result,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        args.output_result.parent.mkdir(parents=True, exist_ok=True)
        with args.output_result.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        result_publication = publish_file_create_only(
            args.output_result,
            f"{selection_root}/{args.output_result.name}",
            client=client,
            content_type="application/json",
        )
        printable = {**result, "result_publication": result_publication}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

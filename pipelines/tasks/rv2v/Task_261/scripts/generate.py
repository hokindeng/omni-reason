#!/usr/bin/env python3
"""Generate the eight-sample Task 261 Gate B Validation locally on the VM."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core.base import validate_sample_directory  # noqa: E402
from src.pipeline import (  # noqa: E402
    GRAY_BUCKET,
    SOURCE_FINAL_BUCKET,
    build_metadata,
    build_prompt,
    decode_reference,
    download_versioned,
    droid_metadata_key,
    load_selection,
    object_identity,
    source_keys,
    task261_sample_id,
    validate_generated_sample,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--aws-profile")
    return parser.parse_args()


def require_clean_head(expected_commit: str) -> None:
    if len(expected_commit) != 40 or any(c not in "0123456789abcdef" for c in expected_commit):
        raise ValueError("pipeline-commit must be a full lowercase Git SHA")
    observed = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    if observed != expected_commit:
        raise ValueError("pipeline-commit does not equal repository HEAD")
    dirty = subprocess.check_output(
        [
            "git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain=v1",
            "--untracked-files=all",
        ],
        text=True,
    )
    if dirty:
        raise ValueError("formal generation requires a clean worktree")


def generate_one(client, source_id: str, output_root: Path, pipeline_commit: str) -> dict:
    sample_id = task261_sample_id(source_id)
    destination = output_root / sample_id
    if destination.exists():
        result = validate_sample_directory(destination, expected_commit=pipeline_commit)
        result["status"] = "resumed"
        return result

    keys = source_keys(source_id)
    identities = {
        "task264_metadata": object_identity(
            client, SOURCE_FINAL_BUCKET, keys["task264_metadata"]
        ),
        "target": object_identity(client, SOURCE_FINAL_BUCKET, keys["target"]),
        "gray": object_identity(client, GRAY_BUCKET, keys["gray"]),
    }

    output_root.mkdir(parents=True, exist_ok=True)
    staging_parent = Path(tempfile.mkdtemp(prefix=".task261-staging-", dir=output_root))
    staging = staging_parent / sample_id
    staging.mkdir()
    try:
        task264_metadata_path = staging_parent / "task264-metadata.json"
        download_versioned(
            client, identities["task264_metadata"], task264_metadata_path
        )
        task264_metadata = json.loads(task264_metadata_path.read_text(encoding="utf-8"))
        expected_task264_id = keys["task264_metadata"].split("/")[-2]
        if task264_metadata.get("sample_id") != expected_task264_id:
            raise ValueError("Task 264 metadata identity differs from selected sample")

        raw_metadata_key = droid_metadata_key(task264_metadata)
        identities["droid_metadata"] = object_identity(
            client, SOURCE_FINAL_BUCKET, raw_metadata_key
        )
        droid_metadata_path = staging_parent / "droid-metadata.json"
        download_versioned(
            client, identities["droid_metadata"], droid_metadata_path
        )
        droid_metadata = json.loads(droid_metadata_path.read_text(encoding="utf-8"))
        if droid_metadata.get("uuid") != task264_metadata["source"]["sample_id"]:
            raise ValueError("DROID metadata UUID differs from Task 264 source")
        action = droid_metadata.get("current_task")

        download_versioned(client, identities["gray"], staging / "input_video.mp4")
        download_versioned(client, identities["target"], staging / "target_video.mp4")
        decode_reference(
            staging / "target_video.mp4",
            staging / "reference" / "first_frame.png",
        )
        prompt = build_prompt(action)
        (staging / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        metadata = build_metadata(
            sample_root=staging,
            source_id=source_id,
            task264_metadata=task264_metadata,
            action=action,
            source_objects=identities,
            pipeline_commit=pipeline_commit,
        )
        (staging / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validation = validate_generated_sample(staging, pipeline_commit)
        task264_metadata_path.unlink()
        droid_metadata_path.unlink()
        os.rename(staging, destination)
        staging_parent.rmdir()
        validation["status"] = "written"
        return validation
    except Exception:
        shutil.rmtree(staging_parent, ignore_errors=True)
        raise


def main() -> int:
    args = parse_args()
    require_clean_head(args.pipeline_commit)
    samples = load_selection(args.selection_manifest)

    import boto3

    session = boto3.Session(profile_name=args.aws_profile, region_name=args.region)
    client = session.client("s3")
    completed = []
    for sample in samples:
        result = generate_one(
            client, sample["source_id"], args.output_dir, args.pipeline_commit
        )
        completed.append(result)
        print(
            json.dumps(
                {
                    "event": "sample_complete",
                    "sample_id": task261_sample_id(sample["source_id"]),
                    "status": result["status"],
                },
                sort_keys=True,
            ),
            flush=True,
        )

    receipt = {
        "schema": "task261-local-generation-receipt/1",
        "pipeline_commit": args.pipeline_commit,
        "selection_manifest": str(args.selection_manifest),
        "sample_count": len(completed),
        "sample_ids": [
            task261_sample_id(sample["source_id"]) for sample in samples
        ],
        "all_valid": True,
    }
    receipt_path = args.output_dir / "generation-receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

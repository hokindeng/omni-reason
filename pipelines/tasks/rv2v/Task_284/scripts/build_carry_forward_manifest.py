#!/usr/bin/env python3
"""Bind local prior samples to an official recoverable Final-repair audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(ROOT))

from tools.rv2v_final_repair import (  # noqa: E402
    load_json,
    validate_audit,
    validate_authorization,
    validate_plan,
)

from src.pipeline import config  # noqa: E402
from src.pipeline.carry_forward import (  # noqa: E402
    PAYLOAD_FILES,
    SCHEMA,
    TaskSampleId,
    digest_json,
)


def file_digests(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5()  # noqa: S324 - binds legacy single-part S3 ETags only
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            md5.update(block)
            sha256.update(block)
    return md5.hexdigest(), sha256.hexdigest()


def build_manifest(
    old_root: Path,
    source_commit: str,
    plan: dict,
    authorization: dict,
    audit: dict,
    expected_count: int,
) -> dict:
    plan = validate_plan(plan)
    authorization = validate_authorization(authorization, plan)
    audit = validate_audit(audit, plan, authorization)
    if audit["task"] != {"id": config.TASK_ID, "name": config.TASK_NAME}:
        raise ValueError("repair audit belongs to a different task")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source commit must be an exact 40-character SHA")
    records = {item["relative_key"]: item for item in audit["payload_objects"]}
    samples = []
    source_pipeline_version = None
    for index in range(1, expected_count + 1):
        sample_id = TaskSampleId.from_index(index)
        sample_dir = old_root / sample_id
        files = {}
        for relative in sorted(PAYLOAD_FILES):
            path = sample_dir / relative
            if not path.is_file():
                raise ValueError(f"carry-forward payload is missing: {path}")
            audit_record = records.pop(f"{sample_id}/{relative}", None)
            if audit_record is None:
                raise ValueError(f"repair audit lacks {sample_id}/{relative}")
            size = path.stat().st_size
            if size != audit_record["size"]:
                raise ValueError(f"local/archive size differs: {sample_id}/{relative}")
            etag = audit_record["etag"].strip('"').lower()
            local_md5, local_sha256 = file_digests(path)
            if not re.fullmatch(r"[0-9a-f]{32}", etag) or local_md5 != etag:
                raise ValueError(f"local/archive ETag differs: {sample_id}/{relative}")
            files[relative] = {
                "bytes": size,
                "sha256": local_sha256,
                "etag": audit_record["etag"],
                "source_version_id": audit_record["source_version_id"],
                "archive_version_id": audit_record["archive_version_id"],
            }
        metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("pipeline", {}).get("commit") != source_commit:
            raise ValueError(f"old metadata commit differs: {sample_id}")
        observed_version = metadata["pipeline"].get("version")
        if not isinstance(observed_version, str) or not observed_version:
            raise ValueError(f"old metadata pipeline version is invalid: {sample_id}")
        if source_pipeline_version is None:
            source_pipeline_version = observed_version
        elif source_pipeline_version != observed_version:
            raise ValueError("old metadata mixes pipeline versions")
        samples.append({"sample_id": sample_id, "files": files})
    if records:
        raise ValueError("repair audit contains payload outside the expected sample boundary")
    manifest = {
        "schema_version": SCHEMA,
        "task": {"id": config.TASK_ID, "name": config.TASK_NAME},
        "source_pipeline_commit": source_commit,
        "source_pipeline_version": source_pipeline_version,
        "repair_audit": {
            "audit_digest": audit["audit_digest"],
            "archive_prefix": audit["archive_prefix"],
            "source_prefix": audit["source_prefix"],
        },
        "sample_count": len(samples),
        "samples": samples,
    }
    manifest["manifest_digest"] = digest_json(manifest)
    return manifest


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--repair-plan", type=Path, required=True)
    parser.add_argument("--repair-authorization", type=Path, required=True)
    parser.add_argument("--repair-audit", type=Path, required=True)
    parser.add_argument("--expected-count", type=positive_int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(
        args.old_root,
        args.source_commit,
        load_json(args.repair_plan),
        load_json(args.repair_authorization),
        load_json(args.repair_audit),
        args.expected_count,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({
        "status": "PASS",
        "sample_count": manifest["sample_count"],
        "manifest_digest": manifest["manifest_digest"],
    }, indent=2))


if __name__ == "__main__":
    main()

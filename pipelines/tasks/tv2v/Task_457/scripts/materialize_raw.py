#!/usr/bin/env python3
"""Materialize exact Task 457 Raw versions on approved EC2 compute."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import RAW_PREFIX
from src.pipeline.materialize import extract_zip_atomic, materialize_direct_file

ZIP_TARGETS = {
    "annotations/train/annotation_train.zip": "materialized/annotations/train",
    "annotations/validation/annotation_validation.zip": "materialized/annotations/validation",
    "videos/train/video_train.zip": "materialized/videos/train",
    "videos/validation/video_validation.zip": "materialized/videos/validation",
}
DIRECT_TARGETS = {
    "README.txt": "materialized/README.txt",
    "questions/train.json": "materialized/questions/train.json",
    "questions/validation.json": "materialized/questions/validation.json",
}


def aws_json(arguments: list[str]) -> dict[str, object]:
    result = subprocess.run(
        ["aws", *arguments],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise ValueError("AWS response is not an object")
    return value


def require_worker_role() -> None:
    identity = aws_json(["sts", "get-caller-identity"])
    arn = str(identity.get("Arn") or "")
    if not arn.startswith("arn:aws:sts::__OMNI_AWS_ACCOUNT__:assumed-role/trusted-worker-role/"):
        raise PermissionError("materialization requires trusted-worker-role")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_remote(
    binding: dict[str, object], *, bucket: str, key: str, region: str
) -> None:
    head = aws_json([
        "s3api", "head-object", "--bucket", bucket, "--key", key,
        "--version-id", str(binding["version_id"]), "--checksum-mode", "ENABLED",
        "--region", region,
    ])
    metadata = head.get("Metadata")
    if not isinstance(metadata, dict):
        raise ValueError("S3 object metadata is missing")
    if (
        int(head.get("ContentLength", -1)) != int(binding["bytes"])
        or str(head.get("VersionId")) != str(binding["version_id"])
        or str(head.get("ServerSideEncryption")) != "AES256"
        or metadata.get("sha256") != binding["sha256"]
    ):
        raise ValueError(f"S3 head binding differs for {key}")
    tags = aws_json([
        "s3api", "get-object-tagging", "--bucket", bucket, "--key", key,
        "--version-id", str(binding["version_id"]),
        "--region", region,
    ])
    observed_tags = {
        str(item["Key"]): str(item["Value"])
        for item in tags.get("TagSet", [])
        if isinstance(item, dict) and "Key" in item and "Value" in item
    }
    expected_tags = {
        "Owner": "task-owner",
        "Task": "Task_457",
        "Dataset": "CLEVRER",
    }
    if any(observed_tags.get(key) != value for key, value in expected_tags.items()):
        raise ValueError(f"required S3 tags differ for {key}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    args = parser.parse_args()
    require_worker_role()
    raw_root = args.raw_root.resolve()
    raw_root.mkdir(parents=True, exist_ok=True)
    snapshot = json.loads(
        (TASK_ROOT / "config" / "2026-09-05_raw-snapshot.json").read_text(encoding="utf-8")
    )
    if snapshot.get("prefix") != RAW_PREFIX:
        raise ValueError("Raw snapshot prefix differs from the frozen task prefix")
    region = str(snapshot.get("bucket_region") or "")
    if region != "us-east-2":
        raise ValueError("Raw snapshot region differs from us-east-2")
    parsed = urlparse(snapshot["prefix"])
    bucket = parsed.netloc
    prefix = parsed.path.lstrip("/")
    if parsed.scheme != "s3" or bucket != "__OMNI_TV2V_BUCKET__" or not prefix.endswith("/"):
        raise ValueError("Raw snapshot S3 URI is invalid")
    bindings = snapshot.get("objects")
    if not isinstance(bindings, list) or not all(
        isinstance(binding, dict) for binding in bindings
    ):
        raise ValueError("Raw snapshot objects must be a list of objects")
    expected_paths = set(ZIP_TARGETS) | set(DIRECT_TARGETS) | {"_RAW_MANIFEST.json"}
    observed_paths = [str(binding.get("relative_path") or "") for binding in bindings]
    if (
        len(observed_paths) != len(set(observed_paths))
        or set(observed_paths) != expected_paths
    ):
        raise ValueError("Raw snapshot object set is incomplete or duplicated")
    results = []
    for binding in bindings:
        relative = str(binding["relative_path"])
        if relative not in ZIP_TARGETS and relative not in DIRECT_TARGETS:
            continue
        key = prefix + relative
        validate_remote(binding, bucket=bucket, key=key, region=region)
        with tempfile.TemporaryDirectory(prefix="task457-download-", dir=raw_root) as directory:
            downloaded = Path(directory) / Path(relative).name
            subprocess.run([
                "aws", "s3api", "get-object", "--bucket", bucket, "--key", key,
                "--version-id", str(binding["version_id"]), str(downloaded),
                "--region", region,
            ], check=True, stdout=subprocess.DEVNULL)
            if downloaded.stat().st_size != binding["bytes"] or sha256_file(downloaded) != binding["sha256"]:
                raise ValueError(f"downloaded Raw binding differs for {relative}")
            if relative in ZIP_TARGETS:
                result = extract_zip_atomic(
                    downloaded,
                    raw_root / ZIP_TARGETS[relative],
                    receipt_path=raw_root / "materialized/.receipts" / (Path(relative).stem + ".json"),
                    archive_binding={
                        "s3_uri": snapshot["prefix"] + relative,
                        "version_id": binding["version_id"],
                        "bytes": binding["bytes"],
                        "sha256": binding["sha256"],
                    },
                )
            else:
                result = materialize_direct_file(
                    downloaded,
                    raw_root / DIRECT_TARGETS[relative],
                    expected_sha256=binding["sha256"],
                )
            results.append({"relative_path": relative, **result})
    if len(results) != len(ZIP_TARGETS) + len(DIRECT_TARGETS):
        raise ValueError("not all frozen source objects were materialized")
    print(json.dumps({
        "schema_version": "task457-materialization-audit/1",
        "status": "PASS",
        "raw_snapshot": snapshot["prefix"],
        "object_count": len(results),
        "results": results,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        FileNotFoundError,
        KeyError,
        OSError,
        PermissionError,
        subprocess.CalledProcessError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

#!/usr/bin/env python3
"""Upload exact source annotation files to canonical Raw without overwrite."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import sha256_file  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    AWS_OWNER_TAGGING,
    HF_REVISION,
    MISTAKE_COMMIT,
    RAW_PREFIX,
)


def git_output(repository: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repository), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def put_exact(s3, source: Path, key: str) -> dict:
    digest = sha256_file(source)
    try:
        head = s3.head_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key)
    except s3.exceptions.ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey", "NotFound"}:
            raise
    else:
        if int(head["ContentLength"]) != source.stat().st_size or head.get("Metadata", {}).get(
            "sha256"
        ) != digest:
            raise ValueError(f"existing Raw annotation differs; overwrite refused: {key}")
        return {"key": key, "status": "skipped", "size": source.stat().st_size, "sha256": digest}
    s3.upload_file(
        str(source),
        "__OMNI_TV2V_BUCKET__",
        key,
        ExtraArgs={
            "Metadata": {"sha256": digest},
            "Tagging": AWS_OWNER_TAGGING,
        },
    )
    head = s3.head_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key)
    if int(head["ContentLength"]) != source.stat().st_size:
        raise ValueError(f"Raw annotation upload size mismatch: {key}")
    return {
        "key": key,
        "status": "uploaded",
        "size": source.stat().st_size,
        "sha256": digest,
        "version_id": head.get("VersionId"),
        "etag": head.get("ETag", "").strip('"'),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-annotations-root", type=Path, required=True)
    parser.add_argument("--mistake-repository", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report already exists; choose a new exact path")
    if git_output(args.mistake_repository, "rev-parse", "HEAD") != MISTAKE_COMMIT:
        parser.error("mistake repository revision mismatch")
    hf_relative = [
        Path("README.md"),
        Path("fine-grained-annotations/actions.csv"),
        Path("fine-grained-annotations/train.csv"),
        Path("fine-grained-annotations/validation.csv"),
        Path("fine-grained-annotations/test.csv"),
        Path("coarse-annotations/coarse_seq_views.txt"),
    ]
    mistake_relative = [
        Path(value)
        for value in git_output(
            args.mistake_repository, "ls-tree", "-r", "--name-only", "HEAD"
        ).splitlines()
    ]
    session = boto3.Session(profile_name=args.aws_profile) if args.aws_profile else boto3.Session()
    s3 = session.client("s3")
    base = RAW_PREFIX.removeprefix("s3://__OMNI_TV2V_BUCKET__/")
    objects = []
    for relative in hf_relative:
        objects.append(
            put_exact(
                s3,
                args.hf_annotations_root / relative,
                f"{base}source_annotations/huggingface-{HF_REVISION}/{relative.as_posix()}",
            )
        )
    for relative in mistake_relative:
        objects.append(
            put_exact(
                s3,
                args.mistake_repository / relative,
                f"{base}source_annotations/mistake-{MISTAKE_COMMIT}/{relative.as_posix()}",
            )
        )
    report = {
        "schema": "task289-annotation-intake/1",
        "huggingface_revision": HF_REVISION,
        "mistake_commit": MISTAKE_COMMIT,
        "object_count": len(objects),
        "total_bytes": sum(item["size"] for item in objects),
        "objects": objects,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report), "objects": len(objects)}))


if __name__ == "__main__":
    main()

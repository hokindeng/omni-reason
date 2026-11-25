#!/usr/bin/env python3
"""Restore the versioned, checksum-bound source cohort from Raw without overwriting files."""

import argparse
import hashlib
import json
import os
import pathlib
import re
import uuid
import boto3

TASK = pathlib.Path(__file__).resolve().parents[1]
REPO = TASK.parents[2]
PREFIX = "raw/taxonomy/Task_506_traffic_event_causal_qa_visualization_data-pipeline/"


def safe_path(root, relative):
    rel = pathlib.PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("unsafe source-relative path")
    dest = (root / str(rel)).resolve()
    if not dest.is_relative_to(root):
        raise ValueError("source path escapes destination")
    return dest


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(client, binding, dest):
    uri = binding["uri"]
    expected = binding["sha256"]
    version = binding["version_id"]
    if (
        not uri.startswith("s3://__OMNI_TV2V_BUCKET__/" + PREFIX)
        or not re.fullmatch("[0-9a-f]{64}", expected)
        or not version
        or version == "null"
    ):
        raise ValueError("invalid immutable Raw binding")
    if dest.exists():
        if not dest.is_file() or dest.is_symlink() or digest(dest) != expected:
            raise ValueError(
                "existing source mismatch; refusing overwrite: " + str(dest)
            )
        return "verified_existing"
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.parent / (dest.name + ".partial-" + uuid.uuid4().hex)
    response = client.get_object(
        Bucket="__OMNI_TV2V_BUCKET__", Key=uri[len("s3://__OMNI_TV2V_BUCKET__/") :], VersionId=version
    )
    if response.get("VersionId") != version:
        raise ValueError("S3 returned a different version")
    with temporary.open("xb") as f:
        for chunk in iter(lambda: response["Body"].read(1024 * 1024), b""):
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
    response["Body"].close()
    if digest(temporary) != expected:
        raise ValueError("download checksum mismatch; retained partial evidence")
    if "bytes" in binding and temporary.stat().st_size != binding["bytes"]:
        raise ValueError("download size mismatch")
    os.link(temporary, dest)
    temporary.unlink()
    return "downloaded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=pathlib.Path, required=True)
    parser.add_argument(
        "--binding",
        type=pathlib.Path,
        default=TASK / "config/2026-09-08_source-catalog.json",
    )
    args = parser.parse_args()
    root = args.source_root.resolve()
    if root == REPO or root.is_relative_to(REPO):
        raise ValueError("source data must remain outside the Git checkout")
    binding = json.loads(args.binding.read_text())
    client = boto3.client("s3", region_name="us-east-1")
    counts = {}

    def restore(record, relative):
        result = fetch(client, record, safe_path(root, relative))
        counts[result] = counts.get(result, 0) + 1

    restore(binding, "curation.json")
    catalog = json.loads((root / "curation.json").read_text())
    if catalog.get("schema") != "task506-screened-source-catalog/1":
        raise ValueError("unsupported source catalog")
    for item in catalog["annotation_objects"]:
        restore(item, item["relative_path"])
    for item in catalog["videos"]:
        restore(item, item["relative_path"])
        screening = item["screening"]
        record = {
            "uri": screening["evidence_uri"],
            "version_id": screening["evidence_version_id"],
            "sha256": screening["evidence_sha256"],
        }
        restore(record, screening["evidence_relative_path"])
    print(json.dumps({"status": "SOURCE_RESTORE_VERIFIED", "counts": counts}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create-only versioned Raw S3 retention with exact-version byte readback."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading

WRITE_LOCK = threading.Lock()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def aws(args, env):
    return json.loads(subprocess.check_output(
        ["aws", *args, "--output", "json"], text=True, env=env, stderr=subprocess.PIPE
    ))


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def verify_version(bucket, key, version_id, local, digest, size, env):
    head = aws(["s3api", "head-object", "--bucket", bucket, "--key", key, "--version-id", version_id], env)
    if head["ContentLength"] != size or head.get("Metadata", {}).get("sha256") != digest:
        raise ValueError(f"S3 head identity differs: {key}")
    with tempfile.TemporaryDirectory(prefix="task497-readback-") as temporary:
        target = Path(temporary) / "object"
        aws(["s3api", "get-object", "--bucket", bucket, "--key", key, "--version-id", version_id, str(target)], env)
        if target.stat().st_size != size or sha256(target) != digest:
            raise ValueError(f"S3 exact-version readback differs: {key}")
    return {
        "uri": f"s3://{bucket}/{key}",
        "version_id": version_id,
        "sha256": digest,
        "bytes": size,
        "readback_verified": True,
    }


def retain_one(item, bucket, prefix, env):
    clip, name, local = item
    key = f"{prefix}/{clip}/{name}"
    digest, size = sha256(local), local.stat().st_size
    try:
        current = aws(["s3api", "head-object", "--bucket", bucket, "--key", key], env)
    except subprocess.CalledProcessError:
        current = None
    if current is not None:
        if current["ContentLength"] != size or current.get("Metadata", {}).get("sha256") != digest:
            raise ValueError(f"Refusing to overwrite existing different Raw object: {key}")
        version_id = current.get("VersionId")
        if not version_id:
            raise ValueError(f"Existing Raw object lacks a version: {key}")
    else:
        result = aws([
            "s3api", "put-object", "--bucket", bucket, "--key", key, "--body", str(local),
            "--metadata", f"sha256={digest},task=Task_497,contract=intake-nine-gateb-20260921",
        ], env)
        version_id = result.get("VersionId")
        if not version_id:
            raise ValueError(f"PutObject did not return a version: {key}")
    return clip, name, verify_version(bucket, key, version_id, local, digest, size, env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--credentials-file", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.prefix.startswith("raw/intake-nine-gateb-20260921/Task_497_appearance_reference_guided_skeletal_animation/"):
        raise ValueError("Raw prefix is outside the new-generation Task_497 namespace")
    env = dict(os.environ)
    env.update(AWS_SHARED_CREDENTIALS_FILE=str(args.credentials_file), AWS_PROFILE=args.profile,
               AWS_REGION=args.region, AWS_DEFAULT_REGION=args.region)
    versioning = aws(["s3api", "get-bucket-versioning", "--bucket", args.bucket], env)
    if versioning.get("Status") != "Enabled":
        raise ValueError("Raw bucket versioning is not Enabled")
    records = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    receipts = json.loads(args.receipts.read_text()) if args.receipts.exists() else {}
    work = []
    unique_records = {record["clip"]: record for record in records}
    for record in unique_records.values():
        clip = record["clip"]
        source = args.source_root / clip
        names = ["skeleton.mp4", *[f"v{index:03d}.mp4" for index in range(4)],
                 *[f"v{index:03d}.json" for index in range(4)]]
        if int(record.get("source_frames", record["frames"])) > 200:
            names.extend([
                "source.glb", "extended/provenance.json",
                *[f"extended/v{index:03d}.mp4" for index in range(4)],
                *[f"extended/v{index:03d}.json" for index in range(4)],
            ])
        receipts.setdefault(clip, {"prefix": f"s3://{args.bucket}/{args.prefix}/{clip}", "files": {}})
        for name in names:
            if name in receipts[clip]["files"]:
                existing = receipts[clip]["files"][name]
                verify_version(args.bucket, f"{args.prefix}/{clip}/{name}", existing["version_id"],
                               source / name, existing["sha256"], existing["bytes"], env)
            else:
                work.append((clip, name, source / name))
    args.receipts.parent.mkdir(parents=True, exist_ok=True)
    save(args.receipts, receipts)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(retain_one, item, args.bucket, args.prefix, env) for item in work]
        for future in concurrent.futures.as_completed(futures):
            clip, name, receipt = future.result()
            with WRITE_LOCK:
                receipts[clip]["files"][name] = receipt
                save(args.receipts, receipts)
            print(json.dumps({"clip": clip, "file": name, "version_id": receipt["version_id"]}), flush=True)
    print(json.dumps({"clips": len(receipts), "objects": sum(len(item["files"]) for item in receipts.values()),
                      "all_exact_version_readback": True, "receipts": str(args.receipts)}))


if __name__ == "__main__":
    main()

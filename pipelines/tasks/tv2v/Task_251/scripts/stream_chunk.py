#!/usr/bin/env python3
import argparse, hashlib, json, os, time
from pathlib import Path

# DROID stores these videos in Xet, but anonymous Xet token requests are
# rate-limited far below the payload throughput available from the official
# Hugging Face HTTP fallback. Set this before importing huggingface_hub.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import boto3
from botocore.exceptions import ClientError
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

REPO = "cadene/droid"
REVISION = "c8fbc029c9786fd4377ea20d9535e86d88199c0f"
VIEWS = ("observation.images.exterior_image_2_left", "observation.images.wrist_image_left")


def download_with_rate_limit_retry(path: str, scratch: Path) -> Path:
    """Download one pinned object, waiting out anonymous Hub rate limits."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return Path(hf_hub_download(
                REPO,
                path,
                repo_type="dataset",
                revision=REVISION,
                local_dir=scratch,
            ))
        except HfHubHTTPError as exc:
            if exc.response is None or exc.response.status_code != 429:
                raise
            retry_after = exc.response.headers.get("Retry-After")
            delay = max(300, int(retry_after)) if retry_after and retry_after.isdigit() else 300
            print(json.dumps({
                "event": "huggingface_rate_limit",
                "path": path,
                "attempt": attempt,
                "retry_in_seconds": delay,
            }), flush=True)
            time.sleep(delay)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--first-chunk", type=int, required=True)
    p.add_argument("--last-chunk", type=int, required=True)
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--inventory-sha256", required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    p.add_argument("--prefix", default="raw/taxonomy/Task_251_real_robot_cross_view_translation/")
    args = p.parse_args()
    if not 0 <= args.first_chunk <= args.last_chunk <= 92:
        p.error("chunk range must be within 0..92")
    payload = args.inventory.read_bytes()
    if hashlib.sha256(payload).hexdigest() != args.inventory_sha256:
        raise SystemExit("inventory SHA-256 mismatch")
    rows = [json.loads(line) for line in payload.splitlines()]
    if any(row["repo"] != REPO or row["revision"] != REVISION for row in rows):
        raise SystemExit("inventory source identity drift")
    selected = [row for row in rows if any(row["path"].startswith(f"videos/chunk-{c:03d}/")
                for c in range(args.first_chunk, args.last_chunk + 1))]
    view_order = {view: index for index, view in enumerate(VIEWS)}
    selected.sort(key=lambda row: (
        row["path"].rsplit("/", 1)[-1].encode(),
        view_order[row["path"].split("/")[-2]],
    ))
    pairs = {}
    uploaded = skipped = 0
    started = time.time()
    for ordinal, row in enumerate(selected, 1):
        episode = row["path"].rsplit("/", 1)[-1]
        pairs.setdefault(episode, set()).add(row["path"].split("/")[-2])
    if not pairs or any(views != set(VIEWS) for views in pairs.values()):
        raise SystemExit("selected inventory has missing/unpaired views")
    s3 = boto3.client("s3", region_name="us-east-2")
    for ordinal, row in enumerate(selected, 1):
        key = args.prefix + row["path"]
        try:
            if s3.head_object(Bucket=args.bucket, Key=key)["ContentLength"] == row["bytes"]:
                skipped += 1
                if ordinal % 100 == 0:
                    print(json.dumps({"processed": ordinal, "total": len(selected),
                                      "uploaded": uploaded, "skipped": skipped,
                                      "elapsed_seconds": round(time.time() - started, 1)}), flush=True)
                continue
            raise RuntimeError(f"existing size mismatch: s3://{args.bucket}/{key}")
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in ("404", "NoSuchKey"):
                raise
        local = download_with_rate_limit_retry(row["path"], args.scratch)
        s3.upload_file(str(local), args.bucket, key)
        if s3.head_object(Bucket=args.bucket, Key=key)["ContentLength"] != row["bytes"]:
            raise RuntimeError(f"readback size mismatch: {key}")
        local.unlink()
        uploaded += 1
        if ordinal % 100 == 0 or ordinal == len(selected):
            print(json.dumps({"processed": ordinal, "total": len(selected),
                              "uploaded": uploaded, "skipped": skipped,
                              "elapsed_seconds": round(time.time() - started, 1)}), flush=True)

if __name__ == "__main__":
    main()

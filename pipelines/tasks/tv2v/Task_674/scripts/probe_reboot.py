"""Cloud readback of all selected REBOOT real-robot camera chunks."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import boto3


BUCKET = "__OMNI_TV2V_BUCKET__"


def probe(row: dict, cache: Path) -> dict:
    s3 = boto3.client("s3", region_name="us-east-2")
    key = row["video_key"]
    version = row["video_version_id"]
    head = s3.head_object(Bucket=BUCKET, Key=key, VersionId=version)
    if head["ContentLength"] != row["video_bytes"] or head["ETag"].strip('"') != row["video_etag"]:
        raise ValueError("pinned REBOOT source changed: " + key)
    path = cache / (hashlib.sha256(key.encode()).hexdigest() + ".mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size != row["video_bytes"]:
        temp = path.with_suffix(".download")
        if temp.exists():
            temp.unlink()
        body = s3.get_object(Bucket=BUCKET, Key=key, VersionId=version)["Body"]
        with temp.open("wb") as output:
            for chunk in body.iter_chunks(chunk_size=4 * 1024 * 1024):
                output.write(chunk)
        if temp.stat().st_size != row["video_bytes"]:
            temp.unlink()
            raise ValueError("incomplete REBOOT cloud download: " + key)
        temp.replace(path)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != row["video_sha256"]:
        raise ValueError("REBOOT source artifact hash mismatch: " + key)
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,nb_frames", "-of", "json", str(path),
    ], text=True))["streams"][0]
    fps = Fraction(info["avg_frame_rate"])
    return {**row, "source_frame_count": int(info["nb_frames"]), "source_fps": float(fps), "source_width": info["width"], "source_height": info["height"], "codec": info["codec_name"], "eligible_media_contract": fps == 30 and info["width"] == 640 and info["height"] == 480}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-key", required=True)
    parser.add_argument("--plan-version", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    raw = boto3.client("s3", region_name="us-east-2").get_object(Bucket=BUCKET, Key=args.plan_key, VersionId=args.plan_version)["Body"].read()
    if hashlib.sha256(raw).hexdigest() != args.plan_sha256:
        raise ValueError("cloud REBOOT plan hash mismatch")
    plan = json.loads(raw)
    rows, errors = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(probe, row, args.cache): row["video_key"] for row in plan["chunks"]}
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except Exception as error:
                errors.append({"key": futures[future], "error": str(error)})
    rows.sort(key=lambda row: row["video_key"])
    report = {"schema": "task674-reboot-chunk-probe/1", "plan_sha256": args.plan_sha256, "chunks": rows, "errors": errors}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"chunks":len(rows), "errors":len(errors), "eligible_chunks":sum(r["eligible_media_contract"] for r in rows), "report":str(args.report)}))
    if errors:
        raise ValueError("REBOOT chunk probe failed; inspect cloud report")


if __name__ == "__main__":
    main()

"""Cloud-only exact-version AgiBot source probe for a frozen metadata plan."""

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
    key = row["key"]
    head = s3.head_object(Bucket=BUCKET, Key=key)
    size = head["ContentLength"]
    etag = head["ETag"].strip('"')
    if size != row["bytes"] or etag != row["etag"]:
        raise ValueError("Raw object changed after metadata plan: " + key)
    version = head["VersionId"]
    path = cache / row["task_id"] / f"{row['episode_id']}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size != size:
        temp = path.with_suffix(".download")
        if temp.exists():
            temp.unlink()
        body = s3.get_object(Bucket=BUCKET, Key=key, VersionId=version)["Body"]
        with temp.open("wb") as output:
            for chunk in body.iter_chunks(chunk_size=4 * 1024 * 1024):
                output.write(chunk)
        if temp.stat().st_size != size:
            temp.unlink()
            raise ValueError("incomplete exact-version cloud download: " + key)
        temp.replace(path)
    with path.open("rb") as source:
        sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames",
        "-of", "json", str(path),
    ]
    info = json.loads(subprocess.check_output(command, text=True))["streams"][0]
    count = info.get("nb_frames")
    if not count or count == "N/A":
        counted = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames", "-of", "json", str(path),
        ], text=True))
        count = counted["streams"][0]["nb_read_frames"]
    fps = Fraction(info["avg_frame_rate"])
    eligible = (fps == 30 and info["width"] == 640 and info["height"] == 480 and int(count) >= 180)
    return {
        **row,
        "video_version_id": version,
        "video_sha256": sha256,
        "source_frame_count": int(count),
        "source_fps": float(fps),
        "source_width": info["width"],
        "source_height": info["height"],
        "codec": info["codec_name"],
        "eligible_media_contract": eligible,
        "window_count": int(count) // 180 if eligible else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-key", required=True)
    parser.add_argument("--plan-version", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    s3 = boto3.client("s3", region_name="us-east-2")
    raw = s3.get_object(Bucket=BUCKET, Key=args.plan_key, VersionId=args.plan_version)["Body"].read()
    if hashlib.sha256(raw).hexdigest() != args.plan_sha256:
        raise ValueError("cloud metadata plan digest mismatch")
    plan = json.loads(raw)
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(probe, row, args.cache): row["key"] for row in plan}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as error:
                errors.append({"key": futures[future], "error": str(error)})
    results.sort(key=lambda row: (int(row["task_id"]), int(row["episode_id"])))
    report = {"schema": "task674-agibot-source-probe/1", "plan_sha256": args.plan_sha256, "sources": results, "errors": errors}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"sources": len(results), "errors": len(errors), "eligible_sources": sum(row["eligible_media_contract"] for row in results), "eligible_windows": sum(row["window_count"] for row in results), "report": str(args.report)}))
    if errors:
        raise ValueError("some source probes failed; inspect cloud report")


if __name__ == "__main__":
    main()

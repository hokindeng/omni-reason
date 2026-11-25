"""Cloud-only whole-source decode and per-window motion/black-frame census."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import numpy as np


BUCKET = "__OMNI_TV2V_BUCKET__"
FRAME_PIXELS = 80 * 60


def path_for(record: dict, fallback: Path) -> Path:
    key = record["video_key"]
    if record["dataset"] == "AgiBotWorld-Beta" and "upstream_task_id" in record:
        path = Path("/srv/task674/agibot-probe") / record["upstream_task_id"] / (record["episode_id"] + ".mp4")
    elif record["dataset"] == "REBOOT":
        path = Path("/srv/task674/reboot-chunks") / (hashlib.sha256(key.encode()).hexdigest() + ".mp4")
    elif record["dataset"] == "AIST Bimanual":
        path = Path("/srv/task674/aist-videos") / key.split("/")[-1]
    elif record["dataset"] == "RoboMIND 2.0":
        path = Path("/srv/task674/robomind-ingest") / (hashlib.sha256(record["source_hdf5_key"].encode()).hexdigest()[:20] + ".mp4")
    else:
        path = fallback / (hashlib.sha256((key + record["video_version_id"]).encode()).hexdigest() + ".mp4")
    if path.exists() and path.stat().st_size == record["video_bytes"]:
        return path
    path = fallback / (hashlib.sha256((key + record["video_version_id"]).encode()).hexdigest() + ".mp4")
    if not path.exists():
        boto3.client("s3", region_name="us-east-2").download_file(BUCKET, key, str(path), ExtraArgs={"VersionId": record["video_version_id"]})
    if path.stat().st_size != record["video_bytes"]:
        raise ValueError("cached source size mismatch: " + key)
    return path


def audit_source(records: list[dict], fallback: Path) -> list[dict]:
    source = records[0]
    path = path_for(source, fallback)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != source["video_sha256"]:
        raise ValueError("source SHA-256 mismatch: " + source["video_key"])
    for row in records[1:]:
        if row["video_sha256"] != digest or row["source_fps"] != source["source_fps"]:
            raise ValueError("shared source object metadata conflicts")
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
        "-vf", "fps=2,scale=80:60,format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    output = subprocess.run(command, capture_output=True, check=True).stdout
    if len(output) % FRAME_PIXELS:
        raise ValueError("downsampled gray source byte count invalid")
    frames = np.frombuffer(output, dtype=np.uint8).reshape(-1, 60, 80)
    if len(frames) < 12:
        raise ValueError("source too short for a six-second audit")
    rows = []
    for row in records:
        first = round(row["source_start_frame"] * 2 / row["source_fps"])
        window = frames[first:first + 12]
        if len(window) != 12:
            raise ValueError("audit window outside decoded source")
        diff = np.abs(window[1:].astype(np.int16) - window[:-1].astype(np.int16))
        scores = np.mean(diff, axis=(1, 2))
        black = np.mean(window < 8, axis=(1, 2))
        rows.append({
            "ordinal": row["ordinal"], "dataset": row["dataset"], "source_id": row["source_id"],
            "motion_mean": round(float(np.mean(scores)), 3),
            "motion_max": round(float(np.max(scores)), 3),
            "black_frame_count": int(np.sum(black > 0.95)),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-key", required=True)
    parser.add_argument("--inventory-version", required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    body = boto3.client("s3", region_name="us-east-2").get_object(Bucket=BUCKET, Key=args.inventory_key, VersionId=args.inventory_version)["Body"].read()
    if hashlib.sha256(body).hexdigest() != args.inventory_sha256:
        raise ValueError("cloud inventory SHA-256 mismatch")
    inventory = json.loads(body)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in inventory["records"]:
        groups[(row["video_key"], row["video_version_id"])].append(row)
    args.cache.mkdir(parents=True, exist_ok=True)
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(audit_source, group, args.cache): key for key, group in groups.items()}
        for future in as_completed(futures):
            try:
                results.extend(future.result())
            except Exception as error:
                errors.append({"source_key": futures[future][0], "error": str(error)})
    results.sort(key=lambda row: row["ordinal"])
    report = {"schema":"task674-candidate-motion-audit/1","inventory_sha256":args.inventory_sha256,"records":results,"errors":errors}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"sources":len(groups),"windows":len(results),"errors":len(errors),"black_windows":sum(r["black_frame_count"]>0 for r in results),"motion_below_1":sum(r["motion_mean"]<1 for r in results),"report":str(args.report)}))
    if errors:
        raise ValueError("candidate motion audit failed; inspect cloud report")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.base import validate_sample
from src.pipeline.config import (FPS, FRAME_COUNT, HEIGHT, INPUT_VIEW, PROMPT,
                                 TARGET_VIEW, WIDTH)

def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--pipeline-commit", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    s3 = boto3.client("s3", region_name="us-east-2")
    records, episodes, fingerprints = [], set(), set()
    for sample in sorted(args.samples.glob("Task_251_*"), key=lambda path: path.name.encode()):
        metadata = validate_sample(sample, args.pipeline_commit, sample.name)
        if (sample / "prompt.txt").read_text() != PROMPT + "\n":
            raise ValueError(f"Prompt mismatch: {sample.name}")
        optional = metadata["optional"]
        if optional["input_view"] != INPUT_VIEW or optional["target_view"] != TARGET_VIEW:
            raise ValueError(f"view mismatch: {sample.name}")
        if optional["source_frame_end"] - optional["source_frame_start"] != FRAME_COUNT:
            raise ValueError(f"window mismatch: {sample.name}")
        if abs((optional["source_time_end_seconds"] - optional["source_time_start_seconds"])
               - FRAME_COUNT / FPS) > 1e-9:
            raise ValueError(f"time mismatch: {sample.name}")
        episode = optional["episode_index"]
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if episode in episodes or fingerprint in fingerprints:
            raise ValueError("duplicate episode or fingerprint")
        episodes.add(episode); fingerprints.add(fingerprint)
        for role in ("input", "target"):
            media = metadata["media"][role]
            if (media["width"], media["height"], media["fps"], media["num_frames"]) != (
                    WIDTH, HEIGHT, float(FPS), FRAME_COUNT):
                raise ValueError(f"media mismatch: {sample.name}/{role}")
            video = sample / media["file"]
            probe = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_entries", "stream=codec_name,pix_fmt,codec_type",
                "-of", "json", str(video)], text=True))["streams"]
            if probe != [{"codec_name": "h264", "codec_type": "video", "pix_fmt": "yuv420p"}]:
                raise ValueError(f"codec/audio mismatch: {sample.name}/{role}")
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "null", "-"], check=True)
            raw = optional["raw_objects"][role]
            head = s3.head_object(Bucket="__OMNI_TV2V_BUCKET__", Key=raw["key"], VersionId=raw["version_id"])
            if head["ContentLength"] != raw["bytes"] or head["ETag"].strip('"') != raw["etag"]:
                raise ValueError(f"Raw identity mismatch: {sample.name}/{role}")
        files = []
        for path in sorted(sample.iterdir(), key=lambda value: value.name.encode()):
            files.append({"name": path.name, "bytes": path.stat().st_size, "sha256": digest(path)})
        records.append({"sample_id": sample.name, "episode_index": episode,
                        "fingerprint": fingerprint, "files": files})
    if not records:
        raise ValueError("no samples")
    result = {"schema_version": "task251-gate-b-validation-audit/1",
              "pipeline_commit": args.pipeline_commit, "sample_count": len(records),
              "payload_object_count": len(records) * 4,
              "payload_bytes": sum(f["bytes"] for row in records for f in row["files"]),
              "full_decode_pass": True, "raw_version_readback_pass": True, "samples": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("sample_count", "payload_object_count", "payload_bytes")}, sort_keys=True))

if __name__ == "__main__":
    main()

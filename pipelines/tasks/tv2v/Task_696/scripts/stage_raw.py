#!/usr/bin/env python3
"""Create-only preservation of CaptainCook4D 360p source videos in Raw S3."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

BUCKET = "__OMNI_TV2V_BUCKET__"
PREFIX = "raw/taxonomy/Task_696_instruction_conditioned_procedural_execution_outcome_continuation_data-pipeline"


def run(command: list[str], *, capture: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, capture_output=capture, text=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def head(key: str) -> dict | None:
    result = subprocess.run(
        ["aws", "s3api", "head-object", "--bucket", BUCKET, "--key", key, "--output", "json"],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        return json.loads(result.stdout)
    if "404" in result.stderr or "Not Found" in result.stderr or "NoSuchKey" in result.stderr:
        return None
    raise RuntimeError(f"cannot safely inspect s3://{BUCKET}/{key}: {result.stderr.strip()}")


def probe_video(path: Path) -> dict:
    payload = json.loads(run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames:format=duration",
        "-of", "json", str(path),
    ]).stdout)
    stream = payload["streams"][0]
    num, den = (int(x) for x in stream["avg_frame_rate"].split("/"))
    duration = float(payload["format"]["duration"])
    frames = int(stream.get("nb_frames") or round(duration * num / den))
    return {
        "width": int(stream["width"]), "height": int(stream["height"]),
        "fps_numerator": num, "fps_denominator": den,
        "num_frames": frames, "duration_seconds": duration,
    }


def metadata_from_head(recording_id: str, member: str, source_kind: str, observed: dict) -> dict:
    metadata = observed.get("Metadata", {})
    required = ("sha256", "width", "height", "fps-numerator", "fps-denominator", "num-frames", "duration-milliseconds", "source-kind")
    if any(key not in metadata for key in required):
        raise ValueError(f"existing Raw video lacks frozen metadata: {recording_id}")
    if metadata["source-kind"] != source_kind:
        raise ValueError(f"existing Raw source kind differs: {recording_id}")
    return {
        "recording_id": recording_id,
        "member": member,
        "s3_uri": f"s3://{BUCKET}/{PREFIX}/{member}",
        "version_id": str(observed["VersionId"]),
        "sha256": metadata["sha256"],
        "bytes": int(observed["ContentLength"]),
        "width": int(metadata["width"]),
        "height": int(metadata["height"]),
        "fps_numerator": int(metadata["fps-numerator"]),
        "fps_denominator": int(metadata["fps-denominator"]),
        "num_frames": int(metadata["num-frames"]),
        "duration_seconds": int(metadata["duration-milliseconds"]) / 1000,
        "source_kind": source_kind,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--links-json", type=Path, required=True)
    parser.add_argument("--download-root", type=Path, required=True)
    parser.add_argument("--inventory-output", type=Path, required=True)
    parser.add_argument("--inventory-key", default="source-inventory.json")
    parser.add_argument("--recording-id", action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit("Raw writes require explicit --execute")
    links = json.loads(args.links_json.read_text(encoding="utf-8"))
    if len(links) != 384:
        raise ValueError(f"expected 384 publisher recording entries, observed {len(links)}")
    selected_ids = sorted(
        set(args.recording_id) if args.recording_id else set(links),
        key=lambda value: tuple(int(part) if part.isdigit() else part for part in value.split("_")),
    )
    unknown = sorted(set(selected_ids) - set(links))
    if unknown:
        raise ValueError(f"unknown recording ids: {unknown}")
    inventory_key = f"{PREFIX}/{args.inventory_key}"
    args.download_root.mkdir(parents=True, exist_ok=True)
    videos = []
    for ordinal, recording_id in enumerate(selected_ids, 1):
        values = links[recording_id]
        url = values.get("gopro_360p")
        source_kind = "gopro_360p"
        if not url:
            url = values.get("hololens_sync_pv_video")
            source_kind = "hololens_sync_pv_fallback"
        if not url:
            raise ValueError(f"no publisher 360p video for {recording_id}")
        member = f"videos/{recording_id}_360p.mp4"
        key = f"{PREFIX}/{member}"
        observed = head(key)
        if observed is not None:
            row = metadata_from_head(recording_id, member, source_kind, observed)
            state = "verified-existing"
        else:
            local = args.download_root / f"{recording_id}_360p.mp4"
            run(["curl", "--fail", "--location", "--continue-at", "-", "--silent", "--show-error", "--output", str(local), str(url)], capture=True)
            probe = probe_video(local)
            run(["ffmpeg", "-v", "error", "-i", str(local), "-map", "0:v:0", "-f", "null", "-"])
            digest = sha256_file(local)
            metadata = (
                f"sha256={digest},width={probe['width']},height={probe['height']},"
                f"fps-numerator={probe['fps_numerator']},fps-denominator={probe['fps_denominator']},"
                f"num-frames={probe['num_frames']},duration-milliseconds={round(probe['duration_seconds'] * 1000)},"
                f"source-kind={source_kind}"
            )
            run([
                "aws", "s3api", "put-object", "--bucket", BUCKET, "--key", key,
                "--body", str(local), "--if-none-match", "*", "--metadata", metadata,
                "--output", "json",
            ])
            observed = head(key)
            if observed is None:
                raise RuntimeError(f"Raw object disappeared after upload: {recording_id}")
            row = metadata_from_head(recording_id, member, source_kind, observed)
            if row["bytes"] != local.stat().st_size or row["sha256"] != digest:
                raise ValueError(f"Raw readback identity mismatch: {recording_id}")
            local.unlink()
            state = "created"
        videos.append(row)
        print(json.dumps({"ordinal": ordinal, "total": len(selected_ids), "recording_id": recording_id, "state": state, "bytes": row["bytes"]}, sort_keys=True), flush=True)

    inventory = {
        "schema_version": "task696-source-inventory/1",
        "dataset": "CaptainCook4D",
        "source_revisions": {
            "main": "1137b884e038cc128589c18eab215024018fb642",
            "annotations": "a8a920a3293c4db27099a20ddbe3a3a9be1283e3",
            "downloader": "cf248fe2139fc6e37f9737141ec719948fbd1747",
        },
        "raw_prefix": f"s3://{BUCKET}/{PREFIX}/",
        "video_count": len(videos),
        "publisher_total_video_count": len(links),
        "scope": "complete" if len(videos) == len(links) else "selected-validation-sources",
        "video_bytes": sum(row["bytes"] for row in videos),
        "videos": videos,
    }
    args.inventory_output.parent.mkdir(parents=True, exist_ok=True)
    args.inventory_output.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    digest = sha256_file(args.inventory_output)
    existing_inventory = head(inventory_key)
    if existing_inventory is None:
        run([
            "aws", "s3api", "put-object", "--bucket", BUCKET, "--key", inventory_key,
            "--body", str(args.inventory_output), "--if-none-match", "*", "--metadata", f"sha256={digest}",
            "--output", "json",
        ])
        existing_inventory = head(inventory_key)
    if existing_inventory is None or existing_inventory.get("Metadata", {}).get("sha256") != digest:
        raise ValueError("source-inventory.json differs from the create-only Raw object")
    print(json.dumps({"status": "PASS", "video_count": len(videos), "video_bytes": inventory["video_bytes"], "inventory_sha256": digest, "inventory_version_id": existing_inventory["VersionId"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

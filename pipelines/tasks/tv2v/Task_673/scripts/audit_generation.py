"""Audit four-file samples and the declared temporal frame order."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata  # noqa: E402
from src.pipeline.corruption import FRAMES, permutation  # noqa: E402
from src.pipeline.pipeline import expected_metadata, probe, prompt_for, sample_id  # noqa: E402


def grayscale_frames(path: Path) -> list[bytes]:
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vf",
            "scale=64:36,format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        check=True,
        capture_output=True,
    )
    data = result.stdout
    if len(data) != FRAMES * 64 * 36:
        raise ValueError(f"media does not fully decode to {FRAMES} frames: {path}")
    stride = 64 * 36
    return [data[index * stride : (index + 1) * stride] for index in range(FRAMES)]


def file_identity(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def audit_one(record: dict, output_root: Path, commit: str) -> dict:
    name = sample_id(record)
    directory = output_root / name
    paths = {filename: directory / filename for filename in (
        "input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"
    )}
    if not directory.is_dir() or {path.name for path in directory.iterdir()} != set(paths):
        raise ValueError(f"noncanonical four-file sample: {name}")
    metadata = json.loads(paths["metadata.json"].read_text(encoding="utf-8"))
    if metadata != expected_metadata(record, commit):
        raise ValueError(f"source/window/corruption metadata mismatch: {name}")
    validate_metadata(metadata, sample_id=name, expected_commit=commit, require_1_2=True)
    if paths["prompt.txt"].read_bytes() != (
        prompt_for(metadata["optional"]["corruption"]) + "\n"
    ).encode("utf-8"):
        raise ValueError(f"Prompt mismatch: {name}")
    for role in ("input", "target"):
        media = probe(paths[f"{role}_video.mp4"])
        if (media["width"], media["height"], media["fps"], media["num_frames"]) != (
            1280, 720, 30, FRAMES
        ):
            raise ValueError(f"media contract mismatch: {name}/{role}")
    input_frames = grayscale_frames(paths["input_video.mp4"])
    target_frames = grayscale_frames(paths["target_video.mp4"])
    order, detail = permutation(record["ordinal"])
    errors = [
        sum(abs(left - right) for left, right in zip(input_frames[index], target_frames[source_index]))
        / (64 * 36)
        for index, source_index in enumerate(order)
    ]
    if max(errors) > 1.0:
        raise ValueError(f"decoded Input does not match the declared Target permutation: {name}")
    identities = {filename: file_identity(path) for filename, path in paths.items()}
    if identities["input_video.mp4"]["sha256"] == identities["target_video.mp4"]["sha256"]:
        raise ValueError(f"Input and Target are identical: {name}")
    return {
        "sample_id": name,
        "ordinal": record["ordinal"],
        "lab": record["lab"],
        "camera_role": record["camera_role"],
        "split": record["split"],
        "mode": detail["mode"],
        "source_video_version_id": record["video_version_id"],
        "max_permuted_frame_mean_abs_error": max(errors),
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": identities,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--sample-ids", help="comma-separated exact sample IDs; omit for every frozen candidate")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads((TASK_ROOT / "source_inventory.json").read_text(encoding="utf-8"))
    records = inventory["records"]
    if args.sample_ids:
        requested_ids = args.sample_ids.split(",")
        requested = set(requested_ids)
        if len(requested) != len(requested_ids):
            raise ValueError("repeated sample ID")
        records = [record for record in records if sample_id(record) in requested]
        if len(records) != len(requested):
            raise ValueError("unknown sample ID")
    rows = [audit_one(record, args.output_root, args.expected_commit) for record in records]
    fingerprints = [row["sample_fingerprint"] for row in rows]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("duplicate sample fingerprints")
    report = {
        "schema_version": "task673-generation-audit/1",
        "expected_commit": args.expected_commit,
        "sample_count": len(rows),
        "payload_object_count": 4 * len(rows),
        "payload_bytes": sum(identity["bytes"] for row in rows for identity in row["files"].values()),
        "splits": dict(Counter(row["split"] for row in rows)),
        "modes": dict(Counter(row["mode"] for row in rows)),
        "samples": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_bytes((json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({key: report[key] for key in ("sample_count", "payload_object_count", "payload_bytes", "splits", "modes")}, sort_keys=True))


if __name__ == "__main__":
    main()

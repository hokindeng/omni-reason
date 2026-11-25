#!/usr/bin/env python3
"""Fully decode and contract-audit a local Task 7 formal Validation tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import av

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core.sample import sha256_file  # noqa: E402
from reference.metadata_contract.core.base import validate_sample_directory  # noqa: E402
from src.config import AUDIT_SCHEMA, SELECTION_SCHEMA, TASK_ID, TASK_NAME  # noqa: E402
from src.manifest import load_generation_manifest  # noqa: E402


def decode_video(path: Path) -> dict[str, Any]:
    with av.open(str(path), mode="r") as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError(f"expected one video stream: {path}")
        stream = streams[0]
        width, height = stream.codec_context.width, stream.codec_context.height
        frames = list(container.decode(stream))
        rate = float(stream.average_rate)
    if not frames or any(frame.width != width or frame.height != height for frame in frames):
        raise ValueError(f"empty or geometry-changing video: {path}")
    return {"width": width, "height": height, "fps": rate, "num_frames": len(frames)}


def decode_image(path: Path) -> dict[str, int]:
    with av.open(str(path), mode="r") as container:
        streams = list(container.streams.video)
        frames = list(container.decode(streams[0])) if len(streams) == 1 else []
    if len(frames) != 1:
        raise ValueError(f"Reference must decode as exactly one frame: {path}")
    return {"width": frames[0].width, "height": frames[0].height}


def canonical_digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def task_tree_digest(commit: str) -> str:
    output = subprocess.run(
        [
            "git", "-C", str(REPOSITORY_ROOT), "ls-tree", "-r", "--full-tree", "-z",
            commit, "--", PIPELINE_ROOT.relative_to(REPOSITORY_ROOT).as_posix(),
        ],
        check=True,
        capture_output=True,
    ).stdout
    if not output:
        raise ValueError("Task 7 tree is empty at producing commit")
    return hashlib.sha256(output).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--generation-run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_generation_manifest(args.manifest)
    if manifest["schema_version"] != SELECTION_SCHEMA:
        raise ValueError("formal Validation audit requires the Gate B selection manifest")
    expected_ids = [sample["sample_id"] for sample in manifest["samples"]]
    observed_ids = sorted(path.name for path in args.sample_root.iterdir() if path.is_dir())
    if observed_ids != expected_ids:
        raise ValueError("local Validation sample set differs from the sealed selection")
    records = []
    for selected in manifest["samples"]:
        sample_root = args.sample_root / selected["sample_id"]
        contract = validate_sample_directory(sample_root, expected_commit=args.pipeline_commit)
        metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
        input_media = decode_video(sample_root / "input_video.mp4")
        target_media = decode_video(sample_root / "target_video.mp4")
        reference = decode_image(sample_root / "reference" / "reference_image1.jpeg")
        if {"file": "input_video.mp4", **input_media} != metadata["media"]["input"]:
            raise ValueError("decoded Input facts differ from Metadata")
        if {"file": "target_video.mp4", **target_media} != metadata["media"]["target"]:
            raise ValueError("decoded Target facts differ from Metadata")
        if input_media != target_media:
            raise ValueError("Input and Target alignment differs")
        if reference != metadata["reference"]["assets"][0]["properties"]:
            raise ValueError("decoded Reference facts differ from Metadata")
        objects = []
        for relative in (
            "input_video.mp4", "target_video.mp4", "prompt.txt",
            "reference/reference_image1.jpeg", "metadata.json",
        ):
            path = sample_root / relative
            objects.append({"relative": f"{sample_root.name}/{relative}", "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        records.append({
            "sample_id": sample_root.name,
            "strata": selected["strata"],
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            "core_object_count": contract["core_object_count"],
            "reference_object_count": contract["reference_object_count"],
            "payload_object_count": contract["payload_object_count"],
            "objects": objects,
        })
    inventory = [item for row in records for item in row["objects"]]
    report = {
        "schema_version": AUDIT_SCHEMA,
        "status": "PASS",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "producing_commit": args.pipeline_commit,
        "task_tree_sha256": task_tree_digest(args.pipeline_commit),
        "generation_run_id": args.generation_run_id,
        "selection_manifest_sha256": sha256_file(args.manifest),
        "sample_count": len(records),
        "core_object_count": sum(row["core_object_count"] for row in records),
        "reference_object_count": sum(row["reference_object_count"] for row in records),
        "payload_object_count": sum(row["payload_object_count"] for row in records),
        "payload_bytes": sum(item["bytes"] for item in inventory),
        "inventory_sha256": canonical_digest(inventory),
        "environment": {
            "python": platform.python_version(),
            "pyav": av.__version__,
            "ffmpeg_libraries": av.library_versions,
        },
        "machine_result": "PASS",
        "samples": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

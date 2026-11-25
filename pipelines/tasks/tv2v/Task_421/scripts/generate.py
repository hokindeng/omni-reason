#!/usr/bin/env python3
"""Generate complete-episode top-camera to one synchronized wrist-camera samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    DATASET,
    DATASET_REVISION,
    FINAL_PREFIX,
    NATIVE_FPS,
    PIPELINE_VERSION,
    SOURCE_LICENSE,
    TASK_ID,
    TASK_NAME,
    prompt_for,
)
from src.pipeline.inventory import canonical_sha256, select_gate_b, sha256_file  # noqa: E402

FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("local", "validation", "full"), required=True)
    parser.add_argument("--producing-commit", required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    return parser.parse_args()


def probe(path: Path) -> dict[str, Any]:
    payload = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,codec_tag_string,pix_fmt,width,height,r_frame_rate,nb_read_frames",
                "-of",
                "json",
                str(path),
            ],
            text=True,
        )
    )
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    row = streams[0]
    numerator, denominator = row["r_frame_rate"].split("/", 1)
    return {
        "file": path.name,
        "width": int(row["width"]),
        "height": int(row["height"]),
        "fps": int(numerator) / int(denominator),
        "num_frames": int(row["nb_read_frames"]),
        "codec": row["codec_name"],
        "tag": row.get("codec_tag_string"),
        "pixel_format": row["pix_fmt"],
    }


def extract(source: Path, destination: Path, start: float, frames: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-i",
            str(source),
            "-ss",
            f"{start:.9f}",
            "-frames:v",
            str(frames),
            "-an",
            "-sn",
            "-dn",
            "-vf",
            f"setpts=N/({NATIVE_FPS}*TB)",
            "-r",
            str(NATIVE_FPS),
            "-fps_mode",
            "cfr",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-tag:v",
            "avc1",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            "-y",
            str(destination),
        ],
        check=True,
    )
    observed = probe(destination)
    if observed["num_frames"] != frames or observed["fps"] != float(NATIVE_FPS):
        raise ValueError(f"packaged cadence/frame count differs for {destination}")
    if observed["codec"] != "h264" or observed["tag"] != "avc1" or observed["pixel_format"] != "yuv420p":
        raise ValueError(f"browser MP4 contract failed for {destination}")


def _raw_identity(inventory: dict[str, Any], relative_path: str) -> dict[str, Any]:
    rows = [row for row in inventory["raw_objects"] if row["relative_path"] == relative_path]
    if len(rows) != 1:
        raise ValueError(f"cannot bind one Raw object for {relative_path}")
    row = rows[0]
    return {
        "s3_uri": row["s3_uri"],
        "version_id": row["version_id"],
        "sha256": row["sha256"],
        "bytes": row["bytes"],
    }


def _assert_clean_formal(stage: str, expected: str) -> None:
    if not FULL_SHA.fullmatch(expected):
        raise ValueError("--producing-commit must be a full lowercase SHA")
    if stage == "local":
        return
    head = subprocess.check_output(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "status", "--porcelain=v1", "--untracked-files=all"], text=True
    )
    if head != expected or status:
        raise ValueError("formal generation requires the exact clean producing commit")


def generate(args: argparse.Namespace) -> dict[str, Any]:
    inventory = json.loads(args.inventory.read_text())
    if inventory["schema_version"] != "task421-lehome-source-inventory/1":
        raise ValueError("wrong inventory schema")
    candidates = select_gate_b(inventory) if args.stage == "validation" else inventory["candidates"]
    if args.stage == "full" and len(candidates) != 2000:
        raise ValueError("Full must cover all 2,000 episode/view candidates")
    if args.stage == "validation" and len(candidates) != 8:
        raise ValueError("Gate B must contain exactly eight selected candidates")
    args.output_root.mkdir(parents=True, exist_ok=True)
    audit_rows = []
    for candidate in candidates:
        ordinal = int(candidate["candidate_index"]) + 1
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        destination = args.output_root / sample_id
        expected_prompt = prompt_for(candidate["target_view"]) + "\n"
        if destination.exists():
            metadata = json.loads((destination / "metadata.json").read_text())
            if metadata["sample_id"] != sample_id or (destination / "prompt.txt").read_text() != expected_prompt:
                raise ValueError(f"existing sample identity collision: {sample_id}")
            status = "skipped"
        else:
            temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=args.output_root))
            try:
                input_source = args.source_root / candidate["input"]["relative_path"]
                target_source = args.source_root / candidate["target"]["relative_path"]
                extract(input_source, temporary / "input_video.mp4", candidate["input"]["from_timestamp"], candidate["length"])
                extract(target_source, temporary / "target_video.mp4", candidate["target"]["from_timestamp"], candidate["length"])
                input_probe = probe(temporary / "input_video.mp4")
                target_probe = probe(temporary / "target_video.mp4")
                for key in ("width", "height", "fps", "num_frames"):
                    if input_probe[key] != target_probe[key]:
                        raise ValueError(f"Input/Target {key} mismatch")
                source = {
                    "dataset": DATASET,
                    "split": "publisher-all",
                    "sample_id": f"four_types_merged/episode_{candidate['episode_index']:06d}:top-to-{candidate['target_view']}",
                    "uri": _raw_identity(inventory, candidate["input"]["relative_path"])["s3_uri"],
                }
                task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
                optional = {
                    "dataset_revision": DATASET_REVISION,
                    "source_license": SOURCE_LICENSE,
                    "episode_index": candidate["episode_index"],
                    "garment_stratum": candidate["garment_stratum"],
                    "target_view": candidate["target_view"],
                    "native_fps": NATIVE_FPS,
                    "temporal_sampling": "complete-episode/no-frame-resampling",
                    "source_inventory_sha256": inventory["inventory_sha256"],
                    "input_raw": _raw_identity(inventory, candidate["input"]["relative_path"]),
                    "target_raw": _raw_identity(inventory, candidate["target"]["relative_path"]),
                    "input_from_timestamp": candidate["input"]["from_timestamp"],
                    "target_from_timestamp": candidate["target"]["from_timestamp"],
                }
                metadata = {
                    "schema_version": "1.2",
                    "sample_id": sample_id,
                    "task": task,
                    "source": source,
                    "media": {
                        "input": {key: input_probe[key] for key in ("file", "width", "height", "fps", "num_frames")},
                        "target": {key: target_probe[key] for key in ("file", "width", "height", "fps", "num_frames")},
                    },
                    "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": args.producing_commit},
                    "optional": optional,
                    "identity": {"sample_fingerprint": canonical_sha256({"task": task, "source": source, "optional": optional})},
                }
                (temporary / "prompt.txt").write_text(expected_prompt)
                (temporary / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
                os.rename(temporary, destination)
                status = "written"
            except Exception:
                shutil.rmtree(temporary, ignore_errors=True)
                raise
        audit_rows.append(
            {
                "sample_id": sample_id,
                "candidate_index": candidate["candidate_index"],
                "episode_index": candidate["episode_index"],
                "garment_stratum": candidate["garment_stratum"],
                "target_view": candidate["target_view"],
                "status": status,
                "files": {
                    path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
                    for path in sorted(destination.iterdir())
                },
            }
        )
    return {
        "schema_version": "task421-generation-audit/1",
        "stage": args.stage,
        "producing_commit": args.producing_commit,
        "source_inventory_sha256": inventory["inventory_sha256"],
        "sample_count": len(audit_rows),
        "written": sum(row["status"] == "written" for row in audit_rows),
        "skipped": sum(row["status"] == "skipped" for row in audit_rows),
        "final_prefix": FINAL_PREFIX if args.stage == "full" else None,
        "samples": audit_rows,
    }


def main() -> None:
    args = parse_args()
    _assert_clean_formal(args.stage, args.producing_commit)
    if args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite {args.audit_output}")
    audit = generate(args)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: audit[key] for key in ("stage", "sample_count", "written", "skipped")}))


if __name__ == "__main__":
    main()

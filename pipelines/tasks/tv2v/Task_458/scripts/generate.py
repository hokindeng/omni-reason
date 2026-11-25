#!/usr/bin/env python3
"""Materialize deterministic OpenVE-HQ-1M background-change samples.

The source videos are already encoded. This pipeline preserves their bytes and
creates the canonical four-file TV2V sample around each metadata row.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path, PurePosixPath

TASK_ID = "Task_458"
TASK_NAME = "openve_hq_1m"
RAW_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_458_openve_hq_1m_data-pipeline/"
CATEGORY = "background_change"
ARCHIVE_CATEGORY = "background_change_new"
METADATA_SHA256 = "4ffd2ece3933910d96252dc46c98e98d7ef1f45594ba20c4b67aa3bcd0fb02d7"
METADATA_REVISION = "07e23dd334831ea10e238d306093e789a9a3fb85"
EXPECTED_FULL_ROWS = 134_822
REQUIRED_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_and_hash(source: Path, destination: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    count = 0
    with source.open("rb") as src, destination.open("xb") as dst:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            dst.write(block)
            digest.update(block)
            count += len(block)
    return digest.hexdigest(), count


def canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def probe(path: Path) -> dict[str, int | float]:
    raw = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames",
            "-of", "json", str(path),
        ],
        text=True,
    )
    streams = json.loads(raw).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    fps = float(Fraction(stream["avg_frame_rate"]))
    frames = int(stream["nb_read_frames"])
    width, height = int(stream["width"]), int(stream["height"])
    if min(width, height, frames) <= 0 or fps <= 0:
        raise ValueError(f"invalid video properties: {path}")
    return {"width": width, "height": height, "fps": fps, "num_frames": frames}


def safe_video_path(video_root: Path, value: str) -> Path:
    relative = PurePosixPath(value)
    if (relative.is_absolute() or len(relative.parts) != 2 or
            relative.parts[0] != CATEGORY or relative.suffix.lower() != ".mp4" or
            not re.fullmatch(r"[0-9a-f]{32}\.mp4", relative.name)):
        raise ValueError(f"unsafe or out-of-scope source path: {value!r}")
    return video_root / ARCHIVE_CATEGORY / relative.name


def metadata_for(row_index: int, row: dict[str, str], commit: str,
                 input_media: dict, target_media: dict) -> dict:
    sample_id = f"{TASK_ID}_{TASK_NAME}_{row_index:09d}"
    source_id = f"{CATEGORY}/{row_index:09d}:{row['original_video']}|{row['video']}"
    task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
    source = {
        "dataset": "OpenVE-HQ-1M",
        "split": "train",
        "sample_id": source_id,
        "uri": f"{RAW_PREFIX}OpenVE-HQ-1M/csv_files/{CATEGORY}.csv",
    }
    optional = {
        "metadata_row": row_index,
        "metadata_revision": METADATA_REVISION,
        "metadata_csv_sha256": METADATA_SHA256,
        "input_source_path": row["original_video"],
        "target_source_path": row["video"],
        "video_archive_revision": "d2c134f01c49d22efc2e0d9aefd798772f039a79",
        "input_archive_member": f"{ARCHIVE_CATEGORY}/{Path(row['original_video']).name}",
        "target_archive_member": f"{ARCHIVE_CATEGORY}/{Path(row['video']).name}",
        "prompt_sha256": hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest(),
    }
    identity = hashlib.sha256(canonical_json({"task": task, "source": source, "optional": optional})).hexdigest()
    return {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": task,
        "source": source,
        "media": {
            "input": {"file": "input_video.mp4", **input_media},
            "target": {"file": "target_video.mp4", **target_media},
        },
        "pipeline": {"name": TASK_NAME, "version": "0.2.0", "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": identity},
    }


def load_rows(metadata_csv: Path) -> list[dict[str, str]]:
    actual_sha = sha256_file(metadata_csv)
    if actual_sha != METADATA_SHA256:
        raise ValueError(f"metadata CSV SHA-256 mismatch: expected {METADATA_SHA256}, got {actual_sha}")
    with metadata_csv.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        if reader.fieldnames != ["video", "prompt", "original_video"]:
            raise ValueError(f"unexpected CSV columns: {reader.fieldnames!r}")
        rows = list(reader)
    if not rows:
        raise ValueError("metadata CSV contains no data rows")
    if len(rows) != EXPECTED_FULL_ROWS:
        raise ValueError(f"metadata row-count mismatch: expected {EXPECTED_FULL_ROWS}, got {len(rows)}")
    for index, row in enumerate(rows, 1):
        if not all(isinstance(row.get(key), str) and row[key].strip()
                   for key in ("video", "prompt", "original_video")):
            raise ValueError(f"empty required field at CSV data row {index}")
        safe_video_path(Path("."), row["video"])
        safe_video_path(Path("."), row["original_video"])
    return rows


def expected_sample_files(row_index: int, row: dict[str, str], video_root: Path,
                          commit: str) -> dict[str, Path | bytes]:
    source_video = safe_video_path(video_root, row["original_video"])
    target_video = safe_video_path(video_root, row["video"])
    if not source_video.is_file() or not target_video.is_file():
        missing = source_video if not source_video.is_file() else target_video
        raise FileNotFoundError(f"source video missing: {missing}")
    in_props, out_props = probe(source_video), probe(target_video)
    if (in_props["width"], in_props["height"], in_props["fps"], in_props["num_frames"]) != (
            out_props["width"], out_props["height"], out_props["fps"], out_props["num_frames"]):
        raise ValueError(f"background edit pair timing/geometry mismatch at CSV row {row_index}")
    metadata = metadata_for(row_index, row, commit, in_props, out_props)
    return {
        "input_video.mp4": source_video,
        "target_video.mp4": target_video,
        "prompt.txt": row["prompt"].encode("utf-8"),
        "metadata.json": (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    }


def check_existing(destination: Path, expected: dict[str, Path | bytes]) -> tuple[int, int]:
    names = {entry.name for entry in destination.iterdir() if entry.is_file()}
    if names != set(REQUIRED_FILES) or any(entry.is_dir() for entry in destination.iterdir()):
        raise FileExistsError(f"refusing partial or non-canonical existing sample: {destination}")
    total_bytes = 0
    for name, value in expected.items():
        target = destination / name
        if isinstance(value, bytes):
            actual = target.read_bytes()
            if actual != value:
                raise FileExistsError(f"refusing to overwrite non-identical file: {target}")
            total_bytes += len(actual)
        else:
            if sha256_file(target) != sha256_file(value) or target.stat().st_size != value.stat().st_size:
                raise FileExistsError(f"refusing to overwrite non-identical file: {target}")
            total_bytes += target.stat().st_size
    return 0, total_bytes


def materialize(row_index: int, row: dict[str, str], output_root: Path,
                video_root: Path, commit: str) -> tuple[int, int, bool]:
    sample_id = f"{TASK_ID}_{TASK_NAME}_{row_index:09d}"
    destination = output_root / sample_id
    expected = expected_sample_files(row_index, row, video_root, commit)
    if destination.exists():
        copied, total_bytes = check_existing(destination, expected)
        return copied, total_bytes, True
    with tempfile.TemporaryDirectory(prefix=f".{sample_id}.", dir=output_root) as tmp:
        temporary = Path(tmp) / sample_id
        temporary.mkdir()
        total_bytes = 0
        for name, value in expected.items():
            target = temporary / name
            if isinstance(value, bytes):
                with target.open("xb") as stream:
                    stream.write(value)
                total_bytes += len(value)
            else:
                _, size = copy_and_hash(value, target)
                total_bytes += size
        # A single directory rename publishes the complete sample atomically.
        os.rename(temporary, destination)
    return 2, total_bytes, False


def read_selection(path: Path) -> list[int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "task458-gate-b-selection/2":
        raise ValueError("unsupported Gate B selection schema")
    if data.get("metadata_revision") != METADATA_REVISION or data.get("metadata_file_sha256") != METADATA_SHA256:
        raise ValueError("Gate B selection is not bound to the pinned metadata source")
    indices = data.get("csv_row_indices")
    if not isinstance(indices, list) or not indices or any(type(x) is not int or x < 1 for x in indices):
        raise ValueError("Gate B selection must contain positive 1-based CSV row indices")
    if len(indices) != len(set(indices)):
        raise ValueError("duplicate CSV row index in Gate B selection")
    return sorted(indices)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True,
                        help="extracted OpenVE-3M/videos root (containing background_change_new/)")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--gate-b-selection", type=Path)
    scope.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        parser.error("--pipeline-commit must be a full lowercase 40-character Git SHA")
    if not args.metadata_csv.is_file() or not args.video_root.is_dir():
        parser.error("metadata CSV or extracted video root does not exist")
    rows = load_rows(args.metadata_csv)
    if args.full:
        row_indices = range(1, len(rows) + 1)
    else:
        row_indices = read_selection(args.gate_b_selection)
        missing = [index for index in row_indices if index > len(rows)]
        if missing:
            parser.error(f"selection row index outside CSV: {missing}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    created_samples = resumed_samples = total_bytes = 0
    manifest = hashlib.sha256()
    for index in row_indices:
        row = rows[index - 1]
        _, sample_bytes, resumed = materialize(index, row, args.output_root, args.video_root, args.pipeline_commit)
        created_samples += not resumed
        resumed_samples += resumed
        total_bytes += sample_bytes
        manifest.update(f"{index}\0{row['original_video']}\0{row['video']}\0".encode("utf-8"))
        manifest.update(hashlib.sha256(row["prompt"].encode("utf-8")).digest())
    expected_names = {f"{TASK_ID}_{TASK_NAME}_{index:09d}" for index in row_indices}
    actual_names = {entry.name for entry in args.output_root.iterdir()}
    if actual_names != expected_names:
        raise ValueError(
            f"output inventory mismatch: missing={len(expected_names - actual_names)}, "
            f"unexpected={len(actual_names - expected_names)}"
        )
    summary = {
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_commit": args.pipeline_commit,
        "metadata_revision": METADATA_REVISION,
        "metadata_file_sha256": METADATA_SHA256,
        "scope": "full" if args.full else "gate-b",
        "expected_full_units": len(rows),
        "sample_count": created_samples + resumed_samples,
        "created_samples": created_samples,
        "resumed_samples": resumed_samples,
        "payload_object_count": (created_samples + resumed_samples) * 4,
        "payload_bytes": total_bytes,
        "ordered_source_rows_sha256": manifest.hexdigest(),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, FileExistsError, ValueError, subprocess.CalledProcessError) as error:
        print(f"generate: {error}", file=sys.stderr)
        raise SystemExit(2)

#!/usr/bin/env python3
"""Finalize Task 538 eligible windows from locally staged depth archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.catalog import balanced_segment_ranges  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.render import decode_depth, valid_depth_fraction  # noqa: E402


DEPTH_RE = re.compile(
    r"^(?P<environment>[^/]+)/Data_(?P<difficulty>easy|hard)/"
    r"(?P<trajectory>P\d{3,4})/depth_lcam_front/"
    r"(?P<frame>\d{6})_lcam_front_depth\.png$"
)
POSE_RE = re.compile(
    r"^[^/]+/Data_(?:easy|hard)/P\d{3,4}/pose_lcam_front\.txt$"
)


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_archive(archive: dict[str, Any], destination: Path) -> None:
    """Download one immutable HF archive, retaining at most one full archive."""
    url = (
        "https://huggingface.co/datasets/theairlabcmu/tartanair2/resolve/"
        f"{DEFAULT_CONFIG.upstream_revision}/{archive['path']}?download=true"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    for attempt in range(8):
        try:
            response = requests.get(
                url,
                stream=True,
                timeout=180,
                headers={"User-Agent": "task538-depth-census/1"},
            )
            if response.status_code == 429:
                response.close()
                time.sleep(min(90, 10 * (attempt + 1)))
                continue
            response.raise_for_status()
            with response:
                with partial.open("wb") as target:
                    for block in response.iter_content(chunk_size=8 << 20):
                        if block:
                            target.write(block)
            break
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(min(90, 10 * (attempt + 1)))
    else:
        raise RuntimeError(f"download repeatedly rate-limited: {archive['path']}")
    if partial.stat().st_size != int(archive["bytes"]):
        partial.unlink()
        raise ValueError(f"downloaded archive size drift: {archive['path']}")
    if file_sha256(partial) != archive["sha256"]:
        partial.unlink()
        raise ValueError(f"downloaded archive SHA-256 drift: {archive['path']}")
    partial.replace(destination)


def load_census(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != "task538-gate-a-source-census/2":
        raise ValueError("depth scan requires Task 538 source census v2")
    if not value.get("complete_archive_population"):
        raise ValueError("depth scan requires a complete archive population")
    observed = value.get("census_digest")
    expected = canonical_sha256({key: item for key, item in value.items() if key != "census_digest"})
    if observed != expected:
        raise ValueError("source census digest mismatch")
    return value


def inspect_group(
    group: str,
    archive: dict[str, Any],
    trajectory_rows: list[dict[str, Any]],
    raw_root: Path,
    *,
    download_from_hf: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    path = raw_root.joinpath(*Path(str(archive["path"])).parts)
    if download_from_hf:
        download_archive(archive, path)
    if not path.is_file():
        raise FileNotFoundError(f"missing staged depth archive: {path}")
    if path.stat().st_size != int(archive["bytes"]) or file_sha256(path) != archive["sha256"]:
        raise ValueError(f"staged depth archive identity drift: {path}")
    expected_by_trajectory = {
        row["trajectory"]: set(range(int(row["first_frame_id"]), int(row["last_frame_id"]) + 1))
        for row in trajectory_rows
    }
    members: dict[str, dict[int, zipfile.ZipInfo]] = {
        trajectory: {} for trajectory in expected_by_trajectory
    }
    with zipfile.ZipFile(path) as source:
        for info in source.infolist():
            if info.is_dir() or POSE_RE.fullmatch(info.filename):
                continue
            match = DEPTH_RE.fullmatch(info.filename)
            if match is None:
                raise ValueError(f"unexpected depth ZIP member: {info.filename}")
            if f"{match['environment']}/Data_{match['difficulty']}" != group:
                raise ValueError(f"depth member group drift: {info.filename}")
            trajectory = match["trajectory"]
            frame_id = int(match["frame"])
            if trajectory not in members or frame_id in members[trajectory]:
                raise ValueError(f"unexpected or duplicate depth frame: {info.filename}")
            members[trajectory][frame_id] = info
        for trajectory, expected in expected_by_trajectory.items():
            if set(members[trajectory]) != expected:
                raise ValueError(f"local depth frame set drift: {group}/{trajectory}")

        results = []
        for row in trajectory_rows:
            trajectory = str(row["trajectory"])
            first = int(row["first_frame_id"])
            frame_count = int(row["synchronized_frame_count"])
            fractions = {
                frame_id: valid_depth_fraction(decode_depth(source.read(members[trajectory][frame_id])))
                for frame_id in range(first, first + frame_count)
            }
            for segment_index, (start, stop) in enumerate(balanced_segment_ranges(frame_count)):
                frame_start = first + start
                frame_stop = first + stop
                values = [fractions[frame_id] for frame_id in range(frame_start, frame_stop)]
                minimum = min(values)
                accepted = minimum >= DEFAULT_CONFIG.minimum_valid_pixel_fraction
                results.append(
                    {
                        "source_id": row["source_id"],
                        "split": row["split"],
                        "segment_index": segment_index,
                        "frame_start": frame_start,
                        "frame_end_exclusive": frame_stop,
                        "frame_count": frame_stop - frame_start,
                        "minimum_valid_depth_fraction": round(minimum, 12),
                        "median_valid_depth_fraction": round(median(values), 12),
                        "accepted": accepted,
                        "rejection_reason": "" if accepted else "frame-below-valid-depth-threshold",
                    }
                )
    if download_from_hf:
        path.unlink()
    return group, results


def write_checkpoint(path: Path, census_digest: str, completed: dict[str, list[dict[str, Any]]]) -> None:
    value = {
        "schema": "task538-depth-validity-checkpoint/1",
        "source_census_digest": census_digest,
        "completed": completed,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_create_or_identical(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"refusing to overwrite changed result: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # pathlib.Path.write_text(..., newline=) is unavailable on Python 3.9.
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-census", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--download-from-hf", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("--workers must be between 1 and 8")
    if args.download_from_hf and not 1 <= args.workers <= 3:
        raise ValueError("--download-from-hf requires workers between 1 and 3")
    census = load_census(args.source_census)
    trajectories_by_group: dict[str, list[dict[str, Any]]] = {}
    for row in census["trajectories"]:
        group = f"{row['environment']}/Data_{row['difficulty']}"
        trajectories_by_group.setdefault(group, []).append(row)
    depth_archives = {
        f"{row['environment']}/Data_{row['difficulty']}": row
        for row in census["source_archives"]
        if row["modality"] == "depth_lcam_front"
    }
    if set(depth_archives) != set(trajectories_by_group):
        raise ValueError("depth archive/group population mismatch")
    completed: dict[str, list[dict[str, Any]]] = {}
    if args.checkpoint and args.checkpoint.exists():
        checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        if (
            checkpoint.get("schema") != "task538-depth-validity-checkpoint/1"
            or checkpoint.get("source_census_digest") != census["census_digest"]
        ):
            raise ValueError("depth checkpoint identity drift")
        completed = dict(checkpoint.get("completed", {}))
    pending = sorted(set(trajectories_by_group) - set(completed))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                inspect_group,
                group,
                depth_archives[group],
                trajectories_by_group[group],
                args.raw_root,
                download_from_hf=args.download_from_hf,
            ): group
            for group in pending
        }
        for future in as_completed(futures):
            group, windows = future.result()
            completed[group] = windows
            if args.checkpoint:
                write_checkpoint(args.checkpoint, census["census_digest"], completed)
            print(json.dumps({"status": "SCANNED", "group": group, "completed_groups": len(completed)}, sort_keys=True), flush=True)
    ordered_windows = [
        window
        for group in sorted(trajectories_by_group)
        for window in completed[group]
    ]
    accepted_ordinal = 0
    for provisional_ordinal, window in enumerate(ordered_windows):
        window["provisional_ordinal"] = provisional_ordinal
        if window["accepted"]:
            window["sample_id"] = f"Task_538_stereo_rgb_to_metric_depth_video_{accepted_ordinal:09d}"
            accepted_ordinal += 1
        else:
            window["sample_id"] = None
    result: dict[str, Any] = {
        "schema": "task538-depth-validity-census/1",
        "source_census_digest": census["census_digest"],
        "minimum_valid_pixel_fraction": DEFAULT_CONFIG.minimum_valid_pixel_fraction,
        "summary": {
            "provisional_window_count": len(ordered_windows),
            "eligible_window_count": accepted_ordinal,
            "rejected_window_count": len(ordered_windows) - accepted_ordinal,
            "split_eligible_window_counts": {
                split: sum(window["accepted"] and window["split"] == split for window in ordered_windows)
                for split in ("train", "validation", "test")
            },
        },
        "windows": ordered_windows,
        "depth_census_digest": "",
    }
    result["depth_census_digest"] = canonical_sha256({key: value for key, value in result.items() if key != "depth_census_digest"})
    write_create_or_identical(args.output, result)
    print(json.dumps({"status": "PASS", **result["summary"], "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

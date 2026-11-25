#!/usr/bin/env python3
"""Audit a fully downloaded and extracted REHAB24-6 source tree."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


OFFICIAL_MD5 = {
    "Segmentation.csv": "90b8fbd7445dd050bf27b17126c78fbe",
    "Segmentation.txt": "5f2a5b886c6f794f03e1a8f642738c86",
    "2d_joints.zip": "dbfbc09d3f087482abc3f6c23bcf48bd",
    "3d_markers.zip": "1c84d3729af71351f5ab44965c989713",
    "2d_markers.zip": "bbac9590be26025cd4a3d8e8bd0adc45",
    "3d_joints.zip": "c75ae3fc13fcf16d7f4ca36b93849c74",
    "videos.zip": "ed183a245a1b171638e422f7a288e5a8",
    "joints_names.txt": "3f04a37cce43086b1ea1fa49f1e4514f",
    "marker_names.txt": "40d7171ee72d44f40dfe54f941f0e083",
}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: Path) -> dict:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration,size,format_name",
        "-of", "json", str(path),
    ]
    return json.loads(subprocess.check_output(command, text=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()

    checksums = {}
    for name, expected in OFFICIAL_MD5.items():
        path = root / "downloads" / name
        actual = md5(path) if path.exists() else None
        checksums[name] = {
            "exists": path.exists(),
            "bytes": path.stat().st_size if path.exists() else None,
            "expected_md5": expected,
            "actual_md5": actual,
            "matches": actual == expected,
        }

    segmentation_path = root / "downloads" / "Segmentation.csv"
    with segmentation_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))

    distribution = {
        key: dict(Counter(row[key] for row in rows))
        for key in (
            "exercise_id", "person_id", "cam17_orientation", "mocap_erroneous",
            "exercise_subtype", "lights_on", "extra_person_in_cam17",
            "extra_person_in_cam18", "correctness",
        )
    }
    groups = defaultdict(set)
    for row in rows:
        key = (
            row["person_id"], row["exercise_id"], row["cam17_orientation"],
            row["exercise_subtype"],
        )
        groups[key].add(row["correctness"])

    extracted = root / "extracted"
    files = [path for path in extracted.rglob("*") if path.is_file()]
    suffixes = Counter(path.suffix.lower() or "<none>" for path in files)
    videos = sorted(path for path in files if path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})
    video_probes = []
    probe_errors = []
    for path in videos:
        try:
            video_probes.append({"path": str(path.relative_to(extracted)), "probe": probe_video(path)})
        except Exception as exc:  # preserve every decode/probe failure in the report
            probe_errors.append({"path": str(path.relative_to(extracted)), "error": str(exc)})

    video_frames = {}
    for item in video_probes:
        name = Path(item["path"]).name
        match = re.match(r"(PM_[^-]+)-Camera(17|18)", name)
        if match:
            video_frames[(match.group(1), match.group(2))] = int(
                item["probe"]["streams"][0]["nb_frames"]
            )
    video_ids = sorted({key[0] for key in video_frames})
    camera_pair_frame_mismatches = [
        {
            "video_id": video_id,
            "camera17_frames": video_frames.get((video_id, "17")),
            "camera18_frames": video_frames.get((video_id, "18")),
        }
        for video_id in video_ids
        if video_frames.get((video_id, "17")) != video_frames.get((video_id, "18"))
    ]
    boundary_violations = []
    for row in rows:
        for camera in ("17", "18"):
            frames = video_frames.get((row["video_id"], camera))
            first = int(row["first_frame"])
            last = int(row["last_frame"])
            if frames is None or first < 0 or last >= frames or first > last:
                boundary_violations.append({
                    "video_id": row["video_id"],
                    "camera": camera,
                    "first_frame": first,
                    "last_frame": last,
                    "video_frames": frames,
                })

    npy_shapes = Counter()
    npy_errors = []
    npy_30fps_lengths = defaultdict(dict)
    for path in sorted(extracted.rglob("*.npy")):
        try:
            array = np.load(path, mmap_mode="r")
            npy_shapes[(path.relative_to(extracted).parts[0], str(array.shape), str(array.dtype))] += 1
            match = re.match(r"(PM_[^-]+)(?:-c(17|18))?-30fps\.npy$", path.name)
            if match:
                stream = path.relative_to(extracted).parts[0]
                camera = match.group(2)
                key = f"{stream}-c{camera}" if camera else stream
                npy_30fps_lengths[match.group(1)][key] = int(array.shape[0])
        except Exception as exc:
            npy_errors.append({"path": str(path.relative_to(extracted)), "error": str(exc)})

    video_pose_length_differences = []
    for video_id in video_ids:
        for camera in ("17", "18"):
            video_length = video_frames[(video_id, camera)]
            for stream in ("2d_joints", "2d_markers"):
                pose_length = npy_30fps_lengths[video_id].get(f"{stream}-c{camera}")
                if pose_length != video_length:
                    video_pose_length_differences.append({
                        "video_id": video_id,
                        "camera": camera,
                        "stream": stream,
                        "video_frames": video_length,
                        "pose_frames": pose_length,
                        "difference": None if pose_length is None else pose_length - video_length,
                    })

    report = {
        "root": str(root),
        "checksums": checksums,
        "all_official_md5_match": all(item["matches"] for item in checksums.values()),
        "annotations": {
            "rows": len(rows),
            "video_ids": len({row["video_id"] for row in rows}),
            "distribution": distribution,
            "same_condition_groups": len(groups),
            "same_condition_groups_with_both_correctness_labels": sum(
                labels == {"0", "1"} for labels in groups.values()
            ),
        },
        "extracted": {
            "files": len(files),
            "bytes": sum(path.stat().st_size for path in files),
            "suffixes": dict(suffixes),
            "videos": len(videos),
            "video_probes": video_probes,
            "video_probe_errors": probe_errors,
            "camera_pairs": len(video_ids),
            "camera_pair_frame_mismatches": camera_pair_frame_mismatches,
            "annotation_boundary_violations": boundary_violations,
            "video_pose_length_differences": video_pose_length_differences,
            "npy_shapes": [
                {"top_level": key[0], "shape": key[1], "dtype": key[2], "files": count}
                for key, count in sorted(npy_shapes.items())
            ],
            "npy_errors": npy_errors,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "md5_ok": report["all_official_md5_match"],
        "annotation_rows": len(rows),
        "files": len(files),
        "videos": len(videos),
        "probe_errors": len(probe_errors),
        "camera_pairs": len(video_ids),
        "camera_pair_frame_mismatches": len(camera_pair_frame_mismatches),
        "annotation_boundary_violations": len(boundary_violations),
        "npy_errors": len(npy_errors),
    }, indent=2))


if __name__ == "__main__":
    main()

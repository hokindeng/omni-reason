#!/usr/bin/env python3
"""Freeze the complete deterministic Task264 DROID selection."""

from __future__ import annotations
import argparse, collections, hashlib, json
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-selector", type=Path, required=True)
    ap.add_argument("--inventory-root", type=Path, required=True)
    ap.add_argument("--reviewed-selection", type=Path, required=True)
    ap.add_argument("--work-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists() or a.summary.exists():
        raise FileExistsError("create-only output collision")
    a.work_root.mkdir(parents=True, exist_ok=False)
    (a.work_root / "source-inventory").symlink_to(a.inventory_root)
    text = a.teacher_selector.read_text(encoding="utf-8")
    text = text.replace(
        'ROOT = Path("/data/task261/scale-canary-v1")',
        f"ROOT = Path({str(a.work_root)!r})",
    )
    text = text.replace(
        'v30 = Path("/data/task261/mask-qc-v1/validation30.json")',
        f"v30 = Path({str(a.reviewed_selection)!r})",
    )
    scope = {"__name__": "task264_full_selector"}
    exec(compile(text, str(a.teacher_selector), "exec"), scope)
    episodes = scope["candidates"]
    if len(episodes) != 3884:
        raise RuntimeError(f"eligible source count drift: {len(episodes)} != 3884")
    episodes.sort(
        key=lambda e: hashlib.sha256(
            ("task264-full-v1|" + e["episode_id"] + "|" + e["camera_serial"]).encode()
        ).hexdigest()
    )
    for index, episode in enumerate(episodes):
        episode["selection_index"] = index
    inventory_names = (
        "shared-s3-objects.json",
        "cam2base_extrinsics.json",
        "camera_serials.json",
        "intrinsics.json",
        "keep_ranges_1_0_1.json",
        "droid_language_annotations.json",
    )
    inventory_hashes = {name: sha(a.inventory_root / name) for name in inventory_names}
    validation = json.loads((a.work_root / "selection.json").read_text())
    manifest = {
        "schema_version": "task264-full-selection/1",
        "state": "frozen",
        "source": {**validation["source"], "inventory_sha256": inventory_hashes},
        "policy": {
            "exclude_reviewed_validation30": True,
            "complete_metadata_video_trajectory": True,
            "external_camera_only": True,
            "intrinsics_1280x720_positive_focal": True,
            "calibration_quality_min": 0.75,
            "kept_frames_range": [48, 900],
            "camera_choice": "ext1 before ext2 when both are calibrated",
            "order": "sha256(task264-full-v1|episode_id|camera_serial)",
            "per_video_parameter_tuning": False,
        },
        "candidate_count": len(episodes),
        "candidate_count_by_lab": dict(
            sorted(collections.Counter(e["lab"] for e in episodes).items())
        ),
        "rejected_counts": validation["rejected_counts"],
        "episodes": episodes,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = {
        "schema_version": "task264-full-selection-summary/1",
        "candidate_count": len(episodes),
        "total_frames": sum(e["frames"] for e in episodes),
        "lab_count": len({e["lab"] for e in episodes}),
        "camera_roles": dict(
            sorted(collections.Counter(e["camera_role"] for e in episodes).items())
        ),
        "selection_sha256": sha(a.output),
        "inventory_sha256": inventory_hashes,
    }
    a.summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

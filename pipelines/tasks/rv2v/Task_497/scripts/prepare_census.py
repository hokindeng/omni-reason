#!/usr/bin/env python3
"""Build the pinned Objaverse action/render intersection and a bounded pilot pool."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

TASK_ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(TASK_ROOT))
from src.config import (
    ASSET_REVISION,
    LONG_CLIP_THRESHOLD,
    MIN_FRAMES,
    RENDER_REVISION,
    UNIML_REVISION,
    UNIMATE_RENDERER_REVISION,
)
from src.timeline import canonical_windows

ASSET = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def known_objaverse_assets(repo_root):
    assets = set()
    for path in (Path(repo_root) / "pipelines").rglob("*"):
        if not path.is_file() or TASK_ROOT in path.parents or path.stat().st_size > 5_000_000:
            continue
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        if "objaverse" in text.lower():
            assets.update(ASSET.findall(text.lower()))
    return assets


def frame_bin(frames):
    if frames > LONG_CLIP_THRESHOLD:
        return ">200-segmented"
    if frames < 30:
        return "10-29"
    if frames < 60:
        return "30-59"
    if frames < 120:
        return "60-119"
    return "120-200"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--uniml-api", type=Path, required=True)
    parser.add_argument("--render-api", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--engineering-pool", type=int, default=24)
    args = parser.parse_args()
    uniml = json.loads(args.uniml_api.read_text())
    renders = json.loads(args.render_api.read_text())
    if uniml["sha"] != UNIML_REVISION or renders["sha"] != RENDER_REVISION:
        raise ValueError("Pinned source API revision mismatch")
    uniml_paths = {item["rfilename"] for item in uniml["siblings"]}
    render_paths = {item["rfilename"] for item in renders["siblings"]}
    rows = [row for row in csv.DictReader(args.clips.open()) if row["dataset"] == "objaverse"]
    known = known_objaverse_assets(args.repo_root)
    candidates, reasons = [], Counter()
    seen_clips = set()
    for row in rows:
        clip = row["clip"]
        if clip in seen_clips:
            raise ValueError(f"Duplicate clip identity: {clip}")
        seen_clips.add(clip)
        source_frames, fps = int(row["frames"]), float(row["fps"])
        asset_id = row["object_type"].lower()
        expected_uniml = row["video"]
        prefix = f"glb_render/{clip}"
        required_render = {
            f"{prefix}/{view}.{suffix}"
            for view in ("v000", "v001", "v002", "v003")
            for suffix in ("mp4", "json")
        }
        rejection = None
        if source_frames < MIN_FRAMES:
            rejection = "below_10_frames"
        elif expected_uniml not in uniml_paths:
            rejection = "missing_skeleton_video"
        elif not required_render.issubset(render_paths):
            rejection = "missing_material_view_or_camera_json"
        elif asset_id in known:
            rejection = "known_objaverse_asset_in_other_task_contract"
        if rejection:
            reasons[rejection] += 1
            continue
        for window in canonical_windows(source_frames):
            start = window["source_window_start"]
            digest = hashlib.sha256(f"{clip}:{start}".encode()).hexdigest()
            candidates.append({
                "clip": clip,
                "unit_key": f"{clip}#segment-{window['segment_index']:04d}",
                "asset_id": asset_id,
                "source_frames": source_frames,
                "frames": window["frames"],
                "fps": fps,
                "source_duration_sec": source_frames / fps,
                "duration_sec": window["frames"] / fps,
                **window,
                "requires_extended_material_render": source_frames > LONG_CLIP_THRESHOLD,
                "category": row["category"],
                "caption": row["caption"],
                "uniml_video_path": expected_uniml,
                "render_prefix": prefix,
                "uniml_revision": UNIML_REVISION,
                "render_revision": RENDER_REVISION,
                "asset_revision": ASSET_REVISION,
                "renderer_revision": UNIMATE_RENDERER_REVISION,
                "frame_bin": frame_bin(source_frames),
                "rank_key": digest,
            })
    # Group split by asset ID prevents the same character appearing across splits.
    for item in candidates:
        bucket = int(hashlib.sha256(item["asset_id"].encode()).hexdigest()[:8], 16) % 100
        item["split"] = "train" if bucket < 90 else "validation" if bucket < 95 else "test"
    # Round-robin over category x length, unique asset IDs, deterministic hash order.
    strata = defaultdict(list)
    for item in candidates:
        strata[(item["category"], item["frame_bin"])].append(item)
    for values in strata.values():
        values.sort(key=lambda item: item["rank_key"])
    selected, selected_assets = [], set()
    keys = sorted(strata)
    while len(selected) < min(args.engineering_pool, len(candidates)):
        progressed = False
        for key in keys:
            while strata[key] and strata[key][0]["asset_id"] in selected_assets:
                strata[key].pop(0)
            if not strata[key]:
                continue
            item = strata[key].pop(0)
            selected.append(item)
            selected_assets.add(item["asset_id"])
            progressed = True
            if len(selected) >= args.engineering_pool:
                break
        if not progressed:
            break
    candidates.sort(key=lambda item: item["clip"])
    ordinal_by_unit = {item["unit_key"]: index + 1 for index, item in enumerate(candidates)}
    for item in selected:
        item["ordinal"] = ordinal_by_unit[item["unit_key"]]
        item.pop("rank_key", None)
    report = {
        "schema": "task497-source-census/1",
        "task_id": "Task_497",
        "source_revisions": {
            "uniml3d": UNIML_REVISION,
            "publisher_renders": RENDER_REVISION,
            "objaverse_assets": ASSET_REVISION,
            "unimate_renderer": UNIMATE_RENDERER_REVISION,
        },
        "input_digests": {"clips_csv": sha256(args.clips), "uniml_api": sha256(args.uniml_api), "render_api": sha256(args.render_api)},
        "objaverse_rows": len(rows),
        "unique_clips": len(seen_clips),
        "unique_assets": len({row["object_type"].lower() for row in rows}),
        "paired_complete_candidate_actions": len({item["clip"] for item in candidates}),
        "canonical_candidate_units": len(candidates),
        "paired_complete_candidate_assets": len({item["asset_id"] for item in candidates}),
        "rejection_counts": dict(sorted(reasons.items())),
        "candidate_category_counts": dict(sorted(Counter(item["category"] for item in candidates).items())),
        "candidate_frame_bins": dict(sorted(Counter(item["frame_bin"] for item in candidates).items())),
        "candidate_split_counts": dict(sorted(Counter(item["split"] for item in candidates).items())),
        "known_objaverse_assets_excluded": sorted(known),
        "engineering_pool_count": len(selected),
        "selection_policy": "Deterministic round-robin over category x source-frame-bin, one unit per asset; clips under 10 frames are excluded, clips through 200 frames stay complete, and clips above 200 frames are covered by consecutive non-overlapping 81-frame samples, with a final remainder below 40 frames merged into the preceding sample; formal Gate B subset is chosen only after real-media QC.",
        "predicted_final": {
            "status": "requires_measured_pilot_retention",
            "formula": "canonical_candidate_units * measured stratum-weighted QC retention, then asset-grouped split",
            "candidate_upper_bound": len(candidates),
            "unmeasured": ["visual quality", "motion observability", "static/abnormal animation", "cross-task raw asset overlap outside disclosed manifests"],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    args.selection.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in selected))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

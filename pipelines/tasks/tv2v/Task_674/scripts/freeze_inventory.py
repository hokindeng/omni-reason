"""Verify the frozen cross-dataset window census against exact Raw sources."""

import json
from pathlib import Path


def build(root: Path) -> dict:
    source = json.loads((root / "raw_sources.json").read_text(encoding="utf-8"))
    if source["schema_version"] != "task674-robot-raw-sources/1":
        raise ValueError("invalid Raw source manifest")
    rows = []
    for video in source["source_objects"]:
        if not video["window_starts"]:
            raise ValueError("source has no selected windows")
        if video["source_fps"] not in (30, 50, 60):
            raise ValueError("unsupported source frame rate")
        span = 180 * video["source_fps"] // 30
        episode_start = video.get("source_episode_start_frame", 0)
        episode_end = video.get("source_episode_end_frame_exclusive", video["source_frame_count"])
        if not 0 <= episode_start < episode_end <= video["source_frame_count"]:
            raise ValueError("invalid source episode boundaries")
        for start in video["window_starts"]:
            if start < episode_start or start + span > episode_end:
                raise ValueError("window outside source episode")
            row = {key: value for key, value in video.items() if key != "window_starts"}
            row.update(ordinal=len(rows) + 1, source_start_frame=start)
            rows.append(row)
    return {
        "schema_version": "task674-robot-source-inventory/1",
        "source_object_count": len(source["source_objects"]),
        "record_count": len(rows),
        "records": rows,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    expected = json.loads((root / "source_inventory.json").read_text(encoding="utf-8"))
    if build(root) != expected:
        raise ValueError("frozen inventory differs from deterministic derivation")
    print(json.dumps({"status": "PASS", "candidates": expected["record_count"]}))

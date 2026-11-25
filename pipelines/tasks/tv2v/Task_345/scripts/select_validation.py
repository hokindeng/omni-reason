#!/usr/bin/env python3
"""Select eight deterministic Task 345 Gate B samples spanning frozen risks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import canonical_sha256  # noqa: E402
from src.pipeline.inventory import load_inventory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--global-selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory, candidates = load_inventory(args.candidate_inventory.resolve())
    global_selection = json.loads(
        args.global_selection.resolve().read_text(encoding="utf-8")
    )
    digest = global_selection.get("selection_sha256")
    if (
        global_selection.get("schema_version")
        != "task345-source-quality-gate-b-selection/2"
        or digest != canonical_sha256({
            key: value for key, value in global_selection.items()
            if key != "selection_sha256"
        })
    ):
        raise ValueError("global source-quality selection is invalid")
    by_identity = {
        (candidate.split, candidate.video_id, candidate.annotation_index): candidate
        for candidate in candidates
    }
    specs = []
    for row in global_selection["samples"]:
        identity = (row["split"], row["video_id"], row["annotation_index"])
        if identity not in by_identity:
            raise ValueError(f"global selection is absent from pilot inventory: {identity}")
        specs.append((row["stratum"], by_identity[identity]))
    if len(specs) != 8:
        raise ValueError("global source-quality selection must contain eight samples")
    rows = [{
        "stratum": stratum, "candidate_index": candidate.index,
        "sample_id": candidate.sample_id, "split": candidate.split,
        "video_id": candidate.video_id, "annotation_index": candidate.annotation_index,
        "sentence": candidate.sentence,
        "annotation_start_seconds": candidate.annotation_start_seconds,
        "annotation_stop_seconds": candidate.annotation_stop_seconds,
        "start_frame": candidate.start_frame,
        "stop_frame_exclusive": candidate.stop_frame_exclusive,
        "target_num_frames": candidate.target_num_frames,
        "source_duration_seconds": candidate.source.duration_seconds,
        "source_container": candidate.source.container_format,
        "source_geometry": [candidate.source.width, candidate.source.height],
    } for stratum, candidate in specs]
    result = {
        "schema_version": "task345-gate-b-selection/1",
        "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
        "selection_policy": (
            "rebind the quality-filtered complete-census source-quality risk selection "
            "to the exact staged pilot inventory"
        ),
        "global_source_quality_selection_sha256": global_selection["selection_sha256"],
        "sample_count": len(rows), "candidate_indices": [row["candidate_index"] for row in rows],
        "samples": rows, "requires_complete_visual_playback": True,
    }
    result["selection_sha256"] = canonical_sha256(result)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.read_text(encoding="utf-8") != payload:
        raise FileExistsError(f"refusing to overwrite different selection: {output}")
    output.write_text(payload, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

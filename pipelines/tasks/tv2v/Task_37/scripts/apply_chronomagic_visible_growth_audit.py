#!/usr/bin/env python3
"""Apply the complete human visible-growth audit to the ChronoMagic cohort."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


NO_VISIBLE_GROWTH = {
    "chronomagic:31us20fy6sw_0001_0001:000001536", "chronomagic:31us20fy6sw_0001_0001:000001584",
    "chronomagic:31us20fy6sw_0001_0001:000001632", "chronomagic:31us20fy6sw_0001_0001:000001728",
    "chronomagic:31us20fy6sw_0001_0001:000001776", "chronomagic:31us20fy6sw_0001_0001:000001824",
    "chronomagic:31us20fy6sw_0001_0001:000001872", "chronomagic:31us20fy6sw_0001_0001:000001920",
    "chronomagic:3XH6fzoxsUY_0001_0002:000000096", "chronomagic:3XH6fzoxsUY_0001_0002:000000240",
    "chronomagic:3XH6fzoxsUY_0001_0002:000000288", "chronomagic:3XH6fzoxsUY_0001_0002:000000480",
    "chronomagic:3XH6fzoxsUY_0001_0002:000000624", "chronomagic:3XH6fzoxsUY_0001_0002:000000768",
    "chronomagic:5bzl4aIkE94_0001_0001:000000576",
    "chronomagic:9nQ6d3A2cTs_0025_0003:000000144", "chronomagic:9nQ6d3A2cTs_0025_0003:000000240",
    "chronomagic:9nQ6d3A2cTs_0025_0003:000000288", "chronomagic:SIIynVwdals_0001:000000576",
    "chronomagic:_O7e3jFDan0_0001_0002:000000288", "chronomagic:_O7e3jFDan0_0001_0002:000000384",
    "chronomagic:_O7e3jFDan0_0001_0002:000000432", "chronomagic:_O7e3jFDan0_0001_0002:000000480",
    "chronomagic:_O7e3jFDan0_0001_0003:000000192", "chronomagic:_O7e3jFDan0_0001_0003:000000288",
    "chronomagic:_WMyyuLsyh4_0001_0003:000000048", "chronomagic:_WMyyuLsyh4_0001_0003:000000096",
    "chronomagic:_WMyyuLsyh4_0001_0003:000000192", "chronomagic:_WMyyuLsyh4_0001_0003:000000240",
    "chronomagic:_WMyyuLsyh4_0001_0003:000000288",
}
NON_GROWTH_CHANGE = {
    "chronomagic:5iUU4w2a1bY_0007_0002:000000096", "chronomagic:5iUU4w2a1bY_0007_0002:000000144",
    "chronomagic:5iUU4w2a1bY_0007_0002:000000192",
}
NO_VISIBLE_INPUT = {"chronomagic:3Z2249JGbf4_0006_0001:000000048"}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--augmentation-output", type=Path, required=True)
    parser.add_argument("--base-count", type=int, default=1_000)
    args = parser.parse_args()
    original = json.loads(args.input.read_text())
    known = {source["source_id"] for source in original["sources"]}
    rejected = NO_VISIBLE_GROWTH | NON_GROWTH_CHANGE | NO_VISIBLE_INPUT
    if rejected - known:
        raise ValueError(f"unknown rejected source IDs: {sorted(rejected - known)}")

    rows = []
    retained = []
    for audit_index, source in enumerate(original["sources"]):
        source_id = source["source_id"]
        if source_id in NO_VISIBLE_INPUT:
            reason = "input_has_no_visible_sprout_root_crown_or_seedling"
        elif source_id in NON_GROWTH_CHANGE:
            reason = "visible_change_is_fruit_ripening_not_plant_growth"
        elif source_id in NO_VISIBLE_GROWTH:
            reason = "input_target_growth_difference_not_clearly_visible"
        else:
            reason = "clear_structural_plant_growth_visible_across_input_and_target"
            retained.append(source)
        rows.append({
            "audit_index": audit_index,
            "source_id": source_id,
            "decision": "PASS" if source_id not in rejected else "FAIL",
            "reason": reason,
        })
    audit = {
        "schema_version": "task37-chronomagic-visible-growth-audit/1.0.0",
        "review_method": "human four-endpoint full-corpus audit: Input first/last and Target first/last",
        "acceptance_rule": "Input must visibly contain plant matter and Target must show clearly visible structural plant growth; reject near-static motion, leaf sway, camera motion, and non-growth changes",
        "audited_count": len(rows),
        "pass_count": len(retained),
        "fail_count": len(rows) - len(retained),
        "failure_reason_counts": dict(sorted(Counter(row["reason"] for row in rows if row["decision"] == "FAIL").items())),
        "rows": rows,
    }
    args.audit_output.write_text(json.dumps(audit, indent=2) + "\n")

    for offset, source in enumerate(retained):
        source["index"] = args.base_count + offset
    original["schema_version"] = "task37-chronomagic-augmentation/1.1.0"
    original["sample_count"] = len(retained)
    original["frame_count"] = len(retained) * 48
    original["source_video_count"] = len({source["sequence_id"] for source in retained})
    original["sources"] = retained
    original["audit_records"]["visible_growth"] = {
        "path": str(args.audit_output.relative_to(args.augmentation_output.parent.parent)),
        "sha256": _digest(args.audit_output),
    }
    args.augmentation_output.write_text(json.dumps(original, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"audited": len(rows), "retained": len(retained), "rejected": len(rows) - len(retained)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

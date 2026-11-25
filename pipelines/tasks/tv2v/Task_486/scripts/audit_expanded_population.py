"""Reproduce selection and independently compare every target annotation with the source index."""

import argparse
import collections
import json
import math
import sqlite3
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.config import (
    HEIGHT,
    WIDTH,
    balanced_split_assignment,
    digest,
    freeze_candidates,
    read_json,
    review_tags,
    select_review,
)
from src.pipeline.media import transform_yx


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--census", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("audit already exists")
    m = read_json(a.manifest)
    census = read_json(a.census)
    assignment = balanced_split_assignment(census["candidates"])
    episode_cap = m.get("selection_policy", {}).get("episode_cap_per_instruction", 3)
    if (
        census.get("selection_policy", {}).get("episode_cap_per_instruction", 3)
        != episode_cap
    ):
        raise ValueError("census cap differs from manifest")
    reproduced = freeze_candidates(census, assignment, episode_cap=episode_cap)
    if (
        digest(reproduced) != m["candidate_digest"]
        or digest(m["rows"]) != m["candidate_digest"]
        or assignment != m["split_assignment"]
    ):
        raise ValueError("candidate reproduction failed")
    review = select_review(reproduced)
    if [r["sample_id"] for r in review] != m["review_ids"] or len(review) != 8:
        raise ValueError("review selection reproduction failed")
    if set().union(*(review_tags(r) for r in review)) != set().union(
        *(review_tags(r) for r in reproduced)
    ):
        raise ValueError("review risk coverage failed")
    del reproduced, census
    db = sqlite3.connect("file:" + str(a.index.resolve()) + "?mode=ro", uri=True)
    maximum_error = 0.0
    fields = (
        "episode_id",
        "step_id",
        "instruction",
        "action_type",
        "yx_touch",
        "yx_lift",
        "image_sha256",
        "source_generation",
        "width",
        "height",
    )
    for row in m["rows"]:
        found = db.execute(
            "SELECT payload FROM records WHERE shard=? AND record_index=?",
            (row["source_shard"], row["record_index"]),
        ).fetchone()
        if found is None:
            raise ValueError("target missing from verified source index")
        source = json.loads(zlib.decompress(found[0]))
        if any(source[k] != row[k] for k in fields) or source["action_type"] != 4:
            raise ValueError("target ground truth changed")
        expected_mode = (
            "tap"
            if math.dist(source["yx_touch"], source["yx_lift"]) <= 0.04
            else "swipe"
        )
        if row["mode"] != "tap" or expected_mode != "tap":
            raise ValueError("action type mismatch")
        scale = min(WIDTH / source["width"], HEIGHT / source["height"])
        rw, rh = round(source["width"] * scale), round(source["height"] * scale)
        xp, yp = (WIDTH - rw) // 2, (HEIGHT - rh) // 2
        geometry = {
            "resized_width": rw,
            "resized_height": rh,
            "x_padding": xp,
            "y_padding": yp,
        }
        for name in ("yx_touch", "yx_lift"):
            y, x = source[name]
            oracle = (x * rw + xp, y * rh + yp)
            actual = transform_yx(row[name], geometry)
            maximum_error = max(maximum_error, math.dist(actual, oracle))
            if actual != oracle:
                raise ValueError("transformed GT error")
    db.close()
    result = {
        "schema": "task486-expanded-population-audit/2",
        "status": "PASS",
        "candidate_digest": m["candidate_digest"],
        "samples": len(m["rows"]),
        "all_target_annotations_match_verified_index": True,
        "all_targets_are_true_taps": True,
        "selection_reproduced": True,
        "review_selection_reproduced": True,
        "review_count": 8,
        "maximum_coordinate_error_pixels": maximum_error,
        "split_counts": dict(collections.Counter(r["split"] for r in m["rows"])),
        "scope": "all candidates; media and human semantics audited separately",
    }
    with a.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

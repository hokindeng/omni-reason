#!/usr/bin/env python3
"""Audit all analytical candidates without generating the Full media population."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.generator import config
from src.generator.circuit import construct, graph_truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise ValueError("census report already exists")
    signatures, counts, bulbs, switches, active = set(), Counter(), Counter(), Counter(), Counter()
    population = hashlib.sha256()
    for index in range(config.COUNT):
        scene = construct(index)
        _, _, _, short = graph_truth(scene["netlist"], {f"S{i+1}" for i in range(scene["switch_count"])})
        if short:
            raise ValueError(f"all-closed short: {index}")
        visible = {key: value for key, value in scene.items() if key not in ("seed", "candidate_id")}
        payload = json.dumps(visible, sort_keys=True, separators=(",", ":")).encode()
        signature = hashlib.sha256(payload).hexdigest()
        if signature in signatures:
            raise ValueError(f"duplicate realized scene: {index}")
        signatures.add(signature)
        counts[(scene["difficulty"], "negative" if scene["negative"] else "positive")] += 1
        bulbs[scene["bulb_count"]] += 1
        switches[scene["switch_count"]] += 1
        active[len(scene["newly_lit_bulbs"])] += 1
        population.update(payload + b"\n")
    for difficulty in ["easy", "medium", "hard", "expert"]:
        if counts[(difficulty, "negative")] != 500 or counts[(difficulty, "positive")] != 2000:
            raise ValueError("frozen difficulty/class ratio mismatch")
    report = {"schema": "task407-analytical-census/1", "status": "PASS", "media_generated": 0,
              "scope": "full analytical configuration census; not Full video generation", "candidates": config.COUNT,
              "unique_realized_scenes": len(signatures), "population_sha256": population.hexdigest(),
              "difficulty_outcome_counts": {f"{k[0]}:{k[1]}": v for k, v in counts.items()},
              "bulb_count_distribution": dict(bulbs), "switch_count_distribution": dict(switches),
              "new_bulb_count_distribution": dict(active)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

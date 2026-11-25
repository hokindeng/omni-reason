#!/usr/bin/env python3
"""Select the frozen eight-sample Task_406 Gate B human-review risk set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.generator import config  # noqa: E402
from src.generator.geometry import construct_scene  # noqa: E402

FROZEN_INDICES = (0, 9, 55, 138, 172, 302, 4933, 9539)
SELECTION_COUNT = len(FROZEN_INDICES)


def _order_band(index: int) -> str | None:
    if index < config.MAX_CANDIDATES // 10:
        return "early"
    if 45 * config.MAX_CANDIDATES // 100 <= index < 55 * config.MAX_CANDIDATES // 100:
        return "middle"
    if index >= 9 * config.MAX_CANDIDATES // 10:
        return "late"
    return None


def _features(index: int, final_hole_count: int) -> set[str]:
    plan = config.candidate_plan(index)
    result = {
        f"fold_count:{plan.fold_count}",
        f"punch_count:{plan.punch_count}",
        f"fold_punch:{plan.fold_count}x{plan.punch_count}",
        f"terminal:{plan.terminal_fold_kind}",
        f"penetration:{plan.penetration_mode}",
        f"palette:{plan.palette_index}",
        f"split:{plan.split}",
    }
    band = _order_band(index)
    if band:
        result.add(f"order_band:{band}")
    if any(fold.moving_sign > 0 for fold in plan.folds):
        result.add("moving_side:positive")
    if any(fold.moving_sign < 0 for fold in plan.folds):
        result.add("moving_side:negative")
    if plan.terminal_fold_kind == "diagonal":
        result.add(f"diagonal_mode:{plan.folds[-1].diagonal_mode}")
        if plan.fold_count > 1 and plan.penetration_mode == "partial_layers":
            result.add("risk:partial_corner_diagonal")
            if plan.punch_count > 1:
                result.add("risk:partial_corner_multi_punch")
    if plan.punch_count > 1 and plan.penetration_mode == "partial_layers":
        result.add("risk:partial_multi_punch")
    if plan.fold_count == 4 and plan.penetration_mode == "partial_layers":
        result.add("risk:four-fold-partial")
    if final_hole_count == 1:
        result.add("final_holes:minimum-1")
    if final_hole_count == 48:
        result.add("final_holes:maximum-48")
    if plan.fold_count == 4:
        result.add("layer_count:maximum-16")
    return result


def _required_features() -> set[str]:
    required = {
        *(f"fold_count:{value}" for value in range(1, 5)),
        *(f"punch_count:{value}" for value in range(1, 4)),
        *(
            f"fold_punch:{fold}x{punch}"
            for fold, punch in (
                (1, 1),
                (1, 2),
                (2, 1),
                (2, 3),
                (3, 1),
                (3, 2),
                (4, 2),
                (4, 3),
            )
        ),
        *(f"terminal:{value}" for value in ("horizontal", "vertical", "diagonal")),
        "penetration:all_layers",
        "penetration:partial_layers",
        *(f"palette:{value}" for value in range(len(config.PALETTES))),
        "split:train",
        "split:validation",
        "split:test",
        "order_band:early",
        "order_band:middle",
        "order_band:late",
        "moving_side:positive",
        "moving_side:negative",
        "diagonal_mode:full_bisector",
        "diagonal_mode:corner_flap",
        "risk:partial_corner_diagonal",
        "risk:partial_corner_multi_punch",
        "risk:partial_multi_punch",
        "risk:four-fold-partial",
        "final_holes:minimum-1",
        "final_holes:maximum-48",
        "layer_count:maximum-16",
    }
    return set(required)


def select_gate_b() -> dict[str, object]:
    facts: dict[int, dict[str, object]] = {}
    for index in range(config.MAX_CANDIDATES):
        scene = construct_scene(index)
        features = _features(index, len(scene.flat_holes))
        facts[index] = {
            "features": features,
            "final_hole_count": len(scene.flat_holes),
            "penetration_depths": [punch.penetrated_layer_count for punch in scene.punches],
        }

    required = _required_features()
    selected = list(FROZEN_INDICES)
    covered = set().union(*(facts[index]["features"] for index in selected))
    missing = sorted(required - covered)
    if missing:
        raise ValueError(f"eight-sample Gate B selection misses required risks: {missing}")
    samples = []
    for index in selected:
        plan = config.candidate_plan(index)
        samples.append(
            {
                "candidate_index": index,
                "candidate_id": plan.candidate_id,
                "sample_id": plan.sample_id,
                "fold_count": plan.fold_count,
                "punch_count": plan.punch_count,
                "terminal_fold_kind": plan.terminal_fold_kind,
                "penetration_mode": plan.penetration_mode,
                "palette": plan.palette.name,
                "split": plan.split,
                "final_hole_count": facts[index]["final_hole_count"],
                "penetration_depths": facts[index]["penetration_depths"],
                "risk_features": sorted(facts[index]["features"] & required),
            }
        )
    return {
        "schema": "task406-gate-b-selection/1",
        "selection_method": (
            "frozen eight-sample human-review cohort covering all core marginals, six palettes, "
            "three order bands, full and corner diagonals, minimum and maximum hole counts, "
            "four-fold partial penetration, and eight distinct fold-count x punch-count pairs"
        ),
        "population_count": config.MAX_CANDIDATES,
        "selection_count": len(samples),
        "candidate_indices": selected,
        "required_risks": sorted(required),
        "covered_risks": sorted(covered & required),
        "missing_risks": missing,
        "samples": samples,
        "valid": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = select_gate_b()
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

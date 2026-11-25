#!/usr/bin/env python3
"""Measure every Full-release MANO reconstruction against dense official 3D joints."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts.stream_extract_selected import digest, validate_plan  # noqa: E402
from src.pipeline.alignment import read_keypoint_jsonl  # noqa: E402
from src.pipeline.mano import (  # noqa: E402
    EASYMOCAP_REVISION,
    GIGAHANDS_REVISION,
    MANO_MODEL_SHA256,
    MANO_REGRESSOR_SHA256,
    build_bimanual_frame_index,
    load_pinned_easymocap_mano_models,
    reconstruct_mano_mesh_sequence,
)


SCHEMA = "task316-gigahands-full-mano-alignment-audit/1"


def select_shard_units(source_units, shard_count, shard_index):
    if shard_count < 1 or shard_index < 0 or shard_index >= shard_count:
        raise ValueError("invalid MANO audit shard coordinates")
    return [
        unit
        for global_index, unit in enumerate(source_units)
        if global_index % shard_count == shard_index
    ]


def _parameters(raw, side):
    if not isinstance(raw, dict) or not isinstance(raw.get(side), dict):
        raise ValueError(f"MANO parameter JSON lacks {side}")
    return {name: np.asarray(values) for name, values in raw[side].items()}


def summarize_side(frame_index, mesh, dense_keypoints, side):
    dense_keypoints = np.asarray(dense_keypoints, dtype=np.float64)
    if dense_keypoints.ndim != 3 or dense_keypoints.shape[1:] != (21, 4):
        raise ValueError("dense official 3D keypoints must have shape (frames,21,4)")
    errors = []
    frame_medians = []
    compared_frames = 0
    for entry in frame_index.entries:
        parameter_index = getattr(entry, f"{side}_index")
        if parameter_index is None:
            continue
        if entry.frame >= len(dense_keypoints):
            raise ValueError("MANO chosen frame lies beyond dense official 3D rows")
        valid = dense_keypoints[entry.frame, :, 3] > 0
        if not valid.any():
            continue
        values = np.linalg.norm(
            mesh.joints[parameter_index][valid]
            - dense_keypoints[entry.frame, valid, :3],
            axis=1,
        )
        if not np.isfinite(values).all():
            raise ValueError("MANO-to-official-3D errors are non-finite")
        errors.extend(values)
        frame_medians.append(float(np.median(values)))
        compared_frames += 1
    if not errors:
        raise ValueError(f"no valid {side} MANO-to-official-3D comparisons")
    values = np.asarray(errors) * 1000.0
    frame_values = np.asarray(frame_medians) * 1000.0
    return {
        "compared_frame_count": compared_frames,
        "compared_point_count": len(values),
        "median_error_mm": float(np.median(values)),
        "p95_error_mm": float(np.percentile(values, 95)),
        "maximum_error_mm": float(np.max(values)),
        "p95_frame_median_error_mm": float(np.percentile(frame_values, 95)),
    }


def audit_unit(unit, hand_root, models):
    sequence_key = f"{int(unit['sequence']):03d}"
    root = Path(hand_root) / unit["session"]
    try:
        raw_parameters = json.loads(
            (root / "params" / f"{sequence_key}.json").read_text(encoding="utf-8")
        )
        chosen = {
            side: json.loads(
                (
                    root
                    / "keypoints_3d"
                    / sequence_key
                    / f"chosen_frames_{side}.json"
                ).read_text(encoding="utf-8")
            )
            for side in ("left", "right")
        }
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot parse Full MANO inputs") from exc
    parameters = {
        side: _parameters(raw_parameters, side) for side in ("left", "right")
    }
    frame_index = build_bimanual_frame_index(
        chosen["left"], chosen["right"], parameters["left"], parameters["right"]
    )
    meshes = {
        side: reconstruct_mano_mesh_sequence(
            side, parameters[side], getattr(models, side)
        )
        for side in ("left", "right")
    }
    dense = {
        side: read_keypoint_jsonl(
            root / "keypoints_3d" / sequence_key / f"{side}.jsonl",
            coordinate_count=3,
        )
        for side in ("left", "right")
    }
    if len(dense["left"]) != len(dense["right"]):
        raise ValueError("left/right dense official 3D row counts differ")
    return {
        "unit_id": unit["unit_id"],
        "session": unit["session"],
        "sequence": unit["sequence"],
        "parameter_axis": {
            "method": "strictly-increasing-bimanual-chosen-frame-union",
            "frame_count": len(frame_index.entries),
            "first_frame": frame_index.frames[0],
            "last_frame": frame_index.frames[-1],
            "dense_keypoint_row_count": len(dense["left"]),
        },
        "left": summarize_side(frame_index, meshes["left"], dense["left"], "left"),
        "right": summarize_side(
            frame_index, meshes["right"], dense["right"], "right"
        ),
        "status": "measured",
        "error": None,
    }


def run(args):
    import torch

    torch.set_num_threads(args.torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    plan = json.loads(args.materialization_plan.read_text(encoding="utf-8"))
    validate_plan(plan)
    output = args.output.resolve()
    partial = output.with_name(f".{output.name}.partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite Full MANO audit: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    models = load_pinned_easymocap_mano_models(
        easymocap_root=args.easymocap_root,
        gigahands_root=args.gigahands_root,
        mano_left_path=args.mano_left,
        mano_right_path=args.mano_right,
        device="cpu",
    )
    shard_units = select_shard_units(
        plan["source_units"], args.shard_count, args.shard_index
    )
    started = time.time()
    records = []
    error_counts = {}
    for index, unit in enumerate(shard_units, 1):
        try:
            record = audit_unit(unit, args.hand_root, models)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            error_counts[reason] = error_counts.get(reason, 0) + 1
            record = {
                "unit_id": unit["unit_id"],
                "session": unit["session"],
                "sequence": unit["sequence"],
                "status": "excluded",
                "error": reason,
            }
        records.append(record)
        if index % args.progress_every == 0:
            print(
                json.dumps(
                    {
                        "units_processed": index,
                        "units_measured": sum(
                            item["status"] == "measured" for item in records
                        ),
                        "elapsed_seconds": round(time.time() - started, 3),
                    }
                ),
                flush=True,
            )
    report = {
        "schema": SCHEMA,
        "plan_digest": plan["plan_digest"],
        "materialization_plan": str(args.materialization_plan.resolve()),
        "hand_root": str(args.hand_root.resolve()),
        "shard": {
            "count": args.shard_count,
            "index": args.shard_index,
            "selection": "zero-based-plan-source-unit-index-modulo-shard-count",
        },
        "runtime": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_threads": args.torch_threads,
        },
        "model_identity": {
            "easymocap_revision": EASYMOCAP_REVISION,
            "gigahands_revision": GIGAHANDS_REVISION,
            "mano_model_sha256": MANO_MODEL_SHA256,
            "mano_regressor_sha256": MANO_REGRESSOR_SHA256,
        },
        "thresholds_frozen": False,
        "plan_source_unit_count": len(plan["source_units"]),
        "source_unit_count": len(records),
        "measured_unit_count": sum(
            item["status"] == "measured" for item in records
        ),
        "excluded_unit_count": sum(
            item["status"] == "excluded" for item in records
        ),
        "error_counts": dict(sorted(error_counts.items())),
        "records": records,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    report["report_digest"] = digest(report)
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, output)
    print(json.dumps({key: value for key, value in report.items() if key != "records"}))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialization-plan", type=Path, required=True)
    parser.add_argument("--hand-root", type=Path, required=True)
    parser.add_argument("--easymocap-root", type=Path, required=True)
    parser.add_argument("--gigahands-root", type=Path, required=True)
    parser.add_argument("--mano-left", type=Path, required=True)
    parser.add_argument("--mano-right", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args()
    if args.progress_every < 1 or args.torch_threads < 1:
        parser.error("progress and thread counts must be positive")
    if args.shard_count < 1 or args.shard_index < 0 or args.shard_index >= args.shard_count:
        parser.error("invalid shard coordinates")
    return args


if __name__ == "__main__":
    run(parse_args())

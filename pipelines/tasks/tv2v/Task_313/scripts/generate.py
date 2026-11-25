#!/usr/bin/env python3
"""Build canonical Task 313 samples from three-repeat replay bundles."""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from src import config
from src.contracts import build_sample
from src.overlay import render_overlay
from src.topology import assert_three_repeat_determinism


def load_bundle(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    arrays = dict(np.load(path / "frames.npz", allow_pickle=False))
    required = {
        "input_rgb",
        "role_masks",
        "contact_xy",
        "grasped",
        "engaged",
        "success",
        "phase_index",
    }
    if set(arrays) != required:
        raise ValueError(f"replay array inventory differs: {path}")
    repeats = manifest.get("repeat_records")
    assert_three_repeat_determinism(repeats)
    return manifest, arrays


def render_target(
    spec: config.EnvironmentSpec, arrays: dict[str, np.ndarray]
) -> np.ndarray:
    inputs, masks = arrays["input_rgb"], arrays["role_masks"]
    if len(inputs) != config.WINDOW_STEPS or masks.shape[:2] != (
        config.WINDOW_STEPS,
        len(spec.roles),
    ):
        raise ValueError("replay window or role-mask shape differs")
    phase_indices = arrays["phase_index"]
    if phase_indices.shape != (config.WINDOW_STEPS,):
        raise ValueError("phase index timeline differs")
    if any(
        int(value) not in range(len(config.STATE_PHASE_LABELS))
        for value in phase_indices
    ):
        raise ValueError("phase index is outside the frozen phase inventory")
    if any(int(left) > int(right) for left, right in itertools.pairwise(phase_indices)):
        raise ValueError("phase index timeline regresses")
    result = []
    for index, rgb in enumerate(inputs):
        points = [
            tuple(map(float, point))
            for point in arrays["contact_xy"][index]
            if np.all(np.isfinite(point))
        ]
        role_masks = {
            role: masks[index, role_index] for role_index, role in enumerate(spec.roles)
        }
        result.append(
            render_overlay(
                rgb,
                role_masks,
                roles=spec.roles,
                contact_points_xy=points,
                state_phase_index=phase_indices[index],
                frame_index=index,
                frame_count=len(inputs),
                grasped_roles=spec.grasp_pair if bool(arrays["grasped"][index]) else (),
                engaged_roles=spec.engaged_pair
                if bool(arrays["engaged"][index])
                else (),
            )
        )
    return np.stack(result)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-root", type=Path)
    parser.add_argument("--full-inventory", type=Path)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--audit-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--env-slug", choices=sorted(config.ENV_BY_SLUG))
    parser.add_argument("--num-samples", type=int)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        raise ValueError("--pipeline-commit must be full lowercase 40-hex")
    if args.full_inventory is not None:
        required = {
            "raw_root": args.raw_root,
            "runtime_root": args.runtime_root,
            "work_root": args.work_root,
            "audit_root": args.audit_root,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing or args.bundle_root is not None or args.selection is not None:
            raise ValueError(
                f"Full mode requires raw/runtime/work/audit roots and no bundle selection: {missing}"
            )
        from full_generate import run_full

        print(json.dumps(run_full(args), indent=2))
        return 0
    if args.bundle_root is None:
        raise ValueError("--bundle-root is required for replay-bundle generation")
    if args.num_samples is not None and args.num_samples < 0:
        raise ValueError("--num-samples must be non-negative")
    if args.selection is None:
        if args.env_slug is not None or args.num_samples is not None:
            raise ValueError("selection is required for sharded or first-N generation")
        bundle_dirs = sorted(
            path for path in args.bundle_root.iterdir() if path.is_dir()
        )
        if len(bundle_dirs) != config.FORMAL_VALIDATION_COUNT:
            raise ValueError("formal replay root must contain exactly eight bundles")
    else:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        if selection.get("schema_version") not in {
            "tv2v-task313-gate-b-selection/3",
            "tv2v-task313-full-inventory/1",
        }:
            raise ValueError("unexpected Task 313 selection schema")
        samples = selection.get("samples")
        if not isinstance(samples, list) or len(
            {item.get("sample_id") for item in samples}
        ) != len(samples):
            raise ValueError("selection samples are missing or duplicated")
        if args.num_samples is not None:
            samples = samples[: args.num_samples]
        if args.env_slug is not None:
            samples = [
                item for item in samples if item.get("env_slug") == args.env_slug
            ]
        bundle_dirs = [args.bundle_root / item["sample_id"] for item in samples]
        missing = [path.name for path in bundle_dirs if not path.is_dir()]
        if missing:
            raise ValueError(f"selected replay bundles are missing: {missing[:10]}")
    results = []
    for bundle in bundle_dirs:
        manifest, arrays = load_bundle(bundle)
        spec = config.ENV_BY_SLUG[manifest["env_slug"]]
        if manifest["sample_id"] != bundle.name:
            raise ValueError("bundle directory/sample identity differs")
        target = render_target(spec, arrays)
        results.append(
            build_sample(
                output_root=args.output_root,
                sample_id=bundle.name,
                source_episode_id=int(manifest["episode_id"]),
                source_start_step=int(manifest["start_step"]),
                source_stop_step=int(manifest["stop_step"]),
                spec=spec,
                input_frames=arrays["input_rgb"],
                target_frames=target,
                transitions=manifest["transitions"],
                replay_manifest=manifest,
                pipeline_commit=args.pipeline_commit,
            )
        )
    print(
        json.dumps(
            {"schema": "tv2v-task313-generation/1", "results": results}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

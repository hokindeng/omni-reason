#!/usr/bin/env python3
"""Disk-bounded complete Task 313 Full generation with three-process replay."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT / "scripts"))
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from run_formal_repeats import assemble_bundle, load_selection, run_repeat
from src import config
from src.contracts import build_sample, validate_sample_directory
from src.overlay import render_overlay
from src.topology import assert_three_repeat_determinism


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    assert_three_repeat_determinism(manifest.get("repeat_records"))
    return manifest, arrays


def render_target(
    spec: config.EnvironmentSpec, arrays: dict[str, np.ndarray]
) -> np.ndarray:
    inputs, masks = arrays["input_rgb"], arrays["role_masks"]
    phase_indices = arrays["phase_index"]
    if (
        len(inputs) != config.WINDOW_STEPS
        or masks.shape[:2] != (config.WINDOW_STEPS, len(spec.roles))
        or phase_indices.shape != (config.WINDOW_STEPS,)
        or any(
            int(value) not in range(len(config.STATE_PHASE_LABELS))
            for value in phase_indices
        )
        or any(
            int(left) > int(right) for left, right in itertools.pairwise(phase_indices)
        )
    ):
        raise ValueError("Full replay arrays violate the frozen frame/phase contract")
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


def output_hashes(sample_root: Path) -> dict[str, str]:
    return {
        name: sha256_file(sample_root / name)
        for name in sorted(
            {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
        )
    }


def write_audit_create_only(path: Path, record: dict) -> None:
    payload = json.dumps(record, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"completed Full sample audit differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{path.name}.",
        dir=path.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
    try:
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_full(args: argparse.Namespace) -> dict:
    samples = load_selection(
        args.full_inventory,
        env_slug=args.env_slug,
        num_samples=args.num_samples,
    )
    repeat_root = args.work_root / "repeats"
    bundle_root = args.work_root / "bundles"
    runner_args = SimpleNamespace(
        raw_root=args.raw_root,
        runtime_root=args.runtime_root,
        repeat_root=repeat_root,
        bundle_root=bundle_root,
    )
    created = resumed = 0
    for sample in samples:
        sample_id = sample["sample_id"]
        destination = args.output_root / sample_id
        audit_path = args.audit_root / f"{sample_id}.json"
        if audit_path.exists():
            validate_sample_directory(destination, expected_commit=args.pipeline_commit)
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            if (
                audit.get("schema") != "tv2v-task313-full-sample-audit/1"
                or audit.get("sample_id") != sample_id
                or audit.get("output_sha256") != output_hashes(destination)
            ):
                raise ValueError(f"resumed Full sample audit differs: {sample_id}")
            resumed += 1
            continue
        repeats = [
            run_repeat(runner_args, sample, repeat)
            for repeat in range(1, config.DETERMINISM_REPEATS + 1)
        ]
        bundle_result = assemble_bundle(runner_args, sample, repeats)
        bundle = bundle_root / sample_id
        manifest, arrays = load_bundle(bundle)
        spec = config.ENV_BY_SLUG[manifest["env_slug"]]
        result = build_sample(
            output_root=args.output_root,
            sample_id=sample_id,
            source_episode_id=int(manifest["episode_id"]),
            source_start_step=int(manifest["start_step"]),
            source_stop_step=int(manifest["stop_step"]),
            spec=spec,
            input_frames=arrays["input_rgb"],
            target_frames=render_target(spec, arrays),
            transitions=manifest["transitions"],
            replay_manifest=manifest,
            pipeline_commit=args.pipeline_commit,
        )
        audit = {
            "schema": "tv2v-task313-full-sample-audit/1",
            "sample_id": sample_id,
            "env_slug": spec.slug,
            "episode_id": int(manifest["episode_id"]),
            "source_window_id": sample["source_window_id"],
            "repeat_digest": manifest["repeat_digest"],
            "frames_npz_sha256": manifest["frames_npz_sha256"],
            "repeated_frame_count": manifest["repeated_frame_count"],
            "minimum_repeated_frame_count": manifest["minimum_repeated_frame_count"],
            "phase_index_sha256": hashlib.sha256(
                np.ascontiguousarray(arrays["phase_index"]).tobytes()
            ).hexdigest(),
            "final_phase_index": int(arrays["phase_index"][-1]),
            "grasped_frame_count": int(np.count_nonzero(arrays["grasped"])),
            "engaged_frame_count": int(np.count_nonzero(arrays["engaged"])),
            "success_frame_count": int(np.count_nonzero(arrays["success"])),
            "output_sha256": output_hashes(destination),
            "result": result,
            "bundle_result": bundle_result,
            "pass": True,
        }
        write_audit_create_only(audit_path, audit)
        # Replays and NPZ bundles are reproducible temporary intermediates. Keep only
        # their content-addressed audit after the canonical four-file sample is sealed.
        for temporary_root in (repeat_root / sample_id, bundle_root / sample_id):
            if temporary_root.exists():
                shutil.rmtree(temporary_root)
        created += 1
    return {
        "schema": "tv2v-task313-full-generation/1",
        "selected_count": len(samples),
        "created_count": created,
        "resumed_count": resumed,
        "env_slug": args.env_slug,
        "num_samples": args.num_samples,
        "disk_bounded_intermediates": True,
        "pass": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-inventory", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--env-slug", choices=sorted(config.ENV_BY_SLUG))
    parser.add_argument("--num-samples", type=int)
    args = parser.parse_args()
    print(json.dumps(run_full(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

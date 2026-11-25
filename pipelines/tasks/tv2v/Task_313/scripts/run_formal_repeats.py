#!/usr/bin/env python3
"""Run and assemble Task 313 three-process replay bundles with exact resume."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src import config
from src.topology import assert_three_repeat_determinism


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_selection(
    path: Path,
    *,
    env_slug: str | None = None,
    num_samples: int | None = None,
) -> list[dict]:
    record = json.loads(path.read_text(encoding="utf-8"))
    schema = record.get("schema_version")
    if schema not in {
        "tv2v-task313-gate-b-selection/3",
        "tv2v-task313-full-inventory/1",
    }:
        raise ValueError("unexpected Task 313 selection schema")
    samples = record.get("samples")
    if not isinstance(samples, list):
        raise TypeError("selection samples must be an array")
    if schema == "tv2v-task313-gate-b-selection/3":
        if record.get("formal_ready") is not True:
            raise ValueError("81-frame selection requires a fresh full replay scan")
        if len(samples) != config.FORMAL_VALIDATION_COUNT:
            raise ValueError("formal selection must contain exactly eight samples")
        if any(
            item.get("render_visibility_policy")
            != "all-three-role-masks-nonempty-every-source-frame"
            for item in samples
        ):
            raise ValueError(
                "formal selection requires all-role render visibility preflight"
            )
    else:
        if (
            record.get("source_unit_count") != config.FULL_SOURCE_UNIT_COUNT
            or record.get("accepted_sample_count") != len(samples)
            or record.get("excluded_source_unit_count")
            != len(record.get("exclusions", []))
            or len(samples) + len(record.get("exclusions", []))
            != config.FULL_SOURCE_UNIT_COUNT
        ):
            raise ValueError("Full inventory census differs")
    if len({item["sample_id"] for item in samples}) != len(samples):
        raise ValueError("formal selection sample IDs are not unique")
    expected_ids = [
        f"{config.TASK_ID}_{config.TASK_NAME}_{index:09d}"
        for index in range(1, len(samples) + 1)
    ]
    if [item.get("sample_id") for item in samples] != expected_ids:
        raise ValueError(
            "formal selection sample IDs are not the canonical ordered IDs"
        )
    source_window_pattern = re.compile(
        r"^Task_313_[a-z0-9_]+_episode-[0-9]{6}_steps-[0-9]{6}-[0-9]{6}$"
    )
    if any(
        not source_window_pattern.fullmatch(str(item.get("source_window_id", "")))
        for item in samples
    ):
        raise ValueError("formal selection source window IDs are missing or invalid")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        samples = samples[:num_samples]
    if env_slug is not None:
        samples = [item for item in samples if item.get("env_slug") == env_slug]
    return samples


def runtime_path(runtime_root: Path, env_slug: str) -> Path:
    path = runtime_root / env_slug
    if not path.is_dir():
        raise ValueError(f"missing pinned runtime: {path}")
    return path


def run_repeat(args, sample: dict, repeat: int) -> tuple[Path, dict]:
    spec = config.ENV_BY_SLUG[sample["env_slug"]]
    runtime = runtime_path(args.runtime_root, spec.slug)
    output = args.repeat_root / sample["sample_id"] / f"repeat-{repeat}"
    record_path = output / "record.json"
    frames_path = output / "frames.npz"
    if output.exists():
        if not record_path.is_file() or not frames_path.is_file():
            raise FileExistsError(f"partial repeat cannot resume: {output}")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        return output, record
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(runtime)
    result = subprocess.run(
        [
            sys.executable,
            str(PIPELINE_ROOT / "scripts" / "replay_worker.py"),
            "--raw-root",
            str(args.raw_root),
            "--runtime-root",
            str(runtime),
            "--env-slug",
            spec.slug,
            "run-window",
            "--episode-id",
            str(sample["episode_id"]),
            "--start-step",
            str(sample["start_step"]),
            "--stop-step",
            str(sample["stop_step_exclusive"]),
            "--output",
            str(output),
        ],
        cwd=runtime,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        diagnostic = (result.stderr or result.stdout)[-4000:]
        raise RuntimeError(
            f"repeat process failed for {sample['sample_id']} #{repeat}:\n{diagnostic}"
        )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    return output, record


def assemble_bundle(args, sample: dict, repeats: list[tuple[Path, dict]]) -> dict:
    records = [record for _, record in repeats]
    repeat_digest = assert_three_repeat_determinism(records)
    destination = args.bundle_root / sample["sample_id"]
    source_frames = repeats[0][0] / "frames.npz"
    manifest = {
        "schema": "tv2v-task313-replay-bundle/1",
        "sample_id": sample["sample_id"],
        "env_slug": sample["env_slug"],
        "episode_id": sample["episode_id"],
        "start_step": sample["start_step"],
        "stop_step": sample["stop_step_exclusive"],
        "transitions": records[0]["transition_labels"],
        "selection_transitions": sample["transitions"],
        "transition_reconciliation_policy": (
            "selection labels are ranking evidence; three-repeat replay labels drive output"
        ),
        "source_frame_count": records[0]["source_frame_count"],
        "output_frame_count": records[0]["output_frame_count"],
        "frame_mapping_source_steps": records[0]["frame_mapping_source_steps"],
        "all_source_frames_used": records[0]["all_source_frames_used"],
        "repeated_frame_count": records[0]["repeated_frame_count"],
        "minimum_repeated_frame_count": records[0]["minimum_repeated_frame_count"],
        "repeat_digest": repeat_digest,
        "repeat_records": records,
        "frames_npz_sha256": sha256_file(source_frames),
    }
    if destination.exists():
        observed = json.loads(
            (destination / "manifest.json").read_text(encoding="utf-8")
        )
        if (
            observed != manifest
            or sha256_file(destination / "frames.npz") != manifest["frames_npz_sha256"]
        ):
            raise FileExistsError(f"completed replay bundle differs: {destination}")
        return {
            "sample_id": sample["sample_id"],
            "resumed": True,
            "repeat_digest": repeat_digest,
        }
    args.bundle_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{sample['sample_id']}.", dir=args.bundle_root
    ) as temporary:
        staging = Path(temporary) / sample["sample_id"]
        staging.mkdir()
        shutil.copyfile(source_frames, staging / "frames.npz")
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.rename(staging, destination)
    return {
        "sample_id": sample["sample_id"],
        "resumed": False,
        "repeat_digest": repeat_digest,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--repeat-root", type=Path, required=True)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--env-slug", choices=sorted(config.ENV_BY_SLUG))
    parser.add_argument("--num-samples", type=int)
    args = parser.parse_args()
    results = []
    for sample in load_selection(
        args.selection,
        env_slug=args.env_slug,
        num_samples=args.num_samples,
    ):
        repeats = [
            run_repeat(args, sample, repeat)
            for repeat in range(1, config.DETERMINISM_REPEATS + 1)
        ]
        results.append(assemble_bundle(args, sample, repeats))
    print(
        json.dumps(
            {"schema": "tv2v-task313-formal-repeats/1", "results": results}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

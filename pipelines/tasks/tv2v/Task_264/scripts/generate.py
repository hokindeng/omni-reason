#!/usr/bin/env python3
"""Run one clean-commit-bound Task264 Method F Validation batch."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TEACHER_CODE = TASK_ROOT / "scripts" / "teacher"
DEFAULT_SELECTION = TASK_ROOT / "config" / "validation_selection.json"
DEFAULT_TEACHER_ROOT = Path("/data/task261")

sys.path.insert(0, str(TASK_ROOT))
from core.base import resolve_clean_commit  # noqa: E402
from robotseg_annotations import AnnotationStore  # noqa: E402
from teacher_workers import TeacherWorkers  # noqa: E402


def load_teacher_driver(source: Path):
    spec = importlib.util.spec_from_file_location("task264_teacher_driver", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load vendored teacher driver: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def local_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(state)
    if state.get("uploaded"):
        state["uploaded"] = False
        state["state"] = "task264_validation_candidate_ready"
    state["external_writes"] = False
    rendered = json.dumps(state, indent=2, sort_keys=True) + "\n"
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(rendered, encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--indices", type=int, nargs="+")
    group.add_argument("--num-samples", type=int)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--robotseg-inventory", type=Path, required=True)
    parser.add_argument("--teacher-root", type=Path, default=DEFAULT_TEACHER_ROOT)
    parser.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    args = parser.parse_args()

    producing_commit = resolve_clean_commit(args.repository_root)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    episodes = selection.get("episodes", [])
    if args.indices is not None:
        indices = list(dict.fromkeys(args.indices))
        if len(indices) != len(args.indices) or not 1 <= len(indices) <= 10:
            raise RuntimeError("Validation generation requires 1-10 unique indices")
    else:
        count = 8 if args.num_samples is None else args.num_samples
        if not 1 <= count <= 10:
            raise RuntimeError("--num-samples must be 1..10")
        indices = list(range(count))
    if any(not 0 <= index < len(episodes) for index in indices):
        raise SystemExit(f"--indices values must be 0..{len(episodes) - 1}")
    run_root = args.run_root or Path(
        f"/data/task264/gate-b-validation-{producing_commit}-first-{len(indices)}"
    )
    if run_root.exists():
        raise RuntimeError(f"no-overwrite run-root collision: {run_root}")
    if args.teacher_root != DEFAULT_TEACHER_ROOT:
        raise RuntimeError("formal Task264 Validation requires the frozen teacher root")
    annotations = AnnotationStore(
        args.robotseg_inventory,
        selection=selection,
        required_indices=indices,
        expected_materializer_commit=producing_commit,
    )

    run_root.mkdir(parents=True)
    shutil.copy2(args.selection, run_root / "selection.json")
    summary = TASK_ROOT / "config" / "validation_selection_summary.json"
    shutil.copy2(summary, run_root / "selection-summary.json")
    run_code = run_root / "code"
    run_code.mkdir()
    names = (
        "select_validation.py",
        "run_episode.py",
        "run_robotseg_method_f.py",
        "run_genesis_parts.py",
        "run_method_f.py",
    )
    for name in names:
        shutil.copy2(TEACHER_CODE / name, run_code / name)
    shutil.copy2(TEACHER_CODE / "select_validation.py", run_code / "select.py")
    shutil.copy2(TASK_ROOT / "scripts" / "teacher_workers.py", run_code / "teacher_workers.py")
    shutil.copy2(
        TASK_ROOT / "scripts" / "robotseg_annotations.py",
        run_code / "robotseg_annotations.py",
    )
    shutil.copy2(args.robotseg_inventory, run_root / "robotseg-inventory.json")

    driver = load_teacher_driver(run_code / "run_episode.py")
    driver.BASE = args.teacher_root
    driver.ROOT = run_root
    driver.SEL = selection
    driver.PANDA = (
        args.teacher_root
        / "third_party"
        / "droid-33ae6a67274f36d2e29525b86f23a56616ef43a7"
        / "droid"
        / "robot_ik"
        / "franka"
        / "panda.xml"
    )
    driver.ROBOTIQ = (
        args.teacher_root / "urdf-projection" / "assets"
        / "robotiq_arg2f_85_model.urdf"
    )
    driver.checkpoint = local_checkpoint
    driver.upload_one = lambda *unused_args, **unused_kwargs: None
    driver.upload_tree = lambda *unused_args, **unused_kwargs: None
    driver.robotseg_annotation_loader = annotations.install

    with TeacherWorkers(run_code, args.teacher_root, enable_robotseg=False) as workers:
        driver.genesis_runner = workers.genesis
        with ThreadPoolExecutor(max_workers=1) as prefetch_executor:
            prefetch_future = prefetch_executor.submit(
                driver.prepare_source, indices[0]
            )
            for position, index in enumerate(indices):
                prefetch_future.result()
                if position + 1 < len(indices):
                    prefetch_future = prefetch_executor.submit(
                        driver.prepare_source, indices[position + 1]
                    )
                driver.main(index)

    checkpoints = sorted((run_root / "checkpoints").glob("*.json"))
    if len(checkpoints) != len(indices):
        raise RuntimeError(
            f"expected {len(indices)} checkpoints, found {len(checkpoints)}"
        )
    completed = []
    for checkpoint in checkpoints:
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("state") != "task264_validation_candidate_ready":
            raise RuntimeError(
                f"teacher did not complete {checkpoint.name}: {state.get('state')}"
            )
        state["producing_commit"] = producing_commit
        state["external_writes"] = False
        local_checkpoint(checkpoint, state)
        completed.append(
            {
                "sample": state["short"],
                "proxy_tier": state["proxy_tier"],
                "flags": state["flags"],
            }
        )
    print(
        json.dumps(
            {
                "state": "task264_validation_batch_ready",
                "producing_commit": producing_commit,
                "run_root": str(run_root),
                "indices": indices,
                "robotseg_inventory_digest": annotations.inventory_digest,
                "samples": completed,
                "external_writes": False,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

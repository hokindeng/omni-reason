#!/usr/bin/env python3
"""Materialize immutable RobotSeg inputs before formal Task 264 generation."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TEACHER_CODE = TASK_ROOT / "scripts" / "teacher"
DEFAULT_SELECTION = TASK_ROOT / "config" / "validation_selection.json"
DEFAULT_TEACHER_ROOT = Path("/data/task261")

sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(TASK_ROOT / "scripts"))
from core.base import resolve_clean_commit  # noqa: E402
from generate_full import put_create_only  # noqa: E402
from robotseg_annotations import (  # noqa: E402
    ANNOTATION_PREFIX,
    CHECKPOINT_SHA256,
    ENTRY_SCHEMA,
    INVENTORY_SCHEMA,
    ROBOTSEG_COMMIT,
    atomic_json,
    canonical_digest,
    decoded_video_sha256,
    sha256,
    short_name,
    validate_entry,
)
from teacher_workers import JsonLineWorker  # noqa: E402


def load_driver(source: Path, teacher_root: Path, run_root: Path, selection: dict):
    spec = importlib.util.spec_from_file_location("task264_annotation_driver", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load teacher driver: {source}")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.BASE = teacher_root
    driver.ROOT = run_root
    driver.SEL = selection
    return driver


def prepare_root(
    run_root: Path,
    *,
    producing_commit: str,
    selection_path: Path,
    indices: list[int],
    destination_prefix: str,
) -> None:
    identity = {
        "schema_version": "task264-robotseg-materialization-run/1",
        "producing_commit": producing_commit,
        "selection_sha256": sha256(selection_path),
        "indices": indices,
        "destination_prefix": destination_prefix.rstrip("/"),
    }
    identity_path = run_root / "run-identity.json"
    if run_root.exists():
        if not identity_path.exists() or json.loads(identity_path.read_text()) != identity:
            raise RuntimeError(f"annotation run-root identity drift: {run_root}")
        return
    run_root.mkdir(parents=True)
    shutil.copy2(selection_path, run_root / "selection.json")
    code = run_root / "code"
    code.mkdir()
    for path in (
        TEACHER_CODE / "run_episode.py",
        TEACHER_CODE / "run_robotseg_method_f.py",
        TASK_ROOT / "scripts" / "teacher_workers.py",
        TASK_ROOT / "scripts" / "robotseg_annotations.py",
        Path(__file__),
    ):
        shutil.copy2(path, code / path.name)
    atomic_json(identity_path, identity)


def build_entry(
    *,
    index: int,
    episode: dict[str, Any],
    source_keep_decoded_sha256: str,
    artifact_uri: str,
    artifact_record: dict[str, Any],
    report: dict[str, Any],
    producing_commit: str,
) -> dict[str, Any]:
    selected = episode["source_objects"]["video"]
    entry = {
        "schema_version": ENTRY_SCHEMA,
        "selection_index": index,
        "selection_short": short_name(index, episode),
        "episode_id": episode["episode_id"],
        "frames": int(episode["frames"]),
        "source_video": {
            "key": selected["Key"],
            "etag": str(selected["ETag"]).strip('"'),
            "bytes": int(selected["Size"]),
        },
        "source_keep_decoded_sha256": source_keep_decoded_sha256,
        "artifact": {
            "s3_uri": artifact_uri,
            "version_id": artifact_record["version_id"],
            "etag": artifact_record["etag"],
            "bytes": artifact_record["bytes"],
            "sha256": artifact_record["sha256"],
        },
        "robotseg_commit": ROBOTSEG_COMMIT,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "materializer_commit": producing_commit,
        "decoded_media": {
            "frames": int(report["frames"]),
            "width": 1280,
            "height": 720,
            "fps": float(report["fps"]),
        },
        "entry_digest": "",
    }
    entry["entry_digest"] = canonical_digest(entry, "entry_digest")
    validate_entry(entry, index=index, episode=episode)
    return entry


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--indices", type=int, nargs="+")
    group.add_argument("--range", type=int, nargs=2, metavar=("START", "STOP"))
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--destination-prefix", default=ANNOTATION_PREFIX)
    parser.add_argument("--teacher-root", type=Path, default=DEFAULT_TEACHER_ROOT)
    parser.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--prune-local-mask", action="store_true")
    args = parser.parse_args()
    if args.destination_prefix.rstrip("/") != ANNOTATION_PREFIX:
        raise RuntimeError("formal RobotSeg annotations require the canonical namespace")

    producing_commit = resolve_clean_commit(args.repository_root)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    episodes = selection.get("episodes", [])
    if args.indices is not None:
        indices = list(dict.fromkeys(args.indices))
        if len(indices) != len(args.indices):
            raise RuntimeError("annotation indices must be unique")
    elif args.range is not None:
        start, stop = args.range
        indices = list(range(start, stop))
    else:
        indices = list(range(len(episodes)))
    if not indices or any(not 0 <= index < len(episodes) for index in indices):
        raise RuntimeError("annotation indices are empty or out of range")
    indices = sorted(indices)
    prepare_root(
        args.run_root,
        producing_commit=producing_commit,
        selection_path=args.selection,
        indices=indices,
        destination_prefix=args.destination_prefix,
    )
    driver = load_driver(
        args.run_root / "code" / "run_episode.py",
        args.teacher_root,
        args.run_root,
        selection,
    )
    missing = [
        index
        for index in indices
        if not (args.run_root / "entries" / f"{index:09d}.json").exists()
    ]
    worker = (
        JsonLineWorker(
            [
                str(args.teacher_root / "venvs/robotseg-py310/bin/python"),
                str(args.run_root / "code" / "run_robotseg_method_f.py"),
                "--serve",
            ],
            "robotseg-materializer",
        )
        if missing
        else None
    )
    entries: list[dict[str, Any]] = []
    try:
        for index in indices:
            episode = episodes[index]
            entry_path = args.run_root / "entries" / f"{index:09d}.json"
            if entry_path.exists():
                entry = json.loads(entry_path.read_text(encoding="utf-8"))
                validate_entry(entry, index=index, episode=episode)
                entries.append(entry)
                print(json.dumps({"event": "annotation_resumed", "index": index}), flush=True)
                continue
            prepared = driver.prepare_source(index)
            output = prepared["work"] / "robotseg" / "robot"
            if output.exists():
                raise RuntimeError(f"incomplete annotation output collision: {output}")
            if worker is None:
                raise RuntimeError("RobotSeg materializer worker is unavailable")
            result = worker.request(
                {
                    "video": str(prepared["keep"]),
                    "output": str(output),
                    "category": "robot",
                    "fps": 15.0,
                }
            )
            report = result["report"]
            mask = output / "binary-mask.mp4"
            observed = driver.probe(mask)
            expected = (int(episode["frames"]), 1280, 720, "15/1")
            if observed != expected or int(report["frames"]) != expected[0]:
                raise RuntimeError(f"annotation media contract mismatch: {observed!r}")
            mask_digest = sha256(mask)
            artifact_uri = (
                f"{args.destination_prefix.rstrip('/')}/objects/"
                f"{mask_digest[:2]}/{mask_digest}.mp4"
            )
            artifact_record = put_create_only(mask, artifact_uri)
            entry = build_entry(
                index=index,
                episode=episode,
                source_keep_decoded_sha256=decoded_video_sha256(prepared["keep"]),
                artifact_uri=artifact_uri,
                artifact_record=artifact_record,
                report=report,
                producing_commit=producing_commit,
            )
            atomic_json(entry_path, entry)
            entries.append(entry)
            if args.prune_local_mask:
                shutil.rmtree(prepared["work"] / "robotseg")
            print(
                json.dumps(
                    {
                        "event": "annotation_complete",
                        "index": index,
                        "sha256": mask_digest,
                    }
                ),
                flush=True,
            )
    finally:
        if worker is not None:
            worker.close()

    inventory = {
        "schema_version": INVENTORY_SCHEMA,
        "task": "Task_264_robot_masked_action_visualization",
        "materializer_commit": producing_commit,
        "selection_sha256": sha256(args.selection),
        "indices": indices,
        "entry_count": len(entries),
        "entries": sorted(entries, key=lambda item: item["selection_index"]),
        "inventory_digest": "",
    }
    inventory["inventory_digest"] = canonical_digest(inventory, "inventory_digest")
    if args.output.exists():
        if json.loads(args.output.read_text(encoding="utf-8")) != inventory:
            raise RuntimeError(f"annotation inventory output collision: {args.output}")
    else:
        atomic_json(args.output, inventory)
    inventory_file_sha256 = sha256(args.output)
    inventory_uri = (
        f"{args.destination_prefix.rstrip('/')}/inventories/"
        f"{inventory_file_sha256}.json"
    )
    inventory_record = put_create_only(args.output, inventory_uri)
    print(
        json.dumps(
            {
                "state": "task264_robotseg_annotations_ready",
                "producing_commit": producing_commit,
                "entry_count": len(entries),
                "inventory_digest": inventory["inventory_digest"],
                "inventory_file_sha256": inventory_file_sha256,
                "inventory_uri": inventory_uri,
                "inventory_version_id": inventory_record["version_id"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

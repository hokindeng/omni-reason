#!/usr/bin/env python3
"""Checkpointed, no-media fresh replay census for every frozen Task 375 row.

The census intentionally runs outside the dataset repository and writes only to a
new diagnostic directory on the authorized EC2 worker.  SQLite commits make a
service restart resumable without deleting or replacing completed row results.
"""

from __future__ import annotations

import argparse
import enum
import functools
import gzip
import hashlib
import json
import multiprocessing
import os
import pickle
import sqlite3
import sys
import time
from collections.abc import Mapping, Sequence
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


_TASK_ROOT: Path | None = None
_DATA_ROOT: Path | None = None
_RUNTIME: dict[str, Any] | None = None
_PIPELINE: Any = None


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def stable_symbol(module: str, qualname: str) -> str:
    for prefix in ("vimasim.", "vima_bench."):
        if module.startswith(prefix):
            module = "vima_runtime." + module[len(prefix) :]
            break
    return f"{module}.{qualname}"


def stable(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return {
            "enum_type": stable_symbol(
                type(value).__module__, type(value).__qualname__
            ),
            "name": value.name,
            "value": stable(value.value),
        }
    if isinstance(value, functools.partial):
        return {
            "partial_function": stable_symbol(
                value.func.__module__, value.func.__qualname__
            ),
            "args": stable(value.args),
            "keywords": stable(value.keywords or {}),
        }
    if isinstance(value, Mapping):
        return {
            str(key): stable(item)
            for key, item in sorted(value.items(), key=lambda row: str(row[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [stable(item) for item in value]
    if hasattr(value, "dtype") and hasattr(value, "shape") and hasattr(value, "tobytes"):
        return {
            "array_dtype": str(value.dtype),
            "array_shape": list(value.shape),
            "array_sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        }
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, str) and "/tasks/assets/" in value:
        return "tasks/assets/" + value.split("/tasks/assets/", 1)[1]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if callable(value):
        return {
            "callable": stable_symbol(value.__module__, value.__qualname__),
        }
    return {"type": type(value).__name__, "repr": repr(value)}


def stable_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(stable(value))).hexdigest()


def atomic_create(path: Path, payload: bytes) -> None:
    if path.exists():
        raise FileExistsError(f"create-only output collision: {path}")
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def load_pipeline(task_root: Path):
    sys.path.insert(0, str(task_root))
    from src.pipeline import pipeline  # type: ignore  # noqa: PLC0415

    return pipeline


def initialize_worker(task_root: str, data_root: str, runtime_root: str) -> None:
    global _TASK_ROOT, _DATA_ROOT, _RUNTIME, _PIPELINE
    _TASK_ROOT = Path(task_root)
    _DATA_ROOT = Path(data_root)
    _PIPELINE = load_pipeline(_TASK_ROOT)
    _RUNTIME = _PIPELINE.load_vima_runtime(runtime_root)


def scalar(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def replay_one(candidate: dict[str, Any]) -> dict[str, Any]:
    assert _DATA_ROOT is not None and _RUNTIME is not None and _PIPELINE is not None
    started = time.monotonic()
    family = candidate["family"]
    trajectory_id = candidate["trajectory_id"]
    source = _DATA_ROOT / family / trajectory_id
    env = None
    base: dict[str, Any] = {
        "family": family,
        "trajectory_id": trajectory_id,
        "population_ordinal": candidate["population_ordinal"],
    }
    try:
        with (source / "trajectory.pkl").open("rb") as stream:
            trajectory = pickle.load(stream)  # noqa: S301 - isolated trusted worker
        with (source / "action.pkl").open("rb") as stream:
            actions = pickle.load(stream)  # noqa: S301 - isolated trusted worker
        lengths = {len(value) for value in actions.values()}
        if len(lengths) != 1:
            raise ValueError("action field lengths disagree")
        steps = lengths.pop()
        if int(trajectory["steps"]) != steps:
            raise ValueError("trajectory/action step count mismatch")
        seed = int(trajectory["seed"])
        env = _RUNTIME["vima_bench"].make(
            task_name=family,
            task_kwargs=_RUNTIME["partition_to_specs"]["train"][family],
            modalities=["rgb", "segm"],
            seed=seed,
            display_debug_window=False,
            hide_arm_rgb=False,
        )
        _PIPELINE.install_xyz_action_schema(env, _RUNTIME["gym"])
        env.seed(seed)
        env.reset()
        prompt_match = env.prompt == trajectory["prompt"]
        prompt_assets_match = stable_digest(env.prompt_assets) == stable_digest(
            trajectory["prompt_assets"]
        )
        metadata_fields = (
            "difficulty",
            "end_effector_type",
            "n_objects",
            "seed",
            "views",
            "modalities",
            "robot_components",
            "obj_id_to_info",
        )
        replay_metadata_match = stable_digest(
            {key: env.meta_info[key] for key in metadata_fields}
        ) == stable_digest({key: trajectory[key] for key in metadata_fields})
        current_goals = getattr(env.task, "goals", None)
        frozen_goals = getattr(env.task, "_all_goals", None)
        initial_goals = len(current_goals) if current_goals is not None else None
        all_goals = len(frozen_goals) if frozen_goals is not None else None
        restore_action_index: int | None = None
        phases: list[dict[str, Any]] = []
        final_info = env._get_info()
        for action_index in range(steps):
            if (
                family == "rearrange_then_restore"
                and restore_action_index is None
                and int(env.task._deduped_achieved)
                >= int(env.task._n_deduped_goals)
            ):
                restore_action_index = action_index
            before = {
                "goals_remaining": len(getattr(env.task, "goals", [])),
                "deduped_achieved": scalar(
                    getattr(env.task, "_deduped_achieved", None)
                ),
            }
            action = {key: value[action_index] for key, value in actions.items()}
            _, _, _, final_info = env.step(action=action, skip_oracle=False)
            phases.append(
                {
                    "action_index": action_index,
                    "before": before,
                    "after": {
                        "goals_remaining": len(getattr(env.task, "goals", [])),
                        "deduped_achieved": scalar(
                            getattr(env.task, "_deduped_achieved", None)
                        ),
                        "success": bool(final_info["success"]),
                        "failure": bool(final_info["failure"]),
                    },
                }
            )
        replay_success = bool(final_info["success"]) and not bool(final_info["failure"])
        goal_progress_valid = all(
            phase["after"]["goals_remaining"]
            <= phase["before"]["goals_remaining"]
            for phase in phases
        ) and all(
            previous["after"]["goals_remaining"]
            == current["before"]["goals_remaining"]
            for previous, current in zip(phases, phases[1:])
        )
        annotation_supported = (
            (family == "follow_order" and steps == 2)
            or (family == "pick_in_order_then_restore" and steps in (3, 4))
            or (
                family == "rearrange_then_restore"
                and 1 <= steps <= 7
                and restore_action_index is not None
                and 0 <= restore_action_index < steps
            )
        ) and goal_progress_valid
        return {
            **base,
            "seed": seed,
            "steps": steps,
            "source_success": bool(trajectory.get("success")),
            "source_failure": bool(trajectory.get("failure")),
            "prompt_match": prompt_match,
            "prompt_assets_match": prompt_assets_match,
            "replay_metadata_match": replay_metadata_match,
            "initial_goals_remaining": initial_goals,
            "all_goals": all_goals,
            "restore_action_index": restore_action_index,
            "phases": phases,
            "replay_success": replay_success,
            "replay_failure": bool(final_info["failure"]),
            "goal_progress_valid": goal_progress_valid,
            "annotation_supported": annotation_supported,
            "eligible": (
                bool(trajectory.get("success"))
                and not bool(trajectory.get("failure"))
                and prompt_match
                and prompt_assets_match
                and replay_metadata_match
                and replay_success
                and annotation_supported
            ),
            "elapsed_seconds": time.monotonic() - started,
        }
    except Exception as error:  # noqa: BLE001 - retain every row-level failure
        return {
            **base,
            "eligible": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_seconds": time.monotonic() - started,
        }
    finally:
        if env is not None:
            env.close()


def open_database(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS results (
            population_ordinal INTEGER PRIMARY KEY,
            family TEXT NOT NULL,
            trajectory_id TEXT NOT NULL,
            eligible INTEGER NOT NULL,
            result_json TEXT NOT NULL
        )
        """
    )
    connection.commit()
    return connection


def summarize(records: list[dict[str, Any]], elapsed_seconds: float) -> dict[str, Any]:
    status_counts: Counter[str] = Counter()
    step_counts: dict[str, Counter[str]] = defaultdict(Counter)
    eligible_step_counts: dict[str, Counter[str]] = defaultdict(Counter)
    boundary_counts: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    for record in records:
        family = record["family"]
        if "error" in record:
            status_counts[f"{family}:exception"] += 1
            error_counts[f"{record['error_type']}:{record['error']}"] += 1
            continue
        steps = str(record["steps"])
        step_counts[family][steps] += 1
        status_counts[f"{family}:{'eligible' if record['eligible'] else 'ineligible'}"] += 1
        if record["eligible"]:
            eligible_step_counts[family][steps] += 1
        if family == "rearrange_then_restore":
            boundary_counts[f"{steps}:{record['restore_action_index']}"] += 1
    eligible = [
        {
            "family": record["family"],
            "trajectory_id": record["trajectory_id"],
            "population_ordinal": record["population_ordinal"],
            "steps": record["steps"],
            "restore_action_index": record["restore_action_index"],
        }
        for record in records
        if record.get("eligible")
    ]
    return {
        "schema": "task375-full-fresh-replay-census/1",
        "population_units": len(records),
        "eligible_units": len(eligible),
        "ineligible_units": len(records) - len(eligible),
        "status_counts": dict(sorted(status_counts.items())),
        "source_step_distribution": {
            family: dict(sorted(counts.items(), key=lambda row: int(row[0])))
            for family, counts in sorted(step_counts.items())
        },
        "eligible_step_distribution": {
            family: dict(sorted(counts.items(), key=lambda row: int(row[0])))
            for family, counts in sorted(eligible_step_counts.items())
        },
        "rearrange_restore_boundary_distribution": dict(sorted(boundary_counts.items())),
        "error_counts": dict(sorted(error_counts.items())),
        "elapsed_seconds": elapsed_seconds,
        "complete": len(records) == 150000,
        "eligible_records": eligible,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--result-db", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--eligible-output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--maxtasksperchild", type=int, default=100)
    parser.add_argument("--commit-every", type=int, default=25)
    args = parser.parse_args()
    if not 1 <= args.workers <= 14:
        raise ValueError("workers must be between 1 and 14")
    if args.summary.exists() or args.eligible_output.exists():
        raise FileExistsError("final create-only census output already exists")
    args.result_db.parent.mkdir(parents=True, exist_ok=True)
    pipeline = load_pipeline(args.task_root)
    inventory = pipeline.load_population_inventory(args.inventory)
    candidates = pipeline.canonical_candidates(inventory, None)
    connection = open_database(args.result_db)
    completed = {
        row[0] for row in connection.execute("SELECT population_ordinal FROM results")
    }
    pending = [
        candidate
        for candidate in candidates
        if candidate["population_ordinal"] not in completed
    ]
    print(
        json.dumps(
            {
                "event": "start_or_resume",
                "completed": len(completed),
                "pending": len(pending),
                "workers": args.workers,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    started = time.monotonic()
    received = 0
    if pending:
        context = multiprocessing.get_context("spawn")
        with context.Pool(
            processes=args.workers,
            initializer=initialize_worker,
            initargs=(str(args.task_root), str(args.data_root), str(args.runtime_root)),
            maxtasksperchild=args.maxtasksperchild,
        ) as pool:
            for record in pool.imap_unordered(replay_one, pending, chunksize=1):
                connection.execute(
                    "INSERT OR IGNORE INTO results VALUES (?, ?, ?, ?, ?)",
                    (
                        record["population_ordinal"],
                        record["family"],
                        record["trajectory_id"],
                        int(record["eligible"]),
                        json.dumps(record, sort_keys=True, separators=(",", ":")),
                    ),
                )
                received += 1
                if received % args.commit_every == 0:
                    connection.commit()
                if received % 500 == 0:
                    print(
                        json.dumps(
                            {
                                "event": "progress",
                                "completed": len(completed) + received,
                                "population": len(candidates),
                                "elapsed_seconds": time.monotonic() - started,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
    connection.commit()
    rows = list(
        connection.execute("SELECT result_json FROM results ORDER BY population_ordinal")
    )
    connection.close()
    records = [json.loads(row[0]) for row in rows]
    if len(records) != len(candidates):
        raise ValueError(
            f"incomplete census after workers exited: {len(records)}/{len(candidates)}"
        )
    report = summarize(records, time.monotonic() - started)
    eligible_records = report.pop("eligible_records")
    eligible_document = {
        "schema": "task375-fresh-replay-eligible-population/1",
        "source_population_inventory_digest": pipeline.POPULATION_INVENTORY_DIGEST,
        "eligibility_rule": (
            "released source row is marked successful, prompt text/assets and source scene "
            "metadata match a fresh seeded reset, and all released actions finish successfully "
            "in a fresh isolated replay with a monotonic supported semantic-stage structure"
        ),
        "eligible_units": len(eligible_records),
        "records": eligible_records,
    }
    eligible_payload = gzip.compress(canonical_json(eligible_document), mtime=0)
    report["eligible_output_sha256"] = hashlib.sha256(eligible_payload).hexdigest()
    report["eligible_output_bytes"] = len(eligible_payload)
    atomic_create(args.eligible_output, eligible_payload)
    atomic_create(
        args.summary,
        json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n",
    )
    print(json.dumps(report, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

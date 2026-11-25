#!/usr/bin/env python3
"""Seal the completed Task 375 replay census into a deterministic Full inventory."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SCHEMA = "task375-fresh-replay-eligible-population/1"
REPORT_SCHEMA = "task375-fresh-replay-census-report/1"
SOURCE_CANDIDATES = 150_000
SOURCE_POPULATION_DIGEST = (
    "d64f29ca101b3255f8a373d58397b268d7445d4336c66b0e7f7195bf8d330311"
)
SOURCE_ARCHIVE_SHA256 = (
    "65d3f1bec7d95ca80214eb1ce1c5deb1a79f0ceb9517eb516b8a5e88dae52510"
)
POPULATION_INVENTORY_FILE_SHA256 = (
    "15a0094d6fa65e4ad0ba3a656f8a65778b89d019056a76e4d4ac74b907aea058"
)
VIMA_BENCH_COMMIT = "97e0af11e126fd477c9d81eeabfb6c739021c680"
CENSUS_SCRIPT_SHA256 = (
    "dfe9b37031790b40146ca76c231058776fc2a5f11db0fd4603e37284ae78d0da"
)
CENSUS_SERVICE_UNIT_SHA256 = (
    "ad09c350ef8c905c0d89aaff93fae6886575517ae46cb63e58776c06eb321645"
)
CENSUS_PIPELINE_SHA256 = (
    "99961b1221559b54b2a92228f3522d0c70c9302ba412f7f62f3c7f5ada218294"
)
CENSUS_CONFIG_SHA256 = (
    "f68cc689605b42d352cd06afbc1119eb3c36a40aecae5abfb5e63971d9c55b1c"
)
CENSUS_EXECUTION_SNAPSHOT_SHA256 = (
    "70feadc5f2cb9049058805ad344aac78dd6802cc27bf37f21badb3d97795c3b9"
)
CENSUS_SERVICE_NAME = "task375-pre-gate-b-full-census-v6.service"
DIGEST = re.compile(r"^[0-9a-f]{64}$")
FAMILY_RANGES = {
    "follow_order": (0, 50_000),
    "pick_in_order_then_restore": (50_000, 100_000),
    "rearrange_then_restore": (100_000, 150_000),
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_population(path: Path) -> list[tuple[int, str, str]]:
    compressed = path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != POPULATION_INVENTORY_FILE_SHA256:
        raise ValueError("population inventory file SHA-256 mismatch")
    document = json.loads(gzip.decompress(compressed).decode("utf-8"))
    if document.get("schema") != "task375-vima-data-population/1":
        raise ValueError("population inventory schema mismatch")
    digest = document.get("inventory_digest")
    digest_input = dict(document)
    digest_input.pop("inventory_digest", None)
    if (
        digest != SOURCE_POPULATION_DIGEST
        or hashlib.sha256(canonical_bytes(digest_input)).hexdigest() != digest
        or document.get("source_archive_sha256") != SOURCE_ARCHIVE_SHA256
        or document.get("expected_full_units") != SOURCE_CANDIDATES
    ):
        raise ValueError("population inventory identity mismatch")
    families = document.get("families")
    if not isinstance(families, list) or [row.get("name") for row in families] != list(
        FAMILY_RANGES
    ):
        raise ValueError("population inventory family order mismatch")
    expected: list[tuple[int, str, str]] = []
    for row in families:
        family = row["name"]
        start, end = FAMILY_RANGES[family]
        trajectory_ids = row.get("trajectory_ids")
        if (
            row.get("included_trajectory_count") != end - start
            or not isinstance(trajectory_ids, list)
            or len(trajectory_ids) != end - start
            or trajectory_ids != sorted(set(trajectory_ids), key=int)
            or any(
                not isinstance(value, str)
                or len(value) != 6
                or not value.isdigit()
                for value in trajectory_ids
            )
        ):
            raise ValueError(f"population inventory rows differ for {family}")
        expected.extend(
            (ordinal, family, trajectory_id)
            for ordinal, trajectory_id in enumerate(trajectory_ids, start=start)
        )
    if len(expected) != SOURCE_CANDIDATES:
        raise ValueError("population inventory candidate count mismatch")
    return expected


def atomic_create(path: Path, payload: bytes) -> None:
    if path.exists():
        raise FileExistsError(f"create-only output collision: {path}")
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def exclusion_reasons(record: dict[str, Any]) -> tuple[str, ...]:
    reasons: list[str] = []
    if record.get("error") is not None:
        reasons.append("row_exception")
    if record.get("source_success") is not True or record.get("source_failure") is not False:
        reasons.append("source_not_successful")
    for field in ("prompt_match", "prompt_assets_match", "replay_metadata_match"):
        if record.get(field) is not True:
            reasons.append(field)
    if record.get("replay_success") is not True or record.get("replay_failure") is not False:
        reasons.append("fresh_replay_not_successful")
    if record.get("goal_progress_valid") is not True:
        reasons.append("non_monotonic_goal_progress")
    if record.get("annotation_supported") is not True:
        reasons.append("unsupported_annotation_structure")
    return tuple(reasons)


def validate_record(record: dict[str, Any], ordinal: int) -> None:
    success_fields = {
        "family",
        "trajectory_id",
        "population_ordinal",
        "seed",
        "steps",
        "source_success",
        "source_failure",
        "prompt_match",
        "prompt_assets_match",
        "replay_metadata_match",
        "initial_goals_remaining",
        "all_goals",
        "restore_action_index",
        "phases",
        "replay_success",
        "replay_failure",
        "goal_progress_valid",
        "annotation_supported",
        "eligible",
        "elapsed_seconds",
    }
    exception_fields = {
        "family",
        "trajectory_id",
        "population_ordinal",
        "eligible",
        "error_type",
        "error",
        "elapsed_seconds",
    }
    if set(record) not in (success_fields, exception_fields):
        raise ValueError(f"census result fields differ at {ordinal}")
    if record.get("population_ordinal") != ordinal:
        raise ValueError(f"census ordinal mismatch at {ordinal}")
    family = record.get("family")
    if family not in FAMILY_RANGES or not (
        FAMILY_RANGES[family][0] <= ordinal < FAMILY_RANGES[family][1]
    ):
        raise ValueError(f"census family/range mismatch at {ordinal}")
    trajectory_id = record.get("trajectory_id")
    if not isinstance(trajectory_id, str) or len(trajectory_id) != 6 or not trajectory_id.isdigit():
        raise ValueError(f"census trajectory ID mismatch at {ordinal}")
    if not isinstance(record.get("eligible"), bool):
        raise ValueError(f"census eligibility type mismatch at {ordinal}")
    elapsed = record.get("elapsed_seconds")
    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(elapsed)
        or elapsed < 0
    ):
        raise ValueError(f"census elapsed time is invalid at {ordinal}")
    if set(record) == exception_fields:
        if (
            record["eligible"] is not False
            or not isinstance(record["error_type"], str)
            or not record["error_type"]
            or not isinstance(record["error"], str)
            or not record["error"]
        ):
            raise ValueError(f"census exception record is invalid at {ordinal}")
        return
    if (
        isinstance(record["seed"], bool)
        or not isinstance(record["seed"], int)
        or isinstance(record["steps"], bool)
        or not isinstance(record["steps"], int)
        or record["steps"] < 0
        or any(
            not isinstance(record[field], bool)
            for field in (
                "source_success",
                "source_failure",
                "prompt_match",
                "prompt_assets_match",
                "replay_metadata_match",
                "replay_success",
                "replay_failure",
                "goal_progress_valid",
                "annotation_supported",
            )
        )
        or any(
            value is not None
            and (isinstance(value, bool) or not isinstance(value, int) or value < 0)
            for value in (record["initial_goals_remaining"], record["all_goals"])
        )
    ):
        raise ValueError(f"census replay facts are invalid at {ordinal}")
    phases = record["phases"]
    if not isinstance(phases, list) or len(phases) != record["steps"]:
        raise ValueError(f"census phase inventory mismatch at {ordinal}")
    for action_index, phase in enumerate(phases):
        if (
            not isinstance(phase, dict)
            or set(phase) != {"action_index", "before", "after"}
            or phase["action_index"] != action_index
            or not isinstance(phase["before"], dict)
            or set(phase["before"]) != {"goals_remaining", "deduped_achieved"}
            or not isinstance(phase["after"], dict)
            or set(phase["after"])
            != {"goals_remaining", "deduped_achieved", "success", "failure"}
            or isinstance(phase["before"]["goals_remaining"], bool)
            or not isinstance(phase["before"]["goals_remaining"], int)
            or phase["before"]["goals_remaining"] < 0
            or isinstance(phase["after"]["goals_remaining"], bool)
            or not isinstance(phase["after"]["goals_remaining"], int)
            or phase["after"]["goals_remaining"] < 0
            or not isinstance(phase["after"]["success"], bool)
            or not isinstance(phase["after"]["failure"], bool)
        ):
            raise ValueError(f"census phase facts are invalid at {ordinal}")
    recomputed_progress = all(
        phase["after"]["goals_remaining"]
        <= phase["before"]["goals_remaining"]
        for phase in phases
    ) and all(
        previous["after"]["goals_remaining"]
        == current["before"]["goals_remaining"]
        for previous, current in zip(phases, phases[1:])
    )
    if record["goal_progress_valid"] is not recomputed_progress:
        raise ValueError(f"census goal-progress result differs at {ordinal}")
    if phases and (
        record["replay_success"]
        is not (
            phases[-1]["after"]["success"]
            and not phases[-1]["after"]["failure"]
        )
        or record["replay_failure"] is not phases[-1]["after"]["failure"]
    ):
        raise ValueError(f"census terminal replay result differs at {ordinal}")
    expected_annotation_supported = (
        (family == "follow_order" and record["steps"] == 2)
        or (
            family == "pick_in_order_then_restore"
            and record["steps"] in (3, 4)
        )
        or (
            family == "rearrange_then_restore"
            and record["steps"] in range(1, 8)
            and isinstance(record["restore_action_index"], int)
            and not isinstance(record["restore_action_index"], bool)
            and 0 <= record["restore_action_index"] < record["steps"]
        )
    ) and recomputed_progress
    if record["annotation_supported"] is not expected_annotation_supported:
        raise ValueError(f"census annotation support differs at {ordinal}")
    if record["eligible"] != (not exclusion_reasons(record)):
        raise ValueError(f"census eligibility/reason mismatch at {ordinal}")
    if record["eligible"]:
        steps = record.get("steps")
        if family == "follow_order" and steps != 2:
            raise ValueError(f"eligible follow-order action count mismatch at {ordinal}")
        if family == "pick_in_order_then_restore" and steps not in (3, 4):
            raise ValueError(f"eligible pick/restore action count mismatch at {ordinal}")
        if family == "rearrange_then_restore" and (
            steps not in range(1, 8)
            or isinstance(record.get("restore_action_index"), bool)
            or not isinstance(record.get("restore_action_index"), int)
            or not 0 <= record["restore_action_index"] < steps
        ):
            raise ValueError(f"eligible rearrange structure mismatch at {ordinal}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--population-inventory", type=Path, required=True)
    parser.add_argument("--census-script", type=Path, required=True)
    parser.add_argument("--census-pipeline", type=Path, required=True)
    parser.add_argument("--census-config", type=Path, required=True)
    parser.add_argument("--service-unit", type=Path, required=True)
    parser.add_argument("--service-name", required=True)
    parser.add_argument("--inventory-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    parser.add_argument("--source-population-digest", required=True)
    parser.add_argument("--source-archive-sha256", required=True)
    parser.add_argument("--runtime-commit", required=True)
    parser.add_argument("--census-script-sha256", required=True)
    parser.add_argument("--census-root", required=True)
    args = parser.parse_args()
    expected_arguments = {
        "source_population_digest": SOURCE_POPULATION_DIGEST,
        "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "runtime_commit": VIMA_BENCH_COMMIT,
        "census_script_sha256": CENSUS_SCRIPT_SHA256,
    }
    for field, expected in expected_arguments.items():
        value = getattr(args, field)
        if value != expected:
            raise ValueError(f"{field} differs from the frozen Task 375 identity")
    if not DIGEST.fullmatch(args.source_population_digest):
        raise ValueError("source population digest format mismatch")
    if not args.census_root.startswith("/opt/task375/"):
        raise ValueError("census root is outside the bounded Task 375 worker path")
    supplied_census_root = Path(args.census_root)
    if not supplied_census_root.is_dir() or supplied_census_root.is_symlink():
        raise ValueError("census root is not a real directory")
    census_root = supplied_census_root.resolve()
    if args.database.parent.resolve() != census_root:
        raise ValueError("census database is outside the declared census root")
    for input_path in (
        args.database,
        args.population_inventory,
        args.census_script,
        args.census_pipeline,
        args.census_config,
        args.service_unit,
    ):
        if not input_path.is_file() or input_path.is_symlink():
            raise ValueError(f"census input is not a real file: {input_path}")
    if sha256_file(args.census_script) != CENSUS_SCRIPT_SHA256:
        raise ValueError("executed census script SHA-256 mismatch")
    if sha256_file(args.census_pipeline) != CENSUS_PIPELINE_SHA256:
        raise ValueError("executed census pipeline SHA-256 mismatch")
    if sha256_file(args.census_config) != CENSUS_CONFIG_SHA256:
        raise ValueError("executed census config SHA-256 mismatch")
    if sha256_file(args.service_unit) != CENSUS_SERVICE_UNIT_SHA256:
        raise ValueError("executed census service unit SHA-256 mismatch")
    if args.service_name != CENSUS_SERVICE_NAME:
        raise ValueError("census service name differs")
    systemd_output = subprocess.run(
        [
            "systemctl",
            "show",
            args.service_name,
            "--property=ActiveState,SubState,Result,ExecMainStatus,NRestarts,ExecMainStartTimestamp,ExecMainExitTimestamp",
            "--no-pager",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    service_state = dict(
        line.split("=", 1)
        for line in systemd_output.splitlines()
        if "=" in line
    )
    if {
        key: service_state.get(key)
        for key in ("ActiveState", "SubState", "Result", "ExecMainStatus", "NRestarts")
    } != {
        "ActiveState": "inactive",
        "SubState": "dead",
        "Result": "success",
        "ExecMainStatus": "0",
        "NRestarts": "0",
    } or not service_state.get("ExecMainStartTimestamp") or not service_state.get(
        "ExecMainExitTimestamp"
    ):
        raise ValueError("census service has not completed once without restart")
    expected_rows = expected_population(args.population_inventory)
    if args.inventory_output.exists() or args.report_output.exists():
        raise FileExistsError("create-only eligibility output collision")
    connection = sqlite3.connect(f"file:{args.database}?mode=ro", uri=True)
    if connection.execute("PRAGMA integrity_check").fetchone() != ("ok",):
        raise ValueError("census SQLite integrity check failed")
    columns = [
        row[1] for row in connection.execute("PRAGMA table_info(results)")
    ]
    if columns != [
        "population_ordinal",
        "family",
        "trajectory_id",
        "eligible",
        "result_json",
    ]:
        raise ValueError("census SQLite result schema differs")
    rows = list(
        connection.execute(
            "SELECT population_ordinal, family, trajectory_id, eligible, result_json "
            "FROM results ORDER BY population_ordinal"
        )
    )
    connection.close()
    if len(rows) != SOURCE_CANDIDATES:
        raise ValueError(f"census is incomplete: {len(rows)}/{SOURCE_CANDIDATES}")

    eligible: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    source_steps: dict[str, Counter[str]] = defaultdict(Counter)
    eligible_steps: dict[str, Counter[str]] = defaultdict(Counter)
    boundaries: Counter[str] = Counter()
    census_digest = hashlib.sha256()
    for ordinal, row in enumerate(rows):
        database_ordinal, database_family, database_trajectory_id, database_eligible, result_json = row
        expected_ordinal, expected_family, expected_trajectory_id = expected_rows[ordinal]
        record = json.loads(result_json)
        if result_json != json.dumps(record, sort_keys=True, separators=(",", ":")):
            raise ValueError(f"census result JSON is not canonical at {ordinal}")
        if (
            (database_ordinal, database_family, database_trajectory_id)
            != (expected_ordinal, expected_family, expected_trajectory_id)
            or database_ordinal != ordinal
            or database_family != record.get("family")
            or database_trajectory_id != record.get("trajectory_id")
            or bool(database_eligible) is not record.get("eligible")
        ):
            raise ValueError(f"database column/result mismatch at {ordinal}")
        census_digest.update(result_json.encode("utf-8"))
        census_digest.update(b"\n")
        validate_record(record, ordinal)
        family = record["family"]
        if "steps" in record:
            source_steps[family][str(record["steps"])] += 1
        reasons = exclusion_reasons(record)
        for reason in reasons:
            exclusions[reason] += 1
        if not record["eligible"]:
            continue
        eligible_steps[family][str(record["steps"])] += 1
        if family == "rearrange_then_restore":
            boundaries[
                f"{record['steps']}:{record['restore_action_index']}"
            ] += 1
        eligible.append(
            {
                "family": family,
                "trajectory_id": record["trajectory_id"],
                "population_ordinal": ordinal,
                "oracle_action_count": record["steps"],
                "restore_action_index": record["restore_action_index"],
            }
        )

    inventory: dict[str, Any] = {
        "schema": SCHEMA,
        "inventory_builder_sha256": sha256_file(Path(__file__).resolve()),
        "source_population_inventory_digest": args.source_population_digest,
        "source_archive_sha256": args.source_archive_sha256,
        "vima_bench_commit": args.runtime_commit,
        "census_script_sha256": args.census_script_sha256,
        "census_service_unit_sha256": CENSUS_SERVICE_UNIT_SHA256,
        "census_pipeline_sha256": CENSUS_PIPELINE_SHA256,
        "census_config_sha256": CENSUS_CONFIG_SHA256,
        "census_execution_snapshot_sha256": CENSUS_EXECUTION_SNAPSHOT_SHA256,
        "population_inventory_file_sha256": POPULATION_INVENTORY_FILE_SHA256,
        "eligibility_rule": (
            "source success; exact prompt text, prompt assets, and normalized scene metadata; "
            "successful fresh isolated replay; monotonic supported semantic-stage structure"
        ),
        "source_candidate_units": SOURCE_CANDIDATES,
        "eligible_units": len(eligible),
        "excluded_units": SOURCE_CANDIDATES - len(eligible),
        "records": eligible,
        "inventory_digest": "",
    }
    digest_input = dict(inventory)
    digest_input.pop("inventory_digest")
    inventory["inventory_digest"] = hashlib.sha256(canonical_bytes(digest_input)).hexdigest()
    inventory_payload = gzip.compress(canonical_bytes(inventory), mtime=0)
    report = {
        "schema": REPORT_SCHEMA,
        "status": "complete",
        "inventory_builder_sha256": inventory["inventory_builder_sha256"],
        "census_root": args.census_root,
        "source_population_inventory_digest": args.source_population_digest,
        "source_archive_sha256": args.source_archive_sha256,
        "vima_bench_commit": args.runtime_commit,
        "census_script_sha256": args.census_script_sha256,
        "census_service_unit_sha256": CENSUS_SERVICE_UNIT_SHA256,
        "census_pipeline_sha256": CENSUS_PIPELINE_SHA256,
        "census_config_sha256": CENSUS_CONFIG_SHA256,
        "census_execution_snapshot_sha256": CENSUS_EXECUTION_SNAPSHOT_SHA256,
        "census_service_state": service_state,
        "population_inventory_file_sha256": POPULATION_INVENTORY_FILE_SHA256,
        "census_result_rows_sha256": census_digest.hexdigest(),
        "source_candidate_units": SOURCE_CANDIDATES,
        "eligible_units": len(eligible),
        "excluded_units": SOURCE_CANDIDATES - len(eligible),
        "exclusion_reason_counts": dict(sorted(exclusions.items())),
        "source_action_count_distribution": {
            family: dict(sorted(counts.items(), key=lambda item: int(item[0])))
            for family, counts in sorted(source_steps.items())
        },
        "eligible_action_count_distribution": {
            family: dict(sorted(counts.items(), key=lambda item: int(item[0])))
            for family, counts in sorted(eligible_steps.items())
        },
        "eligible_rearrange_restore_boundary_distribution": dict(
            sorted(boundaries.items())
        ),
        "eligible_inventory_bytes": len(inventory_payload),
        "eligible_inventory_sha256": hashlib.sha256(inventory_payload).hexdigest(),
        "eligible_inventory_digest": inventory["inventory_digest"],
    }
    report["report_sha256"] = hashlib.sha256(canonical_bytes(report)).hexdigest()
    atomic_create(args.inventory_output, inventory_payload)
    atomic_create(
        args.report_output,
        json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n",
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

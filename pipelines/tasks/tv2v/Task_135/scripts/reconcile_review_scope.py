#!/usr/bin/env python3
"""Reconcile current machine-pass sequences against a prior media disposition report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

MACHINE_SCHEMA = "task-135-machine-quality-upper-bound/2"
SEQUENCE_SCHEMA = "task-135-sequence-dispositions/2"
OUTPUT_SCHEMA = "task-135-review-scope-reconciliation/1"
NOT_EVALUATED = "not_evaluated_machine_excluded"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--machine-report", required=True, type=Path)
    parser.add_argument("--prior-dispositions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _load(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: top level must be an object")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_write(path: Path, payload: dict[str, object]) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != encoded:
            raise FileExistsError(f"refusing to overwrite different report: {path}")
        return
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        temporary.unlink()
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _sequence_key(candidate_key: str) -> str:
    before, separator, _ = candidate_key.rpartition("/start-")
    if not separator:
        raise ValueError(f"invalid candidate key: {candidate_key}")
    return before


def main() -> int:
    args = parse_args()
    machine = _load(args.machine_report)
    prior = _load(args.prior_dispositions)
    if machine.get("schema_version") != MACHINE_SCHEMA:
        raise ValueError("unsupported machine report")
    if prior.get("schema_version") != SEQUENCE_SCHEMA:
        raise ValueError("unsupported prior sequence dispositions")
    machine_rows = machine.get("candidates")
    prior_rows = prior.get("sequences")
    if not isinstance(machine_rows, list) or not isinstance(prior_rows, list):
        raise ValueError("input report rows are missing")

    prior_by_key: dict[str, dict[str, object]] = {}
    for row in prior_rows:
        if not isinstance(row, dict) or not isinstance(row.get("stable_key"), str):
            raise ValueError("invalid prior disposition")
        stable_key = str(row["stable_key"])
        if stable_key in prior_by_key:
            raise ValueError("duplicate prior disposition")
        prior_by_key[stable_key] = row
    passed_by_sequence: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in machine_rows:
        if not isinstance(row, dict) or not isinstance(row.get("stable_key"), str):
            raise ValueError("invalid machine candidate")
        if row.get("machine_status") == "pass":
            passed_by_sequence[_sequence_key(str(row["stable_key"]))].append(row)
    if not set(passed_by_sequence) <= set(prior_by_key):
        raise ValueError("prior dispositions lack current machine-pass sequences")

    output_rows: list[dict[str, object]] = []
    action_counts: Counter[str] = Counter()
    action_candidate_counts: Counter[str] = Counter()
    for stable_key, candidates in sorted(passed_by_sequence.items()):
        previous = prior_by_key[stable_key]
        privacy = previous.get("privacy")
        lens = previous.get("lens_contamination")
        if privacy == NOT_EVALUATED or lens == NOT_EVALUATED:
            action = "media_review_required"
        elif privacy == "exclude" or lens in {"confirmed", "indeterminate"}:
            action = "prior_exclusion_reconciliation_required"
        else:
            action = "prior_clear_reconciliation_required"
        action_counts.update([action])
        action_candidate_counts[action] += len(candidates)
        output_rows.append(
            {
                "stable_key": stable_key,
                "dataset": stable_key.split("/", 1)[0],
                "current_machine_pass_candidate_count": len(candidates),
                "current_machine_pass_candidate_keys": sorted(
                    str(row["stable_key"]) for row in candidates
                ),
                "prior_privacy": privacy,
                "prior_lens_contamination": lens,
                "action": action,
            }
        )
    pass_candidate_count = sum(len(rows) for rows in passed_by_sequence.values())
    if machine.get("machine_pass_upper_bound") != pass_candidate_count:
        raise ValueError("machine pass count does not reconcile")
    output = {
        "schema_version": OUTPUT_SCHEMA,
        "final_sequence_dispositions": False,
        "meaning": (
            "Scope reconciliation only. Prior clear/excluded media findings must be "
            "re-bound to current artifacts; not-evaluated sequences require media review."
        ),
        "implementation": {
            "file": f"scripts/{Path(__file__).name}",
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "inputs": {
            "machine_report": {
                "file": args.machine_report.name,
                "sha256": _sha256(args.machine_report),
            },
            "prior_dispositions": {
                "file": args.prior_dispositions.name,
                "sha256": _sha256(args.prior_dispositions),
            },
        },
        "current_machine_pass_candidate_count": pass_candidate_count,
        "current_machine_pass_sequence_count": len(passed_by_sequence),
        "action_sequence_counts": {
            action: action_counts[action] for action in sorted(action_counts)
        },
        "action_candidate_counts": {
            action: action_candidate_counts[action]
            for action in sorted(action_candidate_counts)
        },
        "sequences": output_rows,
    }
    _safe_write(args.output, output)
    print(
        json.dumps(
            {
                "schema_version": OUTPUT_SCHEMA,
                "current_machine_pass_candidate_count": pass_candidate_count,
                "current_machine_pass_sequence_count": len(passed_by_sequence),
                "action_sequence_counts": output["action_sequence_counts"],
                "action_candidate_counts": output["action_candidate_counts"],
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

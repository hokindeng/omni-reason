#!/usr/bin/env python3
"""Plan the Owner-authorized create-only Task320 v3.2 reselection."""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import heapq
import json
from pathlib import Path, PurePosixPath
import sys
from typing import Any, Iterable, Iterator

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.reference_contract import (  # noqa: E402
    resolve_embodiment,
    validate_reference_bundle,
)


class ReselectionError(RuntimeError):
    """The requested v3.2 population cannot be derived exactly."""


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_path(path),
    }


def journal_rows(paths: Iterable[Path]) -> Iterator[dict[str, Any]]:
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ReselectionError(f"invalid JSON {path}:{line_number}") from error


def target_directory(source_path: str) -> str:
    pure = PurePosixPath(source_path)
    try:
        marker = pure.parts.index("sequence_shards")
        return pure.parts[marker + 1]
    except (ValueError, IndexError) as error:
        raise ReselectionError(f"source path lacks a target directory: {source_path}") from error


@lru_cache(maxsize=None)
def cached_embodiment_id(scope: str, target_name: str, target_dir: str) -> str:
    source_path = f"sequence_shards/{target_dir}/sample.tar"
    return str(
        resolve_embodiment(scope, target_name, source_path=source_path)["id"]
    )


def embodiment_id(sample: dict[str, Any]) -> str:
    scope = str(sample.get("replacement_scope") or "")
    target_name = str(sample.get("target_name") or "")
    source_path = str(sample.get("source_path") or "")
    return cached_embodiment_id(scope, target_name, target_directory(source_path))


def stable_rank(sample_id: str, salt: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{salt}|{sample_id}".encode("utf-8")).digest(), "big"
    )


def validate_materialized_sample(sample: dict[str, Any]) -> None:
    uploads = sample.get("uploads")
    if not isinstance(uploads, list) or len(uploads) != 4:
        raise ReselectionError("materialized sample must declare four uploads")
    keys = {str(item.get("key") or "") for item in uploads}
    if len(keys) != 4 or any(not key for key in keys):
        raise ReselectionError("materialized upload keys are missing or duplicated")
    for upload in uploads:
        if not upload.get("version_id"):
            raise ReselectionError("materialized upload lacks VersionId")
        if str(upload.get("status")) not in {
            "uploaded-verified",
            "already-present-verified",
        }:
            raise ReselectionError("materialized upload status is not terminal verified")
        if int(upload.get("bytes", -1)) < 0:
            raise ReselectionError("materialized upload byte count is invalid")
        digest = str(upload.get("sha256") or "")
        if len(digest) != 64 or any(value not in "0123456789abcdef" for value in digest):
            raise ReselectionError("materialized upload SHA-256 is invalid")


def reference_ids(root: Path) -> set[str]:
    ids: set[str] = set()
    for manifest_path in sorted(root.glob("*/*/embodiment.json")):
        candidate = manifest_path.parent.relative_to(root).as_posix()
        validate_reference_bundle(manifest_path.parent, candidate)
        ids.add(candidate)
    if len(ids) != 19:
        raise ReselectionError(f"expected 19 audited Reference bundles, found {len(ids)}")
    return ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v31-final", type=Path, required=True)
    parser.add_argument("--journal", type=Path, action="append", required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--owner-authorization", type=Path, required=True)
    parser.add_argument("--materialized-extra-inventory", type=Path)
    parser.add_argument("--salt", required=True)
    parser.add_argument("--minimum-short-seconds", type=float, default=0.75)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite v3.2 plan: {output}")
    if not 0.0 <= args.minimum_short_seconds < 1.0:
        raise ReselectionError("minimum short duration must be in [0, 1)")

    authorization = json.loads(args.owner_authorization.read_text(encoding="utf-8"))
    if authorization.get("schema_version") != "task320-gate-b-owner-authorizations/1":
        raise ReselectionError("Owner authorization schema differs")
    authorized = authorization["v3_2_reselection"]
    if authorized.get("authorization") != "ALLOW" or authorized.get("write_mode") != "create-only":
        raise ReselectionError("v3.2 create-only reselection is not authorized")
    expected_remove = {
        str(key): int(value)
        for key, value in authorized["remove_exactly"]["embodiments"].items()
    }
    target_count = int(authorized["target_population"].rsplit("-", 1)[-1])
    refs = reference_ids(args.reference_root.resolve())

    v31 = json.loads(args.v31_final.read_text(encoding="utf-8"))
    if v31.get("schema_version") != "task320-v31-bounded-final-raw-population-1.0":
        raise ReselectionError("v3.1 final population schema differs")
    if int(v31.get("selected_sample_count", -1)) != target_count:
        raise ReselectionError("v3.1 population count differs from authorization")
    selected = v31.get("samples")
    if not isinstance(selected, list) or len(selected) != target_count:
        raise ReselectionError("v3.1 selected samples are incomplete")
    selected_ids = {str(sample["sample_id"]) for sample in selected}
    if len(selected_ids) != target_count:
        raise ReselectionError("v3.1 selected sample IDs are duplicated")

    verified_extras: list[dict[str, Any]] | None = None
    if args.materialized_extra_inventory is not None:
        extra_inventory = json.loads(
            args.materialized_extra_inventory.read_text(encoding="utf-8")
        )
        if extra_inventory.get("schema_version") != "task320-v31-core-extra-inventory/1":
            raise ReselectionError("materialized extra inventory schema differs")
        if extra_inventory.get("status") != "VERIFIED_CURRENT_SINGLE_VERSION_EXTRAS":
            raise ReselectionError("materialized extra inventory is not verified")
        if extra_inventory.get("v31_final_sha256") != sha256_path(args.v31_final):
            raise ReselectionError("materialized extras bind a different v3.1 final")
        verified_extras = extra_inventory.get("extra_samples")
        if not isinstance(verified_extras, list) or len(verified_extras) != 185:
            raise ReselectionError("materialized extra sample set differs")

    removed: list[dict[str, Any]] = []
    retained: list[dict[str, Any]] = []
    removed_by_scope: dict[str, int] = {}
    removed_by_embodiment: dict[str, int] = {}
    for sample in selected:
        validate_materialized_sample(sample)
        candidate_id = embodiment_id(sample)
        if candidate_id in expected_remove:
            removed.append({**sample, "embodiment_id": candidate_id})
            scope = str(sample["replacement_scope"])
            removed_by_scope[scope] = removed_by_scope.get(scope, 0) + 1
            removed_by_embodiment[candidate_id] = removed_by_embodiment.get(candidate_id, 0) + 1
        else:
            if candidate_id not in refs:
                raise ReselectionError(f"retained sample lacks Reference: {candidate_id}")
            retained.append({**sample, "embodiment_id": candidate_id})
    if removed_by_embodiment != expected_remove:
        raise ReselectionError(
            f"removed embodiment counts differ: {removed_by_embodiment} != {expected_remove}"
        )

    terminal_indices: set[int] = set()
    terminal_source_paths: set[str] = set()
    unresolved_errors: set[int] = set()
    extra_materialized_by_scope: dict[str, list[dict[str, Any]]] = {
        scope: [] for scope in removed_by_scope
    }
    if verified_extras is not None:
        seen_extra_ids: set[str] = set()
        for sample in verified_extras:
            sample_id = str(sample.get("sample_id") or "")
            if not sample_id or sample_id in seen_extra_ids or sample_id in selected_ids:
                raise ReselectionError(
                    f"materialized extra ID is empty, duplicated, or selected: {sample_id}"
                )
            seen_extra_ids.add(sample_id)
            validate_materialized_sample(sample)
            candidate_id = embodiment_id(sample)
            if candidate_id != sample.get("embodiment_id"):
                raise ReselectionError(f"materialized extra embodiment differs: {sample_id}")
            scope = str(sample["replacement_scope"])
            if candidate_id in refs and scope in extra_materialized_by_scope:
                extra_materialized_by_scope[scope].append(sample)
    short_heaps: dict[str, list[tuple[int, str, dict[str, Any]]]] = {
        scope: [] for scope in removed_by_scope
    }
    short_ids: set[str] = set()
    status_counts: dict[str, int] = {}
    for row in journal_rows(args.journal):
        status = str(row.get("status") or "")
        status_counts[status] = status_counts.get(status, 0) + 1
        sequence_index = int(row["sequence_index"])
        if status == "error":
            if sequence_index not in terminal_indices:
                unresolved_errors.add(sequence_index)
            continue
        if status == "failed":
            raise ReselectionError(f"journal contains a failed source: {sequence_index}")
        if status not in {"complete", "pool-only", "rejected"}:
            raise ReselectionError(f"non-terminal journal status: {status}")
        if sequence_index in terminal_indices:
            raise ReselectionError(f"duplicate journal source index: {sequence_index}")
        source_path = str(row.get("source_path") or "")
        if not source_path or source_path in terminal_source_paths:
            raise ReselectionError(f"missing or duplicated terminal source path: {source_path}")
        terminal_indices.add(sequence_index)
        terminal_source_paths.add(source_path)
        unresolved_errors.discard(sequence_index)
        if status != "complete":
            continue
        for sample in row.get("long_segments", []):
            sample_id = str(sample.get("sample_id") or "")
            if sample_id in selected_ids:
                continue
            validate_materialized_sample(sample)
            candidate_id = embodiment_id(sample)
            scope = str(sample["replacement_scope"])
            if (
                verified_extras is None
                and candidate_id in refs
                and scope in extra_materialized_by_scope
            ):
                extra_materialized_by_scope[scope].append(
                    {**sample, "embodiment_id": candidate_id}
                )
        for sample in row.get("short_candidates", []):
            sample_id = str(sample.get("sample_id") or "")
            if not sample_id or sample_id in selected_ids:
                continue
            if sample_id in short_ids:
                raise ReselectionError(f"duplicate short candidate ID: {sample_id}")
            short_ids.add(sample_id)
            duration = float(sample.get("duration_seconds", 0.0))
            if not args.minimum_short_seconds <= duration < 1.0:
                continue
            candidate_id = embodiment_id(sample)
            scope = str(sample["replacement_scope"])
            if candidate_id not in refs or scope not in short_heaps:
                continue
            enriched = {**sample, "embodiment_id": candidate_id}
            rank = stable_rank(sample_id, f"{args.salt}|{scope}|short")
            entry = (-rank, sample_id, enriched)
            limit = removed_by_scope[scope]
            heap = short_heaps[scope]
            if len(heap) < limit:
                heapq.heappush(heap, entry)
            elif rank < -heap[0][0]:
                heapq.heapreplace(heap, entry)

    if len(terminal_indices) != 104683 or len(terminal_source_paths) != 104683:
        raise ReselectionError(
            f"bounded journal coverage differs: {len(terminal_indices)} != 104683"
        )
    if unresolved_errors:
        raise ReselectionError(
            f"bounded journals contain unresolved errors: {sorted(unresolved_errors)[:10]}"
        )

    replacement_materialized: list[dict[str, Any]] = []
    replacement_pending: list[dict[str, Any]] = []
    for scope, required in sorted(removed_by_scope.items()):
        materialized = sorted(
            extra_materialized_by_scope[scope],
            key=lambda item: (
                bool(item.get("shorter_than_one_second")),
                stable_rank(
                    str(item["sample_id"]),
                    f"{args.salt}|{scope}|materialized",
                ),
                str(item["sample_id"]),
            ),
        )[:required]
        replacement_materialized.extend(materialized)
        remaining = required - len(materialized)
        ranked_shorts = sorted(
            (entry[2] for entry in short_heaps[scope]),
            key=lambda item: (
                stable_rank(str(item["sample_id"]), f"{args.salt}|{scope}|short"),
                str(item["sample_id"]),
            ),
        )[:remaining]
        if len(ranked_shorts) != remaining:
            raise ReselectionError(
                f"insufficient Reference-complete replacements for {scope}: "
                f"{len(materialized)} materialized + {len(ranked_shorts)} short < {required}"
            )
        replacement_pending.extend(ranked_shorts)

    replacement_ids = {
        str(item["sample_id"])
        for item in replacement_materialized + replacement_pending
    }
    if len(replacement_ids) != len(removed) or replacement_ids & selected_ids:
        raise ReselectionError("replacement IDs are duplicated or already selected")
    expected_final_short_count = sum(
        bool(item.get("shorter_than_one_second")) for item in retained
    ) + sum(
        bool(item.get("shorter_than_one_second"))
        for item in replacement_materialized
    ) + len(replacement_pending)
    if len(retained) + len(replacement_ids) != target_count:
        raise ReselectionError("planned v3.2 population count differs")

    plan = {
        "schema_version": "task320-v32-reference-complete-reselection-plan/1",
        "task": "Task_320",
        "source_revision": v31["source_revision"],
        "quality_contract": v31["quality_contract"],
        "selection_salt": args.salt,
        "selection_policy": (
            "remove exact unavailable RH5DG2 identities; per scope prefer verified "
            "materialized Reference-complete extras with long clips first, then smallest "
            "salted SHA-256 Reference-complete short candidates at or above the duration floor"
        ),
        "minimum_pending_short_seconds": args.minimum_short_seconds,
        "owner_authorization": file_identity(args.owner_authorization),
        "v31_final_population": file_identity(args.v31_final),
        "materialized_extra_inventory": (
            file_identity(args.materialized_extra_inventory)
            if args.materialized_extra_inventory is not None
            else None
        ),
        "bounded_journals": [file_identity(path) for path in args.journal],
        "reference_build_summary": file_identity(
            args.reference_root / "build-summary.json"
        ),
        "journal_status_counts": status_counts,
        "reference_complete_embodiment_ids": sorted(refs),
        "original_sample_count": len(selected),
        "removed_sample_count": len(removed),
        "removed_by_embodiment": removed_by_embodiment,
        "removed_by_scope": removed_by_scope,
        "retained_sample_count": len(retained),
        "replacement_materialized_count": len(replacement_materialized),
        "replacement_pending_short_count": len(replacement_pending),
        "planned_sample_count": target_count,
        "expected_final_short_count": expected_final_short_count,
        "expected_final_short_fraction": round(expected_final_short_count / target_count, 12),
        "retained_samples": sorted(retained, key=lambda item: str(item["sample_id"])),
        "removed_samples": sorted(removed, key=lambda item: str(item["sample_id"])),
        "replacement_materialized_samples": sorted(
            replacement_materialized, key=lambda item: str(item["sample_id"])
        ),
        "selected_short_candidates": sorted(
            replacement_pending, key=lambda item: str(item["sample_id"])
        ),
        "selected_short_count": len(replacement_pending),
        "status": "READY_FOR_INCREMENTAL_MATERIALIZATION_PREFLIGHT",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: plan[key]
                for key in (
                    "schema_version",
                    "removed_by_embodiment",
                    "removed_by_scope",
                    "retained_sample_count",
                    "replacement_materialized_count",
                    "replacement_pending_short_count",
                    "planned_sample_count",
                    "expected_final_short_count",
                    "expected_final_short_fraction",
                    "status",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

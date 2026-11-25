#!/usr/bin/env python3
"""Generate deterministic Task 374 four-file V2V samples."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = next(parent for parent in (ROOT, *ROOT.parents) if (parent / ".git").exists())
sys.path.insert(0, str(ROOT))

from core.base import assert_clean_worktree  # noqa: E402
from src.pipeline.catalog import (  # noqa: E402
    Candidate,
    catalogs,
    load_census,
    select_candidates,
)
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.render import render_candidate  # noqa: E402
from src.pipeline.sample_io import (  # noqa: E402
    CANONICAL_FILES,
    atomic_publish_local,
    build_metadata,
    sha256_file,
    temporary_sample_directory,
    validate_sample,
    write_control_files,
)
from src.pipeline.sources import InvalidSourceError, SourceArchiveCache  # noqa: E402


def current_commit(*, formal: bool) -> str:
    if formal:
        assert_clean_worktree(REPOSITORY_ROOT)
    commit = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()
    if len(commit) != 40:
        raise ValueError("generation commit must be a full Git SHA")
    return commit


def parse_indices(value: str | None) -> list[int] | None:
    if value is None:
        return None
    if not value.strip():
        raise ValueError("--candidate-indices cannot be empty")
    return [int(item) for item in value.split(",")]


def file_digests(directory: Path) -> dict[str, str]:
    return {name: sha256_file(directory / name) for name in sorted(CANONICAL_FILES)}


def render_and_validate(
    candidate: Candidate,
    *,
    sources: SourceArchiveCache,
    output_root: Path,
    commit: str,
    determinism_check: bool,
) -> tuple[dict, dict[str, str]]:
    with temporary_sample_directory(output_root, candidate.sample_id) as temporary_name:
        temporary = Path(temporary_name)
        stats = render_candidate(candidate, sources.bundle(candidate), temporary)
        metadata = build_metadata(candidate, stats, commit=commit)
        write_control_files(temporary, metadata)
        qc = validate_sample(
            temporary, expected_candidate=candidate, expected_commit=commit
        )
        first_digests = file_digests(temporary)
        if determinism_check:
            with temporary_sample_directory(output_root, candidate.sample_id + "-rerender") as repeat_name:
                repeat = Path(repeat_name)
                repeat_stats = render_candidate(candidate, sources.bundle(candidate), repeat)
                repeat_metadata = build_metadata(candidate, repeat_stats, commit=commit)
                write_control_files(repeat, repeat_metadata)
                validate_sample(repeat, expected_candidate=candidate, expected_commit=commit)
                if file_digests(repeat) != first_digests:
                    raise InvalidSourceError("clean rerender is not byte-identical")
        atomic_publish_local(temporary, output_root / candidate.sample_id)
    return qc, first_digests


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--census",
        type=Path,
        default=Path(os.environ.get("TASK374_CENSUS", ROOT / "config" / "frozen-census.json")),
    )
    parser.add_argument(
        "--raw-root",
        default=os.environ.get("TASK374_RAW_ROOT", DEFAULT_CONFIG.raw_s3_prefix),
    )
    parser.add_argument("--raw-manifest", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "output")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--candidate-indices")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--determinism-check", action="store_true")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()

    commit = current_commit(formal=args.formal)
    census = load_census(args.census)
    primary, reserves = catalogs(census)
    selected = select_candidates(
        primary,
        num_samples=args.num_samples,
        candidate_indices=parse_indices(args.candidate_indices),
    )
    inventory = {row["identity"]: row for row in census["archive_inventory"]}
    reserve_cursor = {split: 0 for split in reserves}
    generated: list[str] = []
    skipped: list[str] = []
    replacements: list[dict[str, object]] = []
    invalid_attempts: list[dict[str, object]] = []
    sample_qc: list[dict[str, object]] = []
    deterministic = args.formal or args.determinism_check

    with SourceArchiveCache(
        args.raw_root, raw_manifest=args.raw_manifest, formal=args.formal
    ) as sources:
        for primary_candidate in selected:
            destination = args.output_root / primary_candidate.sample_id
            if destination.exists():
                metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
                optional = metadata.get("optional", {})
                effective = primary_candidate
                if optional.get("replacement_used"):
                    rank = int(optional["replacement_rank"])
                    row = reserves[primary_candidate.split][rank]
                    effective = primary_candidate.with_replacement(row, inventory[row["identity"]], rank)
                    reserve_cursor[primary_candidate.split] = max(
                        reserve_cursor[primary_candidate.split], rank + 1
                    )
                validate_sample(
                    destination,
                    expected_candidate=effective,
                    expected_commit=commit,
                )
                skipped.append(primary_candidate.sample_id)
                print(json.dumps({"sample_id": primary_candidate.sample_id, "status": "SKIPPED"}))
                continue

            candidate = primary_candidate
            attempts = 0
            while True:
                attempts += 1
                if attempts > DEFAULT_CONFIG.max_attempts:
                    raise RuntimeError("Task 374 MAX_ATTEMPTS exhausted")
                try:
                    qc, digests = render_and_validate(
                        candidate,
                        sources=sources,
                        output_root=args.output_root,
                        commit=commit,
                        determinism_check=deterministic,
                    )
                    generated.append(primary_candidate.sample_id)
                    sample_qc.append(
                        {
                            "sample_id": primary_candidate.sample_id,
                            "source_identity": candidate.source_identity,
                            "replacement_rank": candidate.replacement_rank,
                            "file_sha256": digests,
                            "max_palette_channel_error": qc["palette"]["max_channel_error"],
                            "status": "PASS",
                        }
                    )
                    if candidate.replacement_used:
                        replacements.append(
                            {
                                "sample_id": primary_candidate.sample_id,
                                "primary_source_identity": primary_candidate.primary_identity,
                                "replacement_source_identity": candidate.source_identity,
                                "replacement_rank": candidate.replacement_rank,
                            }
                        )
                    print(json.dumps({"sample_id": primary_candidate.sample_id, "status": "GENERATED"}))
                    break
                except InvalidSourceError as error:
                    invalid_attempts.append(
                        {
                            "sample_id": primary_candidate.sample_id,
                            "source_identity": candidate.source_identity,
                            "replacement_rank": candidate.replacement_rank,
                            "reason": str(error),
                        }
                    )
                    split = primary_candidate.split
                    rank = reserve_cursor[split]
                    if rank >= len(reserves[split]):
                        raise RuntimeError(f"{split} frozen reserve exhausted; FAIL_CLOSED") from error
                    reserve_cursor[split] += 1
                    row = reserves[split][rank]
                    candidate = primary_candidate.with_replacement(
                        row, inventory[row["identity"]], rank
                    )

    audit = {
        "schema": "task374-generation-audit/1",
        "task": {"id": DEFAULT_CONFIG.task_id, "name": DEFAULT_CONFIG.task_name},
        "pipeline_commit": commit,
        "census_sha256": census["_file_sha256"],
        "formal": args.formal,
        "determinism_check": deterministic,
        "selected_candidate_indices": [row.candidate_index for row in selected],
        "selected_count": len(selected),
        "generated_count": len(generated),
        "skipped_count": len(skipped),
        "replacement_count": len(replacements),
        "invalid_attempt_count": len(invalid_attempts),
        "generated_sample_ids": generated,
        "skipped_sample_ids": skipped,
        "replacements": replacements,
        "invalid_attempts": invalid_attempts,
        "sample_qc": sample_qc,
        "status": "PASS",
    }
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

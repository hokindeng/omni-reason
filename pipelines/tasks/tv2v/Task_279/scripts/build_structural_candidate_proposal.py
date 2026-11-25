#!/usr/bin/env python3
"""Build Task 279's non-generating structural candidate proposal."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.structural_candidates import (  # noqa: E402
    build_structural_candidate_proposal,
    proposal_payload,
)


def _absolute_without_resolving(path: Path) -> Path:
    return Path(os.path.abspath(path))


def _require_regular_input(path: Path, *, label: str) -> Path:
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    absolute = _absolute_without_resolving(path)
    if (
        not absolute.is_file()
        or absolute.is_symlink()
        or absolute.stat().st_size <= 0
    ):
        raise ValueError(f"{label} must be a non-empty regular non-symlink file")
    return absolute


def write_new(path: Path, value: object) -> None:
    """Create one proposal without overwrite; identical output is idempotent."""

    output = _absolute_without_resolving(path)
    payload = proposal_payload(value)
    if output.is_symlink():
        raise FileExistsError(f"refusing output symlink: {output}")
    if output.exists():
        if output.is_file() and output.read_bytes() == payload:
            return
        raise FileExistsError(f"refusing to overwrite different output: {output}")
    if not output.parent.is_dir() or output.parent.is_symlink():
        raise FileExistsError(
            f"output parent must be a real directory: {output.parent}"
        )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    created = False
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"output appeared during staging: {output}")
        os.link(temporary, output)
        created = True
        parent_descriptor = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
    except BaseException:
        if created:
            try:
                if output.stat().st_ino == temporary.stat().st_ino:
                    output.unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--upstream-pointer-census", type=Path, required=True)
    parser.add_argument("--formal-episode-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    annotation = _require_regular_input(args.annotation, label="official sidecar")
    census = _require_regular_input(
        args.upstream_pointer_census,
        label="upstream pointer census",
    )
    evidence = _require_regular_input(
        args.formal_episode_evidence,
        label="formal episode evidence",
    )
    value = build_structural_candidate_proposal(
        annotation_path=annotation,
        upstream_pointer_census_path=census,
        formal_episode_evidence_path=evidence,
    )
    write_new(args.output, value)
    print(
        json.dumps(
            {
                "structural_candidate_count": value[
                    "structural_candidate_count"
                ],
                "structural_exclusion_count": value[
                    "structural_exclusion_count"
                ],
                "eligible_candidate_count": 0,
                "expected_full_units": None,
                "formal_ready": False,
                "generation_compatible": False,
                "structural_candidate_proposal_sha256": value[
                    "structural_candidate_proposal_sha256"
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        json.JSONDecodeError,
        OSError,
        TypeError,
        UnicodeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

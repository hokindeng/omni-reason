#!/usr/bin/env python3
"""Build fail-closed Task 279 episode evidence and an unapplied source plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.models import (  # noqa: E402
    FORMAL_PRIVACY_STATUSES,
    FormalEpisodeRecord,
)
from src.pipeline.selection import (  # noqa: E402
    FORMAL_EPISODE_COUNT,
    build_formal_episode_evidence,
    build_formal_source_plan,
)
from src.pipeline.upstream_census import (  # noqa: E402
    EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256,
    load_upstream_pointer_census,
)


def _payload(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def _existing_state(path: Path, payload: bytes) -> str:
    if path.is_symlink():
        raise FileExistsError(f"refusing output symlink: {path}")
    if not path.exists():
        return "missing"
    if not path.is_file() or path.read_bytes() != payload:
        raise FileExistsError(f"refusing to overwrite different output: {path}")
    return "matching"


def _absolute_without_resolving(path: Path) -> Path:
    return Path(os.path.abspath(path))


def _require_plain_parent(path: Path) -> None:
    if path.parent.is_symlink() or not path.parent.is_dir():
        raise FileExistsError(f"output parent must be a real directory: {path.parent}")


def write_new_pair(outputs: tuple[tuple[Path, object], tuple[Path, object]]) -> None:
    """Create a pair without overwrite and roll back only this call's links."""
    paths = [item[0] for item in outputs]
    if paths[0] == paths[1]:
        raise ValueError("episode evidence and source plan outputs must differ")
    payloads = [_payload(item[1]) for item in outputs]
    states = [
        _existing_state(path, payload)
        for path, payload in zip(paths, payloads)
    ]
    if states == ["matching", "matching"]:
        return
    for path in paths:
        _require_plain_parent(path)

    temporaries: list[Path | None] = [None, None]
    created: list[tuple[Path, Path]] = []
    try:
        for index, (path, payload, state) in enumerate(
            zip(paths, payloads, states)
        ):
            if state == "matching":
                continue
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
            )
            temporary = Path(temporary_name)
            temporaries[index] = temporary
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())

        # Recheck both destinations after staging to close the collision window.
        for path, payload, state in zip(paths, payloads, states):
            if state == "missing" and path.exists():
                _existing_state(path, payload)
                raise FileExistsError(f"output appeared during pair staging: {path}")

        for path, state, temporary in zip(paths, states, temporaries):
            if state == "matching":
                continue
            if temporary is None:
                raise RuntimeError("output temporary was not staged")
            os.link(temporary, path)
            created.append((path, temporary))
        for parent in {path.parent for path, _ in created}:
            descriptor = os.open(parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    except BaseException:
        for path, temporary in reversed(created):
            try:
                if path.exists() and path.stat().st_ino == temporary.stat().st_ino:
                    path.unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        for temporary in temporaries:
            if temporary is not None:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass


def load_privacy_statuses(path: Path | None, episode_ids: list[str]) -> dict[str, str]:
    if path is None:
        return {episode_id: "pending" for episode_id in episode_ids}
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise ValueError("privacy status input must be a non-empty regular file")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) != set(episode_ids):
        raise ValueError("privacy status input must exactly cover all 197 episodes")
    if any(status not in FORMAL_PRIVACY_STATUSES for status in value.values()):
        raise ValueError(
            "formal episode evidence v1 accepts only pending privacy status"
        )
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--upstream-pointer-census", type=Path, required=True)
    parser.add_argument(
        "--expected-upstream-pointer-census-sha256", required=True
    )
    parser.add_argument(
        "--privacy-statuses",
        type=Path,
        help="Optional JSON object keyed by all 197 episode IDs; default is pending",
    )
    parser.add_argument("--episode-evidence-output", type=Path, required=True)
    parser.add_argument("--source-plan-output", type=Path, required=True)
    args = parser.parse_args()

    if args.annotation.is_symlink():
        raise ValueError("official sidecar must not be a symlink")
    annotation = _absolute_without_resolving(args.annotation)
    if (
        not annotation.is_file()
        or annotation.is_symlink()
        or annotation.stat().st_size != DEFAULT_CONFIG.expected_annotation_size_bytes
    ):
        raise ValueError("official sidecar size or file type differs from its lock")
    annotation_bytes = annotation.read_bytes()
    if (
        hashlib.sha256(annotation_bytes).hexdigest()
        != DEFAULT_CONFIG.expected_annotation_sha256
    ):
        raise ValueError("official sidecar SHA-256 differs from its lock")
    payload = json.loads(annotation_bytes)
    if not isinstance(payload, list) or len(payload) != FORMAL_EPISODE_COUNT:
        raise ValueError("official sidecar must contain exactly 197 episode records")
    episode_ids = [record.get("id") for record in payload if isinstance(record, dict)]
    if len(episode_ids) != FORMAL_EPISODE_COUNT or any(
        not isinstance(item, str) for item in episode_ids
    ):
        raise ValueError("official sidecar episode IDs are incomplete")
    if args.upstream_pointer_census.is_symlink():
        raise ValueError("upstream pointer census must not be a symlink")
    census_path = _absolute_without_resolving(args.upstream_pointer_census)
    if not census_path.is_file() or census_path.is_symlink():
        raise ValueError("upstream pointer census must be a regular non-symlink file")
    if (
        args.expected_upstream_pointer_census_sha256
        != EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256
    ):
        raise ValueError(
            "expected upstream pointer census SHA-256 differs from the trusted digest"
        )
    census = load_upstream_pointer_census(census_path)
    statuses = load_privacy_statuses(
        _absolute_without_resolving(args.privacy_statuses)
        if args.privacy_statuses
        else None,
        episode_ids,
    )
    evidence = build_formal_episode_evidence(
        annotation,
        upstream_pointer_census=census,
        expected_upstream_pointer_census_sha256=(
            args.expected_upstream_pointer_census_sha256
        ),
        privacy_statuses=statuses,
    )
    episodes = tuple(
        FormalEpisodeRecord.from_record(item) for item in evidence["episodes"]
    )
    plan = build_formal_source_plan(evidence, episodes)
    evidence_output = _absolute_without_resolving(args.episode_evidence_output)
    plan_output = _absolute_without_resolving(args.source_plan_output)
    write_new_pair(((evidence_output, evidence), (plan_output, plan)))
    print(
        json.dumps(
            {
                "episode_count": evidence["episode_count"],
                "privacy_counts": evidence["privacy_counts"],
                "formal_ready": False,
                "upstream_pointer_census_sha256": evidence[
                    "upstream_pointer_census_sha256"
                ],
                "formal_episode_evidence_sha256": evidence[
                    "formal_episode_evidence_sha256"
                ],
                "formal_source_plan_sha256": plan["formal_source_plan_sha256"],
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

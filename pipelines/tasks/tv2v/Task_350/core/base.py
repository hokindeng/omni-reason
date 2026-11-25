from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical = {key: metadata[key] for key in ("task", "source", "optional")}
    return hashlib.sha256(canonical_json(logical).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def repository_commit(root: Path, *, require_clean: bool) -> tuple[str, bool]:
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    dirty = bool(status)
    if require_clean and dirty:
        raise ValueError("formal Validation requires a clean producing worktree")
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("producing commit is not a full lowercase SHA")
    return commit, dirty


def validate_metadata(metadata: dict[str, Any], *, sample_id: str, commit: str) -> None:
    if list(metadata) != [
        "schema_version",
        "sample_id",
        "task",
        "source",
        "media",
        "pipeline",
        "optional",
        "identity",
    ]:
        raise ValueError("metadata top-level fields/order differ from Metadata 1.2")
    if metadata["schema_version"] != "1.2" or metadata["sample_id"] != sample_id:
        raise ValueError("metadata identity differs")
    if metadata["task"]["modality"] != "v2v":
        raise ValueError("metadata modality differs")
    if metadata["pipeline"]["commit"] != commit:
        raise ValueError("metadata producing commit differs")
    if metadata["identity"]["sample_fingerprint"] != sample_fingerprint(metadata):
        raise ValueError("metadata fingerprint differs")

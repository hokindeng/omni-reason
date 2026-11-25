"""Task-local access to the canonical RV2V Metadata 1.0 contract."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.metadata_contract.core.base import (  # noqa: E402,F401
    compute_sample_fingerprint,
    validate_metadata,
    validate_metadata_set,
    validate_sample_directory,
)

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def assert_clean_worktree(repository_root: str | Path) -> None:
    root = Path(repository_root)
    result = subprocess.run(
        [
            "git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.stdout:
        raise ValueError("formal Validation/Full Generation requires a clean worktree")


def resolve_clean_commit(repository_root: str | Path) -> str:
    assert_clean_worktree(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit

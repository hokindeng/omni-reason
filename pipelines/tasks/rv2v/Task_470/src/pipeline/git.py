"""Git identity checks for formal Task 470 generation."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


FULL_COMMIT = re.compile(r"[0-9a-f]{40}")


def resolve_clean_commit(repository_root: str | Path) -> str:
    root = Path(repository_root)
    status = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if status.stdout:
        raise ValueError("formal Validation/Full generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    if FULL_COMMIT.fullmatch(commit) is None:
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


__all__ = ["resolve_clean_commit"]

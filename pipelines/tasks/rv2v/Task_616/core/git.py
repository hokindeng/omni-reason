"""Fail-closed exact-commit resolution for formal generation."""

from __future__ import annotations

import subprocess
from pathlib import Path


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, encoding="utf-8"
    ).strip()


def resolve_clean_commit(repository_root: Path) -> str:
    status = _git(repository_root, "status", "--porcelain", "--untracked-files=all")
    if status:
        raise ValueError("formal generation requires a clean repository worktree")
    commit = _git(repository_root, "rev-parse", "HEAD")
    if len(commit) != 40 or any(ch not in "0123456789abcdef" for ch in commit):
        raise ValueError("HEAD is not a full lowercase Git commit")
    return commit

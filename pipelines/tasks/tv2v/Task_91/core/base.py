"""Minimal Metadata 1.2 writer used by the Task 91 Gate B Draft."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sample_fingerprint(task: dict[str, Any], source: dict[str, Any], optional: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json({"task": task, "source": source, "optional": optional})).hexdigest()


def resolve_clean_commit(repository: Path) -> str:
    status = subprocess.run(["git", "status", "--porcelain"], cwd=repository, capture_output=True, text=True, check=True).stdout
    if status:
        raise RuntimeError("formal generation requires a clean repository")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository, capture_output=True, text=True, check=True).stdout.strip()
    if len(commit) != 40:
        raise RuntimeError("could not resolve full producing commit")
    return commit


def write_metadata(path: Path, *, sample_id: str, task: dict[str, Any], source: dict[str, Any], media: dict[str, Any], pipeline: dict[str, Any], optional: dict[str, Any]) -> None:
    value = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": task,
        "source": source,
        "media": media,
        "pipeline": pipeline,
        "optional": optional,
        "identity": {"sample_fingerprint": sample_fingerprint(task, source, optional)},
    }
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

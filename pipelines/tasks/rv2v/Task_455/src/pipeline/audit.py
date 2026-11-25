"""Complete local RV2V payload, Metadata, media, identity, and resume audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import h5py

from .pipeline import generate_sample
from .source import Candidate, SourceLayout


def canonical_inventory(sample_root: Path) -> list[dict[str, Any]]:
    inventory = []
    for path in sorted(
        (item for item in sample_root.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(sample_root).as_posix(),
    ):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        inventory.append(
            {
                "file": path.relative_to(sample_root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
    return inventory


def audit_output_set(
    handle: h5py.File,
    layout: SourceLayout,
    candidates: list[Candidate],
    *,
    output_root: Path,
    commit: str,
) -> dict[str, Any]:
    if not output_root.is_dir():
        raise ValueError("output root is not a directory")
    expected_ids = [candidate.sample_id for candidate in candidates]
    observed = sorted(item.name for item in output_root.iterdir())
    if observed != sorted(expected_ids):
        raise ValueError("output root does not contain exactly the selected sample IDs")
    fingerprints: set[str] = set()
    source_ids: set[str] = set()
    total_bytes = 0
    inventory = []
    for candidate in candidates:
        path, resumed = generate_sample(
            handle,
            layout,
            candidate,
            output_root=output_root,
            commit=commit,
        )
        if not resumed:
            raise AssertionError("audit unexpectedly created a sample")
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints or source_id in source_ids:
            raise ValueError("duplicate logical fingerprint or source episode")
        fingerprints.add(fingerprint)
        source_ids.add(source_id)
        files = canonical_inventory(path)
        total_bytes += sum(item["bytes"] for item in files)
        inventory.append({"sample_id": candidate.sample_id, "files": files})
    return {
        "schema_version": "task455-output-audit/1",
        "pipeline_commit": commit,
        "sample_count": len(candidates),
        "object_count": len(candidates) * 5,
        "total_bytes": total_bytes,
        "unique_fingerprints": len(fingerprints),
        "unique_source_episodes": len(source_ids),
        "resume_writes": 0,
        "inventory": inventory,
    }

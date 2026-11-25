"""Independent local audit for generated Task 366 samples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import config as defaults
from .inventory import canonical_sha256
from .pipeline import sha256_file, validate_sample


CANONICAL_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)


def audit_samples(
    output_root: str | Path,
    *,
    expected_commit: str,
    ffprobe: str,
) -> dict[str, Any]:
    root = Path(output_root)
    sample_roots = sorted(
        item
        for item in root.iterdir()
        if item.is_dir()
        and not item.is_symlink()
        and item.name.startswith(f"{defaults.TASK_ID}_{defaults.TASK_NAME}_")
    )
    if not sample_roots:
        raise ValueError("no Task 366 sample directories found")
    samples: list[dict[str, Any]] = []
    fingerprints: set[str] = set()
    source_windows: set[str] = set()
    source_objects: dict[tuple[str, str | None], dict[str, Any]] = {}
    payload_bytes = 0
    for sample_root in sample_roots:
        metadata = validate_sample(sample_root, expected_commit, ffprobe)
        fingerprint = str(metadata["identity"]["sample_fingerprint"])
        source_window = str(metadata["source"]["sample_id"])
        if fingerprint in fingerprints:
            raise ValueError(f"duplicate sample fingerprint: {fingerprint}")
        if source_window in source_windows:
            raise ValueError(f"duplicate source window: {source_window}")
        fingerprints.add(fingerprint)
        source_windows.add(source_window)
        files: dict[str, dict[str, Any]] = {}
        for name in CANONICAL_FILES:
            path = sample_root / name
            size = path.stat().st_size
            if size <= 0:
                raise ValueError(f"empty canonical payload: {path}")
            files[name] = {"bytes": size, "sha256": sha256_file(path)}
            payload_bytes += size
        if files["input_video.mp4"]["sha256"] == files["target_video.mp4"]["sha256"]:
            raise ValueError(f"Target is byte-identical to Input: {sample_root.name}")
        optional = metadata["optional"]
        for receipt in list(optional["source_annotations"].values()) + list(
            optional["source_frames"]
        ):
            identity = (str(receipt["uri"]), receipt.get("version_id"))
            retained = {
                "uri": identity[0],
                "version_id": identity[1],
                "etag": receipt.get("etag"),
                "bytes": int(receipt["bytes"]),
                "sha256": receipt.get("sha256"),
            }
            if identity in source_objects and source_objects[identity] != retained:
                raise ValueError(f"mixed source identity for {identity[0]}")
            source_objects[identity] = retained
        samples.append(
            {
                "sample_id": sample_root.name,
                "source": metadata["source"],
                "window": optional["window"],
                "correlation_group": optional["correlation_group"],
                "sample_fingerprint": fingerprint,
                "files": files,
                "status": "PASS",
            }
        )
    source_inventory = sorted(
        source_objects.values(), key=lambda item: (item["uri"], item["version_id"] or "")
    )
    report: dict[str, Any] = {
        "schema_version": "task366-gate-b-audit/1",
        "task": {"id": defaults.TASK_ID, "name": defaults.TASK_NAME},
        "expected_commit": expected_commit,
        "sample_count": len(samples),
        "payload_object_count": len(samples) * len(CANONICAL_FILES),
        "payload_bytes": payload_bytes,
        "unique_fingerprint_count": len(fingerprints),
        "unique_source_window_count": len(source_windows),
        "source_object_count": len(source_inventory),
        "source_bytes_unique": sum(item["bytes"] for item in source_inventory),
        "source_inventory": source_inventory,
        "samples": samples,
        "status": "PASS",
    }
    report["audit_sha256"] = canonical_sha256(report)
    return report

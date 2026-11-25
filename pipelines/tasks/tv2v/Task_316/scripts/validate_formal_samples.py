#!/usr/bin/env python3
"""Independently validate Task 316 formal samples and generation receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_sample  # noqa: E402
from src.pipeline.config import PROMPT_TEXT  # noqa: E402
from src.pipeline.inventory import (  # noqa: E402
    INVENTORY_SCHEMA,
    canonical_digest,
    validate_candidate_identity_order,
    validate_selection_coverage,
)


SELECTION_SCHEMA = "task316-gate-b-selection/1"
SAMPLE_AUDIT_SCHEMA = "task316-formal-sample-generation-audit/1"
RUN_AUDIT_SCHEMA = "task316-formal-generation-audit/1"
REPORT_SCHEMA = "task316-formal-validation-audit/1"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse JSON: {path}") from exc


def verify_digest(record, field: str, *, label: str):
    unsigned = {key: value for key, value in record.items() if key != field}
    if record.get(field) != canonical_digest(unsigned):
        raise ValueError(f"{label} digest mismatch")


def paired_decode(input_path: Path, target_path: Path):
    captures = [cv2.VideoCapture(str(path)) for path in (input_path, target_path)]
    if not all(capture.isOpened() for capture in captures):
        raise ValueError("cannot open encoded Input/Target pair")
    frame_count = 0
    changed_pixel_counts = []
    input_hash = hashlib.sha256()
    target_hash = hashlib.sha256()
    try:
        while True:
            source_ok, source = captures[0].read()
            target_ok, target = captures[1].read()
            if source_ok != target_ok:
                raise ValueError("encoded Input/Target decode lengths differ")
            if not source_ok:
                break
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError("encoded Input/Target frame geometry differs")
            if source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3:
                raise ValueError("encoded pair does not decode as uint8 BGR")
            input_hash.update(source.tobytes())
            target_hash.update(target.tobytes())
            changed_pixel_counts.append(
                int(np.count_nonzero(np.max(cv2.absdiff(source, target), axis=2) > 4))
            )
            frame_count += 1
    finally:
        for capture in captures:
            capture.release()
    if frame_count < 1 or not any(changed_pixel_counts):
        raise ValueError("encoded Target has no independently observable overlay change")
    return {
        "frame_count": frame_count,
        "decoded_bgr_sha256": {
            "input": input_hash.hexdigest(),
            "target": target_hash.hexdigest(),
        },
        "changed_pixel_count": {
            "minimum": min(changed_pixel_counts),
            "median": float(np.median(changed_pixel_counts)),
            "maximum": max(changed_pixel_counts),
            "zero_change_frame_count": sum(value == 0 for value in changed_pixel_counts),
        },
    }


def validate_metadata_privacy(metadata):
    payload = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
    forbidden = (
        "/data/",
        "/Users/",
        "MANO_LEFT.pkl",
        "MANO_RIGHT.pkl",
        "aws_access_key",
        "secret_access_key",
        "x-amz-signature",
    )
    present = [token for token in forbidden if token.lower() in payload.lower()]
    if present:
        raise ValueError(f"metadata contains forbidden local/secret material: {present}")


def run(args):
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        raise ValueError("expected commit must be a full lowercase Git SHA")
    inventory = load_json(args.inventory)
    if inventory.get("schema") != INVENTORY_SCHEMA:
        raise ValueError("unsupported formal inventory schema")
    verify_digest(inventory, "inventory_digest", label="formal inventory")
    validate_candidate_identity_order(inventory.get("candidates"))
    selection = load_json(args.selection)
    if selection.get("schema") != SELECTION_SCHEMA:
        raise ValueError("unsupported Gate B selection schema")
    verify_digest(selection, "selection_digest", label="Gate B selection")
    if selection.get("inventory_digest") != inventory["inventory_digest"]:
        raise ValueError("selection does not bind the formal inventory")
    validate_selection_coverage(selection)
    sample_order = [item["sample_id"] for item in selection["samples"]]
    if len(sample_order) != 8 or len(set(sample_order)) != 8:
        raise ValueError("Task 316 Gate B requires exactly eight unique samples")
    candidates = {item["sample_id"]: item for item in inventory["candidates"]}
    if any(sample_id not in candidates for sample_id in sample_order):
        raise ValueError("selection contains a sample outside the formal inventory")

    run_audit = load_json(args.run_audit)
    if run_audit.get("schema") != RUN_AUDIT_SCHEMA:
        raise ValueError("unsupported generation run audit schema")
    verify_digest(run_audit, "run_audit_digest", label="generation run audit")
    if (
        run_audit.get("pipeline_commit") != args.expected_commit
        or run_audit.get("inventory_digest") != inventory["inventory_digest"]
        or run_audit.get("selection_digest") != selection["selection_digest"]
        or run_audit.get("sample_order") != sample_order
    ):
        raise ValueError("generation run audit identity differs from the selection")

    fingerprints = set()
    source_ids = set()
    records = []
    payload_bytes = 0
    for sample_id in sample_order:
        candidate = candidates[sample_id]
        root = args.sample_root / sample_id
        metadata = validate_sample(
            root,
            expected_commit=args.expected_commit,
            expected_sample_id=sample_id,
        )
        validate_metadata_privacy(metadata)
        if (root / "prompt.txt").read_text(encoding="utf-8") != PROMPT_TEXT + "\n":
            raise ValueError(f"frozen Prompt bytes differ: {sample_id}")
        if metadata["source"]["sample_id"] != candidate["source_id"]:
            raise ValueError(f"sample source identity differs from inventory: {sample_id}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints or source_id in source_ids:
            raise ValueError("duplicate sample fingerprint or source identity")
        fingerprints.add(fingerprint)
        source_ids.add(source_id)

        audit_path = args.audit_root / f"{sample_id}.json"
        audit = load_json(audit_path)
        if audit.get("schema") != SAMPLE_AUDIT_SCHEMA:
            raise ValueError(f"unsupported sample audit schema: {sample_id}")
        verify_digest(audit, "audit_digest", label=f"sample audit {sample_id}")
        if (
            audit.get("sample_id") != sample_id
            or audit.get("source_id") != candidate["source_id"]
            or audit.get("pipeline_commit") != args.expected_commit
            or audit.get("inventory_digest") != inventory["inventory_digest"]
            or audit.get("frame_start") != candidate["frame_start"]
            or audit.get("frame_stop") != candidate["frame_stop"]
        ):
            raise ValueError(f"sample audit identity differs: {sample_id}")
        frame_audits = audit.get("frame_audits", [])
        expected_frames = list(range(candidate["frame_start"], candidate["frame_stop"]))
        if [item.get("frame") for item in frame_audits] != expected_frames:
            raise ValueError(f"sample audit frame axis differs: {sample_id}")
        if any(item.get("support_pixel_count", 0) <= 0 for item in frame_audits):
            raise ValueError(f"sample has an empty rendered overlay frame: {sample_id}")
        for name, identity in audit["outputs"].items():
            path = root / name
            if (
                path.stat().st_size != identity["bytes"]
                or file_sha256(path) != identity["sha256"]
            ):
                raise ValueError(f"sample output hash/size differs: {path}")
            payload_bytes += path.stat().st_size
        decode = paired_decode(root / "input_video.mp4", root / "target_video.mp4")
        if decode["frame_count"] != candidate["frame_count"]:
            raise ValueError(f"independent paired decode frame count differs: {sample_id}")
        records.append(
            {
                "sample_id": sample_id,
                "source_id": source_id,
                "sample_fingerprint": fingerprint,
                "audit_digest": audit["audit_digest"],
                "contact_summary": audit["contact_summary"],
                "decode": decode,
                "status": "PASS",
            }
        )

    report = {
        "schema": REPORT_SCHEMA,
        "expected_commit": args.expected_commit,
        "inventory_digest": inventory["inventory_digest"],
        "selection_digest": selection["selection_digest"],
        "generation_run_audit_digest": run_audit["run_audit_digest"],
        "sample_order": sample_order,
        "sample_count": len(records),
        "payload_object_count": len(records) * 4,
        "payload_bytes": payload_bytes,
        "checks": {
            "exact_four_files": "PASS",
            "metadata_1_2_commit_binding": "PASS",
            "frozen_prompt_bytes": "PASS",
            "independent_complete_paired_decode": "PASS",
            "nonempty_overlay_every_frame": "PASS",
            "sample_output_hashes": "PASS",
            "unique_source_and_fingerprint": "PASS",
            "no_local_or_secret_metadata": "PASS",
        },
        "records": records,
        "result": "PASS",
    }
    report["report_digest"] = canonical_digest(report)
    output = args.output.resolve()
    partial = output.with_name(f".{output.name}.partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite formal validation audit: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, output)
    print(json.dumps({key: value for key, value in report.items() if key != "records"}))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--run-audit", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

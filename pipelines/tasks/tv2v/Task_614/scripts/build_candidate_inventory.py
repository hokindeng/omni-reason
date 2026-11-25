#!/usr/bin/env python3
"""Build the deterministic AddBiomechanics Task 614 candidate inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import sha256_file  # noqa: E402
from src.pipeline.config import CONTACT_BODIES, DEFAULT_CONFIG, JOINT_NAMES  # noqa: E402
from src.pipeline.pipeline import MANIFEST_SCHEMA, SELECTION_RULE_VERSION  # noqa: E402

CLINICAL_MARKERS = (
    "tka", "acl", "osteo", "injur", "stroke", "cerebral", "amput",
    "parkinson", "patholog", "surgery", "pain",
)


def sampled_offsets(timestep: float) -> list[int]:
    return [
        int(math.floor(index / (DEFAULT_CONFIG.fps * timestep) + 0.5))
        for index in range(DEFAULT_CONFIG.frame_count)
    ]


def valid_runs(reasons: Iterable[Any]) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    start: int | None = None
    values = list(reasons)
    for index, reason in enumerate(values + [None]):
        valid = reason is not None and str(reason).endswith(".notMissingGRF")
        if valid and start is None:
            start = index
        if not valid and start is not None:
            result.append((start, index))
            start = None
    return result


def study_name(relative: Path) -> str:
    for part in relative.parts:
        if part.endswith("_Formatted_No_Arm"):
            return part.removesuffix("_Formatted_No_Arm")
    raise ValueError(f"cannot identify upstream study from {relative}")


def split_name(relative: Path) -> str:
    matches = [part for part in relative.parts if part in {"train", "test"}]
    if len(matches) != 1:
        raise ValueError(f"cannot identify one official split from {relative}")
    return matches[0]


def load_s3_receipt(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "task-614-raw-s3-receipt/1":
        raise ValueError("Raw receipt schema mismatch")
    result: dict[str, dict[str, str]] = {}
    for item in payload.get("objects", []):
        relative = item["source_relpath"]
        if relative in result:
            raise ValueError(f"duplicate Raw receipt path: {relative}")
        if not item.get("version_id") or not item.get("etag") or item.get("server_side_encryption") != "AES256":
            raise ValueError(f"incomplete immutable Raw identity: {relative}")
        result[relative] = {"version_id": item["version_id"], "etag": item["etag"]}
    return result


def scan_file(path: Path, raw_root: Path, receipt: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    import nimblephysics as nimble

    relative = path.relative_to(raw_root)
    relative_text = relative.as_posix()
    split = split_name(relative)
    study = study_name(relative)
    subject = nimble.biomechanics.SubjectOnDisk(str(path))
    if list(subject.getGroundForceBodies()) != list(CONTACT_BODIES):
        raise ValueError(f"{relative_text}: ground force bodies/order mismatch")
    if not math.isfinite(float(subject.getMassKg())) or float(subject.getMassKg()) <= 0:
        raise ValueError(f"{relative_text}: invalid mass")
    pass_types = [str(subject.getProcessingPassType(index)) for index in range(subject.getNumProcessingPasses())]
    if not any(value.endswith(".KINEMATICS") for value in pass_types):
        raise ValueError(f"{relative_text}: no KINEMATICS pass")
    dynamics_indices = [index for index, value in enumerate(pass_types) if value.endswith(".DYNAMICS")]
    if not dynamics_indices:
        raise ValueError(f"{relative_text}: no DYNAMICS pass")
    kinematics_index = next(
        index for index, value in enumerate(pass_types) if value.endswith(".KINEMATICS")
    )
    probe_trial = next(
        (index for index in range(subject.getNumTrials()) if subject.getTrialLength(index) > 0),
        None,
    )
    if probe_trial is None:
        raise ValueError(f"{relative_text}: no nonempty trial")
    probe = subject.readFrames(probe_trial, 0, 1, False, True)
    joint_value_count = len(probe[0].processingPasses[kinematics_index].jointCenters)
    if joint_value_count != len(JOINT_NAMES) * 3:
        raise ValueError(
            f"{relative_text}: expected {len(JOINT_NAMES)} No_Arm joint centers"
        )
    tags = [str(tag).strip().lower() for tag in subject.getSubjectTags()]
    public_review_eligible = not any(marker in tag for tag in tags for marker in CLINICAL_MARKERS)
    identity = receipt.get(relative_text, {})
    size = path.stat().st_size
    digest = sha256_file(path)
    rows: list[dict[str, Any]] = []
    for trial_index in range(subject.getNumTrials()):
        if subject.getTrialNumProcessingPasses(trial_index) <= max(dynamics_indices):
            continue
        timestep = float(subject.getTrialTimestep(trial_index))
        if not math.isfinite(timestep) or timestep <= 0:
            raise ValueError(f"{relative_text}: trial {trial_index} has invalid timestep")
        offsets = sampled_offsets(timestep)
        if offsets != sorted(set(offsets)):
            raise ValueError(f"{relative_text}: source FPS is too low for unique 30 FPS sampling")
        span = int(math.ceil(DEFAULT_CONFIG.duration_seconds / timestep))
        if offsets[-1] >= span:
            raise ValueError(f"{relative_text}: sampling offsets exceed native span")
        reasons = subject.getMissingGRF(trial_index)
        if len(reasons) != subject.getTrialLength(trial_index):
            raise ValueError(f"{relative_text}: missing-GRF vector length mismatch")
        for run_start, run_stop in valid_runs(reasons):
            for native_start in range(run_start, run_stop - span + 1, span):
                rows.append(
                    {
                        "split": split,
                        "source_relpath": relative_text,
                        "source_size_bytes": size,
                        "source_sha256": digest,
                        "source_s3_version_id": identity.get("version_id", ""),
                        "source_s3_etag": identity.get("etag", ""),
                        "study": study,
                        "trial_index": trial_index,
                        "trial_name": subject.getTrialName(trial_index),
                        "native_start": native_start,
                        "native_span_frames": span,
                        "source_timestep_seconds": timestep,
                        "sampled_native_offsets": offsets,
                        "processing_pass_types": pass_types,
                        "public_review_eligible": public_review_eligible,
                    }
                )
    return rows


def balanced_selection(rows: list[dict[str, Any]], target: int) -> list[dict[str, Any]]:
    grouped: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
    for row in rows:
        grouped[row["study"]].append(row)
    selected: list[dict[str, Any]] = []
    studies = sorted(grouped)
    while len(selected) < min(target, len(rows)):
        progress = False
        for study in studies:
            if grouped[study]:
                selected.append(grouped[study].popleft())
                progress = True
                if len(selected) == target:
                    break
        if not progress:
            break
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--s3-head-receipt", type=Path)
    parser.add_argument("--allow-short", action="store_true")
    parser.add_argument("--max-files", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    files = sorted(args.raw_root.rglob("*.b3d"))
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise SystemExit("no B3D sources found")
    receipt = load_s3_receipt(args.s3_head_receipt)
    rows: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for path in files:
        try:
            rows.extend(scan_file(path, args.raw_root, receipt))
        except Exception as exc:
            rejected.append({"source_relpath": path.relative_to(args.raw_root).as_posix(), "reason": str(exc)})
    rows.sort(key=lambda row: (0 if row["split"] == "train" else 1, row["source_relpath"], row["trial_index"], row["native_start"]))
    selected = balanced_selection(rows, DEFAULT_CONFIG.full_target_count)
    if len(selected) < DEFAULT_CONFIG.full_target_count and not args.allow_short:
        raise SystemExit(f"eligible candidate census {len(rows)} cannot satisfy exact Full target {DEFAULT_CONFIG.full_target_count}")
    selected.sort(key=lambda row: (0 if row["split"] == "train" else 1, row["source_relpath"], row["trial_index"], row["native_start"]))
    for ordinal, row in enumerate(selected):
        row["ordinal"] = ordinal
        row_order = ["ordinal"] + [key for key in row if key != "ordinal"]
        reordered = {key: row[key] for key in row_order}
        row.clear()
        row.update(reordered)
    logical_digest = hashlib.sha256(
        json.dumps(selected, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = {
        "schema": MANIFEST_SCHEMA,
        "selection_rule_version": SELECTION_RULE_VERSION,
        "full_target_count": DEFAULT_CONFIG.full_target_count,
        "source_file_count": len(files),
        "eligible_window_count": len(rows),
        "candidate_count": len(selected),
        "candidate_digest": logical_digest,
        "rejected_sources": rejected,
        "candidates": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "candidates"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

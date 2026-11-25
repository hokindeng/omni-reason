"""Deterministic Task 641 loader, preflight, and formal generator."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import av

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import (
    CONFIG,
    DATASET,
    DATASET_REVISION,
    EXPANSION_RAW_PREFIX,
    PIPELINE_VERSION,
    RAW_PREFIX,
    SOURCE_PLAN,
    SOURCE_PLAN_COUNT,
    SOURCE_PLAN_SHA256,
    SOURCE_SPLIT_COUNTS,
    TASK_ID,
    TASK_NAME,
)
from .media import check_pair, probe_media, remux_video_only, sha256_file, verify_remux


FOUR_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
RIGHTS_SCHEMA = "tv2v-rights-disposition/1"
RIGHTS_STATUSES = {"APPROVED_FOR_TASK", "EXCLUDED"}

_CLOCK = r"\d{1,2}\s*:\s*\d{1,2}"
_TIME_RANGE = rf"{_CLOCK}\s*(?:-|–|—|to)\s*{_CLOCK}"
_TIME_UNIT = r"(?:seconds?|secs?|sec)\.?"


def clean_instruction(instruction: str) -> str:
    """Remove source-video time-range annotations from emitted prompts.

    The source plan stays unchanged for provenance. This normalizes only the
    user-facing prompt written into each generated payload.
    """
    prompt = instruction.strip()
    if not re.search(_TIME_RANGE, prompt):
        return prompt
    prompt = re.sub(
        rf"(?i)\bextract\s+between\s*\(?\s*{_TIME_RANGE}\s*\)?"
        rf"\s*(?:{_TIME_UNIT})?\s*(?:[.,;:]|\s+and\b)?\s*",
        "",
        prompt,
    )
    prompt = re.sub(
        rf"(?i)\bbetween\s*\(?\s*{_TIME_RANGE}\s*\)?"
        rf"\s*(?:{_TIME_UNIT})?\s*",
        "",
        prompt,
    )
    prompt = re.sub(
        rf"(?i)\b(?:from|for|during|in|at|on|to)\s+{_TIME_RANGE}"
        rf"\s*(?:{_TIME_UNIT})?\s*",
        "",
        prompt,
    )
    prompt = re.sub(
        rf"{_TIME_RANGE}\s*(?:{_TIME_UNIT})?\s*",
        "",
        prompt,
    )
    prompt = re.sub(r"\s+", " ", prompt).strip()
    prompt = re.sub(r"\s+([,.!?;:])", r"\1", prompt)
    prompt = re.sub(r"\(\s*\)", "", prompt).strip()
    prompt = re.sub(r"(?i)^and\s+", "", prompt).strip()
    prompt = re.sub(
        r"(?i)\s+(?:to|from|for|between|in|at|on)[.!?]?$", "", prompt
    ).strip()
    if prompt and prompt[0].islower():
        prompt = prompt[0].upper() + prompt[1:]
    if not prompt:
        raise ValueError("instruction becomes empty after timestamp cleanup")
    return prompt


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def write_new_or_same(path: str | Path, data: bytes) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"output collision: {path}")
        return "reused"
    with path.open("xb") as handle:
        handle.write(data)
    return "created"


def load_source_plan(path: str | Path = SOURCE_PLAN) -> list[dict[str, Any]]:
    path = Path(path)
    if sha256_file(path) != SOURCE_PLAN_SHA256:
        raise ValueError("source plan hash does not match the frozen Task 641 plan")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for ordinal, line in enumerate(handle, start=1):
            row = json.loads(line)
            sample_id = row.get("sample_id")
            videosham_match = row.get("videosham_url_match")
            overlap_authorized = (
                videosham_match is True
                and row.get("videosham_overlap_inclusion_authorized") is True
                and isinstance(row.get("videosham_license_evidence_uri"), str)
                and bool(row["videosham_license_evidence_uri"])
            )
            if (
                row.get("schema") != "tv2v-raw-source-candidate/1"
                or row.get("task_id") != TASK_ID
                or row.get("dataset") != DATASET
                or row.get("dataset_revision") != DATASET_REVISION
                or row.get("manipulation_type") != "swap"
                or (videosham_match is not False and not overlap_authorized)
                or not isinstance(sample_id, str)
                or not sample_id
            ):
                raise ValueError(f"invalid source plan row {ordinal}")
            if sample_id in seen:
                raise ValueError(f"duplicate source sample ID: {sample_id}")
            if row.get("planned_input_member") != f"trimmed/{sample_id}.mp4":
                raise ValueError(f"unexpected input member for {sample_id}")
            if row.get("planned_target_member") != f"edited/{sample_id}.mp4":
                raise ValueError(f"unexpected target member for {sample_id}")
            raw_prefix = row.get("raw_prefix", RAW_PREFIX)
            expected_raw_prefix = (
                EXPANSION_RAW_PREFIX if videosham_match is True else RAW_PREFIX
            )
            if raw_prefix != expected_raw_prefix:
                raise ValueError(f"invalid Raw prefix for {sample_id}")
            instruction = row.get("instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError(f"missing instruction for {sample_id}")
            row = dict(row)
            row["candidate_ordinal"] = ordinal
            rows.append(row)
            seen.add(sample_id)
    if len(rows) != SOURCE_PLAN_COUNT:
        raise ValueError("source plan candidate count mismatch")
    if dict(Counter(row["official_split"] for row in rows)) != SOURCE_SPLIT_COUNTS:
        raise ValueError("source plan split census mismatch")
    return rows


def load_rights_manifest(
    path: str | Path, candidates: Iterable[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    candidate_ids = {row["sample_id"] for row in candidates}
    records: dict[str, dict[str, Any]] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            record = json.loads(line)
            sample_id = record.get("sample_id")
            if (
                record.get("schema") != RIGHTS_SCHEMA
                or sample_id not in candidate_ids
                or record.get("status") not in RIGHTS_STATUSES
                or not isinstance(record.get("evidence_uri"), str)
                or not record["evidence_uri"]
                or not isinstance(record.get("checked_at"), str)
                or not record["checked_at"]
            ):
                raise ValueError(f"invalid rights record at line {line_number}")
            if sample_id in records:
                raise ValueError(f"duplicate rights record for {sample_id}")
            records[sample_id] = record
    missing = sorted(candidate_ids - set(records))
    if missing:
        raise ValueError(
            f"rights manifest is incomplete: {len(missing)} candidates have no disposition"
        )
    return records


def select_candidates(
    rows: list[dict[str, Any]], num_samples: int | None
) -> list[dict[str, Any]]:
    if num_samples is not None and num_samples < 1:
        raise ValueError("num-samples must be positive")
    return rows if num_samples is None else rows[:num_samples]


def select_requested_candidates(
    rows: list[dict[str, Any]], sample_ids: Iterable[str]
) -> list[dict[str, Any]]:
    requested = list(sample_ids)
    if len(requested) != len(set(requested)):
        raise ValueError("requested sample IDs contain duplicates")
    requested_set = set(requested)
    selected = [row for row in rows if row["sample_id"] in requested_set]
    missing = sorted(requested_set - {row["sample_id"] for row in selected})
    if missing:
        raise ValueError(f"requested sample IDs are unavailable: {missing}")
    return selected


def sample_name(row: dict[str, Any]) -> str:
    return f'{TASK_ID}_{TASK_NAME}_{row["candidate_ordinal"]:09d}'


def resolve_member(raw_root: str | Path, member: str) -> Path:
    raw_root = Path(raw_root).resolve()
    path = (raw_root / member).resolve()
    try:
        path.relative_to(raw_root)
    except ValueError as exc:
        raise ValueError(f"raw member escapes source root: {member}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"raw member is missing: {member}")
    return path


def _inspect_pair(row: dict[str, Any], raw_root: str | Path) -> dict[str, Any]:
    input_path = resolve_member(raw_root, row["planned_input_member"])
    target_path = resolve_member(raw_root, row["planned_target_member"])
    input_fact = probe_media(input_path)
    target_fact = probe_media(target_path)
    pair_fact = check_pair(input_fact, target_fact)
    return {
        "input_path": input_path,
        "target_path": target_path,
        "input": input_fact,
        "target": target_fact,
        "pair": pair_fact,
    }


def preflight(args: Any) -> dict[str, Any]:
    rows = load_source_plan(args.source_plan)
    if args.sample_id:
        if args.num_samples is not None:
            raise ValueError("sample-id and num-samples are mutually exclusive")
        selected = select_requested_candidates(rows, args.sample_id)
    else:
        selected = select_candidates(rows, args.num_samples)
    results: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []
    for row in selected:
        try:
            facts = _inspect_pair(row, args.raw_root)
            with tempfile.TemporaryDirectory(prefix="task641-preflight-") as temp:
                temp = Path(temp)
                input_output = temp / "input_video.mp4"
                target_output = temp / "target_video.mp4"
                remux_video_only(facts["input_path"], input_output)
                remux_video_only(facts["target_path"], target_output)
                remux_input = verify_remux(facts["input"], input_output)
                remux_target = verify_remux(facts["target"], target_output)
                check_pair(remux_input, remux_target)
            results.append(
                {
                    "sample_id": row["sample_id"],
                    "canonical_sample_id": sample_name(row),
                    "instruction": row["instruction"].strip(),
                    "input": _public_media_fact(facts["input"]),
                    "target": _public_media_fact(facts["target"]),
                    "pair": facts["pair"],
                    "video_only_remux": "PASS",
                }
            )
        except (ValueError, FileNotFoundError, av.error.FFmpegError) as exc:
            quarantine.append({"sample_id": row["sample_id"], "reason": str(exc)[:500]})
    report = {
        "schema": "task641-local-preflight/1",
        "formal": False,
        "rights_enforced": False,
        "outputs_persisted": False,
        "dataset_revision": DATASET_REVISION,
        "source_plan_sha256": SOURCE_PLAN_SHA256,
        "selected_sample_ids": [row["sample_id"] for row in selected],
        "passed": results,
        "quarantine": quarantine,
        "complete": len(results) + len(quarantine) == len(selected),
    }
    write_new_or_same(
        args.report, json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )
    return report


def _public_media_fact(fact: dict[str, Any]) -> dict[str, Any]:
    return {
        key: fact[key]
        for key in (
            "codec",
            "width",
            "height",
            "fps",
            "fps_rational",
            "num_frames",
            "duration_seconds",
            "audio_streams",
            "black_frame_fraction",
            "sha256",
        )
    }


def _produce(
    row: dict[str, Any],
    rights: dict[str, Any],
    raw_root: str | Path,
    output_root: str | Path,
    commit: str,
) -> dict[str, Any]:
    facts = _inspect_pair(row, raw_root)
    sample_id = sample_name(row)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / sample_id
    with tempfile.TemporaryDirectory(prefix=".task641-pair-", dir=output_root) as temp:
        payload = Path(temp) / "payload"
        payload.mkdir()
        remux_video_only(facts["input_path"], payload / "input_video.mp4")
        remux_video_only(facts["target_path"], payload / "target_video.mp4")
        output_input = verify_remux(facts["input"], payload / "input_video.mp4")
        output_target = verify_remux(facts["target"], payload / "target_video.mp4")
        pair_fact = check_pair(output_input, output_target)
        prompt = clean_instruction(row["instruction"])
        (payload / "prompt.txt").write_bytes(prompt.encode("utf-8"))

        raw_prefix = row.get("raw_prefix", RAW_PREFIX)
        target_uri = raw_prefix + row["planned_target_member"]
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": DATASET,
                "split": row["official_split"],
                "sample_id": row["sample_id"],
                "uri": raw_prefix + row["planned_input_member"],
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": output_input["width"],
                    "height": output_input["height"],
                    "fps": output_input["fps"],
                    "num_frames": output_input["num_frames"],
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": output_target["width"],
                    "height": output_target["height"],
                    "fps": output_target["fps"],
                    "num_frames": output_target["num_frames"],
                },
            },
            "pipeline": {
                "name": TASK_NAME,
                "version": PIPELINE_VERSION,
                "commit": commit,
            },
            "optional": {
                "candidate_ordinal": row["candidate_ordinal"],
                "manipulation_type": "swap",
                "source_url": row["source_url"],
                "source_member": row["planned_input_member"],
                "target_member": row["planned_target_member"],
                "target_uri": target_uri,
                "source_sha256": facts["input"]["sha256"],
                "target_sha256": facts["target"]["sha256"],
                "instruction_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "rights_evidence_uri": rights["evidence_uri"],
                "rights_checked_at": rights["checked_at"],
            },
            "identity": {},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=sample_id,
            expected_commit=commit,
            require_1_2=True,
        )
        (payload / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if {path.name for path in payload.iterdir()} != FOUR_FILES:
            raise ValueError("payload does not contain exactly the canonical four files")
        hashes = {path.name: sha256_file(path) for path in sorted(payload.iterdir())}
        if destination.exists():
            if {path.name for path in destination.iterdir()} != FOUR_FILES:
                raise ValueError(f"existing sample collision: {sample_id}")
            existing = {
                path.name: sha256_file(path) for path in sorted(destination.iterdir())
            }
            if existing != hashes:
                raise ValueError(f"existing sample collision: {sample_id}")
            disposition = "reused"
        else:
            os.rename(payload, destination)
            disposition = "created"
    return {
        "sample_id": sample_id,
        "source_sample_id": row["sample_id"],
        "disposition": disposition,
        "payload_sha256": hashes,
        "media": {
            "input": _public_media_fact(output_input),
            "target": _public_media_fact(output_target),
        },
        "pair": pair_fact,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
    }


def generate(args: Any, repository_root: str | Path) -> dict[str, Any]:
    commit = resolve_clean_commit(repository_root)
    rows = load_source_plan(args.source_plan)
    rights_records = load_rights_manifest(args.rights_manifest, rows)
    eligible = [
        row
        for row in rows
        if rights_records[row["sample_id"]]["status"] == "APPROVED_FOR_TASK"
    ]
    if args.sample_id:
        if args.num_samples is not None:
            raise ValueError("sample-id and num-samples are mutually exclusive")
        selected = select_requested_candidates(eligible, args.sample_id)
    else:
        selected = select_candidates(eligible, args.num_samples)
    if not selected:
        raise ValueError("rights manifest approves no candidates for this task")
    results: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []
    for row in selected:
        try:
            result = _produce(
                row,
                rights_records[row["sample_id"]],
                args.raw_root,
                args.output,
                commit,
            )
            results.append(result)
            print(json.dumps({"sample_id": row["sample_id"], "status": result["disposition"]}), flush=True)
        except (ValueError, FileNotFoundError, av.error.FFmpegError) as exc:
            if "collision" in str(exc):
                raise
            quarantine.append({"sample_id": row["sample_id"], "reason": str(exc)[:500]})
            print(json.dumps({"sample_id": row["sample_id"], "quarantined": str(exc)[:300]}), flush=True)
    report = {
        "schema": "task641-generation-audit/1",
        "commit": commit,
        "config": CONFIG,
        "source_plan_sha256": SOURCE_PLAN_SHA256,
        "rights_manifest_sha256": sha256_file(args.rights_manifest),
        "eligible_count": len(eligible),
        "selected_sample_ids": [row["sample_id"] for row in selected],
        "samples": results,
        "quarantine": quarantine,
        "complete": len(results) + len(quarantine) == len(selected),
    }
    if not results:
        raise ValueError("no valid pair was generated")
    write_new_or_same(
        args.report, json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )
    return report

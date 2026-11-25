#!/usr/bin/env python3
"""Inventory, generate, resume, and audit Task 342 samples."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit, validate_metadata, validate_metadata_set  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    EXPECTED_PAIR_COUNT,
    MAX_CLIP_FRAMES,
    PROMPT,
    SAMPLE_ID_SEGMENT_STRIDE,
    TARGET_CLIP_FRAMES,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.media import (  # noqa: E402
    assert_pair_aligned,
    audit_pair_decode_and_difference,
    media_audit_record,
    probe,
    sha256_file,
)
from src.pipeline.sample import (  # noqa: E402
    audit_frozen_alignment_exclusion,
    create_candidate_samples,
    frozen_alignment_exclusion,
    sample_id,
)
from src.pipeline.source import (  # noqa: E402
    build_inventory,
    canonical_json_bytes,
    load_inventory,
)

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
EXACT_FILES = {"input_video.mp4", "prompt.txt", "target_video.mp4", "metadata.json"}
MANIFEST_NAME = "generation-input-binding.json"


def _write_new_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _task_tree_sha256() -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in TASK_ROOT.rglob("*") if item.is_file()):
        relative = path.relative_to(TASK_ROOT).as_posix()
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _resolve_commit(allow_dirty: bool, explicit_commit: str | None) -> str:
    if allow_dirty:
        if explicit_commit is None or not FULL_COMMIT.fullmatch(explicit_commit):
            raise ValueError("--allow-dirty requires --commit with a full lowercase 40-character SHA")
        return explicit_commit
    if explicit_commit is not None:
        raise ValueError("formal clean generation resolves HEAD itself; omit --commit")
    return resolve_clean_commit(REPOSITORY_ROOT)


def _run_binding(
    *,
    commit: str,
    inventory: dict[str, Any],
    scope: str,
    selection: dict[str, Any],
    workers: int,
) -> dict[str, Any]:
    config_path = TASK_ROOT / "src" / "pipeline" / "config.py"
    lock_path = TASK_ROOT / "requirements.lock.txt"
    return {
        "approved_code_commit": commit,
        "task_tree_sha256": _task_tree_sha256(),
        "dependency_lock_sha256": sha256_file(lock_path),
        "source_inventory_sha256": inventory["inventory_sha256"],
        "source_archive_sha256": inventory["archive_sha256"],
        "entrypoint": "scripts/generate.py generate",
        "arguments": {"scope": scope, "selection": selection, "workers": workers},
        "config_sha256": sha256_file(config_path),
        "seed": 0,
        "deterministic_order": (
            "split(train,test,other),pairing_key lexical,then contiguous segment_index"
        ),
    }


def _manifest(binding: dict[str, Any]) -> dict[str, Any]:
    run_id = _sha256_bytes(canonical_json_bytes(binding))
    return {
        "schema_version": "task342-generation-input-binding/1",
        "generation_run_id": run_id,
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "binding": binding,
    }


def _ensure_manifest(output_root: Path, expected: dict[str, Any], resume: bool) -> None:
    path = output_root / MANIFEST_NAME
    if path.exists():
        if not resume:
            raise FileExistsError(f"input binding already exists: {path}; use --resume to verify it")
        observed = json.loads(path.read_text(encoding="utf-8"))
        if observed != expected:
            raise ValueError("existing generation input binding does not exactly match this run")
        return
    if resume and any(output_root.iterdir() if output_root.exists() else []):
        raise ValueError("cannot resume non-empty output without the exact generation input binding")
    _write_new_json(path, expected)


def _audit_sample(directory: Path, expected_commit: str) -> dict[str, Any]:
    observed = {item.name for item in directory.iterdir()}
    if observed != EXACT_FILES or any(not item.is_file() for item in directory.iterdir()):
        raise ValueError(f"{directory.name} violates the exact four-file contract: {observed}")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=directory.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if prompt != PROMPT + "\n":
        raise ValueError(f"prompt differs from the frozen task prompt: {directory}")
    input_path = directory / "input_video.mp4"
    target_path = directory / "target_video.mp4"
    input_info = probe(input_path)
    target_info = probe(target_path)
    assert_pair_aligned(input_info, target_info)
    pair_decode = audit_pair_decode_and_difference(
        input_path,
        target_path,
        expected_frames=input_info.num_frames,
    )
    input_record = media_audit_record(input_path, info=input_info, decode=False)
    target_record = media_audit_record(target_path, info=target_info, decode=False)
    input_record["complete_decode"] = True
    target_record["complete_decode"] = True
    if input_record["sha256"] != metadata["optional"]["input_sha256"]:
        raise ValueError(f"input SHA-256 mismatch: {directory}")
    if target_record["sha256"] != metadata["optional"]["target_sha256"]:
        raise ValueError(f"target SHA-256 mismatch: {directory}")
    if input_record["sha256"] == target_record["sha256"]:
        raise ValueError(f"identical input/target bytes: {directory}")
    optional = metadata["optional"]
    segment_fields = (
        "candidate_ordinal",
        "segment_index",
        "segment_count",
        "source_start_frame",
        "source_end_frame_exclusive",
        "source_total_frames",
    )
    if any(not isinstance(optional.get(field), int) for field in segment_fields):
        raise ValueError(f"invalid or missing segment metadata: {directory}")
    candidate_ordinal = optional["candidate_ordinal"]
    segment_index = optional["segment_index"]
    segment_count = optional["segment_count"]
    start_frame = optional["source_start_frame"]
    end_frame = optional["source_end_frame_exclusive"]
    total_frames = optional["source_total_frames"]
    if directory.name != sample_id(candidate_ordinal, segment_index):
        raise ValueError(f"sample ID does not bind candidate/segment identity: {directory}")
    if not 0 <= segment_index < segment_count < SAMPLE_ID_SEGMENT_STRIDE:
        raise ValueError(f"invalid segment index/count: {directory}")
    if not 0 <= start_frame < end_frame <= total_frames:
        raise ValueError(f"invalid source frame window: {directory}")
    if end_frame - start_frame != input_info.num_frames:
        raise ValueError(f"source frame window length differs from output media: {directory}")
    if input_info.num_frames > MAX_CLIP_FRAMES:
        raise ValueError(f"sample frame count exceeds the bounded clip policy: {directory}")
    if optional.get("target_clip_frames") != TARGET_CLIP_FRAMES:
        raise ValueError(f"target clip-frame policy differs from task config: {directory}")
    if optional.get("max_clip_frames") != MAX_CLIP_FRAMES:
        raise ValueError(f"maximum clip-frame policy differs from task config: {directory}")
    return {
        "sample_id": directory.name,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "candidate_ordinal": candidate_ordinal,
        "pairing_key": optional["pairing_key"],
        "segment_index": segment_index,
        "segment_count": segment_count,
        "source_start_frame": start_frame,
        "source_end_frame_exclusive": end_frame,
        "source_total_frames": total_frames,
        "input": input_record,
        "target": target_record,
        "pair_decode": pair_decode,
        "valid": True,
    }


def _validate_segment_sets(
    records: list[dict[str, Any]],
    *,
    expected_candidate_ordinals: list[int] | None,
    allow_incomplete: bool = False,
) -> dict[int, set[int]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["candidate_ordinal"], []).append(record)
    if expected_candidate_ordinals is not None:
        unexpected = set(grouped) - set(expected_candidate_ordinals)
        if unexpected:
            raise ValueError(f"output contains unrequested source candidates: {sorted(unexpected)}")
        if not allow_incomplete and set(grouped) != set(expected_candidate_ordinals):
            missing = set(expected_candidate_ordinals) - set(grouped)
            raise ValueError(f"output is missing source candidates: {sorted(missing)}")
    indexes_by_candidate: dict[int, set[int]] = {}
    for candidate_ordinal, items in grouped.items():
        segment_counts = {item["segment_count"] for item in items}
        total_frames = {item["source_total_frames"] for item in items}
        pairing_keys = {item["pairing_key"] for item in items}
        if len(segment_counts) != 1 or len(total_frames) != 1 or len(pairing_keys) != 1:
            raise ValueError(f"inconsistent segment-set metadata for candidate {candidate_ordinal}")
        count = next(iter(segment_counts))
        ordered = sorted(items, key=lambda item: item["segment_index"])
        indexes = [item["segment_index"] for item in ordered]
        if len(indexes) != len(set(indexes)):
            raise ValueError(f"duplicate segment index for candidate {candidate_ordinal}")
        if not allow_incomplete and indexes != list(range(count)):
            raise ValueError(f"incomplete segment set for candidate {candidate_ordinal}")
        if not allow_incomplete:
            if ordered[0]["source_start_frame"] != 0:
                raise ValueError(f"segment set does not start at frame zero: {candidate_ordinal}")
            for previous, current in zip(ordered, ordered[1:]):
                if previous["source_end_frame_exclusive"] != current["source_start_frame"]:
                    raise ValueError(f"segment set is not contiguous: {candidate_ordinal}")
            if ordered[-1]["source_end_frame_exclusive"] != ordered[-1]["source_total_frames"]:
                raise ValueError(f"segment set does not cover the source tail: {candidate_ordinal}")
        indexes_by_candidate[candidate_ordinal] = set(indexes)
    return indexes_by_candidate


def command_inventory(args: argparse.Namespace) -> None:
    result = build_inventory(
        args.archive,
        verify_crc=not args.no_crc,
        require_publisher_counts=args.require_publisher_counts,
    )
    _write_new_json(args.output, result)
    summary_keys = (
        "archive_sha256",
        "inventory_sha256",
        "candidate_count",
        "split_counts",
    )
    print(json.dumps({key: result[key] for key in summary_keys}, indent=2))


def command_generate(args: argparse.Namespace) -> None:
    commit = _resolve_commit(args.allow_dirty, args.commit)
    if args.workers < 1 or args.workers > 16:
        raise ValueError("--workers must be between 1 and 16")
    inventory = load_inventory(args.inventory, args.archive)
    candidates = inventory["candidates"]
    if args.ordinals is not None:
        if args.start != 0:
            raise ValueError("--start cannot be combined with --ordinals")
        ordinals = list(args.ordinals)
        if ordinals != sorted(set(ordinals)):
            raise ValueError("--ordinals must be unique and in ascending order")
        if not ordinals or ordinals[0] < 0 or ordinals[-1] >= len(candidates):
            raise ValueError("requested ordinal is outside the frozen inventory")
        selection: dict[str, Any] = {
            "mode": "explicit-ordinals",
            "ordinals": ordinals,
        }
    else:
        if args.count is None:
            raise ValueError("--count is required when --ordinals is omitted")
        if args.start < 0 or args.count <= 0 or args.start + args.count > len(candidates):
            raise ValueError("requested candidate range is outside the frozen inventory")
        ordinals = list(range(args.start, args.start + args.count))
        selection = {
            "mode": "contiguous",
            "start": args.start,
            "count": args.count,
        }
    if args.scope == "full" and ordinals != list(range(EXPECTED_PAIR_COUNT)):
        raise ValueError(
            f"Full requires the complete ordinal range 0..{EXPECTED_PAIR_COUNT - 1}"
        )
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    binding = _run_binding(
        commit=commit,
        inventory=inventory,
        scope=args.scope,
        selection=selection,
        workers=args.workers,
    )
    manifest = _manifest(binding)
    _ensure_manifest(output_root, manifest, args.resume)

    excluded_ordinals = [
        ordinal
        for ordinal in ordinals
        if frozen_alignment_exclusion(ordinal, candidates[ordinal]) is not None
    ]
    exclusion_audit = [
        audit_frozen_alignment_exclusion(
            archive=args.archive,
            candidate=candidates[ordinal],
            candidate_ordinal=ordinal,
            output_root=output_root,
        )
        for ordinal in excluded_ordinals
    ]
    generation_ordinals = [ordinal for ordinal in ordinals if ordinal not in excluded_ordinals]

    existing_directories = sorted(
        item
        for item in output_root.iterdir()
        if item.is_dir() and item.name.startswith(f"{TASK_ID}_{TASK_NAME}_")
    )
    if existing_directories and not args.resume:
        raise FileExistsError("refusing to overwrite existing samples; use --resume to validate them")
    existing_records = [_audit_sample(directory, commit) for directory in existing_directories]
    existing_by_candidate = _validate_segment_sets(
        existing_records,
        expected_candidate_ordinals=generation_ordinals,
        allow_incomplete=True,
    )
    existing_counts = {
        candidate_ordinal: next(
            record["segment_count"]
            for record in existing_records
            if record["candidate_ordinal"] == candidate_ordinal
        )
        for candidate_ordinal in existing_by_candidate
    }

    def generate_one(ordinal: int) -> dict[str, int]:
        existing = existing_by_candidate.get(ordinal, set())
        if existing and existing == set(range(existing_counts[ordinal])):
            return {"segment_count": existing_counts[ordinal], "generated": 0}
        return create_candidate_samples(
            archive=args.archive,
            inventory=inventory,
            candidate=candidates[ordinal],
            candidate_ordinal=ordinal,
            output_root=output_root,
            commit=commit,
            existing_segment_indexes=existing,
        )

    results: list[dict[str, int]]
    if args.workers == 1:
        results = [generate_one(ordinal) for ordinal in generation_ordinals]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(generate_one, generation_ordinals))
    generated = sum(result["generated"] for result in results)
    expected_sample_count = sum(result["segment_count"] for result in results)
    resumed = expected_sample_count - generated
    audit = audit_output(
        output_root,
        commit,
        expected_count=expected_sample_count,
        expected_candidate_ordinals=generation_ordinals,
    )
    summary = {
        "generation_run_id": manifest["generation_run_id"],
        "generated": generated,
        "resumed": resumed,
        "excluded_candidate_count": len(exclusion_audit),
        "exclusions": exclusion_audit,
        "audit": audit,
    }
    print(json.dumps(summary, indent=2))


def audit_output(
    output_root: Path,
    expected_commit: str,
    expected_count: int | None = None,
    expected_candidate_ordinals: list[int] | None = None,
) -> dict[str, Any]:
    directories = sorted(
        item
        for item in output_root.iterdir()
        if item.is_dir() and item.name.startswith(f"{TASK_ID}_{TASK_NAME}_")
    )
    if expected_count is not None and len(directories) != expected_count:
        raise ValueError(f"sample count {len(directories)} != expected {expected_count}")
    records = [_audit_sample(directory, expected_commit) for directory in directories]
    _validate_segment_sets(
        records,
        expected_candidate_ordinals=expected_candidate_ordinals,
    )
    metadata_paths = [directory / "metadata.json" for directory in directories]
    metadata_audit = validate_metadata_set(metadata_paths, expected_commit=expected_commit)
    return {
        "schema_version": "task342-output-audit/1",
        "expected_commit": expected_commit,
        "sample_count": len(records),
        "metadata_audit": metadata_audit,
        "samples": records,
        "valid": True,
    }


def command_audit(args: argparse.Namespace) -> None:
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        raise ValueError("--expected-commit must be a full lowercase 40-character SHA")
    result = audit_output(args.output_root.resolve(), args.expected_commit, args.expected_count)
    if args.output:
        _write_new_json(args.output, result)
    print(json.dumps({"sample_count": result["sample_count"], "valid": result["valid"]}, indent=2))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    inventory = commands.add_parser("inventory", help="freeze and hash the official ZIP inventory")
    inventory.add_argument("--archive", type=Path, required=True)
    inventory.add_argument("--output", type=Path, required=True)
    inventory.add_argument("--no-crc", action="store_true", help="diagnostic only; resulting inventory cannot generate")
    inventory.add_argument("--require-publisher-counts", action="store_true")
    inventory.set_defaults(function=command_inventory)

    generate = commands.add_parser("generate", help="generate an immutable local Validation or Full run")
    generate.add_argument("--archive", type=Path, required=True)
    generate.add_argument("--inventory", type=Path, required=True)
    generate.add_argument("--output-root", type=Path, required=True)
    generate.add_argument("--scope", choices=("gate-b", "full"), default="gate-b")
    generate.add_argument("--start", type=int, default=0)
    selection = generate.add_mutually_exclusive_group(required=True)
    selection.add_argument("--count", type=int)
    selection.add_argument("--ordinals", type=int, nargs="+")
    generate.add_argument("--workers", type=int, default=1)
    generate.add_argument("--resume", action="store_true")
    generate.add_argument("--allow-dirty", action="store_true", help="local prototype only")
    generate.add_argument("--commit")
    generate.set_defaults(function=command_generate)

    audit = commands.add_parser("audit", help="decode and validate a completed output")
    audit.add_argument("--output-root", type=Path, required=True)
    audit.add_argument("--expected-commit", required=True)
    audit.add_argument("--expected-count", type=int)
    audit.add_argument("--output", type=Path)
    audit.set_defaults(function=command_audit)
    return root


def main() -> None:
    args = parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate the frozen Task 339 strict-semantic Full manifest."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_RELATIVE = TASK_ROOT.relative_to(REPOSITORY_ROOT)
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT)]

from core import compute_sample_fingerprint, validate_sample_directory  # noqa: E402
from src.pipeline.generation import (  # noqa: E402
    REFERENCE_NAME,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
    _encode_frames,
    _extract_frames,
    _media_properties,
    _metadata,
    _validate_delivery,
    build_mapping,
    canonical_sha256,
    probe_video,
    sha256_file,
)


EXPECTED_SAMPLE_COUNT = 11_556
FULL_SCHEMA = "task-339-full-semantic-manifest/1"
EXPECTED_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "reference/reference_video.mp4",
    "metadata.json",
)


def write_new_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def verify_reviewed_checkout(pipeline_commit: str) -> str:
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPOSITORY_ROOT,
        check=True, capture_output=True, text=True,
    ).stdout
    if status:
        raise RuntimeError("Full generation requires a clean Git worktree")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT,
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", pipeline_commit, head],
        cwd=REPOSITORY_ROOT,
    ).returncode:
        raise RuntimeError("control checkout is not a descendant of the merged Gate B commit")
    if subprocess.run(
        ["git", "diff", "--quiet", pipeline_commit, head, "--", str(TASK_RELATIVE)],
        cwd=REPOSITORY_ROOT,
    ).returncode:
        raise RuntimeError("reviewed Task 339 tree differs from the merged Gate B commit")
    return head


def load_full_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    digest = payload.get("manifest_digest")
    unsigned = dict(payload)
    unsigned.pop("manifest_digest", None)
    if (
        payload.get("schema_version") != FULL_SCHEMA
        or payload.get("source_revision") != SOURCE_REVISION
        or payload.get("accepted_sample_count") != EXPECTED_SAMPLE_COUNT
        or len(payload.get("records") or []) != EXPECTED_SAMPLE_COUNT
        or digest != canonical_sha256(unsigned)
    ):
        raise ValueError("Full manifest identity or cardinality differs")
    records = payload["records"]
    if [record.get("ordinal") for record in records] != list(
        range(1, EXPECTED_SAMPLE_COUNT + 1)
    ):
        raise ValueError("Full manifest ordinals are not consecutive 1..11556")
    targets = [record.get("target_episode") for record in records]
    if len(set(targets)) != EXPECTED_SAMPLE_COUNT:
        raise ValueError("Full manifest Target episodes are not unique")
    if any(
        record.get("target_episode") == record.get("reference_episode")
        or record.get("target_episode") // 550 != record.get("reference_episode") // 550
        or record.get("source_pair_quality", {}).get("pass") is not True
        or record.get("source_pair_screening", {}).get("decision") != "PASS_AUTOMATED"
        or max(
            record.get("maximum_phase_boundary_shift_frames") or 0,
            record.get("pause_frames") or 0,
        ) < 30
        for record in records
    ):
        raise ValueError("Full manifest semantic or visible-timing contract differs")
    return payload


def sample_id(ordinal: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def validate_full_identity(
    sample_root: Path,
    record: dict[str, Any],
    *,
    pipeline_commit: str,
    manifest_digest: str,
) -> dict[str, Any]:
    validate_sample_directory(sample_root, expected_commit=pipeline_commit)
    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    optional = metadata.get("optional", {})
    if (
        metadata.get("sample_id") != sample_id(record["ordinal"])
        or metadata.get("pipeline", {}).get("commit") != pipeline_commit
        or optional.get("full_manifest_digest") != manifest_digest
        or optional.get("full_output_ordinal") != record["ordinal"]
        or optional.get("target_episode") != record["target_episode"]
        or optional.get("reference_episode") != record["reference_episode"]
        or optional.get("anomaly") != record["anomaly"]
    ):
        raise ValueError(f"Full sample identity differs: {sample_root.name}")
    return metadata


def generate_one(payload: dict[str, Any]) -> dict[str, Any]:
    record = payload["record"]
    source_root = Path(payload["source_root"])
    output_root = Path(payload["output_root"])
    pipeline_commit = payload["pipeline_commit"]
    manifest_digest = payload["manifest_digest"]
    manifest_sha256 = payload["manifest_sha256"]
    source_inventory_sha256 = payload["source_inventory_sha256"]
    prompt_template = payload["prompt_template"]
    current_id = sample_id(record["ordinal"])
    sample_root = output_root / current_id
    if sample_root.exists():
        validate_full_identity(
            sample_root, record,
            pipeline_commit=pipeline_commit,
            manifest_digest=manifest_digest,
        )
        return {"sample_id": current_id, "status": "resumed"}

    temporary_parent = Path(tempfile.mkdtemp(prefix=f".{current_id}-", dir=output_root))
    temporary = temporary_parent / current_id
    reference_root = temporary / "reference"
    reference_root.mkdir(parents=True)
    work_root = temporary_parent / "frames"
    target_frames = work_root / "target"
    reference_frames = work_root / "reference"
    input_frames = work_root / "input"
    try:
        target_source = source_root / record["target_video_file"]
        reference_source = source_root / record["reference_video_file"]
        _extract_frames(
            target_source, target_frames,
            record["target_start_seconds"], record["target_frames"],
        )
        _extract_frames(
            reference_source, reference_frames,
            record["reference_start_seconds"], record["reference_frames"],
        )
        input_frames.mkdir(parents=True)
        mapping = build_mapping(record)
        source_files = sorted(target_frames.glob("*.png"))
        for output_index, source_index in enumerate(mapping, 1):
            os.symlink(
                source_files[source_index].resolve(),
                input_frames / f"{output_index:06d}.png",
            )
        target_path = temporary / "target_video.mp4"
        input_path = temporary / "input_video.mp4"
        reference_path = reference_root / REFERENCE_NAME
        _encode_frames(target_frames / "%06d.png", target_path, record["target_frames"])
        _encode_frames(input_frames / "%06d.png", input_path, record["target_frames"])
        _encode_frames(
            reference_frames / "%06d.png", reference_path, record["reference_frames"]
        )
        shutil.rmtree(work_root)
        prompt = prompt_template.format(
            task_description=record["target_task_text"],
            anomaly_description=record["anomaly_description"],
        )
        (temporary / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        input_probe = probe_video(input_path)
        target_probe = probe_video(target_path)
        reference_probe = probe_video(reference_path)
        _validate_delivery(input_probe, frames=record["target_frames"])
        _validate_delivery(target_probe, frames=record["target_frames"])
        _validate_delivery(reference_probe, frames=record["reference_frames"])
        if _media_properties(input_probe) != _media_properties(target_probe):
            raise ValueError("Input/Target media properties differ")
        metadata = _metadata(
            record=record,
            sample_id=current_id,
            commit=pipeline_commit,
            mapping=mapping,
            input_probe=input_probe,
            target_probe=target_probe,
            reference_probe=reference_probe,
            reference_path=reference_path,
            source_video=target_source,
            selection_sha256=manifest_sha256,
            source_inventory_sha256=source_inventory_sha256,
        )
        metadata["optional"].update({
            "full_manifest_digest": manifest_digest,
            "full_output_ordinal": record["ordinal"],
            "full_candidate_episode_count": 27_500,
            "full_accepted_sample_count": EXPECTED_SAMPLE_COUNT,
            "full_policy": "strict-semantic-max-v5",
        })
        metadata["identity"]["sample_fingerprint"] = "0" * 64
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        validate_full_identity(
            temporary, record,
            pipeline_commit=pipeline_commit,
            manifest_digest=manifest_digest,
        )
        if sample_root.exists():
            raise FileExistsError(f"sample appeared during generation: {sample_root}")
        temporary.rename(sample_root)
        temporary_parent.rmdir()
        return {"sample_id": current_id, "status": "created"}
    except Exception:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        raise


def verify_sources(
    records: list[dict[str, Any]],
    *,
    source_root: Path,
    source_inventory: dict[str, Any],
) -> list[dict[str, Any]]:
    inventory_by_path = {item["path"]: item for item in source_inventory["objects"]}
    wanted = sorted({
        record[key]
        for record in records
        for key in ("target_video_file", "reference_video_file")
    })
    verified = []
    for relative in wanted:
        expected = inventory_by_path.get(relative)
        path = source_root / relative
        if (
            expected is None
            or not path.is_file()
            or path.stat().st_size != expected["bytes"]
            or sha256_file(path) != expected["sha256"]
        ):
            raise ValueError(f"Full source identity differs: {relative}")
        verified.append({
            "path": relative,
            "bytes": expected["bytes"],
            "sha256": expected["sha256"],
        })
    return verified


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--record-ordinal",
        type=int,
        action="append",
        default=[],
        help="diagnostic-only: generate only these ordinals from the selected shard",
    )
    parser.add_argument("--generation-report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 <= args.shard_index < args.shard_count or args.workers < 1:
        raise ValueError("invalid shard or worker configuration")
    control_commit = verify_reviewed_checkout(args.pipeline_commit)
    manifest = load_full_manifest(args.manifest)
    source_inventory = json.loads(args.source_inventory.read_text(encoding="utf-8"))
    source_inventory_sha256 = sha256_file(args.source_inventory)
    if (
        source_inventory.get("revision") != SOURCE_REVISION
        or manifest["source_inventory_sha256"] != source_inventory_sha256
    ):
        raise ValueError("source inventory differs from Full manifest")
    records = [
        record for record in manifest["records"]
        if (record["ordinal"] - 1) % args.shard_count == args.shard_index
    ]
    diagnostic_ordinals = sorted(set(args.record_ordinal))
    if diagnostic_ordinals:
        available = {record["ordinal"] for record in records}
        missing = sorted(set(diagnostic_ordinals) - available)
        if missing:
            raise ValueError(
                f"diagnostic ordinal is not in the selected shard: {missing[0]}"
            )
        records = [
            record for record in records if record["ordinal"] in diagnostic_ordinals
        ]
    expected_ids = {sample_id(record["ordinal"]) for record in manifest["records"]}
    args.output_root.mkdir(parents=True, exist_ok=True)
    unexpected = sorted(
        path.name for path in args.output_root.iterdir()
        if path.is_dir() and not path.name.startswith(".") and path.name not in expected_ids
    )
    if unexpected:
        raise ValueError(f"unexpected Full output directory: {unexpected[0]}")
    verified_sources = verify_sources(
        records, source_root=args.source_root, source_inventory=source_inventory
    )
    common = {
        "source_root": str(args.source_root),
        "output_root": str(args.output_root),
        "pipeline_commit": args.pipeline_commit,
        "manifest_digest": manifest["manifest_digest"],
        "manifest_sha256": sha256_file(args.manifest),
        "source_inventory_sha256": source_inventory_sha256,
        "prompt_template": (TASK_ROOT / "prompt_v1.txt").read_text(encoding="utf-8").strip(),
    }
    payloads = [{"record": record, **common} for record in records]
    if args.workers == 1:
        results = [generate_one(payload) for payload in payloads]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(generate_one, payloads))
    counts = Counter(result["status"] for result in results)
    report: dict[str, Any] = {
        "schema_version": "task-339-full-local-generation-shard/1",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "pipeline_commit": args.pipeline_commit,
        "control_commit": control_commit,
        "source_revision": SOURCE_REVISION,
        "manifest_digest": manifest["manifest_digest"],
        "manifest_sha256": sha256_file(args.manifest),
        "source_inventory_sha256": source_inventory_sha256,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "execution_scope": (
            "diagnostic-selected-records" if diagnostic_ordinals else "formal-full-shard"
        ),
        "diagnostic_only": bool(diagnostic_ordinals),
        "selected_record_ordinals": diagnostic_ordinals,
        "expected_shard_sample_count": len(records),
        "created_this_invocation": counts["created"],
        "verified_existing_samples": counts["resumed"],
        "verified_source_files": verified_sources,
        "write_policy": "atomic-create-missing-never-overwrite",
        "pass": len(results) == len(records),
    }
    unsigned = dict(report)
    report["report_digest"] = canonical_sha256(unsigned)
    write_new_json(args.generation_report, report)
    print(json.dumps({
        "status": "PASS",
        "shard": f"{args.shard_index}/{args.shard_count}",
        "expected": len(records),
        "created": counts["created"],
        "resumed": counts["resumed"],
        "report_digest": report["report_digest"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

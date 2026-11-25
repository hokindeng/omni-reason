#!/usr/bin/env python3
"""Plan or stage exact version-pinned Task 282 source MP4s from canonical Raw S3."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.annotations import load_candidate_inventory
from src.pipeline.pipeline import select_candidates
from src.pipeline.source import canonical_sha256

BUCKET = "__OMNI_TV2V_BUCKET__"
DIGEST_LINE = re.compile(r'^  "candidate_inventory_sha256": "([0-9a-f]{64})",?$')


@dataclass(frozen=True)
class SourceSelection:
    index: int
    sample_id: str
    participant_id: str
    video_id: str


def inventory_digest_without_loading(path: Path) -> str:
    matches: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            match = DIGEST_LINE.fullmatch(line.rstrip("\n"))
            if match:
                matches.append(match.group(1))
    if len(matches) != 1:
        raise ValueError("candidate inventory must contain one root SHA-256 field")
    return matches[0]


def load_selection_manifest(
    path: Path,
    *,
    candidate_inventory_sha256: str,
) -> list[SourceSelection]:
    value = json.loads(path.read_text(encoding="utf-8"))
    digest = value.get("selection_sha256") if isinstance(value, dict) else None
    digest_input = dict(value) if isinstance(value, dict) else {}
    digest_input.pop("selection_sha256", None)
    if not isinstance(digest, str) or canonical_sha256(digest_input) != digest:
        raise ValueError("selection manifest SHA-256 mismatch")
    if (
        value.get("schema_version") != "task282-gate-b-selection/3"
        or value.get("candidate_inventory_sha256") != candidate_inventory_sha256
    ):
        raise ValueError("selection manifest identity mismatch")
    rows = value.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError("selection manifest contains no samples")
    selected = [
        SourceSelection(
            index=int(row["candidate_index"]),
            sample_id=str(row["sample_id"]),
            participant_id=str(row["participant_id"]),
            video_id=str(row["video_id"]),
        )
        for row in rows
    ]
    if len({item.index for item in selected}) != len(selected):
        raise ValueError("selection manifest contains duplicate candidate indexes")
    return sorted(selected, key=lambda item: item.index)


def load_source_plan(
    path: Path,
    *,
    candidate_inventory_sha256: str,
) -> tuple[list[dict[str, Any]], list[int], list[str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    digest = value.get("source_plan_sha256") if isinstance(value, dict) else None
    digest_input = dict(value) if isinstance(value, dict) else {}
    digest_input.pop("source_plan_sha256", None)
    if not isinstance(digest, str) or canonical_sha256(digest_input) != digest:
        raise ValueError("source plan SHA-256 mismatch")
    if (
        value.get("schema_version") != "task282-source-plan/1"
        or value.get("candidate_inventory_sha256") != candidate_inventory_sha256
        or value.get("applied") is not False
    ):
        raise ValueError("source plan identity mismatch")
    records = value.get("objects")
    selection = value.get("selection")
    if (
        not isinstance(records, list)
        or not records
        or not isinstance(selection, dict)
        or not isinstance(selection.get("candidate_indices"), list)
        or not isinstance(selection.get("sample_ids"), list)
    ):
        raise ValueError("source plan is incomplete")
    return (
        records,
        [int(index) for index in selection["candidate_indices"]],
        [str(sample_id) for sample_id in selection["sample_ids"]],
    )


def non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def write_new(path: Path, value: object) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") == payload:
            return
        raise FileExistsError(f"refusing to overwrite different inventory: {path}")
    path.write_text(payload, encoding="utf-8")


def hash_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def s3_etag(path: Path, expected_etag: str, *, part_size: int = 8 * 1024 * 1024) -> str:
    """Recompute the canonical Raw uploader's single/multipart S3 ETag."""
    if "-" not in expected_etag:
        digest = hashlib.md5(usedforsecurity=False)
        with path.open("rb") as handle:
            while chunk := handle.read(part_size):
                digest.update(chunk)
        return digest.hexdigest()
    _, count_text = expected_etag.rsplit("-", 1)
    expected_parts = int(count_text)
    part_digests: list[bytes] = []
    with path.open("rb") as handle:
        while chunk := handle.read(part_size):
            part_digests.append(hashlib.md5(chunk, usedforsecurity=False).digest())
    combined = hashlib.md5(b"".join(part_digests), usedforsecurity=False).hexdigest()
    return (
        f"{combined}-{len(part_digests)}" if len(part_digests) == expected_parts else ""
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument(
        "--selection-manifest",
        type=Path,
        help=(
            "Memory-bounded Gate B selection produced by "
            "select_validation_candidates.py"
        ),
    )
    parser.add_argument(
        "--source-plan",
        type=Path,
        help="Apply the exact immutable plan from a previous read-only invocation",
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=non_negative)
    selection.add_argument(
        "--sample-index", type=non_negative, action="append", default=[]
    )
    parser.add_argument("--aws-profile")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    selection_modes = sum(
        (
            args.selection_manifest is not None,
            args.source_plan is not None,
            args.num_samples is not None or bool(args.sample_index),
        )
    )
    if selection_modes > 1:
        parser.error(
            "--source-plan, --selection-manifest, and direct selection are "
            "mutually exclusive"
        )
    if args.source_plan is not None and not args.apply:
        parser.error("--source-plan is valid only with --apply")

    candidate_inventory_path = args.candidate_inventory.resolve()
    candidate_inventory_sha256 = inventory_digest_without_loading(
        candidate_inventory_path
    )
    planned_records: list[dict[str, Any]] | None = None
    if args.source_plan is not None:
        planned_records, selected_indices, selected_sample_ids = load_source_plan(
            args.source_plan.resolve(),
            candidate_inventory_sha256=candidate_inventory_sha256,
        )
    elif args.selection_manifest is not None:
        selected = load_selection_manifest(
            args.selection_manifest.resolve(),
            candidate_inventory_sha256=candidate_inventory_sha256,
        )
    else:
        inventory, candidates = load_candidate_inventory(candidate_inventory_path)
        if inventory["candidate_inventory_sha256"] != candidate_inventory_sha256:
            raise ValueError("candidate inventory root digest readback mismatch")
        selected_candidates = select_candidates(
            candidates,
            num_samples=args.num_samples,
            selected_indexes=args.sample_index,
        )
        selected = [
            SourceSelection(
                index=candidate.index,
                sample_id=candidate.sample_id,
                participant_id=candidate.participant_id,
                video_id=candidate.video_id,
            )
            for candidate in selected_candidates
        ]
    if planned_records is None:
        selected_indices = [candidate.index for candidate in selected]
        selected_sample_ids = [candidate.sample_id for candidate in selected]
        unique = {candidate.video_id: candidate for candidate in selected}
    session = (
        boto3.Session(profile_name=args.aws_profile)
        if args.aws_profile
        else boto3.Session()
    )
    client = session.client("s3")
    raw_root = args.raw_root.resolve()
    raw_root.mkdir(parents=True, exist_ok=True)
    if planned_records is None:
        planned_records = []
        for video_id in sorted(unique):
            candidate = unique[video_id]
            relative_path = f"{candidate.participant_id}/videos/{video_id}.MP4"
            s3_key = (
                f"raw/taxonomy/Task_18_cooking_next/EPIC-KITCHENS-100/{relative_path}"
            )
            head = client.head_object(Bucket=BUCKET, Key=s3_key)
            version_id = head.get("VersionId")
            if not version_id:
                raise ValueError(f"canonical Raw object has no VersionId: {s3_key}")
            planned_records.append(
                {
                    "video_id": video_id,
                    "participant_id": candidate.participant_id,
                    "relative_path": relative_path,
                    "s3_uri": f"s3://{BUCKET}/{s3_key}",
                    "s3_key": s3_key,
                    "version_id": version_id,
                    "etag": str(head.get("ETag") or "").strip('"'),
                    "size_bytes": int(head["ContentLength"]),
                }
            )

    records: list[dict[str, Any]] = []
    expected_plan_fields = {
        "video_id",
        "participant_id",
        "relative_path",
        "s3_uri",
        "s3_key",
        "version_id",
        "etag",
        "size_bytes",
    }
    for planned in planned_records:
        if not isinstance(planned, dict) or set(planned) != expected_plan_fields:
            raise ValueError("source plan object has unexpected fields")
        record = dict(planned)
        video_id = record["video_id"]
        relative_path = record["relative_path"]
        s3_key = record["s3_key"]
        version_id = record["version_id"]
        if record["s3_uri"] != f"s3://{BUCKET}/{s3_key}":
            raise ValueError("source plan URI/key mismatch")
        if args.apply:
            exact_head = client.head_object(
                Bucket=BUCKET,
                Key=s3_key,
                VersionId=version_id,
            )
            if (
                int(exact_head["ContentLength"]) != record["size_bytes"]
                or str(exact_head.get("ETag") or "").strip('"') != record["etag"]
            ):
                raise ValueError(f"exact planned source version changed: {video_id}")
            destination = (raw_root / relative_path).resolve()
            try:
                destination.relative_to(raw_root)
            except ValueError as error:
                raise ValueError("destination escapes Raw root") from error
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if (
                    not destination.is_file()
                    or destination.is_symlink()
                    or destination.stat().st_size != record["size_bytes"]
                    or s3_etag(destination, record["etag"]) != record["etag"]
                ):
                    raise FileExistsError(
                        "refusing to overwrite source not matching exact S3 ETag: "
                        f"{destination}"
                    )
                record["sha256"] = hash_file(destination)
                records.append(record)
                continue
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{video_id}.", suffix=".part", dir=str(destination.parent)
            )
            os.close(descriptor)
            temporary = Path(temporary_name)
            try:
                command = [
                    "aws",
                    "s3api",
                    "get-object",
                    "--bucket",
                    BUCKET,
                    "--key",
                    s3_key,
                    "--version-id",
                    version_id,
                    str(temporary),
                ]
                if args.aws_profile:
                    command[1:1] = ["--profile", args.aws_profile]
                subprocess_environment = os.environ.copy()
                subprocess_environment.pop("PYTHONPATH", None)
                subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    text=True,
                    env=subprocess_environment,
                )
                observed_size = temporary.stat().st_size
                if observed_size != record["size_bytes"]:
                    raise ValueError(f"source readback size mismatch: {video_id}")
                record["sha256"] = hash_file(temporary)
                os.rename(temporary, destination)
            finally:
                if temporary.exists():
                    temporary.unlink()
        records.append(record)

    result: dict[str, Any] = {
        "schema_version": "task282-source-inventory/1"
        if args.apply
        else "task282-source-plan/1",
        "task": {
            "id": "Task_282",
            "name": "action_prediction_overlay",
            "modality": "v2v",
        },
        "candidate_inventory_sha256": candidate_inventory_sha256,
        "selection": {
            "candidate_indices": selected_indices,
            "sample_ids": selected_sample_ids,
        },
        "source_video_count": len(records),
        "source_bytes": sum(record["size_bytes"] for record in records),
        "objects": records,
    }
    if not args.apply:
        result["applied"] = False
        result["transfer_states"] = {}
    digest_field = "source_inventory_sha256" if args.apply else "source_plan_sha256"
    result[digest_field] = canonical_sha256(result)
    write_new(args.output.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        subprocess.CalledProcessError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

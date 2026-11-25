#!/usr/bin/env python3
"""Build the complete Task 586 census from pinned mirror metadata."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import boto3


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.models import Candidate  # noqa: E402


SPLITS = ("train", "val", "test")
# The pinned continuous-video mirror omits 1,510 otherwise duration-eligible
# training annotations.  The census is therefore bounded by both the annotation
# interval contract and actual source availability at the pinned revision.
EXPECTED_ELIGIBLE = {"train": 24384, "val": 1477, "test": 1910}
BUCKET = "__OMNI_TV2V_BUCKET__"
ANNOTATION_PREFIX = (
    "raw/taxonomy/Task_8_sign_language_recognition_subtitling/How2Sign/text/"
)
ANNOTATION_KEYS = {
    "train": ANNOTATION_PREFIX + "csv_1dUHSoefk9OxKJnHrHPX--I4tpm9QD0ok",
    "val": ANNOTATION_PREFIX + "csv_1Vpag7VPfdTCCJSao8Pz14rlPfekRMggI",
    "test": ANNOTATION_PREFIX + "csv_1AgwBZW26kFHS4CWNMQTCMPGkBPkH3qCu",
}
REQUIRED_COLUMNS = {
    "VIDEO_ID",
    "VIDEO_NAME",
    "SENTENCE_ID",
    "SENTENCE_NAME",
    "START_REALIGNED",
    "END_REALIGNED",
    "SENTENCE",
}


def canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def verify_mirror_index(manifest: dict[str, Any]) -> None:
    claimed = str(manifest.get("index_content_sha256", ""))
    unsigned = dict(manifest)
    unsigned.pop("index_content_sha256", None)
    actual = hashlib.sha256(canonical_json(unsigned)).hexdigest()
    if not claimed or actual != claimed:
        raise ValueError("mirror index content digest mismatch")
    if manifest.get("schema_version") != "task586-how2sign-mirror-index/1":
        raise ValueError("unsupported mirror index schema")


def source_index(manifest: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for shard in manifest["shards"]:
        split = str(shard["split"])
        for member in shard["members"]:
            key = (split, str(member["video_id"]))
            if key in result:
                raise ValueError(f"duplicate continuous source: {key}")
            result[key] = {
                "source_archive_path": str(shard["path"]),
                "source_archive_size": int(shard["size"]),
                "source_archive_git_oid": str(shard["git_oid"]),
                "source_member": str(member["member"]),
                "source_member_size": int(member["size"]),
                "source_member_crc32": str(member["crc32"]),
            }
    return result


def annotation_index(s3) -> dict[str, dict[str, Any]]:
    result = {}
    for split, key in ANNOTATION_KEYS.items():
        response = s3.get_object(Bucket=BUCKET, Key=key)
        body = response["Body"].read()
        result[split] = {
            "s3_key": key,
            "s3_uri": f"s3://{BUCKET}/{key}",
            "version_id": str(response["VersionId"]),
            "size": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "body": body,
        }
    return result


def load_annotation_rows(s3, item: dict[str, Any]) -> list[dict[str, str]]:
    body = item["body"]
    if len(body) != int(item["size"]):
        raise ValueError("annotation size mismatch")
    if hashlib.sha256(body).hexdigest() != str(item["sha256"]):
        raise ValueError("annotation SHA-256 mismatch")
    reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig")), delimiter="\t")
    if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
        raise ValueError(f"annotation columns mismatch: {reader.fieldnames}")
    return list(reader)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rejections-output", type=Path, required=True)
    args = parser.parse_args()

    config = DEFAULT_CONFIG
    config.validate()
    manifest = json.loads(args.mirror_index.read_text(encoding="utf-8"))
    verify_mirror_index(manifest)
    sources = source_index(manifest)
    s3 = boto3.client("s3", region_name="us-east-2")
    annotations = annotation_index(s3)
    accepted_rows: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    source_rows = Counter()

    for split in SPLITS:
        annotation = annotations[split]
        rows = load_annotation_rows(s3, annotation)
        source_rows[split] = len(rows)
        for source_ordinal, row in enumerate(rows):
            video_id = row["VIDEO_NAME"].strip()
            reason = None
            try:
                start = Decimal(row["START_REALIGNED"].strip())
                end = Decimal(row["END_REALIGNED"].strip())
            except Exception:
                reason = "invalid_boundary"
                start = Decimal(0)
                end = Decimal(0)
            duration = end - start
            source = sources.get((split, video_id))
            if reason is None and duration <= 0:
                reason = "nonpositive_duration"
            elif reason is None and duration < Decimal(str(config.minimum_duration_seconds)):
                reason = "duration_below_minimum"
            elif reason is None and duration > Decimal(str(config.maximum_duration_seconds)):
                reason = "duration_above_maximum"
            elif reason is None and source is None:
                reason = "continuous_source_missing"
            if reason is not None:
                rejections.append(
                    {
                        "split": split,
                        "source_ordinal": source_ordinal,
                        "sentence_name": row["SENTENCE_NAME"].strip(),
                        "video_id": video_id,
                        "reason": reason,
                    }
                )
                continue
            target_frames = int(
                (duration * config.fps).to_integral_value(rounding=ROUND_HALF_UP)
            )
            if target_frames < 2:
                raise ValueError("eligible candidate has fewer than two Target frames")
            accepted_rows.append(
                {
                    "split": split,
                    "video_id": video_id,
                    "sentence_id": row["SENTENCE_ID"].strip(),
                    "sentence_name": row["SENTENCE_NAME"].strip(),
                    "start_seconds": float(start),
                    "end_seconds": float(end),
                    "sentence": row["SENTENCE"],
                    "target_frames": target_frames,
                    "split_frame": target_frames // 2,
                    "annotation_s3_uri": str(annotation["s3_uri"]),
                    "annotation_version_id": str(annotation["version_id"]),
                    "annotation_sha256": str(annotation["sha256"]),
                    **source,
                }
            )

    accepted_rows.sort(
        key=lambda row: (
            SPLITS.index(str(row["split"])),
            str(row["video_id"]),
            float(row["start_seconds"]),
            str(row["sentence_name"]),
        )
    )
    candidates = [Candidate(index=index, **row) for index, row in enumerate(accepted_rows)]
    observed = Counter(candidate.split for candidate in candidates)
    if dict(observed) != EXPECTED_ELIGIBLE:
        raise RuntimeError(
            f"eligible census drift: {dict(observed)} != {EXPECTED_ELIGIBLE}"
        )
    sentence_names = [candidate.sentence_name for candidate in candidates]
    if len(sentence_names) != len(set(sentence_names)):
        raise RuntimeError("SENTENCE_NAME is not globally unique")

    payload = {
        "schema_version": "task586-candidate-inventory/1",
        "task_id": config.task_id,
        "pipeline_version": config.pipeline_version,
        "mirror_index_sha256": hashlib.sha256(args.mirror_index.read_bytes()).hexdigest(),
        "candidate_order": (
            "split train,val,test; VIDEO_NAME lexical; START_REALIGNED numeric; "
            "SENTENCE_NAME lexical"
        ),
        "eligibility": {
            "minimum_duration_seconds": config.minimum_duration_seconds,
            "maximum_duration_seconds": config.maximum_duration_seconds,
            "target_fps": config.fps,
        },
        "source_rows": dict(source_rows),
        "eligible_by_split": dict(observed),
        "candidate_count": len(candidates),
        "candidates": [candidate.to_dict() for candidate in candidates],
    }
    payload["inventory_content_sha256"] = hashlib.sha256(
        canonical_json(payload)
    ).hexdigest()
    rejection_payload = {
        "schema_version": "task586-candidate-rejections/1",
        "task_id": config.task_id,
        "rejection_count": len(rejections),
        "reason_counts": dict(Counter(row["reason"] for row in rejections)),
        "rejections": rejections,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.rejections_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_json(payload))
    args.rejections_output.write_bytes(canonical_json(rejection_payload))
    print(
        json.dumps(
            {
                "status": "PASS",
                "candidate_count": len(candidates),
                "eligible_by_split": dict(observed),
                "rejection_count": len(rejections),
                "inventory_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

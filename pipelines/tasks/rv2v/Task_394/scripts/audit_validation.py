#!/usr/bin/env python3
"""Seal complete, create-only local evidence for Task 394 Gate B Validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_RELATIVE_ROOT = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(TASK_ROOT / "src"))

from core.base import validate_sample_directory  # noqa: E402
from pipeline.config import (  # noqa: E402
    FRAME_COUNT,
    FPS,
    HEIGHT,
    PROMPT,
    REFERENCE_PATH,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)
from pipeline.media import probe_video, sha256_file  # noqa: E402
from tools.rv2v_stage import git_tree_digest  # noqa: E402

SCHEMA = "task394-rv2v-validation-audit/1"
PAYLOAD_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    REFERENCE_PATH,
)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def create_only(path: Path, payload: bytes) -> str:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different audit: {path}")
        return "verified-existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.link(temporary, path)
        return "written"
    finally:
        temporary.unlink(missing_ok=True)


def validation_run_id(value: dict[str, Any]) -> str:
    identity = {
        "schema_version": value["schema_version"],
        "task": {
            "id": value["task"]["id"],
            "name": value["task"]["name"],
        },
        "producing_commit": value["producing_commit"],
        "selection_sha256": value["selection"]["selection_sha256"],
        "sample_payloads": [
            {"sample_id": row["sample_id"], "files": row["files"]}
            for row in value["samples"]
        ],
    }
    return digest_json(identity)


def ffmpeg_version() -> str:
    import imageio_ffmpeg

    executable = imageio_ffmpeg.get_ffmpeg_exe()
    return subprocess.run(
        [executable, "-version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]


def validate_audit(value: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "status",
        "task",
        "producing_commit",
        "task_tree_sha256",
        "source",
        "selection",
        "environment",
        "data",
        "coverage",
        "samples",
        "automated_checks",
        "validation_run_id",
        "audit_sha256",
    }
    if set(value) != required or value["schema_version"] != SCHEMA:
        raise ValueError("Validation audit fields or schema differ")
    if value["status"] != "formal-validation":
        raise ValueError("Validation audit is not formal")
    if value["task"] != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": "rv2v",
        "work_type": "pipeline",
    }:
        raise ValueError("Validation audit Task identity differs")
    samples = value["samples"]
    if len(samples) != 8 or len({row["sample_id"] for row in samples}) != 8:
        raise ValueError("Validation audit must contain eight unique samples")
    data = value["data"]
    expected = {
        "sample_count": 8,
        "core_object_count": 32,
        "reference_object_count": 8,
        "payload_object_count": 40,
    }
    if any(data.get(key) != count for key, count in expected.items()):
        raise ValueError("Validation audit object counts differ")
    if not isinstance(data.get("payload_bytes"), int) or data["payload_bytes"] <= 0:
        raise ValueError("Validation audit byte count is invalid")
    if value["validation_run_id"] != validation_run_id(value):
        raise ValueError("Validation run identity differs")
    unsigned = {key: item for key, item in value.items() if key != "audit_sha256"}
    if value["audit_sha256"] != digest_json(unsigned):
        raise ValueError("Validation audit digest differs")


def build_audit(
    *,
    selection_path: Path,
    validation_root: Path,
    source_uri_prefix: str,
    pipeline_commit: str,
) -> dict[str, Any]:
    selection_payload = selection_path.read_bytes()
    selection = json.loads(selection_payload.decode("utf-8"))
    candidates = selection["candidates"]
    if len(candidates) != 8 or selection["coverage_unit_count"] != 8:
        raise ValueError("Gate B selection scale differs")
    expected_ids = [row["sample_id"] for row in candidates]
    observed = sorted(validation_root.iterdir(), key=lambda path: path.name)
    if any(not path.is_dir() for path in observed):
        raise ValueError("Validation root contains a non-directory entry")
    if [path.name for path in observed] != sorted(expected_ids):
        raise ValueError("Validation sample inventory differs from selection")

    samples: list[dict[str, Any]] = []
    payload_bytes = 0
    for candidate in candidates:
        sample_id = candidate["sample_id"]
        root = validation_root / sample_id
        validate_sample_directory(root, expected_commit=pipeline_commit)
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        expected_uri = source_uri_prefix.rstrip("/") + "/" + candidate["sequence"] + "/"
        if metadata["source"]["uri"] != expected_uri:
            raise ValueError(f"source URI differs: {sample_id}")
        if (root / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"Prompt differs: {sample_id}")
        media = {
            "input": probe_video(root / "input_video.mp4"),
            "target": probe_video(root / "target_video.mp4"),
            "reference": probe_video(root / REFERENCE_PATH),
        }
        required_media = {
            "width": WIDTH,
            "height": HEIGHT,
            "fps": float(FPS),
            "num_frames": FRAME_COUNT,
        }
        if any(item != required_media for item in media.values()):
            raise ValueError(f"media contract differs: {sample_id}")
        files = {relative: file_identity(root / relative) for relative in PAYLOAD_FILES}
        payload_bytes += sum(item["bytes"] for item in files.values())
        samples.append(
            {
                "ordinal": candidate["ordinal"],
                "sample_id": sample_id,
                "source_sample_id": candidate["source_sample_id"],
                "sequence": candidate["sequence"],
                "family": candidate["family"],
                "split": candidate["split"],
                "files": files,
                "media": media,
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                "raw_verification_sha256": metadata["optional"]["raw_identities"][
                    "raw_verification_sha256"
                ],
            }
        )

    data = {
        "sample_count": 8,
        "core_object_count": 32,
        "reference_object_count": 8,
        "payload_object_count": 40,
        "payload_bytes": payload_bytes,
    }
    report: dict[str, Any] = {
        "schema_version": SCHEMA,
        "status": "formal-validation",
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "rv2v",
            "work_type": "pipeline",
        },
        "producing_commit": pipeline_commit,
        "task_tree_sha256": git_tree_digest(
            REPOSITORY_ROOT, pipeline_commit, TASK_RELATIVE_ROOT
        ),
        "source": {
            "dataset": "DSEC Train",
            "uri_prefix": source_uri_prefix,
            "source_sequences": sorted({row["sequence"] for row in candidates}),
        },
        "selection": {
            "file_bytes": len(selection_payload),
            "file_sha256": hashlib.sha256(selection_payload).hexdigest(),
            "selection_sha256": selection["selection_sha256"],
            "ordinals": [row["ordinal"] for row in candidates],
            "sample_ids": expected_ids,
        },
        "environment": {
            "python": sys.version.split()[0],
            "ffmpeg": ffmpeg_version(),
            "tools": {"task394-pipeline": "0.1.0"},
        },
        "data": data,
        "coverage": [
            {
                "stratum": f"split:{split}",
                "sample_ids": [row["sample_id"] for row in samples if row["split"] == split],
            }
            for split in ("train", "validation", "test")
        ],
        "samples": samples,
        "automated_checks": [
            {
                "id": "complete-frozen-selection",
                "status": "PASS",
                "evidence": {"sample_ids": expected_ids},
            },
            {
                "id": "complete-five-part-readback",
                "status": "PASS",
                "evidence": data,
            },
            {
                "id": "stereo-disparity-media-contract",
                "status": "PASS",
                "evidence": required_media,
            },
        ],
        "validation_run_id": "",
        "audit_sha256": "",
    }
    report["validation_run_id"] = validation_run_id(report)
    report["audit_sha256"] = digest_json(
        {key: item for key, item in report.items() if key != "audit_sha256"}
    )
    validate_audit(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--source-uri-prefix", required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    if not args.source_uri_prefix.startswith("s3://__OMNI_RV2V_BUCKET__/raw/taxonomy/"):
        parser.error("source URI prefix must use registered __OMNI_RV2V_BUCKET__ Raw")
    report = build_audit(
        selection_path=args.selection,
        validation_root=args.validation_root,
        source_uri_prefix=args.source_uri_prefix,
        pipeline_commit=args.pipeline_commit,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2).encode() + b"\n"
    status = create_only(args.evidence, payload)
    print(
        json.dumps(
            {
                "status": status,
                "validation_run_id": report["validation_run_id"],
                "audit_sha256": report["audit_sha256"],
                **report["data"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

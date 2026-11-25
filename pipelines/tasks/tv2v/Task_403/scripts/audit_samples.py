#!/usr/bin/env python3
"""Audit Task 403 four-file media, metadata, uniqueness, and reproduction."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import validate_metadata_set  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    DATASET,
    EXPECTED_SCENES,
    PROMPT,
    SAMPLE_FRAMES,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.sample_io import FOUR_FILES, validate_sample  # noqa: E402
from src.pipeline.source import sha256_file  # noqa: E402


SAMPLE_RE = re.compile(
    rf"^{re.escape(TASK_ID)}_{re.escape(TASK_NAME)}_(\d{{9}})$"
)


def full_commit(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", value) is None:
        raise argparse.ArgumentTypeError("must be a full lowercase commit SHA")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", type=full_commit, required=True)
    parser.add_argument("--reproduction-root", type=Path)
    parser.add_argument("--require-continuous-from-zero", action="store_true")
    parser.add_argument("--audit-output", type=Path, required=True)
    return parser.parse_args()


def sample_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        raise ValueError(f"output root is absent: {root}")
    result = []
    for path in root.iterdir():
        match = SAMPLE_RE.fullmatch(path.name)
        if not path.is_dir() or match is None:
            raise ValueError(f"unexpected Task 403 output entry: {path}")
        result.append(path)
    result.sort(key=lambda path: int(SAMPLE_RE.fullmatch(path.name).group(1)))
    if not result:
        raise ValueError("Task 403 output is empty")
    return result


def main() -> None:
    args = parse_args()
    if args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.audit_output}")
    directories = sample_dirs(args.output_root)
    ordinals = [int(SAMPLE_RE.fullmatch(path.name).group(1)) for path in directories]
    if max(ordinals) >= EXPECTED_SCENES or len(ordinals) != len(set(ordinals)):
        raise ValueError("Task 403 sample ordinals differ")
    if args.require_continuous_from_zero and ordinals != list(range(len(ordinals))):
        raise ValueError("Task 403 Full sample IDs are not continuous from zero")
    metadata_audit = validate_metadata_set(
        [path / "metadata.json" for path in directories],
        expected_commit=args.expected_commit,
        require_1_2=True,
    )
    rows = []
    fingerprints: set[str] = set()
    source_ids: set[str] = set()
    total_bytes = 0
    for path in directories:
        input_facts, target_facts, metadata = validate_sample(
            path,
            expected_prompt=PROMPT,
            expected_metadata=None,
            expected_commit=args.expected_commit,
        )
        optional = metadata["optional"]
        frame_window = optional.get("frame_window", {})
        match = SAMPLE_RE.fullmatch(path.name)
        if (
            metadata["task"]
            != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
            or metadata["source"]["dataset"] != DATASET
            or frame_window.get("frame_count") != SAMPLE_FRAMES
            or frame_window.get("last_frame_id")
            - frame_window.get("first_frame_id")
            + 1
            != SAMPLE_FRAMES
            or optional.get("candidate_index") != int(match.group(1))
        ):
            raise ValueError(f"Task 403 source/window metadata differs: {path}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints or source_id in source_ids:
            raise ValueError("Task 403 fingerprint/source identity is not unique")
        fingerprints.add(fingerprint)
        source_ids.add(source_id)
        files = {
            name: {
                "bytes": (path / name).stat().st_size,
                "sha256": sha256_file(path / name),
            }
            for name in FOUR_FILES
        }
        total_bytes += sum(int(item["bytes"]) for item in files.values())
        if args.reproduction_root is not None:
            reproduction = args.reproduction_root / path.name
            if tuple(sorted(item.name for item in reproduction.iterdir())) != tuple(sorted(FOUR_FILES)):
                raise ValueError(f"Task 403 reproduction four-file set differs: {reproduction}")
            for name in FOUR_FILES:
                if sha256_file(reproduction / name) != files[name]["sha256"]:
                    raise ValueError(f"Task 403 reproduction bytes differ: {path.name}/{name}")
        rows.append(
            {
                "sample_id": path.name,
                "source_id": source_id,
                "sample_fingerprint": fingerprint,
                "input": input_facts.__dict__,
                "target": target_facts.__dict__,
                "files": files,
            }
        )
    sample_set_sha256 = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    audit = {
        "schema_version": "task403-sample-audit/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "expected_commit": args.expected_commit,
        "sample_count": len(rows),
        "object_count": 4 * len(rows),
        "payload_bytes": total_bytes,
        "continuous_from_zero": ordinals == list(range(len(ordinals))),
        "unique_fingerprints": len(fingerprints),
        "unique_source_ids": len(source_ids),
        "byte_identical_reproduction": args.reproduction_root is not None,
        "metadata_audit": metadata_audit,
        "sample_set_sha256": sample_set_sha256,
        "samples": rows,
    }
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    with args.audit_output.open("x", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({key: audit[key] for key in (
        "sample_count", "object_count", "payload_bytes", "unique_fingerprints",
        "unique_source_ids", "byte_identical_reproduction", "sample_set_sha256"
    )}, indent=2))


if __name__ == "__main__":
    main()

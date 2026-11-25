#!/usr/bin/env python3
"""Census every frozen train/Aria archive and record fail-closed exclusions."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
from functools import partial
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import DATASET_REVISION, OBJECT_MODEL_COUNT
from src.pipeline.hot3d import (
    Candidate,
    ClipExcluded,
    inspect_clip,
    load_glb_mesh,
    load_source_candidates,
    sha256_file,
)


def canonical_digest(document: dict) -> str:
    payload = dict(document)
    payload.pop("inventory_digest", None)
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def inspect_candidate(source_root: str, candidate: Candidate) -> tuple[dict, str | None]:
    root = Path(source_root)
    archive = root / candidate.archive_name
    entry = {
        "ordinal": candidate.ordinal,
        "clip_id": candidate.clip_id,
        "participant_id": candidate.participant_id,
        "sequence_id": candidate.sequence_id,
        "first_timestamp_ns": candidate.first_timestamp_ns,
        "last_timestamp_ns": candidate.last_timestamp_ns,
        "archive_path": candidate.archive_name,
        "archive_size": archive.stat().st_size if archive.is_file() else None,
        "archive_sha256": sha256_file(archive) if archive.is_file() else None,
        "eligible": False,
        "exclusion_reason": None,
        "exclusion_detail": None,
        "object_instance_ids": [],
        "selection_metrics": None,
    }
    try:
        facts = inspect_clip(archive, candidate)
    except (ClipExcluded, FileNotFoundError) as error:
        reason = error.reason if isinstance(error, ClipExcluded) else "missing_archive"
        entry["exclusion_reason"] = reason
        entry["exclusion_detail"] = (
            error.detail if isinstance(error, ClipExcluded) else candidate.archive_name
        )
        return entry, reason
    entry["eligible"] = True
    entry["object_instance_ids"] = list(facts.object_ids)
    entry["selection_metrics"] = facts.selection_metrics
    return entry, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    model_root = args.source_root / "object_models_eval"
    models_info_path = model_root / "models_info.json"
    models_info = json.loads(models_info_path.read_text(encoding="utf-8"))
    expected_model_ids = list(range(1, OBJECT_MODEL_COUNT + 1))
    if sorted(int(key) for key in models_info) != expected_model_ids:
        raise ValueError("object_models_eval/models_info.json does not contain IDs 1..33")
    model_entries = []
    for bop_id in expected_model_ids:
        model_path = model_root / f"obj_{bop_id:06d}.glb"
        load_glb_mesh(model_path)
        model_entries.append(
            {
                "bop_id": bop_id,
                "path": f"object_models_eval/{model_path.name}",
                "size": model_path.stat().st_size,
                "sha256": sha256_file(model_path),
            }
        )
    candidates = load_source_candidates(args.source_root)
    entries = []
    reason_counts: dict[str, int] = {}
    worker = partial(inspect_candidate, str(args.source_root))
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, (entry, reason) in enumerate(
            executor.map(worker, candidates, chunksize=1), start=1
        ):
            entries.append(entry)
            if reason is not None:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
            if index % 100 == 0 or index == len(candidates):
                print(f"inspected {index}/{len(candidates)}", file=sys.stderr)
    document = {
        "schema_version": "task315-source-inventory/1",
        "dataset_revision": DATASET_REVISION,
        "candidate_count": len(entries),
        "eligible_count": sum(bool(entry["eligible"]) for entry in entries),
        "excluded_count": sum(not entry["eligible"] for entry in entries),
        "exclusion_reason_counts": dict(sorted(reason_counts.items())),
        "models_info": {
            "path": "object_models_eval/models_info.json",
            "size": models_info_path.stat().st_size,
            "sha256": sha256_file(models_info_path),
        },
        "object_models": model_entries,
        "entries": entries,
        "inventory_digest": "",
    }
    document["inventory_digest"] = canonical_digest(document)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps({key: document[key] for key in document if key != "entries"}, indent=2))


if __name__ == "__main__":
    main()

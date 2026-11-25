#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
from core import resolve_clean_commit
from src.pipeline.pipeline import EposePipeline
from src.pipeline.config import PIPELINE_NAME, PROMPT, RAW_PREFIX, RENDERER_DIGEST, TASK_ID, TASK_NAME
from src.pipeline.source import SourceError, canonical_json


def version(command: str) -> str:
    result = subprocess.run([command, "-version"], check=True, capture_output=True, text=True)
    return result.stdout.splitlines()[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate strict four-file E-POSE 6D pose/mask overlay samples")
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--source-inventory-uri", default=RAW_PREFIX + "manifests/source-inventory.json")
    parser.add_argument("--unrar", required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe", required=True)
    parser.add_argument("--num-samples", type=int)
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 1:
        raise SystemExit("--num-samples must be positive")
    commit = resolve_clean_commit(REPOSITORY)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if selection.get("schema") != "epose-selection/1" or not isinstance(selection.get("samples"), list):
        raise SystemExit("invalid selection manifest")
    release = json.loads((ROOT / "source_release.json").read_text(encoding="utf-8"))
    candidates = selection["samples"][:args.num_samples] if args.num_samples is not None else selection["samples"]
    pipeline = EposePipeline(archive_dir=args.archive_dir, output_dir=args.output_dir, work_dir=args.work_dir, source_inventory_uri=args.source_inventory_uri, unrar=args.unrar, ffmpeg=args.ffmpeg, ffprobe=args.ffprobe, commit=commit, release=release)
    records = []
    for candidate in candidates:
        try:
            records.append(pipeline.generate(candidate))
        except SourceError as exc:
            records.append({"sample_id": candidate.get("sample_id"), "status": "excluded", "reason_code": exc.reason_code, "message": str(exc)})
    payload = {
        "schema": "task-414-generation-report/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "pipeline": PIPELINE_NAME,
        "commit": commit,
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "renderer_digest": RENDERER_DIGEST,
        "selection_sha256": hashlib.sha256(canonical_json(selection)).hexdigest(),
        "candidate_count": len(candidates),
        "processed": sum(item["status"] == "generated" for item in records),
        "skipped": sum(item["status"] == "skipped-valid-existing" for item in records),
        "excluded": sum(item["status"] == "excluded" for item in records),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "ffmpeg": version(args.ffmpeg)},
        "records": records,
    }
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({key: payload[key] for key in ("processed", "skipped", "excluded", "commit")}))


if __name__ == "__main__":
    main()

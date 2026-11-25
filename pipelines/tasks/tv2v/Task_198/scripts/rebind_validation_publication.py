#!/usr/bin/env python3
"""Rebind preserved Gate B samples to a new public-publication commit.

This repair changes only ``metadata.pipeline.commit``. Input, Target, Prompt,
sample identity, and every other Metadata field must remain byte- or
value-identical. The destination must be new; existing samples are never
overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
UNCHANGED_BYTES = ("input_video.mp4", "target_video.mp4", "prompt.txt")
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact(path: Path) -> dict[str, object]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def rebind_sample(source: Path, destination: Path, old_commit: str, new_commit: str) -> dict:
    names = {path.name for path in source.iterdir() if path.is_file()}
    if names != FILES:
        raise ValueError(f"source four-file contract mismatch: {source}")
    if destination.exists():
        raise FileExistsError(f"destination already exists: {destination}")

    before = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    if before.get("pipeline", {}).get("commit") != old_commit:
        raise ValueError(f"source commit mismatch: {source.name}")
    after = json.loads(json.dumps(before))
    after["pipeline"]["commit"] = new_commit
    comparison = json.loads(json.dumps(after))
    comparison["pipeline"]["commit"] = old_commit
    if comparison != before:
        raise ValueError(f"Metadata repair changes more than pipeline.commit: {source.name}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{source.name}.", dir=destination.parent))
    renamed = False
    try:
        for filename in UNCHANGED_BYTES:
            shutil.copyfile(source / filename, temporary / filename)
        (temporary / "metadata.json").write_text(
            json.dumps(after, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        validate_sample(temporary, new_commit, source.name)
        for filename in UNCHANGED_BYTES:
            if artifact(source / filename) != artifact(temporary / filename):
                raise ValueError(f"preserved payload changed: {source.name}/{filename}")
        temporary.rename(destination)
        renamed = True
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        if renamed:
            shutil.rmtree(destination, ignore_errors=True)
        raise

    return {
        "sample_id": source.name,
        "old_metadata": artifact(source / "metadata.json"),
        "new_metadata": artifact(destination / "metadata.json"),
        "preserved": {name: artifact(destination / name) for name in UNCHANGED_BYTES},
        "downsample_psnr_db": "historical-v0.1-validation-not-recomputed",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--old-commit", required=True)
    parser.add_argument("--new-commit", required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    args = parser.parse_args()
    for label, value in (("old", args.old_commit), ("new", args.new_commit)):
        if not FULL_SHA.fullmatch(value):
            parser.error(f"--{label}-commit must be a full lowercase Git SHA")
    if args.old_commit == args.new_commit:
        parser.error("old and new commits must differ")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit("output directory must be absent or empty")

    sources = sorted(path for path in args.source_dir.iterdir() if path.is_dir())
    if len(sources) != 8:
        raise SystemExit(f"expected exactly 8 source samples, found {len(sources)}")
    results = [
        rebind_sample(source, args.output_dir / source.name, args.old_commit, args.new_commit)
        for source in sources
    ]
    report = {
        "schema_version": "task198-public-publication-rebind/1",
        "status": "PASS",
        "old_commit": args.old_commit,
        "new_commit": args.new_commit,
        "sample_count": len(results),
        "metadata_files_changed": len(results),
        "input_target_prompt_bytes_preserved": True,
        "complete_task_media_validation": "historical-v0.1-only",
        "samples": results,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

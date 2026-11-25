#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import generate  # noqa: E402


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_formal_source_manifest(path: Path, root: Path, expected_commit: str) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "producing_commit", "files", "manifest_digest"}
    if set(manifest) != required or manifest["schema_version"] != "task556-source-bundle/1":
        raise ValueError("formal source manifest schema differs")
    if manifest["producing_commit"] != expected_commit:
        raise ValueError("formal source manifest commit differs")
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_digest"}
    if hashlib.sha256(_canonical_json(unsigned)).hexdigest() != manifest["manifest_digest"]:
        raise ValueError("formal source manifest digest differs")
    expected: dict[str, dict[str, object]] = {}
    for record in manifest["files"]:
        if set(record) != {"path", "bytes", "sha256"} or record["path"] in expected:
            raise ValueError("formal source file record differs")
        relative = str(record["path"])
        if relative.startswith(("/", "~")) or ".." in Path(relative).parts:
            raise ValueError("unsafe formal source path")
        expected[relative] = record
    observed = sorted(
        item.relative_to(root).as_posix()
        for item in root.rglob("*")
        if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc"
    )
    if observed != sorted(expected):
        raise ValueError("formal source file set differs")
    for relative in observed:
        item = root / relative
        if item.stat().st_size != expected[relative]["bytes"] or _sha256(item) != expected[relative]["sha256"]:
            raise ValueError(f"formal source file identity differs: {relative}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Task_556 SA-FARI masklet samples")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--gate-b", action="store_true", help="generate the eight frozen review samples")
    parser.add_argument("--video-names", help="comma-separated official video names for a deterministic partition")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--formal-source-manifest", type=Path)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    selectors = sum(bool(value) for value in (args.num_samples is not None, args.gate_b, args.video_names, args.shard_count is not None))
    if selectors > 1:
        parser.error("--num-samples, --gate-b, --video-names, and sharding are mutually exclusive")
    if (args.shard_index is None) != (args.shard_count is None):
        parser.error("--shard-index and --shard-count must be supplied together")
    if args.pipeline_commit and not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        parser.error("--pipeline-commit must be a full lowercase SHA")
    if args.formal_source_manifest:
        if args.allow_dirty or not args.pipeline_commit:
            parser.error("--formal-source-manifest requires --pipeline-commit and forbids --allow-dirty")
        verify_formal_source_manifest(args.formal_source_manifest, ROOT, args.pipeline_commit)
        commit = args.pipeline_commit
    else:
        dirty = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"], text=True
        )
        if dirty and not args.allow_dirty:
            raise SystemExit("formal generation requires a clean worktree")
        head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        if not args.allow_dirty and args.pipeline_commit and args.pipeline_commit != head:
            raise SystemExit("formal --pipeline-commit must equal clean git HEAD")
        commit = args.pipeline_commit or head
    result = generate(
        raw_root=args.raw_root, output_root=args.output_dir, commit=commit,
        num_samples=args.num_samples, gate_b=args.gate_b,
        video_names=tuple(value.strip() for value in args.video_names.split(",")) if args.video_names else None,
        shard_index=args.shard_index, shard_count=args.shard_count,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

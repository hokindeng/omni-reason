#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_formal_source_manifest(path: Path, root: Path, expected_commit: str) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version", "producing_commit", "task_root", "task_tree_sha256",
        "files", "manifest_digest",
    }
    if set(manifest) != required or manifest["schema_version"] != "tv2v-source-bundle/1":
        raise ValueError("formal source manifest schema differs")
    if manifest["producing_commit"] != expected_commit:
        raise ValueError("formal source manifest commit differs")
    if not isinstance(manifest["task_tree_sha256"], str) or len(manifest["task_tree_sha256"]) != 64:
        raise ValueError("formal source manifest task tree digest differs")
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_digest"}
    if hashlib.sha256(_canonical_json(unsigned)).hexdigest() != manifest["manifest_digest"]:
        raise ValueError("formal source manifest digest differs")
    expected: dict[str, dict[str, object]] = {}
    for record in manifest["files"]:
        if set(record) != {"path", "bytes", "sha256"}:
            raise ValueError("formal source file record schema differs")
        relative = str(record["path"])
        if relative.startswith(("/", "~")) or ".." in Path(relative).parts:
            raise ValueError("unsafe formal source path")
        if relative in expected:
            raise ValueError("duplicate formal source path")
        expected[relative] = record
    observed_paths = sorted(
        item.relative_to(root).as_posix()
        for item in root.rglob("*")
        if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc"
    )
    if observed_paths != sorted(expected):
        raise ValueError("formal source file set differs")
    for relative in observed_paths:
        item = root / relative
        record = expected[relative]
        if item.stat().st_size != record["bytes"] or _sha256(item) != record["sha256"]:
            raise ValueError(f"formal source file identity differs: {relative}")


def main() -> None:
    from src.pipeline.pipeline import generate

    parser = argparse.ArgumentParser(description="Generate Task 329 four-file samples")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals", help="comma-separated zero-based canonical ordinals")
    parser.add_argument("--pipeline-commit")
    parser.add_argument(
        "--formal-source-manifest", type=Path,
        help="commit/tree/file inventory for an immutable private-repository code bundle",
    )
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--skip-archive-sha256", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.skip_archive_sha256 and not args.allow_dirty:
        parser.error("--skip-archive-sha256 is development-only and requires --allow-dirty")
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
        head = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        if not args.allow_dirty and args.pipeline_commit and args.pipeline_commit != head:
            raise SystemExit("formal --pipeline-commit must equal clean git HEAD")
        commit = args.pipeline_commit or head
    ordinals = [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    result = generate(
        raw_root=args.raw_root,
        output_root=args.output_dir,
        commit=commit,
        num_samples=args.num_samples,
        ordinals=ordinals,
        verify_hashes=not args.skip_archive_sha256,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

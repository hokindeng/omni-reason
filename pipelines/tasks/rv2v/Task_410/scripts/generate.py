#!/usr/bin/env python3
from __future__ import annotations

import argparse, hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; REPOSITORY = ROOT.parents[2]
sys.path[:0] = [str(REPOSITORY), str(ROOT)]
from core.base import resolve_clean_commit
from src.pipeline import Task410Pipeline
from src.pipeline.config import VALIDATION_PREFIX_TEMPLATE


def sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(root: Path) -> str:
    digest=hashlib.sha256()
    for path in sorted(item for item in root.rglob('*') if item.is_file() and '__pycache__' not in item.parts and not any(part.startswith('.') for part in item.relative_to(root).parts)):
        relative=path.relative_to(root).as_posix().encode(); digest.update(len(relative).to_bytes(8,'big')); digest.update(relative)
        value=path.read_bytes(); digest.update(len(value).to_bytes(8,'big')); digest.update(value)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, default=ROOT / "config" / "formal_revision_selection.json")
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int); parser.add_argument("--source-ids", nargs="+")
    parser.add_argument("--stage", choices=("local", "validation"), default="local")
    parser.add_argument("--generation-run-id"); parser.add_argument("--intended-s3-prefix"); parser.add_argument("--pipeline-commit")
    parser.add_argument("--exact-source-archive", type=Path); parser.add_argument("--exact-source-archive-sha256"); parser.add_argument("--task-tree-sha256")
    args = parser.parse_args()
    if args.stage == 'local':
        commit=resolve_clean_commit(REPOSITORY)
        if args.pipeline_commit and args.pipeline_commit != commit: raise SystemExit("pipeline commit differs from clean exact HEAD")
    else:
        if not args.pipeline_commit or not re.fullmatch(r'[0-9a-f]{40}',args.pipeline_commit): raise SystemExit('formal Validation requires exact pipeline commit')
        if not args.exact_source_archive or sha256(args.exact_source_archive)!=args.exact_source_archive_sha256: raise SystemExit('exact source archive checksum mismatch')
        observed_tree=tree_sha256(ROOT)
        if observed_tree!=args.task_tree_sha256: raise SystemExit(f'task tree mismatch: {observed_tree}')
        commit=args.pipeline_commit
    if args.stage == "validation":
        if not args.generation_run_id or not re.fullmatch(r"[0-9a-f]{64}", args.generation_run_id): raise SystemExit("Validation requires generation run ID")
        expected = VALIDATION_PREFIX_TEMPLATE.format(generation_run_id=args.generation_run_id)
        if args.intended_s3_prefix != expected: raise SystemExit(f"Validation prefix must be {expected}")
    elif args.generation_run_id or args.intended_s3_prefix: raise SystemExit("local generation cannot bind formal run identity")
    pipeline = Task410Pipeline(args.selection, args.frozen_manifest, args.source_root, args.output, commit=commit)
    result = pipeline.run(args.num_samples, args.source_ids); result.update(stage=args.stage, generation_run_id=args.generation_run_id, intended_s3_prefix=args.intended_s3_prefix, pipeline_commit=commit)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__": main()

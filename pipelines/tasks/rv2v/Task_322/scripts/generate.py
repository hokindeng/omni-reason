#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(TASK_ROOT))

from core.git import resolve_clean_commit  # noqa: E402
from src.pipeline import generate  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    DAVIS,
    DEFAULT_DAVIS_ARCHIVE,
    DEFAULT_RGB_STACKING_ARCHIVE,
    RGB_STACKING,
)
from src.pipeline.tapvid import iter_archive_examples, iter_candidates  # noqa: E402
from src.pipeline.selection import selection_ordinals  # noqa: E402


FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _working_commit() -> str:
    commit = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def _parse_ordinals(value: str | None) -> list[int] | None:
    if value is None:
        return None
    if not value.strip():
        raise argparse.ArgumentTypeError("--ordinals must not be empty")
    try:
        return [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--ordinals must be comma-separated integers") from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--davis-archive", type=Path, default=DEFAULT_DAVIS_ARCHIVE)
    parser.add_argument(
        "--rgb-stacking-archive",
        type=Path,
        default=DEFAULT_RGB_STACKING_ARCHIVE,
    )
    parser.add_argument("--output-dir", type=Path, default=TASK_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--ordinals")
    selection.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--skip-archive-identity", action="store_true")
    args = parser.parse_args()

    if args.skip_archive_identity and not args.allow_dirty:
        parser.error("--skip-archive-identity is limited to non-formal --allow-dirty checks")
    if args.allow_dirty:
        commit = args.pipeline_commit or _working_commit()
        if not FULL_COMMIT.fullmatch(commit):
            parser.error("--pipeline-commit must be a full lowercase Git SHA")
    else:
        if args.pipeline_commit:
            parser.error("formal generation resolves clean HEAD; omit --pipeline-commit")
        if args.ordinals:
            parser.error(
                "formal explicit selection requires --selection-manifest; "
                "raw --ordinals is limited to --allow-dirty checks"
            )
        commit = resolve_clean_commit(REPOSITORY_ROOT)

    selection_identity = None
    if args.selection_manifest:
        selection_payload = args.selection_manifest.read_bytes()
        selection_value = json.loads(selection_payload.decode("utf-8"))
        ordinals = selection_ordinals(selection_value)
        selection_identity = {
            "path": str(args.selection_manifest),
            "bytes": len(selection_payload),
            "file_sha256": hashlib.sha256(selection_payload).hexdigest(),
            "selection_sha256": selection_value["selection_sha256"],
        }
    else:
        ordinals = _parse_ordinals(args.ordinals)
    examples = itertools.chain(
        iter_archive_examples(
            args.davis_archive,
            DAVIS,
            verify_identity=not args.skip_archive_identity,
        ),
        iter_archive_examples(
            args.rgb_stacking_archive,
            RGB_STACKING,
            verify_identity=not args.skip_archive_identity,
        ),
    )
    result = generate(
        iter_candidates(examples),
        args.output_dir,
        commit,
        num_samples=args.num_samples,
        ordinals=ordinals,
    )
    if selection_identity is not None:
        result["selection_manifest"] = selection_identity
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

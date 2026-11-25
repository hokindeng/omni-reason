#!/usr/bin/env python3
"""Task 433 source census and trusted-manifest Gate B generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.config import TASK_ID, TASK_NAME, PROMPT, DEFAULT_STRIDE_FRAMES  # noqa: E402
from src.pipeline.generation import (  # noqa: E402
    GenerationError,
    generate_from_manifest_publication,
)
from src.pipeline.source import SourceError, scan_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals")
    parser.add_argument("--kit-qualified", action="store_true", help="Generate the complete declared kit-qualified scope; exclude only individually recorded source windows.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stride-frames", type=int, help="Dry-run candidate stride; default 5 (0.2 seconds). Formal runs use the sealed manifest stride.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.ordinals is not None and not args.ordinals.strip():
        raise SystemExit("--ordinals must contain at least one integer")
    if args.num_samples is not None and args.num_samples < 0:
        raise SystemExit("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals is not None:
        raise SystemExit("--num-samples and --ordinals are mutually exclusive")
    if args.dry_run and args.ordinals is not None:
        raise SystemExit("--ordinals is available only for formal non-dry generation")
    if not args.dry_run and args.stride_frames is not None:
        raise SystemExit("formal generation uses the sealed manifest stride")
    if args.kit_qualified and (args.ordinals is not None or args.num_samples is not None or args.dry_run):
        raise SystemExit("--kit-qualified cannot be combined with --ordinals, --num-samples or --dry-run")
    try:
        if args.dry_run:
            rows, audit = scan_dataset(args.dataset_root, stride_frames=DEFAULT_STRIDE_FRAMES if args.stride_frames is None else args.stride_frames)
            selected = rows if args.num_samples is None else rows[: args.num_samples]
            print(
                json.dumps(
                    {
                        "task": {"id": TASK_ID, "name": TASK_NAME},
                        "prompt": PROMPT,
                        "selected_prompts": [{"sample_id": row["sample_id"], "prompt": PROMPT} for row in selected],
                        "dry_run": True,
                        "audit": audit,
                        "selected_count": len(selected),
                        "selected_sample_ids": [row["sample_id"] for row in selected],
                    },
                    sort_keys=True,
                )
            )
            return 0

        missing = [
            name
            for name, value in (
                ("--manifest", args.manifest),
                ("--audit-output", args.audit_output),
                ("--output-root", args.output_root),
            )
            if value is None
        ]
        if missing:
            raise GenerationError(
                f"non-dry generation requires: {', '.join(missing)}"
            )
        ordinals = (
            [int(value.strip()) for value in args.ordinals.split(",")]
            if args.ordinals is not None
            else None
        )
        if args.kit_qualified:
            from src.pipeline.source import verify_manifest_publication
            from src.pipeline.team_prompt import qualified_ordinals
            publication = verify_manifest_publication(args.manifest, args.audit_output)
            ordinals = qualified_ordinals(publication.candidates)
        commit = resolve_clean_commit(ROOT)
        result = generate_from_manifest_publication(
            args.manifest,
            args.audit_output,
            args.dataset_root,
            args.output_root,
            commit=commit,
            num_samples=args.num_samples,
            ordinals=ordinals,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (GenerationError, SourceError, ValueError, OSError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    raise SystemExit(main())

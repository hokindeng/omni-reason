#!/usr/bin/env python3
"""Build Task 279's metadata-only mapped-output exposure manifest."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.mapped_output_exposures import (  # noqa: E402
    build_mapped_output_exposure_manifest,
    write_create_only_manifest,
)


def parse_arguments(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-pointer-census", type=Path, required=True)
    parser.add_argument("--formal-episode-evidence", type=Path, required=True)
    parser.add_argument("--structural-candidate-proposal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    manifest = build_mapped_output_exposure_manifest(
        upstream_pointer_census_path=arguments.upstream_pointer_census,
        formal_episode_evidence_path=arguments.formal_episode_evidence,
        structural_candidate_proposal_path=(arguments.structural_candidate_proposal),
    )
    created = write_create_only_manifest(arguments.output, manifest)
    print(
        json.dumps(
            {
                "created": created,
                **manifest["census"],
                "privacy_status": "pending",
                "eligible_exposure_count": 0,
                "formal_ready": False,
                "generation_compatible": False,
                "mapped_output_exposure_manifest_sha256": manifest[
                    "mapped_output_exposure_manifest_sha256"
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        TypeError,
        UnicodeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

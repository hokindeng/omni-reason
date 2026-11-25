#!/usr/bin/env python3
"""Generate Task_334 four-file samples from staged MultiCamVideo Raw data."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
RUNTIME_BIN = PIPELINE_ROOT / "scripts" / "bin"
os.environ["PATH"] = os.pathsep.join(
    (str(Path(sys.executable).parent), str(RUNTIME_BIN), os.environ.get("PATH", ""))
)
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PipelineConfig, TaskPipeline  # noqa: E402
from src.pipeline.bundle import resolve_generation_commit  # noqa: E402
from src.pipeline.config import PERSON_DETECTOR_SHA256  # noqa: E402


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def candidate_indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "must be comma-separated non-negative integers"
        ) from error
    if (
        not result
        or any(item < 0 for item in result)
        or len(set(result)) != len(result)
    ):
        raise argparse.ArgumentTypeError("indices must be non-negative and unique")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(os.environ.get("TASK334_SOURCE_ROOT", PIPELINE_ROOT / "raw")),
        help="Directory containing the staged MultiCamVideo-Dataset directory",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PIPELINE_ROOT / "output",
    )
    parser.add_argument(
        "--person-detector-model",
        type=Path,
        default=Path(
            os.environ.get(
                "TASK334_PERSON_DETECTOR",
                PIPELINE_ROOT / "models" / f"yolox_nano_{PERSON_DETECTOR_SHA256}.onnx",
            )
        ),
        help="Pinned YOLOX-Nano ONNX file with the Task_334-configured SHA256",
    )
    parser.add_argument(
        "--immutable-bundle-manifest",
        type=Path,
        help=(
            "Approved private-repository compute only: verify a commit-bound code "
            "archive and use its exact GitHub commit instead of a local Git checkout"
        ),
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument(
        "--candidate-indices",
        type=candidate_indices,
        help="Comma-separated deterministic zero-based candidate ordinals",
    )
    args = parser.parse_args()
    commit = resolve_generation_commit(
        repository_root=REPOSITORY_ROOT,
        pipeline_root=PIPELINE_ROOT,
        immutable_bundle_manifest=args.immutable_bundle_manifest,
    )
    outputs = TaskPipeline(
        PipelineConfig(
            source_root=args.source_root,
            output_root=args.output_root,
            pipeline_commit=commit,
            person_detector_model=args.person_detector_model,
            num_samples=args.num_samples,
            candidate_indices=args.candidate_indices,
        )
    ).run()
    print(f"done: generated/validated {len(outputs)} sample(s)")


if __name__ == "__main__":
    main()

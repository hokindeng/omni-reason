#!/usr/bin/env python3
"""Regenerate exact-Prompt evidence while preserving audited media bytes."""

from __future__ import annotations

import argparse
import hashlib
import json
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

from core.base import TaskSample, resolve_clean_commit, validate_sample, write_sample  # noqa: E402
from src.pipeline.camera import build_prompt  # noqa: E402
from src.pipeline.config import PIPELINE_VERSION, TASK_ID, TASK_NAME  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sample-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-source-commit", required=True)
    parser.add_argument("--expected-source-version", required=True)
    args = parser.parse_args()

    producing_commit = resolve_clean_commit(REPOSITORY_ROOT)
    source_directories = sorted(
        path for path in args.source_sample_root.iterdir() if path.is_dir()
    )
    if not source_directories:
        raise ValueError("source sample root contains no sample directories")

    written = 0
    skipped = 0
    for source_directory in source_directories:
        source_metadata = validate_sample(
            source_directory,
            expected_commit=args.expected_source_commit,
        )
        if source_metadata["task"] != {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "v2v",
        }:
            raise ValueError(f"source sample belongs to another task: {source_directory}")
        if source_metadata["pipeline"]["version"] != args.expected_source_version:
            raise ValueError(
                f"source pipeline version is not exact: {source_directory.name}"
            )

        prompt = build_prompt(source_metadata["optional"]["shot_plan"])
        state, destination = write_sample(
            TaskSample(
                sample_id=source_metadata["sample_id"],
                input_video=source_directory / "input_video.mp4",
                target_video=source_directory / "target_video.mp4",
                prompt=prompt,
                task=source_metadata["task"],
                source=source_metadata["source"],
                pipeline={
                    "name": TASK_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": producing_commit,
                },
                optional=source_metadata["optional"],
            ),
            args.output_root,
        )
        output_metadata = validate_sample(
            destination,
            expected_commit=producing_commit,
        )
        if output_metadata["optional"] != source_metadata["optional"]:
            raise ValueError(f"shot plan drifted: {destination.name}")
        if output_metadata["identity"] != source_metadata["identity"]:
            raise ValueError(f"logical sample identity drifted: {destination.name}")
        for name in ("input_video.mp4", "target_video.mp4"):
            if sha256(source_directory / name) != sha256(destination / name):
                raise ValueError(f"audited media bytes drifted: {destination.name}/{name}")
        written += state == "written"
        skipped += state == "skipped"

    summary = {
        "schema": "task334-exact-prompt-regeneration/1",
        "source_commit": args.expected_source_commit,
        "source_version": args.expected_source_version,
        "producing_commit": producing_commit,
        "pipeline_version": PIPELINE_VERSION,
        "samples": len(source_directories),
        "written": written,
        "skipped": skipped,
        "media_equivalence": "byte-identical",
    }
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()

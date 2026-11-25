#!/usr/bin/env python3
"""Audit a local Task_408 dataset population without changing it."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config
from src.generator.generator import validate_sample, write_report
from src.generator.render import ffmpeg_executable

SAMPLE_RE = re.compile(
    rf"^{re.escape(config.TASK_ID)}_{re.escape(config.TASK_NAME)}_([0-9]{{9}})$"
)


def canonical_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def discover_indices(dataset_root: Path) -> list[int]:
    if not dataset_root.is_dir():
        raise ValueError(f"dataset root is missing: {dataset_root}")
    indices: list[int] = []
    unexpected: list[str] = []
    for item in dataset_root.iterdir():
        match = SAMPLE_RE.fullmatch(item.name)
        if not match or not item.is_dir():
            unexpected.append(item.name)
            continue
        indices.append(int(match.group(1)))
    if unexpected:
        raise ValueError(f"unexpected dataset-root entries: {sorted(unexpected)}")
    if len(indices) != len(set(indices)):
        raise ValueError("duplicate candidate indices in dataset root")
    return sorted(indices)


def parse_indices(value: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "indices must be comma-separated integers"
        ) from exc
    if not result or result != sorted(set(result)):
        raise argparse.ArgumentTypeError("indices must be unique and ascending")
    return result


def runtime_facts() -> dict[str, object]:
    import imageio_ffmpeg
    import PIL

    ffmpeg = Path(ffmpeg_executable())
    version = subprocess.run(
        [str(ffmpeg), "-version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.splitlines()[0]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pillow": PIL.__version__,
        "imageio_ffmpeg": imageio_ffmpeg.__version__,
        "ffmpeg_version": version,
        "ffmpeg_sha256": hashlib.sha256(ffmpeg.read_bytes()).hexdigest(),
    }


def audit(
    dataset_root: Path,
    *,
    expected_commit: str,
    candidate_indices: list[int] | None,
    expected_count: int | None,
    deep_media: bool,
) -> dict[str, object]:
    discovered = discover_indices(dataset_root)
    expected = candidate_indices if candidate_indices is not None else discovered
    if discovered != expected:
        raise ValueError("discovered sample IDs differ from the declared selection")
    if expected_count is not None and len(discovered) != expected_count:
        raise ValueError(
            f"sample count {len(discovered)} does not equal expected {expected_count}"
        )
    if expected_count == config.EXPECTED_FULL_SAMPLES and discovered != list(
        range(config.EXPECTED_FULL_SAMPLES)
    ):
        raise ValueError(
            "Full audit requires the exact continuous "
            f"0..{config.EXPECTED_FULL_SAMPLES - 1} population"
        )

    results: list[dict[str, object]] = []
    for position, candidate_index in enumerate(discovered, start=1):
        results.append(
            validate_sample(
                dataset_root / config.sample_id(candidate_index),
                candidate_index=candidate_index,
                commit=expected_commit,
                deep_media=deep_media,
            )
        )
        if position % 100 == 0:
            print(f"audited {position}/{len(discovered)}", file=sys.stderr, flush=True)

    fingerprints = [str(item["fingerprint"]) for item in results]
    sources = [str(item["candidate_id"]) for item in results]
    seeds = [int(item["seed"]) for item in results]
    if len(set(fingerprints)) != len(results):
        raise ValueError("duplicate logical sample fingerprints")
    if len(set(sources)) != len(results) or len(set(seeds)) != len(results):
        raise ValueError("duplicate procedural source or seed identity")

    primary = Counter(str(item["primary_outcome"]) for item in results)
    difficulty = Counter(str(item["difficulty"]) for item in results)
    shapes = Counter(str(item["shape"]) for item in results)
    liquids = Counter(str(item["liquid"]) for item in results)
    cells = Counter(
        (
            str(item["primary_outcome"]),
            str(item["difficulty"]),
            str(item["shape"]),
            str(item["liquid"]),
        )
        for item in results
    )
    object_outcomes: Counter[str] = Counter()
    for item in results:
        object_outcomes.update(str(value) for value in item["object_outcomes"])  # type: ignore[arg-type]
    if expected_count == config.EXPECTED_FULL_SAMPLES:
        if dict(sorted(primary.items())) != dict(
            sorted(config.EXPECTED_PRIMARY_COUNTS.items())
        ):
            raise ValueError("Full primary-result distribution drift")
        if dict(sorted(difficulty.items())) != dict(
            sorted(config.EXPECTED_DIFFICULTY_COUNTS.items())
        ):
            raise ValueError("Full difficulty distribution drift")
        if dict(sorted(shapes.items())) != dict(
            sorted(config.EXPECTED_SHAPE_COUNTS.items())
        ):
            raise ValueError("Full shape distribution drift")
        if dict(sorted(liquids.items())) != dict(
            sorted(config.EXPECTED_LIQUID_COUNTS.items())
        ):
            raise ValueError("Full liquid distribution drift")
        if dict(sorted(object_outcomes.items())) != dict(
            sorted(config.EXPECTED_OBJECT_OUTCOME_COUNTS.items())
        ):
            raise ValueError("Full per-object result distribution drift")
        if (
            len(cells) != config.STRATIFICATION_PERIOD
            or dict(Counter(cells.values())) != config.EXPECTED_CELL_FREQUENCIES
        ):
            raise ValueError("Full factorial-cell distribution drift")

    inventory_rows = [
        {
            "sample_id": item["sample_id"],
            "candidate_id": item["candidate_id"],
            "fingerprint": item["fingerprint"],
            "payload_bytes": item["payload_bytes"],
            "file_sha256": item["file_sha256"],
        }
        for item in results
    ]
    media_results = [item["media"] for item in results]
    minimum_input_psnr = None
    minimum_target_psnr = None
    if deep_media:
        minimum_input_psnr = min(
            float(item["minimum_input_psnr_db"])
            for item in media_results  # type: ignore[index]
        )
        minimum_target_psnr = min(
            float(item["minimum_target_psnr_db"])
            for item in media_results  # type: ignore[index]
        )
    return {
        "schema": "task408-dataset-audit/1",
        "status": "PASS",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "pipeline_version": config.PIPELINE_VERSION,
        "expected_commit": expected_commit,
        "sample_count": len(results),
        "payload_object_count": len(results) * len(config.CANONICAL_FILES),
        "payload_bytes": sum(int(item["payload_bytes"]) for item in results),
        "primary_outcomes": dict(sorted(primary.items())),
        "difficulties": dict(sorted(difficulty.items())),
        "shapes": dict(sorted(shapes.items())),
        "liquids": dict(sorted(liquids.items())),
        "object_outcomes": dict(sorted(object_outcomes.items())),
        "factorial_cell_count": len(cells),
        "factorial_cell_frequency_counts": {
            str(repetitions): cell_count
            for repetitions, cell_count in sorted(Counter(cells.values()).items())
        },
        "deep_media": deep_media,
        "minimum_input_psnr_db": minimum_input_psnr,
        "minimum_target_psnr_db": minimum_target_psnr,
        "maximum_volume_residual_px2": max(
            float(item["maximum_volume_residual_px2"]) for item in results
        ),
        "unique_fingerprint_count": len(set(fingerprints)),
        "unique_source_count": len(set(sources)),
        "unique_seed_count": len(set(seeds)),
        "inventory_sha256": canonical_digest(inventory_rows),
        "runtime": runtime_facts(),
        "samples": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--candidate-indices", type=parse_indices)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--deep-media", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(
        args.dataset_root,
        expected_commit=args.expected_commit,
        candidate_indices=args.candidate_indices,
        expected_count=args.expected_count,
        deep_media=args.deep_media,
    )
    write_report(args.output, report)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "samples"},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

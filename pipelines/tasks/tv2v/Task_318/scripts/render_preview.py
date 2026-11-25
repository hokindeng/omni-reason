#!/usr/bin/env python3
"""Render a real-source development preview without claiming formal Gate-B evidence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.config import FPS, SOURCE_CLIP_END, SOURCE_CLIP_START
from pipeline.media import encode_rgb, read_rgb
from pipeline.source import load_candidates, sequence_digest, sha256_file
from pipeline.synthesis import composite_frame, load_flare, parameters_from_seed, render_flare


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--candidate-index", type=int, required=True)
    parser.add_argument("--reds-root", type=Path, required=True)
    parser.add_argument("--flare-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-snapshot-sha256", required=True)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise ValueError(f"refusing to overwrite preview: {arguments.output}")
    candidates, candidate_manifest_sha256, raw_manifest_sha256 = load_candidates(
        arguments.candidate_manifest
    )
    candidate = next(
        (item for item in candidates if item.index == arguments.candidate_index), None
    )
    if candidate is None:
        raise ValueError("unknown candidate index")
    sequence = arguments.reds_root / candidate.sequence_directory
    frames = sorted(path for path in sequence.iterdir() if path.suffix.casefold() == ".png")
    if sequence_digest(frames, arguments.reds_root) != candidate.sequence_sha256:
        raise ValueError("source sequence digest mismatch")
    flare_path = arguments.flare_root / candidate.flare_path
    if sha256_file(flare_path) != candidate.flare_sha256:
        raise ValueError("flare asset digest mismatch")
    source = [read_rgb(path) for path in frames]
    target = source[SOURCE_CLIP_START : SOURCE_CLIP_END + 1]
    height, width = target[0].shape[:2]
    flare_linear, flare_alpha = load_flare(str(flare_path))
    parameters = parameters_from_seed(candidate.seed)
    corrupted = []
    deltas = []
    for index, clean in enumerate(target):
        energy = render_flare(
            flare_linear,
            flare_alpha,
            width,
            height,
            index,
            len(target),
            parameters,
        )
        frame = composite_frame(clean, energy)
        corrupted.append(frame)
        deltas.append(float(np.mean(np.abs(frame.astype(np.int16) - clean.astype(np.int16)))))
    arguments.output.mkdir(parents=True)
    input_media = encode_rgb(corrupted, arguments.output / "input_video.mp4", FPS)
    target_media = encode_rgb(target, arguments.output / "target_video.mp4", FPS)
    receipt = {
        "schema": "task318-development-preview/1",
        "formal_evidence": False,
        "code_snapshot_sha256": arguments.code_snapshot_sha256,
        "raw_manifest_sha256": raw_manifest_sha256,
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "candidate_id": candidate.candidate_id,
        "source_sequence_sha256": candidate.sequence_sha256,
        "flare_asset_sha256": candidate.flare_sha256,
        "input_media": input_media,
        "target_media": target_media,
        "mean_input_target_delta": float(np.mean(deltas)),
        "std_input_target_delta": float(np.std(deltas)),
        "synthesis": parameters.as_metadata(),
    }
    (arguments.output / "preview.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

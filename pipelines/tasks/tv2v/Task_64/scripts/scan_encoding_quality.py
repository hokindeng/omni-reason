#!/usr/bin/env python3
"""Run a resumable full-eligible-corpus Task 64 encoding-quality audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit
from src.pipeline.config import (
    ENCODE_CRF,
    MINIMUM_LUMA_PSNR_DB,
    MINIMUM_LUMA_SSIM,
    MINIMUM_RGB_PSNR_DB,
    PIPELINE_VERSION,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.eligibility import load_manifest
from src.pipeline.pipeline import _decision
from src.pipeline.source import MoviAReader
from src.pipeline.video import encode_video, render_pair, round_trip_metrics


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.head_sha):
        parser.error("--head-sha must be a full lowercase 40-character Git SHA")
    if args.checkpoint_every <= 0:
        parser.error("--checkpoint-every must be positive")
    observed_head = resolve_clean_commit(REPOSITORY_ROOT)
    if observed_head != args.head_sha:
        parser.error("--head-sha differs from the current repository head")
    return args


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def role_summary(records: list[dict], role: str) -> dict:
    rgb = np.asarray(
        [item[role]["minimum_rgb_psnr_db"] for item in records], dtype=np.float64
    )
    luma_psnr = np.asarray(
        [item[role]["minimum_bt601_luma_psnr_db"] for item in records],
        dtype=np.float64,
    )
    luma_ssim = np.asarray(
        [item[role]["minimum_bt601_luma_ssim"] for item in records],
        dtype=np.float64,
    )
    percentiles = (0, 1, 5, 25, 50, 75, 95, 99, 100)
    return {
        "minimum_rgb_psnr_db": float(np.min(rgb)),
        "rgb_psnr_percentiles_db": {
            str(value): float(np.percentile(rgb, value)) for value in percentiles
        },
        "rgb_psnr_below_40_diagnostic_count": int(np.count_nonzero(rgb < 40.0)),
        "rgb_psnr_below_contract_count": int(
            np.count_nonzero(rgb < MINIMUM_RGB_PSNR_DB)
        ),
        "minimum_bt601_luma_psnr_db": float(np.min(luma_psnr)),
        "luma_psnr_percentiles_db": {
            str(value): float(np.percentile(luma_psnr, value))
            for value in percentiles
        },
        "luma_psnr_below_contract_count": int(
            np.count_nonzero(luma_psnr < MINIMUM_LUMA_PSNR_DB)
        ),
        "minimum_bt601_luma_ssim": float(np.min(luma_ssim)),
        "luma_ssim_below_contract_count": int(
            np.count_nonzero(luma_ssim < MINIMUM_LUMA_SSIM)
        ),
    }


def summarize(records: list[dict]) -> dict:
    def role_fails(item: dict, role: str) -> bool:
        luma_psnr = item[role]["minimum_bt601_luma_psnr_db"]
        luma_ssim = item[role]["minimum_bt601_luma_ssim"]
        return (
            not math.isfinite(item[role]["minimum_rgb_psnr_db"])
            or not math.isfinite(luma_psnr)
            or not math.isfinite(luma_ssim)
            or item[role]["minimum_rgb_psnr_db"] < MINIMUM_RGB_PSNR_DB
            or luma_psnr < MINIMUM_LUMA_PSNR_DB
            or luma_ssim < MINIMUM_LUMA_SSIM
        )

    contract_failures = [
        item
        for item in records
        if role_fails(item, "input") or role_fails(item, "target")
    ]
    rgb_boundary = sorted(
        records,
        key=lambda item: min(
            item["input"]["minimum_rgb_psnr_db"],
            item["target"]["minimum_rgb_psnr_db"],
        ),
    )
    luma_boundary = sorted(
        records,
        key=lambda item: min(
            item["input"]["minimum_bt601_luma_psnr_db"],
            item["target"]["minimum_bt601_luma_psnr_db"],
        ),
    )
    return {
        "quality_contract_pass": not contract_failures,
        "quality_contract_failure_count": len(contract_failures),
        "input": role_summary(records, "input"),
        "target": role_summary(records, "target"),
        "worst_rgb_diagnostic_records": rgb_boundary[:20],
        "worst_luma_contract_records": luma_boundary[:20],
    }


def checkpoint_payload(
    *,
    args: argparse.Namespace,
    manifest_sha256: str,
    expected_eligible: int,
    records: list[dict],
    complete: bool,
    elapsed_seconds: float,
) -> dict:
    payload = {
        "schema_version": "task64-encoding-quality-audit/1.0",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "head_sha": args.head_sha,
        "pipeline_version": PIPELINE_VERSION,
        "manifest_sha256": manifest_sha256,
        "encoding": {
            "codec": "h264",
            "profile": "High",
            "pixel_format": "yuv420p",
            "crf": ENCODE_CRF,
            "preset": "medium",
        },
        "quality_contract": {
            "color_space": "bt601_luma",
            "minimum_rgb_psnr_db": MINIMUM_RGB_PSNR_DB,
            "minimum_luma_psnr_db": MINIMUM_LUMA_PSNR_DB,
            "minimum_luma_ssim": MINIMUM_LUMA_SSIM,
            "rgb_psnr_role": "secondary_chroma_safeguard",
        },
        "expected_eligible": expected_eligible,
        "processed": len(records),
        "complete": complete,
        "elapsed_seconds": elapsed_seconds,
        "records": records,
    }
    if records:
        payload["summary"] = summarize(records)
    return payload


def write_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    args = arguments()
    started = time.time()
    manifest = load_manifest(args.dataset_root, args.manifest)
    manifest_sha256 = sha256_path(args.manifest)
    eligible = {
        (item["split"], int(item["dataset_index"])): _decision(item)
        for item in manifest["candidates"]
        if item["status"] == "eligible"
    }
    expected_eligible = int(manifest["summary"]["eligible"])
    if len(eligible) != expected_eligible:
        raise RuntimeError(
            f"eligible manifest records differ: {len(eligible)} != {expected_eligible}"
        )

    existing: dict[int, dict] = {}
    if args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        expected_identity = (args.head_sha, manifest_sha256, expected_eligible)
        observed_identity = (
            previous.get("head_sha"),
            previous.get("manifest_sha256"),
            previous.get("expected_eligible"),
        )
        if observed_identity != expected_identity:
            raise ValueError("existing checkpoint identity differs")
        existing = {
            int(record["output_index"]): record
            for record in previous.get("records", [])
        }
    records = [existing[index] for index in sorted(existing)]
    completed_indices = set(existing)
    print(f"resuming with {len(records)} completed records", flush=True)

    reader = MoviAReader(args.dataset_root)
    with tempfile.TemporaryDirectory(prefix="task64-quality-audit-") as temporary:
        root = Path(temporary)
        input_video = root / "input_video.mp4"
        target_video = root / "target_video.mp4"
        for split in ("train", "validation"):
            split_keys = {key for key in eligible if key[0] == split}
            for example in reader.iter_examples(split, include_video=True):
                key = (split, example.dataset_index)
                if key not in split_keys:
                    continue
                decision = eligible[key]
                if decision.output_index in completed_indices:
                    continue
                rendered = render_pair(
                    example.video,
                    example.segmentations,
                    decision,
                )
                role_records = {}
                for role, frames, path in (
                    ("input", rendered.input_frames, input_video),
                    ("target", rendered.target_frames, target_video),
                ):
                    encode_video(frames, path)
                    metrics = round_trip_metrics(path, frames)
                    role_records[role] = {
                        "minimum_rgb_psnr_db": metrics.minimum_rgb_psnr_db,
                        "minimum_bt601_luma_psnr_db": (
                            metrics.minimum_bt601_luma_psnr_db
                        ),
                        "minimum_bt601_luma_ssim": (
                            metrics.minimum_bt601_luma_ssim
                        ),
                        "encoded_bytes": path.stat().st_size,
                    }
                records.append(
                    {
                        "output_index": decision.output_index,
                        "sample_id": (
                            f"{TASK_ID}_{TASK_NAME}_{decision.output_index:09d}"
                        ),
                        "split": split,
                        "dataset_index": example.dataset_index,
                        "video_name": example.video_name,
                        **role_records,
                    }
                )
                completed_indices.add(decision.output_index)
                records.sort(key=lambda item: item["output_index"])
                if len(records) % args.checkpoint_every == 0:
                    write_checkpoint(
                        args.output,
                        checkpoint_payload(
                            args=args,
                            manifest_sha256=manifest_sha256,
                            expected_eligible=expected_eligible,
                            records=records,
                            complete=False,
                            elapsed_seconds=time.time() - started,
                        ),
                    )
                    print(
                        f"processed={len(records)}/{expected_eligible}",
                        flush=True,
                    )

    if len(records) != expected_eligible:
        raise RuntimeError(f"incomplete scan: {len(records)}/{expected_eligible}")
    result = checkpoint_payload(
        args=args,
        manifest_sha256=manifest_sha256,
        expected_eligible=expected_eligible,
        records=records,
        complete=True,
        elapsed_seconds=time.time() - started,
    )
    write_checkpoint(args.output, result)
    if not result["summary"]["quality_contract_pass"]:
        raise RuntimeError("full-corpus encoding-quality contract failed")
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

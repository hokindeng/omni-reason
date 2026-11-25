#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.amp import autocast

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TASK_ROOT), str(TASK_ROOT / "src")]

from core.base import compute_sample_fingerprint, validate_sample_directory  # noqa: E402
from pipeline.config import (  # noqa: E402
    ART_COMMIT, FPS, FRAME_COUNT, GUIDANCE_SCALE, HEIGHT, INFERENCE_STEPS,
    PIPELINE_VERSION, PROMPT, SEED, TASK_FULL_ID, TASK_ID, TASK_NAME, WIDTH,
)
from pipeline.media import encode_video, progressive_frames, read_rgb, sha256_file  # noqa: E402
from pipeline.selection import validate_selection_rows  # noqa: E402
from pipeline.inference_cache import cache_key, read_transfer, reserve_attempt, write_transfer  # noqa: E402

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--art-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--transfer-cache", type=Path, required=True)
    parser.add_argument("--inference-ledger", type=Path, required=True)
    parser.add_argument("--max-new-art-calls", type=int, required=True)
    return parser.parse_args()


def probe_video(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot decode {path}")
    result = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    expected = {"width": WIDTH, "height": HEIGHT, "fps": float(FPS), "num_frames": FRAME_COUNT}
    if result != expected:
        raise ValueError(f"video properties differ: {path}: {result}")
    return result


def build_pipeline(args):
    observed_art_commit = subprocess.check_output(
        ["git", "-C", str(args.art_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if observed_art_commit != ART_COMMIT:
        raise ValueError(f"ART commit drift: {observed_art_commit}")
    if not args.lora.is_file() or args.lora.stat().st_size <= 0:
        raise ValueError("ART LoRA is missing or empty")
    if not (args.model_root / "model_index.json").is_file():
        raise ValueError("FLUX.1-Kontext model snapshot is incomplete")
    sys.path.insert(0, str(args.art_root))
    from pipeline_flux_kontext_art import FluxKontextPipeline_Art
    pipe = FluxKontextPipeline_Art.from_pretrained(
        str(args.model_root), torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, local_files_only=True,
    )
    pipe.load_lora_weights(str(args.lora.parent), weight_name=args.lora.name, local_files_only=True)
    pipe.enable_sequential_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def validate_existing(root: Path, row: dict, pipeline_commit: str):
    result = validate_sample_directory(root, expected_commit=pipeline_commit)
    metadata = json.loads((root / "metadata.json").read_text())
    observed = {
        "pair_id": metadata["source"]["sample_id"],
        "source_id": metadata["optional"].get("source_id"),
        "reference_id": metadata["optional"].get("reference_id"),
        "reference_sha256": metadata["reference"]["assets"][0]["sha256"],
    }
    expected = {
        "pair_id": row["pair_id"],
        "source_id": row["source_id"],
        "reference_id": row["reference_id"],
        "reference_sha256": row["reference_crop_sha256"],
    }
    if observed != expected:
        raise ValueError(f"existing sample identity drift: {root.name}")
    return result


def main() -> int:
    args = parse_args()
    if not FULL_COMMIT.fullmatch(args.pipeline_commit):
        raise ValueError("pipeline commit must be a full lowercase SHA")
    if not args.source_uri.startswith("s3://"):
        raise ValueError("formal source URI must use s3://")
    selection = json.loads(args.selection.read_text())
    rows = validate_selection_rows(selection)
    pipe = None
    args.output_root.mkdir(parents=True, exist_ok=True)
    report = []
    for row in rows:
        sample_id = f"{TASK_FULL_ID}_{row['ordinal']:09d}"
        final_root = args.output_root / sample_id
        if final_root.exists():
            report.append({**validate_existing(final_root, row, args.pipeline_commit), "status": "resumed"})
            continue
        source_path = args.source_root / "images" / "crop512" / f"{row['source_id']}.png"
        reference_path = args.source_root / "images" / "crop512" / f"{row['reference_id']}.png"
        if sha256_file(source_path) != row["source_crop_sha256"] or sha256_file(reference_path) != row["reference_crop_sha256"]:
            raise ValueError(f"source snapshot digest drift: {row['pair_id']}")
        source = read_rgb(source_path)
        reference = read_rgb(reference_path)
        transfer_identity = {
            "producing_commit": args.pipeline_commit, "pair_id": row["pair_id"],
            "source_sha256": row["source_crop_sha256"],
            "reference_sha256": row["reference_crop_sha256"],
        }
        transfer = read_transfer(args.transfer_cache, transfer_identity)
        if transfer is None:
            if pipe is None:
                pipe = build_pipeline(args)
            number = reserve_attempt(args.inference_ledger, transfer_identity, args.max_new_art_calls)
            started = time.monotonic()
            print(json.dumps({"event": "art-start", "attempt": number, "sample_id": sample_id}), flush=True)
            with torch.no_grad(), autocast(device_type="cuda", dtype=torch.bfloat16):
                transfer_image = pipe(
                    image=Image.fromarray(source), cond=Image.fromarray(reference),
                    prompt="Apply makeup transfer", guidance_scale=GUIDANCE_SCALE,
                    height=HEIGHT, width=WIDTH, num_inference_steps=INFERENCE_STEPS,
                    generator=torch.Generator(device="cpu").manual_seed(SEED),
                ).images[0]
            transfer = np.asarray(transfer_image.convert("RGB"), dtype=np.uint8)
            write_transfer(args.transfer_cache, transfer_identity, transfer)
            print(json.dumps({"event": "art-finished", "attempt": number, "sample_id": sample_id, "seconds": time.monotonic() - started}), flush=True)
        transfer_sha = sha256_file(args.transfer_cache / (cache_key(transfer_identity) + ".png"))
        parent = Path(tempfile.mkdtemp(prefix=".task479-partial-", dir=args.output_root))
        temporary = parent / sample_id
        temporary.mkdir(); (temporary / "reference").mkdir()
        try:
            shutil.copyfile(reference_path, temporary / "reference" / "makeup.png")
            encode_video(temporary / "input_video.mp4", (source for _ in range(FRAME_COUNT)))
            encode_video(temporary / "target_video.mp4", progressive_frames(source, transfer))
            (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            ref = temporary / "reference" / "makeup.png"
            media = probe_video(temporary / "input_video.mp4")
            probe_video(temporary / "target_video.mp4")
            metadata = {
                "schema_version": "1.0", "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
                "source": {"dataset": "MF2K-current-CDN-snapshot", "split": "test", "sample_id": row["pair_id"], "uri": args.source_uri},
                "media": {"input": {"file": "input_video.mp4", **media}, "target": {"file": "target_video.mp4", **media}},
                "reference": {"directory": "reference", "assets": [{"path": "reference/makeup.png", "mime_type": "image/png", "bytes": ref.stat().st_size, "sha256": sha256_file(ref), "properties": {"width": WIDTH, "height": HEIGHT}}]},
                "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": args.pipeline_commit},
                "optional": {"mf2k_test_index": row["test_index"], "source_id": row["source_id"], "reference_id": row["reference_id"], "art_seed": SEED, "art_inference_steps": INFERENCE_STEPS, "art_transfer_png_sha256": transfer_sha, "art_transfer_cache_key": cache_key(transfer_identity), "temporal_schedule": ["source_hold", "eyes", "lips", "left_to_right_remaining"]},
                "identity": {"sample_fingerprint": "0" * 64},
            }
            metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
            (temporary / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            validate_sample_directory(temporary, expected_commit=args.pipeline_commit)
            os.rename(temporary, final_root); parent.rmdir()
            report.append({**validate_sample_directory(final_root, expected_commit=args.pipeline_commit), "status": "generated"})
        except Exception:
            raise
    payload = {"schema": "task479-generation-result/1", "samples": report, "valid": True}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate a conservative SAM3 text proposal for visible robot parts and cables."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam3VideoModel, Sam3VideoProcessor

MODEL_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
SNAPSHOT = Path(
    "/data/task261/cache/huggingface/hub/models--facebook--sam3/"
    f"snapshots/{MODEL_REVISION}"
)
KERNEL = Path(
    "/root/.cache/huggingface/hub/"
    "kernels--kernels-community--cv-utils/snapshots/"
    "10f56378d52ebbc0dceb8a97006a659706f35cd9/"
    "build/torch210-cxx11-cu126-x86_64-linux"
)
OUTPUT_FPS = 15.0
PROMPTS = [
    "the complete robot",
    "robot arm",
    "robot gripper",
    "robot base",
    "cables physically attached to the robot",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode(path: Path) -> tuple[list[np.ndarray], float]:
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    numerator, denominator = probe.split("/", 1)
    fps = float(numerator) / float(denominator)
    with tempfile.TemporaryDirectory(prefix="task264-text-decode-") as temp:
        pattern = str(Path(temp) / "frame_%06d.png")
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
                "-vsync", "0", "-start_number", "0", pattern,
            ],
            check=True,
        )
        frame_paths = sorted(Path(temp).glob("frame_*.png"))
        frames = [
            np.asarray(Image.open(item).convert("RGB")).copy()
            for item in frame_paths
        ]
    if not frames or fps <= 0:
        raise RuntimeError(f"invalid decoded video: {path}")
    return frames, fps


def write_mask(path: Path, masks: list[np.ndarray], fps: float) -> None:
    with tempfile.TemporaryDirectory(prefix="task264-text-encode-") as temp:
        temp_path = Path(temp)
        for index, mask in enumerate(masks):
            Image.fromarray(mask.astype(np.uint8) * 255).save(
                temp_path / f"frame_{index:06d}.png"
            )
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-framerate", f"{fps:.12g}", "-start_number", "0",
                "-i", str(temp_path / "frame_%06d.png"),
                "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "15",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episode", required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError(f"output exists: {args.out}")
    args.out.mkdir(parents=True)

    frames, source_fps = decode(args.source)
    fps = OUTPUT_FPS
    pil_frames = [Image.fromarray(frame) for frame in frames]
    sys.path.insert(0, str(KERNEL))
    import cv_utils  # type: ignore
    import transformers.models.sam3_video.modeling_sam3_video as sam3_modeling

    sam3_modeling.cv_utils_kernel = cv_utils
    started = time.monotonic()
    model = Sam3VideoModel.from_pretrained(
        str(SNAPSHOT),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to("cuda").eval()
    processor = Sam3VideoProcessor.from_pretrained(
        str(SNAPSHOT),
        local_files_only=True,
    )
    session = processor.init_video_session(
        video=pil_frames,
        inference_device="cuda",
        processing_device="cpu",
        video_storage_device="cpu",
        dtype=torch.bfloat16,
    )
    session = processor.add_text_prompt(inference_session=session, text=PROMPTS)
    masks: dict[int, np.ndarray] = {}
    object_counts: dict[int, int] = {}
    with torch.inference_mode():
        for output in model.propagate_in_video_iterator(
            session,
            show_progress_bar=False,
        ):
            rendered = processor.postprocess_outputs(session, output)
            frame_masks = rendered["masks"].detach().cpu().numpy()
            union = (
                np.squeeze(np.any(frame_masks > 0, axis=0)).astype(bool)
                if len(frame_masks)
                else np.zeros(frames[0].shape[:2], dtype=bool)
            )
            frame_index = int(output.frame_idx)
            masks[frame_index] = union
            object_counts[frame_index] = int(len(frame_masks))
    if sorted(masks) != list(range(len(frames))):
        raise RuntimeError("SAM3 text proposal is missing output frames")
    ordered = [masks[index] for index in range(len(frames))]
    write_mask(args.out / "binary-mask.mp4", ordered, fps)
    empty_indices = [index for index, mask in enumerate(ordered) if not mask.any()]
    report = {
        "schema_version": "task264-sam3-text-parts/1",
        "state": "proposal_only_not_final_mask",
        "episode": args.episode,
        "frames": len(frames),
        "fps": fps,
        "source_container_fps": source_fps,
        "model_revision": MODEL_REVISION,
        "prompts": PROMPTS,
        "aggregation": "union of returned prompt masks per frame",
        "empty_indices": empty_indices,
        "coverage": {
            "min": float(min(mask.mean() for mask in ordered)),
            "mean": float(np.mean([mask.mean() for mask in ordered])),
            "max": float(max(mask.mean() for mask in ordered)),
        },
        "object_count": {
            "min": min(object_counts.values()),
            "max": max(object_counts.values()),
        },
        "runtime_seconds": time.monotonic() - started,
        "outputs": {
            "binary_mask": {
                "path": str(args.out / "binary-mask.mp4"),
                "bytes": (args.out / "binary-mask.mp4").stat().st_size,
                "sha256": sha256(args.out / "binary-mask.mp4"),
            }
        },
    }
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    del model, processor, session
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

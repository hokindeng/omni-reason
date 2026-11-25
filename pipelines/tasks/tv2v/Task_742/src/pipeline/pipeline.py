from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from core.base import compute_sample_fingerprint, validate_metadata
from .config import DATASET, FILES, FPS, NUM_FRAMES, PIPELINE_NAME, PROMPT, REVISION, TASK_ID, TASK_NAME, VERSION
from .media import probe, render_depth, require_source_pair, sha256
from .source import fetch


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def sample_id(row: dict) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{row['ordinal']:09d}"


def metadata_for(row: dict, rgb_info: dict, target_info: dict, commit: str) -> dict:
    sid = sample_id(row)
    media = {
        "input": {"file": "input_video.mp4", "width": rgb_info["width"], "height": rgb_info["height"], "fps": FPS, "num_frames": NUM_FRAMES},
        "target": {"file": "target_video.mp4", "width": target_info["width"], "height": target_info["height"], "fps": FPS, "num_frames": NUM_FRAMES},
    }
    metadata = {
        "schema_version": "1.2", "sample_id": sid,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {"dataset": "StereoGenBench", "split": row["split"], "sample_id": row["scene"],
                   "uri": f"generator://huggingface/{DATASET}/{row['scene']}/cam_00"},
        "media": media,
        "pipeline": {"name": PIPELINE_NAME, "version": VERSION, "commit": commit},
        "optional": {
            "source_revision": REVISION, "camera_index": 0,
            "rgb_sha256": row["rgb"]["sha256"], "depth_sha256": row["depth"]["sha256"],
            "depth_encoding": "uint16 log metric optical-axis depth",
            "depth_decode": "v=0 invalid; depth_m=0.1*(50000**((v-1)/65534)) for v>0",
            "alignment": "frame index; depth container timestamps ignored", "depth_container_rate": "30/1",
            "target_mapping": "fixed full uint16 log-code to grayscale; invalid 0 black",
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sid, expected_commit=commit, require_1_2=True)
    return metadata


def audit(directory: Path, row: dict, commit: str, expected_hashes: dict | None = None) -> dict:
    if {path.name for path in directory.iterdir()} != set(FILES):
        raise ValueError("sample must contain exactly four canonical files")
    metadata = json.loads((directory / "metadata.json").read_text())
    validate_metadata(metadata, sample_id=sample_id(row), expected_commit=commit, require_1_2=True)
    if (directory / "prompt.txt").read_text() != PROMPT:
        raise ValueError("prompt drift")
    input_info, target_info = probe(directory / "input_video.mp4"), probe(directory / "target_video.mp4")
    if input_info["num_frames"] != NUM_FRAMES or target_info["num_frames"] != NUM_FRAMES or target_info["rate"] != "15/1":
        raise ValueError("output timing drift")
    hashes = {name: sha256(directory / name) for name in FILES}
    if hashes["input_video.mp4"] != row["rgb"]["sha256"]:
        raise ValueError("input is not exact publisher RGB")
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError("retained output hash drift")
    return hashes


def generate(manifest: dict, output: Path, cache: Path, commit: str, limit: int | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True); cache.mkdir(parents=True, exist_ok=True)
    rows = manifest["sources"] if limit is None else manifest["sources"][:limit]
    results = []
    with (output / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for row in rows:
            sid = sample_id(row); destination = output / sid; receipt_path = output / "receipts" / (sid + ".json")
            receipt_path.parent.mkdir(exist_ok=True)
            if destination.exists():
                receipt = json.loads(receipt_path.read_text())
                audit(destination, row, commit, receipt["hashes"])
                results.append({"sample_id": sid, "status": "skipped_verified"}); continue
            started = time.monotonic(); rgb = fetch(row["rgb"], cache); depth = fetch(row["depth"], cache)
            rgb_info, _ = require_source_pair(rgb, depth)
            staging = Path(tempfile.mkdtemp(prefix=".staging-" + sid + "-", dir=output))
            try:
                shutil.copy2(rgb, staging / "input_video.mp4")
                target_info = render_depth(depth, staging / "target_video.mp4")
                (staging / "prompt.txt").write_text(PROMPT)
                (staging / "metadata.json").write_bytes(_json_bytes(metadata_for(row, rgb_info, target_info, commit)))
                hashes = audit(staging, row, commit)
                receipt = {"schema": "task742-sample-qc/1", "sample_id": sid, "commit": commit,
                           "source_scene": row["scene"], "hashes": hashes,
                           "elapsed_seconds": time.monotonic() - started}
                with receipt_path.open("x") as stream:
                    stream.write(json.dumps(receipt, indent=2) + "\n"); stream.flush(); os.fsync(stream.fileno())
                staging.rename(destination)
            finally:
                if staging.exists(): shutil.rmtree(staging)
            results.append({"sample_id": sid, "status": "generated"})
    return {"schema": "task742-generation-result/1", "commit": commit, "selected": len(rows), "results": results}

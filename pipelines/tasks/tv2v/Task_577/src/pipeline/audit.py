"""Read-only audit of every target frame against retained publisher depth."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .media import depth_frames, measure_depth, render_frame
from .pipeline import audit_sample, digest_file


def audit_depth_fidelity(sample, row, depth):
    if digest_file(depth) != row["depth"]["sha256"]:
        raise ValueError("Audit depth does not match retained Raw")
    metadata = json.loads((sample / "metadata.json").read_text())
    scale = measure_depth(depth, row["num_frames"])
    for key in ("lower", "upper"):
        if metadata["optional"][f"scale_{key}"] != scale[key]:
            raise ValueError("Recorded sequence scale differs from Raw")
    return compare_depth_frames(sample / "target_video.mp4", depth, row["num_frames"], scale)


def compare_depth_frames(target, depth, frame_count, scale):
    """Same pixel audit for source inspection and formal metadata-bound samples."""
    frame_bytes = scale["height"] * scale["width"]
    errors = []
    # A temporary stream avoids pipe deadlocks and keeps RAM independent of clip length.
    with tempfile.TemporaryFile() as decoded:
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(target),
                        "-map", "0:v:0", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"],
                       stdout=decoded, stderr=subprocess.PIPE, check=True, timeout=300)
        if decoded.tell() != frame_bytes * frame_count:
            raise ValueError("Decoded target byte/geometry count differs from Raw")
        decoded.seek(0)
        for raw in depth_frames(depth, frame_count):
            observed = np.frombuffer(decoded.read(frame_bytes), dtype=np.uint8).reshape(raw.shape)
            expected = render_frame(raw, scale["lower"], scale["upper"])
            delta = np.abs(observed.astype(np.int16) - expected.astype(np.int16))
            errors.append({"mae": float(delta.mean()), "p99_absolute_error": float(np.quantile(delta, .99)),
                           "maximum_absolute_error": int(delta.max())})
    # Provisional engineering bounds for the pinned lossy codec, to be inspected on real Pilot data.
    passed = all(e["mae"] <= 3.0 and e["p99_absolute_error"] <= 12.0 for e in errors)
    return {"passed": passed, "frames_audited": len(errors), "scale": scale,
            "thresholds": {"maximum_frame_mae": 3.0, "maximum_frame_p99_absolute_error": 12.0},
            "frame_errors": errors}


def audit_output(manifest, output, cache, commit, limit=None):
    rows = manifest["sources"] if limit is None else manifest["sources"][:limit]
    samples = []
    seen_rgb, seen_pairs = set(), set()
    from .config import TASK_ID, TASK_NAME
    for row in rows:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{row['ordinal']:09d}"
        receipt = json.loads((output / "receipts" / f"{sample_id}.json").read_text())
        directory = output / sample_id
        hashes = audit_sample(directory, row, commit, receipt["hashes"])
        pair = (row["rgb"]["sha256"], row["depth"]["sha256"])
        if row["rgb"]["sha256"] in seen_rgb or pair in seen_pairs:
            raise ValueError("Exact source-content duplication in selected samples")
        seen_rgb.add(row["rgb"]["sha256"])
        seen_pairs.add(pair)
        fidelity = audit_depth_fidelity(directory, row, cache / row["depth"]["sha256"])
        samples.append({"sample_id": sample_id, "hashes": hashes, "depth_fidelity": fidelity})
    return {"schema_version": "task577-media-audit/1", "passed": all(s["depth_fidelity"]["passed"] for s in samples),
            "sample_count": len(samples), "samples": samples,
            "limitations": ["No sensor or metric-depth accuracy claim", "Source-family and near-duplicate audit is separate", "Human media decisions are separate"]}

"""Atomic four-file generation, deep semantic/media audit, exact resume."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from core.base import FULL_COMMIT, compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from . import config
from .circuit import construct
from .render import decoded_frames, drawing, encode

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metadata(index, scene, commit):
    sid = config.sample_id(index)
    value = {"schema_version": "1.2", "sample_id": sid,
             "task": {"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "v2v"},
             "source": {"dataset": f"{config.TASK_NAME}_procedural", "split": "generated",
                        "sample_id": scene["candidate_id"], "uri": f"generator://{config.TASK_ID}/{scene['candidate_id']}"},
             "media": {r: {"file": f"{r}_video.mp4", "width": config.WIDTH, "height": config.HEIGHT,
                           "fps": float(config.FPS), "num_frames": config.FRAMES} for r in ["input", "target"]},
             "pipeline": {"name": config.TASK_NAME, "version": config.VERSION, "commit": commit},
             "optional": scene, "identity": {"sample_fingerprint": ""}}
    value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
    validate_metadata(value, sample_id=sid, expected_commit=commit, require_1_2=True)
    return value


def audit_sample(path, index, commit):
    path = Path(path)
    if {p.name for p in path.iterdir()} != FILES or any(p.is_symlink() or not p.is_file() for p in path.iterdir()):
        raise ValueError("four-file contract failure")
    scene = construct(index)
    observed = json.loads((path / "metadata.json").read_text())
    validate_metadata(observed, sample_id=config.sample_id(index), expected_commit=commit, require_1_2=True)
    if observed != metadata(index, scene, commit):
        raise ValueError("metadata differs from reconstructed circuit authority")
    if (path / "prompt.txt").read_bytes() != (config.PROMPT + "\n").encode():
        raise ValueError("exact Prompt mismatch")
    minimum_psnr, maximum_exterior_mean, maximum_static_difference = 100.0, 0.0, 0
    role_hashes, decoded_sequences = {}, {}
    for role in ["input", "target"]:
        video = path / f"{role}_video.mp4"
        capture = cv2.VideoCapture(str(video))
        properties = tuple(round(capture.get(prop), 5) for prop in [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT])
        capture.release()
        if properties != (config.WIDTH, config.HEIGHT, config.FPS, config.FRAMES):
            raise ValueError(f"video property mismatch: {properties}")
        hashes, previous, count = [], None, 0
        decoded_sequences[role] = []
        for f, decoded in enumerate(decoded_frames(video)):
            count += 1
            decoded_sequences[role].append(decoded)
            expected, regions = drawing(scene, f, role == "target")
            difference = decoded.astype(np.float32) - expected.astype(np.float32)
            mse = float(np.mean(difference * difference))
            psnr = 100.0 if not mse else float(10 * np.log10(255**2 / mse))
            minimum_psnr = min(minimum_psnr, psnr)
            if psnr < 34:
                raise ValueError(f"frame render mismatch at {role}/{f}: PSNR={psnr}")
            if previous is not None and f >= 52:
                static_difference = int(np.max(np.abs(decoded.astype(np.int16) - previous.astype(np.int16))))
                maximum_static_difference = max(maximum_static_difference, static_difference)
                if static_difference:
                    raise ValueError("decoded final hold must be pixel-identical")
            for bulb, (x0, y0, x1, y1) in regions.items():
                # Exclude dark filament and outline; test the interior yellow channel signal.
                patch = decoded[y0 + 2:y1 - 1, x0 + 2:x1 - 1].astype(np.int16)
                yellow = float(np.mean((patch[:, :, 0] - patch[:, :, 2]) > 70)) > 0.30
                required = bulb in scene["initial_lit_bulbs"] or (role == "target" and f >= scene["activation_frames"].get(bulb, 1000))
                if yellow != required:
                    raise ValueError(f"visible bulb truth mismatch: {role}/{f}/{bulb}")
            hashes.append(hashlib.sha256(decoded.tobytes()).hexdigest())
            previous = decoded
        if count != config.FRAMES:
            raise ValueError("decoded frame count mismatch")
        role_hashes[role] = hashes
    # Exact pre-action and all-negative decoded equality, plus exterior preservation.
    for f, (a, b) in enumerate(zip(decoded_sequences["input"], decoded_sequences["target"], strict=True)):
        raw_a, regions = drawing(scene, f, False)
        raw_b, _ = drawing(scene, f, True)
        support = np.zeros((config.HEIGHT, config.WIDTH), dtype=np.uint8)
        for bulb in scene["newly_lit_bulbs"]:
            x0, y0, x1, y1 = regions[bulb]
            support[y0:y1 + 1, x0:x1 + 1] = 1
        if np.any(raw_a[support == 0] != raw_b[support == 0]):
            raise ValueError("renderer changed pixels outside bulb state support")
        if (f < config.CLOSE_END or scene["negative"]) and not np.array_equal(a, b):
            raise ValueError("pre-event/negative Input and Target must be decoded-identical")
        margin = cv2.dilate(support, np.ones((35, 35), np.uint8))
        exterior = float(np.mean(np.abs(a[margin == 0].astype(np.float32) - b[margin == 0].astype(np.float32))))
        maximum_exterior_mean = max(maximum_exterior_mean, exterior)
        if exterior > 0.5:
            raise ValueError("decoded exterior preservation failure")
    return {"status": "PASS", "candidate_index": index, "sample_id": config.sample_id(index),
            "fingerprint": observed["identity"]["sample_fingerprint"], "difficulty": scene["difficulty"],
            "negative": scene["negative"], "newly_lit": scene["newly_lit_bulbs"],
            "minimum_psnr_db": minimum_psnr, "maximum_exterior_mean": maximum_exterior_mean,
            "maximum_static_difference": maximum_static_difference,
            "decoded_sha256": role_hashes,
            "objects": [{"file": name, "bytes": (path / name).stat().st_size, "sha256": digest(path / name)} for name in sorted(FILES)]}


def generate_one(output, index, commit):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    final = output / config.sample_id(index)
    # Serialize writers at sample granularity; retained partials are never published.
    lock = output / f".{final.name}.lock"
    with lock.open("x"):
        pass
    try:
        if final.exists():
            result = audit_sample(final, index, commit)
            # Independently reproduce all four bytes before accepting existing media.
            temporary = Path(tempfile.mkdtemp(prefix=".resume-", dir=output))
        else:
            result = None
            temporary = Path(tempfile.mkdtemp(prefix=".partial-", dir=output))
        scene = construct(index)
        for role in ["input", "target"]:
            encode(scene, role, temporary / f"{role}_video.mp4")
        (temporary / "prompt.txt").write_text(config.PROMPT + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(json.dumps(metadata(index, scene, commit), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if result is not None:
            if any(digest(temporary / name) != digest(final / name) for name in FILES):
                raise ValueError("existing sample is not byte-identical; refusing overwrite")
            result["disposition"] = "verified-skipped"
            for name in FILES:
                (temporary / name).unlink()
            temporary.rmdir()
        else:
            result = audit_sample(temporary, index, commit)
            temporary.rename(final)
            result["disposition"] = "generated"
        return result
    finally:
        # This removes only our ephemeral lock, never sample data or failed evidence.
        lock.unlink()


def producing_commit(repository, formal):
    attested = os.environ.get("TASK407_CLEAN_CHECKOUT_COMMIT" if formal else "TASK407_DEVELOPMENT_COMMIT")
    if attested:
        if not FULL_COMMIT.fullmatch(attested):
            raise ValueError("host wrapper commit is not a full SHA")
        return attested
    if formal:
        return resolve_clean_commit(repository)
    return subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()

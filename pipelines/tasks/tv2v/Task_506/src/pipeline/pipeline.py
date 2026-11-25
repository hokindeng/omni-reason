"""Four-file generation with exact provenance, no-overwrite publication and validated resume."""

import ctypes
import errno
import fcntl
from fractions import Fraction
import hashlib
import json
import os
import pathlib
import subprocess
import uuid

from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)
from .config import (
    FILES,
    PIPELINE_VERSION,
    PROMPT,
    REPOSITORY,
    TASK_ID,
    TASK_NAME,
    sha256,
)
from .media import render
from .source import resolve_video


def write_json(path, value):
    with pathlib.Path(path).open("x", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())


def probe(path, ffprobe):
    p = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    streams = json.loads(p.stdout)["streams"]
    if len(streams) != 1:
        raise ValueError("expected one selected video stream")
    s = streams[0]
    return {
        "file": pathlib.Path(path).name,
        "width": int(s["width"]),
        "height": int(s["height"]),
        "fps": float(Fraction(s["avg_frame_rate"])),
        "num_frames": int(s["nb_read_frames"]),
    }


def timestamps(path, ffprobe):
    p = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    values = [
        float(x["best_effort_timestamp_time"]) for x in json.loads(p.stdout)["frames"]
    ]
    if not values or any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError("missing or non-increasing frame timestamps")
    return [x - values[0] for x in values]


def check_timing(source, sample, ffprobe):
    original = timestamps(source, ffprobe)
    a = timestamps(sample / "input_video.mp4", ffprobe)
    b = timestamps(sample / "target_video.mp4", ffprobe)
    if len(original) != len(a) or len(a) != len(b):
        raise ValueError("source/input/target frame count differs")
    if a != b or any(abs(x - y) > 0.0001 for x, y in zip(original, a)):
        raise ValueError("source/input/target frame timing differs")
    return {
        "frames": len(a),
        "source_timing_preserved": True,
        "input_target_timestamps_identical": True,
    }


def metadata_for(row, media, commit, cfg):
    item = row["source_item"]
    result = {
        "schema_version": "1.2",
        "sample_id": row["sample_id"],
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "SUTD-TrafficQA",
            "split": row["official_split"],
            "sample_id": str(row["vid_id"]),
            "uri": item["uri"],
        },
        "media": media,
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "record_id": row["record_id"],
            "duplicate_official_record_ids": row["duplicate_official_record_ids"],
            "question": row["q_body"],
            "options": [row["option" + str(i)] for i in range(4)],
            "correct_option_index": row["answer"],
            "question_type": row["q_type"],
            "official_perspective": row["perspective"],
            "verified_camera_mode": item["camera_mode"],
            "source_filename": row["vid_filename"],
            "source_group": row["source_group"],
            "assigned_split": row["assigned_split"],
            "source_sha256": item["sha256"],
            "source_version_id": item["version_id"],
            "annotation_file": row["annotation_file"],
            "annotation_sha256": cfg["source"]["file_sha256"][row["annotation_file"]],
            "source_roi_xywh": item["roi"],
            "source_frame_window": [0, media["input"]["num_frames"]],
        },
        "identity": {"sample_fingerprint": ""},
    }
    result["identity"]["sample_fingerprint"] = compute_sample_fingerprint(result)
    validate_metadata(
        result, sample_id=row["sample_id"], expected_commit=commit, require_1_2=True
    )
    return result


def file_inventory(folder):
    return {
        name: {"bytes": (folder / name).stat().st_size, "sha256": sha256(folder / name)}
        for name in FILES
    }


def check_package(folder, row, commit, cfg, runtime):
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or {x.name for x in folder.iterdir()} != set(FILES)
    ):
        raise ValueError("sample must contain exactly the four canonical files")
    if any(
        (folder / n).is_symlink()
        or not (folder / n).is_file()
        or (folder / n).stat().st_size <= 0
        for n in FILES
    ):
        raise ValueError("sample file is missing, empty or a symlink")
    raw_metadata = (folder / "metadata.json").read_text(encoding="utf-8")
    actual = json.loads(raw_metadata)
    validate_metadata(
        actual, sample_id=folder.name, expected_commit=commit, require_1_2=True
    )
    media = {
        role: probe(folder / (role + "_video.mp4"), runtime["ffprobe"])
        for role in ("input", "target")
    }
    expected = metadata_for(row, media, commit, cfg)
    if raw_metadata != json.dumps(expected, ensure_ascii=False, indent=2) + "\n":
        raise ValueError(
            "metadata bytes differ from current official source and canonical write profile"
        )
    if (folder / "prompt.txt").read_bytes() != PROMPT.format(
        question=row["q_body"]
    ).encode():
        raise ValueError("prompt differs from the official per-sample template")
    if any(
        media["input"][k] != media["target"][k]
        for k in ("width", "height", "fps", "num_frames")
    ):
        raise ValueError("input/target media properties differ")
    if (media["input"]["width"], media["input"]["height"]) != (960, 640):
        raise ValueError("unexpected output canvas")
    return file_inventory(folder), actual["identity"]["sample_fingerprint"]


def rename_noreplace(source, destination):
    """Linux atomic directory publication, including a last-moment destination collision."""
    libc = ctypes.CDLL(None, use_errno=True)
    fn = libc.renameat2
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    fn.restype = ctypes.c_int
    if fn(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise FileExistsError(destination)
        raise OSError(code, os.strerror(code), destination)


def generate_one(row, source_root, output, state, commit, cfg, runtime):
    source = resolve_video(source_root, row["source_item"])
    destination = output / row["sample_id"]
    receipt_path = state / (row["sample_id"] + ".json")
    if destination.exists():
        inventory, fingerprint = check_package(destination, row, commit, cfg, runtime)
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if (
                receipt["files"] != inventory
                or receipt["fingerprint"] != fingerprint
                or receipt["commit"] != commit
            ):
                raise ValueError(
                    "existing sample differs from its generation receipt; refusing overwrite"
                )
            check_timing(source, destination, runtime["ffprobe"])
            return dict(receipt, disposition="skipped")
    else:
        inventory = None
    work = state / ("work-" + str(row["record_id"]) + "-" + uuid.uuid4().hex)
    work.mkdir()
    render_dir = work / "render"
    report = render(
        source,
        row["source_item"]["roi"],
        row["answer_text"],
        render_dir,
        runtime["ffmpeg"],
        runtime["ffprobe"],
        pathlib.Path(runtime["DejaVuSans.ttf"]),
    )
    staged = work / row["sample_id"]
    staged.mkdir()
    for name in ("input_video.mp4", "target_video.mp4"):
        os.rename(render_dir / name, staged / name)
    media = {
        role: probe(staged / (role + "_video.mp4"), runtime["ffprobe"])
        for role in ("input", "target")
    }
    metadata = metadata_for(row, media, commit, cfg)
    with (staged / "prompt.txt").open("xb") as f:
        f.write(PROMPT.format(question=row["q_body"]).encode())
    write_json(staged / "metadata.json", metadata)
    new_inventory, fingerprint = check_package(staged, row, commit, cfg, runtime)
    timing = check_timing(source, staged, runtime["ffprobe"])
    if resolve_clean_commit(REPOSITORY) != commit:
        raise ValueError("producing code changed during generation")
    receipt = {
        "sample_id": row["sample_id"],
        "commit": commit,
        "fingerprint": fingerprint,
        "files": new_inventory,
        "timing": timing,
        "outside_banner_changed_channels": report["outside_banner_changed_channels"],
        "target_unique_banner_hashes": report["target_unique_banner_hashes"],
    }
    if receipt_path.exists() and json.loads(receipt_path.read_text()) != receipt:
        raise ValueError("recreated sample differs from the retained receipt")
    if inventory is not None:
        if inventory != new_inventory:
            raise ValueError(
                "unreceipted existing sample fails exact reproduction; refusing overwrite"
            )
        disposition = "skipped_after_reproduction"
    else:
        rename_noreplace(staged, destination)
        disposition = "generated"
    if not receipt_path.exists():
        write_json(receipt_path, receipt)
    return dict(receipt, disposition=disposition)


def generate(
    candidates,
    source_root,
    output,
    state_root,
    commit,
    cfg,
    runtime,
    config_digest,
    catalog_digest,
    limit,
):
    output = pathlib.Path(output).resolve()
    state_root = pathlib.Path(state_root).resolve()
    if (
        output.is_relative_to(REPOSITORY)
        or state_root.is_relative_to(REPOSITORY)
        or state_root.is_relative_to(output)
    ):
        raise ValueError(
            "media and control records must be outside the code repository and sample root"
        )
    if type(limit) is not int or limit <= 0:
        raise ValueError("--num-samples must be a positive integer")
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "commit": commit,
        "config_sha256": config_digest,
        "catalog_sha256": catalog_digest,
    }
    run_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    location_key = hashlib.sha256(str(output).encode()).hexdigest()[:16]
    state = state_root / location_key / run_key
    state.mkdir(parents=True, exist_ok=True)
    with (state_root / (location_key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        allowed = {x["sample_id"] for x in candidates}
        if any(x.name not in allowed for x in output.iterdir()):
            raise ValueError("output contains data outside this catalog")
        records = []
        for row in candidates[:limit]:
            if resolve_clean_commit(REPOSITORY) != commit:
                raise ValueError("producing code changed")
            records.append(
                generate_one(row, source_root, output, state, commit, cfg, runtime)
            )
        if resolve_clean_commit(REPOSITORY) != commit:
            raise ValueError("code changed before the generation run was completed")
    if len({x["fingerprint"] for x in records}) != len(records):
        raise ValueError("duplicate sample fingerprints")
    binding = dict(
        identity,
        samples=[{k: v for k, v in x.items() if k != "disposition"} for x in records],
    )
    generation_run_id = hashlib.sha256(
        json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    result = {
        "schema": "task506-local-generation/1",
        "status": "PASS",
        "generation_run_id": generation_run_id,
        **identity,
        "candidate_count": len(candidates),
        "requested_first_n": limit,
        "sample_count": len(records),
        "object_count": 4 * len(records),
        "payload_bytes": sum(y["bytes"] for x in records for y in x["files"].values()),
        "generated": sum(x["disposition"] == "generated" for x in records),
        "skipped": sum(x["disposition"].startswith("skipped") for x in records),
        "samples": records,
    }
    report = state / ("run-" + uuid.uuid4().hex + ".json")
    write_json(report, result)
    return result, report

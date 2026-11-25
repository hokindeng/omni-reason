"""Lossless Input retiming and native Target pairing; local output is atomic."""

import binascii
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import zipfile
from fractions import Fraction
from pathlib import Path

from core import compute_sample_fingerprint, validate_metadata

from .config import (
    BUCKET,
    KEY,
    REVISION,
    TASK_ID,
    TASK_NAME,
    VERSION,
    VERSION_ID,
    sample_id,
)
from .media import (
    probe_video,
    validate_pair,
    validate_sample_directory,
)
from .remote_zip import S3RangeReader


def decoded_hash(path):
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip().removeprefix("SHA256=")


def retime_input(source, destination, target_fps):
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("Target frame rate must be finite and positive")
    rate = Fraction(str(target_fps)).limit_denominator(1_000_000)
    timescale = rate.numerator * 1000
    frame_ticks = rate.denominator * 1000
    native = probe_video(source, full_decode=False)
    # Preserve H.264 packets/profile and scale PTS/DTS plus packet duration.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-itsscale",
            format(native.fps / target_fps, ".17g"),
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-map_metadata",
            "-1",
            "-c:v",
            "copy",
            "-bsf:v",
            (
                f"setts=time_base=1/{timescale}:prescale=1:"
                f"pts=round(PTS/{frame_ticks})*{frame_ticks}:"
                f"dts=round(DTS/{frame_ticks})*{frame_ticks}:duration={frame_ticks}"
            ),
            "-movflags",
            "+faststart",
            "-video_track_timescale",
            str(timescale),
            "-n",
            str(destination),
        ],
        check=True,
        capture_output=True,
    )
    before = decoded_hash(source)
    after = decoded_hash(destination)
    if before != after:
        raise ValueError("Input decoded frames changed during retiming")
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(destination),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    frames = json.loads(result.stdout)["frames"]
    if len(frames) != native.num_frames or any(
        abs(float(frame["best_effort_timestamp_time"]) - n / target_fps) > 0.000001
        for n, frame in enumerate(frames)
    ):
        raise ValueError(
            "Input is not uniformly frame-index aligned after lossless remux"
        )
    return before


def _verify_native(path, member):
    crc = 0
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            crc = binascii.crc32(b, crc)
    if path.stat().st_size != member["bytes"] or f"{crc:08x}" != member["crc32"]:
        raise ValueError("native member CRC/size mismatch")


def metadata_for(index, row, commit, left, right, native, frame_hash):
    sid = Path(row["prompt_member"]).name.removesuffix("_prompt.txt")
    meta = {
        "schema_version": "1.2",
        "sample_id": sample_id(index),
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": f"RefVideo6M/RefVideo6M@{REVISION}",
            "split": "publisher-unsplit",
            "sample_id": sid,
            "uri": f"s3://{BUCKET}/{KEY}?versionId={VERSION_ID}#{row['prompt_member']}",
        },
        "media": {"input": left.metadata("input"), "target": right.metadata("target")},
        "pipeline": {"name": TASK_NAME, "version": VERSION, "commit": commit},
        "optional": {
            "source_prompt_ordinal": row["ordinal"],
            "source_prompt_sha256": row["prompt_sha256"],
            "native_input_sha256": native.sha256,
            "native_input_fps": native.fps,
            "input_decoded_sha256": frame_hash,
            "input_sha256": left.sha256,
            "target_sha256": right.sha256,
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    meta["identity"]["sample_fingerprint"] = compute_sample_fingerprint(meta)
    validate_metadata(
        meta, sample_id=sample_id(index), expected_commit=commit, require_1_2=True
    )
    return meta


def generate(inventory, indices, output, commit, client=None, native_cache=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # An exclusive per-output lock prevents two writers from racing the atomic rename.
    lock = output / ".task447-generation.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    records = []
    try:
        for index in indices:
            row = inventory["candidates"][index]
            destination = output / sample_id(index)
            prompt = row["metadata"]["instructions"][0]
            if destination.exists():
                meta, _, _ = validate_sample_directory(
                    destination, expected_commit=commit, expected_prompt=prompt
                )
                if meta["optional"]["source_prompt_sha256"] != row[
                    "prompt_sha256"
                ] or meta["source"]["sample_id"] != Path(
                    row["prompt_member"]
                ).name.removesuffix("_prompt.txt"):
                    raise ValueError("resume source identity differs")
                if (
                    decoded_hash(destination / "input_video.mp4")
                    != meta["optional"]["input_decoded_sha256"]
                ):
                    raise ValueError("resume decoded Input differs")
                records.append(
                    {
                        "index": index,
                        "sample_id": sample_id(index),
                        "status": "skipped-valid",
                    }
                )
                continue
            with tempfile.TemporaryDirectory(
                prefix=f".{sample_id(index)}-", dir=output
            ) as temp:
                temp = Path(temp)
                native_path = temp / "native_input.mp4"
                unit = temp / "unit"
                unit.mkdir()
                paths = {"input": native_path, "target": unit / "target_video.mp4"}
                cached = (
                    None
                    if native_cache is None
                    else Path(native_cache) / f"{index:03d}"
                )
                if cached is not None and all(
                    (cached / f"{role}_video.mp4").is_file() for role in paths
                ):
                    supplied = json.loads(
                        (cached / "publisher-prompt.json").read_text()
                    )
                    if supplied != row["metadata"]:
                        raise ValueError("cached prompt differs")
                    for role, p in paths.items():
                        shutil.copyfile(cached / f"{role}_video.mp4", p)
                else:
                    if client is None:
                        raise ValueError("S3 client required for uncached native media")
                    with zipfile.ZipFile(
                        S3RangeReader(client, **inventory["archive"])
                    ) as archive:
                        raw_prompt = archive.read(row["prompt_member"])
                        if (
                            hashlib.sha256(raw_prompt).hexdigest()
                            != row["prompt_sha256"]
                            or json.loads(raw_prompt) != row["metadata"]
                        ):
                            raise ValueError("native Prompt identity differs")
                        for role, p in paths.items():
                            with (
                                archive.open(row["members"][role]["path"]) as src,
                                p.open("xb") as dst,
                            ):
                                shutil.copyfileobj(src, dst)
                for role, p in paths.items():
                    _verify_native(p, row["members"][role])
                native = probe_video(native_path)
                right = probe_video(paths["target"])
                if native.num_frames != right.num_frames or native.num_frames < 2:
                    raise ValueError("native pair frame counts differ or are too short")
                frame_hash = retime_input(
                    native_path, unit / "input_video.mp4", right.fps
                )
                left = probe_video(unit / "input_video.mp4")
                validate_pair(left, right)
                if (left.width, left.height, left.num_frames) != (
                    native.width,
                    native.height,
                    native.num_frames,
                ):
                    raise ValueError("Input geometry/frame count changed")
                meta = metadata_for(index, row, commit, left, right, native, frame_hash)
                (unit / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
                (unit / "metadata.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                validate_sample_directory(
                    unit,
                    expected_sample_id=sample_id(index),
                    expected_commit=commit,
                    expected_prompt=prompt,
                )
                if destination.exists():
                    raise FileExistsError(destination)
                os.rename(unit, destination)
                records.append(
                    {
                        "index": index,
                        "sample_id": sample_id(index),
                        "status": "generated",
                        "input_sha256": left.sha256,
                        "target_sha256": right.sha256,
                        "input_decoded_sha256": frame_hash,
                    }
                )
            print(json.dumps(records[-1]), flush=True)
    finally:
        lock.unlink()
    return records

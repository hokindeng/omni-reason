"""Four-file building blocks; formal entry remains blocked until source sealing."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile

import numpy as np
from PIL import Image
from core import compute_sample_fingerprint, validate_metadata
from .config import REQUIRED_FILES, TASK_ID, TASK_NAME, VERSION, sample_id
from .rendering import FPS, PROMPT, SIZE, WINDOW_FRAMES, contract_digest, frame_facts, render_frame
from .source import decode_jpeg, digest, require


def validate_runtime():
    require(Image.__version__ == "10.4.0" and np.__version__ == "2.0.2", "locked Python dependencies differ")
    facts = {}
    for binary in ("ffmpeg", "ffprobe"):
        output = subprocess.check_output([binary, "-version"], text=True, timeout=20)
        require(output.splitlines()[0].startswith(binary + " version 7.1.1"), "FFmpeg/FFprobe version differs")
        facts[binary] = hashlib.sha256(output.encode()).hexdigest()
    return facts


def metadata_for(candidate, *, raw_binding, commit, source_frames):
    """raw_binding is verified externally, never accepted as an arbitrary CLI URI."""
    require(candidate["sample_id"] == sample_id(candidate["ordinal"]), "wrong sample ID")
    require(candidate["num_frames"] == WINDOW_FRAMES, "wrong candidate length")
    require(len(source_frames) == WINDOW_FRAMES, "wrong source frame binding count")
    require([row.get("frame") for row in source_frames] ==
            list(range(candidate["start_frame"], candidate["start_frame"] + WINDOW_FRAMES)),
            "source frame order/gap mismatch")
    require(all(isinstance(row.get("sha256"), str) and len(row["sha256"]) == 64 and
                set(row["sha256"]) <= set("0123456789abcdef") for row in source_frames),
            "invalid JPEG content digest")
    require(set(raw_binding) == {"uri", "version_id", "archive_sha256", "readback_receipt_sha256"},
            "raw binding requires a complete exact-version readback")
    uri = raw_binding["uri"]
    require(isinstance(uri, str) and uri.startswith("s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/") and
            "?" not in uri and "#" not in uri and "/../" not in uri, "invalid Raw URI")
    require(isinstance(raw_binding["version_id"], str) and raw_binding["version_id"] not in ("", "null"),
            "missing exact Raw VersionId")
    for key in ("archive_sha256", "readback_receipt_sha256"):
        require(isinstance(raw_binding[key], str) and len(raw_binding[key]) == 64 and
                set(raw_binding[key]) <= set("0123456789abcdef"), "invalid Raw content binding")
    logical = {
        "schema_version": "1.2",
        "sample_id": candidate["sample_id"],
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {"dataset": "SoccerNet Game State gamestate-2024",
                   "split": candidate["split"],
                   "sample_id": candidate["sequence"] + ":" + str(candidate["start_frame"]),
                   "uri": uri},
        "media": {role: {"file": role + "_video.mp4", "width": SIZE[0], "height": SIZE[1],
                         "fps": FPS, "num_frames": WINDOW_FRAMES} for role in ("input", "target")},
        "pipeline": {"name": TASK_NAME, "version": VERSION, "commit": commit},
        "optional": {"sequence": candidate["sequence"], "start_frame": candidate["start_frame"],
                     "num_frames": WINDOW_FRAMES, "label_sha256": candidate["label_sha256"],
                     "source_frames_sha256": digest(source_frames), "raw_binding": raw_binding,
                     "render_contract_sha256": contract_digest(),
                     "prompt_sha256": hashlib.sha256((PROMPT + "\n").encode()).hexdigest()},
        "identity": {"sample_fingerprint": ""},
    }
    logical["identity"]["sample_fingerprint"] = compute_sample_fingerprint(logical)
    validate_metadata(logical, sample_id=candidate["sample_id"], expected_commit=commit, require_1_2=True)
    return logical


def paired_frames(raw_jpegs, pitches):
    require(len(raw_jpegs) == len(pitches) == WINDOW_FRAMES, "incomplete window")
    for raw, lines in zip(raw_jpegs, pitches):
        require(frame_facts(lines)["eligible"], "window contains an ineligible frame")
        with decode_jpeg(raw) as source:
            input_frame = source.resize(SIZE, Image.Resampling.LANCZOS)
        target_frame = render_frame(lines)
        yield input_frame, target_frame


def encode_video(frames, destination):
    """Create only. All encodes use frozen thread count/settings and no audio."""
    command = ["ffmpeg", "-v", "error", "-nostdin", "-n",
               "-filter_threads", "1", "-filter_complex_threads", "1",
               "-fflags", "+bitexact", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", "960x540", "-r", "25", "-threads", "1", "-i", "pipe:0",
               "-an", "-c:v", "libx264", "-threads", "1", "-preset", "fast",
               "-crf", "0", "-x264-params",
               "threads=1:lookahead-threads=1:sync-lookahead=0:cpu-independent=1",
               "-sws_flags", "+accurate_rnd+bitexact", "-flags:v", "+bitexact",
               "-fflags", "+bitexact", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)]
    with tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=stderr)
        try:
            count = 0
            for frame in frames:
                require(frame.size == SIZE and frame.mode == "RGB", "wrong encoder frame format")
                process.stdin.write(frame.tobytes())
                count += 1
            process.stdin.close()
            require(process.wait(timeout=120) == 0, "encoder failed")
            require(count == WINDOW_FRAMES, "wrong encoder frame count")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def source_yuv420_roundtrip(frames):
    """Canonical RGB -> YUV420 -> RGB baseline with matched deterministic swscale."""
    raw = b"".join(frame.tobytes() for frame in frames)
    for source_format, output_format in (("rgb24", "yuv420p"), ("yuv420p", "rgb24")):
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", source_format,
             "-s", "960x540", "-r", "25", "-i", "pipe:0", "-filter_threads", "1",
             "-threads", "1", "-sws_flags", "+accurate_rnd+bitexact", "-pix_fmt", output_format,
             "-f", "rawvideo", "pipe:1"], input=raw, stderr=subprocess.PIPE, timeout=120)
    require(len(raw) == WINDOW_FRAMES * SIZE[0] * SIZE[1] * 3, "baseline frame count differs")
    return raw


def validate_video(path, expected, *, role="target"):
    """Complete decode + per-frame source-derived pixel and timestamp check."""
    require(len(expected) == WINDOW_FRAMES, "incorrect expected frame count")
    probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_frames", "-of", "json", str(path)],
        timeout=120))
    require(len(probe["streams"]) == 1, "extra stream/audio")
    stream = probe["streams"][0]
    require(stream.get("codec_type") == "video" and stream.get("codec_name") == "h264" and
            stream.get("pix_fmt") == "yuv420p" and
            (stream.get("width"), stream.get("height")) == SIZE and
            stream.get("avg_frame_rate") == "25/1", "video header mismatch")
    timeline = probe["frames"]
    require(len(timeline) == WINDOW_FRAMES and all(
        abs(float(row["best_effort_timestamp_time"]) - i/FPS) < 1e-5
        for i, row in enumerate(timeline)), "frame count/timeline mismatch")
    output = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-xerror",
                             "-err_detect", "explode", "-threads", "1", "-i", str(path),
                             "-map", "0:v:0", "-an", "-sn", "-fps_mode", "passthrough",
                             "-threads", "1", "-sws_flags", "+accurate_rnd+bitexact", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                            check=True, capture_output=True, timeout=120)
    require(not output.stderr, "decoder error")
    require(len(output.stdout) == WINDOW_FRAMES * SIZE[0] * SIZE[1] * 3, "decoded frame count mismatch")
    decoded = np.frombuffer(output.stdout, dtype=np.uint8).reshape(WINDOW_FRAMES, SIZE[1], SIZE[0], 3)
    require(role in {"input", "target"}, "unknown media role")
    if role == "input":
        # CRF0 is lossless in YUV420, not RGB. Compare against the exact required
        # representation conversion rather than pretending chroma subsampling
        # has no error. This requires byte equality, not a relaxed PSNR limit.
        baseline = source_yuv420_roundtrip(expected)
        require(output.stdout == baseline, "decoded input differs from exact source YUV420 representation")
    min_psnr, max_mae = 99.0, 0.0
    for frame, reference in zip(decoded, expected):
        delta = frame.astype(np.float32) - np.asarray(reference, dtype=np.float32)
        mse, mae = float(np.mean(delta * delta)), float(np.mean(np.abs(delta)))
        psnr = 99.0 if mse == 0 else float(10 * np.log10(255**2/mse))
        if role == "target":
            require(psnr >= 32 and mae <= 5, "decoded pixels disagree with source renderer")
        min_psnr, max_mae = min(min_psnr, psnr), max(max_mae, mae)
    return {"decoded_frames": WINDOW_FRAMES, "minimum_psnr_db": min_psnr, "maximum_mae": max_mae,
            "pixel_oracle": "exact_source_yuv420_roundtrip" if role == "input" else "source_rgb_psnr32_mae5"}


def metadata_bytes(metadata):
    # Canonical shared section order is significant to the team writer profile.
    return (json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def _read_at(descriptor, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=descriptor)
    with os.fdopen(fd, "rb") as handle:
        require(stat.S_ISREG(os.fstat(handle.fileno()).st_mode), "nonregular sample payload")
        return handle.read()


def publish_payloads(output_root, metadata, payloads):
    """Testable create-only publication; metadata is the final commit marker.

    Existing files must equal freshly reproduced bytes. Partial directories are
    preserved and rejected, never silently repaired or removed.
    """
    require(set(payloads) == set(REQUIRED_FILES) - {"metadata.json"}, "wrong payload set")
    validate_metadata(metadata, sample_id=metadata["sample_id"], expected_commit=metadata["pipeline"]["commit"],
                      require_1_2=True)
    suffix = metadata["sample_id"].rsplit("_", 1)[-1]
    require(len(suffix) == 9 and suffix.isdigit() and metadata["sample_id"] == sample_id(int(suffix)) and
            metadata["task"] == {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "unsafe sample directory")
    require(payloads["prompt.txt"] == (PROMPT + "\n").encode(), "incorrect Prompt bytes")
    expected = {**payloads, "metadata.json": metadata_bytes(metadata)}
    require(not Path(output_root).is_symlink(), "output root must not be a symlink")
    root = Path(output_root).resolve(strict=True)
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    name = metadata["sample_id"]
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        try:
            os.mkdir(name, mode=0o700, dir_fd=descriptor)
            created = True
        except FileExistsError:
            created = False
        folder = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
        try:
            if not created:
                require(set(os.listdir(folder)) == set(REQUIRED_FILES), "incomplete or extra-file sample; refusing resume")
                different = [n for n, b in expected.items() if _read_at(folder, n) != b]
                require(not different, "resume byte/identity conflict: " + ", ".join(different))
                return {"status": "skipped", "sample_id": name}
            for filename in REQUIRED_FILES:
                fd = os.open(filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=folder)
                with os.fdopen(fd, "wb") as handle:
                    handle.write(expected[filename])
                    handle.flush()
                    os.fsync(handle.fileno())
            os.fsync(folder)
            require(set(os.listdir(folder)) == set(REQUIRED_FILES), "published file set changed")
            require(all(_read_at(folder, n) == b for n, b in expected.items()), "published content changed")
        finally:
            os.close(folder)
        os.fsync(descriptor)
        return {"status": "written", "sample_id": name}
    finally:
        os.close(descriptor)


def write_window(output_root, candidate, *, raw_jpegs, pitches, raw_binding, commit, source_frames):
    """Reproduce and fully validate bytes before calling the publisher, including resume."""
    validate_runtime()
    metadata = metadata_for(candidate, raw_binding=raw_binding, commit=commit, source_frames=source_frames)
    require(len(raw_jpegs) == WINDOW_FRAMES and all(
        hashlib.sha256(raw).hexdigest() == record["sha256"]
        for raw, record in zip(raw_jpegs, source_frames)), "JPEG bytes differ from bound source frames")
    inputs, targets = [], []
    try:
        for input_frame, target_frame in paired_frames(raw_jpegs, pitches):
            inputs.append(input_frame)
            targets.append(target_frame)
        with tempfile.TemporaryDirectory(prefix="task468-encode-") as temporary:
            files, checks = {}, {}
            for role, frames in (("input", inputs), ("target", targets)):
                path = Path(temporary) / (role + "_video.mp4")
                encode_video(frames, path)
                checks[role] = validate_video(path, frames, role=role)
                files[path.name] = path.read_bytes()
            files["prompt.txt"] = (PROMPT + "\n").encode()
            result = publish_payloads(output_root, metadata, files)
            return {**result, "checks": checks,
                    "sha256": {n: hashlib.sha256(b).hexdigest()
                               for n, b in {**files, "metadata.json": metadata_bytes(metadata)}.items()}}
    finally:
        for image in inputs + targets:
            image.close()

from __future__ import annotations
import concurrent.futures, multiprocessing, re, itertools
from collections import OrderedDict
import argparse, ctypes, functools, gzip, hashlib, io, json, os, subprocess, tempfile
from pathlib import Path
import boto3, h5py, imageio_ffmpeg, numpy as np
from core.base import (
    compute_sample_fingerprint,
    validate_sample_directory,
    validate_metadata,
)
from core.runtime import resolve_clean_commit
from .config import load_config
from .renderer import WIDTH, HEIGHT, FPS, PALETTE, BRIGHTNESS, POSITIONS, render, reference_bytes

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parents[2]
FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json", "reference/traffic_legend.png"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def config():
    return load_config()


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode()


def get_bytes(uri, version=None):
    if not uri.startswith("s3://"):
        raise ValueError("source URI must be s3")
    bucket, key = uri[5:].split("/", 1)
    params = {"Bucket": bucket, "Key": key}
    if version:
        params["VersionId"] = version
    result = boto3.client("s3", region_name="us-east-1").get_object(**params)
    try:
        return result["Body"].read()
    finally:
        result["Body"].close()


@functools.lru_cache(maxsize=1)
def source(uri, version, expected_sha):
    b = get_bytes(uri, version)
    if sha(b) != expected_sha:
        raise ValueError("Raw source checksum mismatch")
    return b


def load_manifest(c, path=None):
    b = (
        Path(path).read_bytes()
        if path
        else get_bytes(c["raw_manifest"]["uri"], c["raw_manifest"]["version_id"])
    )
    if sha(b) != c["raw_manifest"]["sha256"]:
        raise ValueError("source manifest identity mismatch")
    m = json.loads(gzip.decompress(b) if b.startswith(bytes([31, 139])) else b)
    if m.get("schema") == "task488-raw-inventory/2":
        from .population import WindowPopulation, audit_sequence_deduplication

        audit_sequence_deduplication(m)
        if m["window_stride"] != c["windows"]["stride"]:
            raise ValueError("manifest/config stride mismatch")
        m["windows"] = WindowPopulation(m)
    ws = m["windows"]
    if (
        len(ws) != m["eligible_count"]
        or len(ws) != c["expected_eligible_count"]
        or len(ws) < 1000
    ):
        raise ValueError("manifest population mismatch")
    if len({w["sample_id"] for w in ws}) != len(ws):
        raise ValueError("duplicate sample ID")
    groups = {}
    for i, w in enumerate(ws):
        if w["ordinal"] != i or w[
            "sample_id"
        ] != "Task_488_urban_traffic_flow_nowcasting_" + str(i).zfill(9):
            raise ValueError("noncanonical ID/order")
        group = (w["city"], w["date"])
        groups.setdefault(group, set()).add(w["split"])
        if (w["city"] == "BERLIN") != (w["split"] == "test"):
            raise ValueError("heldout city leak")
        if (
            w["city"] in c["split"].get("overlapping_release_cities_training", [])
            and w["split"] != "train"
        ):
            raise ValueError("cross-release city split leakage")
    if any(len(s) != 1 for s in groups.values()):
        raise ValueError("date group leakage")
    return m


@functools.lru_cache(maxsize=1)
def normalized_day(uri, version, expected_sha, release, indices, channels):
    expected_indices = {
        2020: tuple(range(8)),
        2021: tuple(range(8)),
        2022: (0, 1, 4, 5, 6, 7, 2, 3),
    }
    if release not in expected_indices or indices != expected_indices[release]:
        raise ValueError("unverified source channel adapter")
    if channels != (9 if release == 2020 else 8):
        raise ValueError("source release/channel mismatch")
    b = source(uri, version, expected_sha)
    with h5py.File(io.BytesIO(b), "r") as h:
        if set(h.keys()) != {"array"}:
            raise ValueError("source HDF5 keys")
        d = h["array"]
        if d.dtype != np.uint8 or d.shape not in (
            (288, 495, 436, channels),
            (1, 288, 495, 436, channels),
        ):
            raise ValueError("source complete-day shape")
        a = d[...] if d.ndim == 4 else d[0, ...]
    a = np.ascontiguousarray(a[..., list(indices)])
    a.flags.writeable = False
    return a


def frames(w):
    day = normalized_day(
        w["source_uri"],
        w["source_version_id"],
        w["source_sha256"],
        w.get("source_release", 2021),
        tuple(w.get("source_channel_indices", range(8))),
        w.get("source_channels", 8),
    )
    start = w["start_frame"]
    if not isinstance(start, int) or not 0 <= start <= 264:
        raise ValueError("source window start")
    a = day[start : start + 24]
    if a.shape != (24, 495, 436, 8) or a.dtype != np.uint8:
        raise ValueError("window shape")
    if np.any(np.count_nonzero(a[..., ::2], axis=(1, 2, 3)) == 0):
        raise ValueError("zero activity frame")
    return a


def metadata(w, commit):
    t = {"id": "Task_488", "name": "urban_traffic_flow_nowcasting", "modality": "rv2v"}
    s = {
        "dataset": "Traffic4cast " + str(w.get("source_release", 2021)),
        "split": w["split"],
        "sample_id": str(w.get("source_release", 2021))
        + "/"
        + w["city"]
        + "/"
        + w["date"]
        + "/"
        + str(w["start_frame"]),
        "uri": w["source_uri"],
    }
    media = {
        role: {
            "file": role + "_video.mp4",
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "num_frames": 12,
        }
        for role in ("input", "target")
    }
    optional = {
        "city": w["city"],
        "date": w["date"],
        "start_frame": w["start_frame"],
        "input_range": w["input_range"],
        "target_range": w["target_range"],
        "source_version_id": w["source_version_id"],
        "source_sha256": w["source_sha256"],
        "source_release": w.get("source_release", 2021),
        "source_channel_indices": w.get("source_channel_indices", list(range(8))),
    }
    m = {
        "schema_version": "1.0",
        "sample_id": w["sample_id"],
        "task": t,
        "source": s,
        "media": media,
        "reference": {"directory": "reference", "assets": [{
            "path": "reference/traffic_legend.png",
            "mime_type": "image/png",
            "bytes": len(reference_bytes()),
            "sha256": sha(reference_bytes()),
            "properties": {"width": WIDTH, "height": 132},
        }]},
        "pipeline": {
            "name": t["name"],
            "version": config()["version"],
            "commit": commit,
        },
        "optional": optional,
        "identity": {},
    }
    m["identity"]["sample_fingerprint"] = compute_sample_fingerprint(m)
    validate_metadata(
        m, sample_id=w["sample_id"], expected_commit=commit
    )
    return m


_ENCODING_CACHE = OrderedDict()
_ENCODING_CACHE_LIMIT = 26


def encode(path, a):
    if a.shape != (12, 495, 436, 8) or a.dtype != np.uint8:
        raise ValueError("encoding requires exactly twelve source frames")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    c = config()
    if sha(Path(ffmpeg).read_bytes()) != c["ffmpeg_sha256"]:
        raise ValueError("FFmpeg binary drift")
    cache_key = (sha(a.tobytes()), sha(json_bytes(c)))
    if cache_key in _ENCODING_CACHE:
        with Path(path).open("xb") as output:
            output.write(_ENCODING_CACHE[cache_key])
        _ENCODING_CACHE.move_to_end(cache_key)
        return
    args = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        str(WIDTH) + "x" + str(HEIGHT),
        "-framerate",
        "1",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "12",
        "-pix_fmt",
        "yuv420p",
        "-sws_flags",
        "neighbor+bitexact",
        "-threads",
        "1",
        "-x264-params",
        "threads=1:keyint=12:min-keyint=12:scenecut=0:bframes=0",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        "-n",
        str(path),
    ]
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in a:
            proc.stdin.write(render(frame).tobytes())
        proc.stdin.close()
        err = proc.stderr.read()
        rc = proc.wait()
        if rc:
            raise RuntimeError("FFmpeg failed: " + err.decode(errors="replace")[-1000:])
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    # With five-minute starts, the matching Input occurs twelve windows later.
    _ENCODING_CACHE[cache_key] = Path(path).read_bytes()
    _ENCODING_CACHE.move_to_end(cache_key)
    while len(_ENCODING_CACHE) > _ENCODING_CACHE_LIMIT:
        _ENCODING_CACHE.popitem(last=False)


def audit_direction_colors(got, frame):
    """Measure active road cells separately so black background cannot hide damage."""
    correct = count = 0
    rgb_error = brightness_error = 0.0
    background_max = 0
    for k, (row, col) in enumerate(POSITIONS):
        # All four pixels in a directional block must retain the same semantics.
        volume, speed = frame[..., 2 * k], frame[..., 2 * k + 1]
        active = volume > 0
        for dy in range(2):
            for dx in range(2):
                rgb = got[row + dy : 1980 : 4, col + dx : 1744 : 4].astype(np.float32)
                actual = rgb[active]
                expected = (
                    PALETTE[speed[active] // 32] * BRIGHTNESS[volume[active], None]
                    + 127
                ) // 255
                chroma = actual / np.maximum(actual.max(axis=1, keepdims=True), 1)
                bins = (
                    ((chroma[:, None, :] - PALETTE[None, :, :] / 255) ** 2)
                    .sum(axis=2)
                    .argmin(axis=1)
                )
                correct += int((bins == speed[active] // 32).sum())
                count += len(actual)
                rgb_error += float(np.abs(actual - expected).sum() / 3)
                brightness_error += float(
                    np.abs(actual.max(axis=1) - BRIGHTNESS[volume[active]]).sum()
                )
                if (~active).any():
                    background_max = max(background_max, int(rgb[~active].max()))
    return {
        "speed_bin_accuracy": correct / count,
        "active_rgb_mae": rgb_error / count,
        "brightness_mae": brightness_error / count,
        "inactive_rgb_max": background_max,
    }


def audit_stream_header(path):
    """Inspect input streams without performing a second full decode."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True
    )
    header = result.stderr
    videos = re.findall(r"^\s*Stream #0:\d+[^\n]*: Video:", header, re.MULTILINE)
    audio = re.findall(r"^\s*Stream #0:\d+[^\n]*: Audio:", header, re.MULTILINE)
    if len(videos) != 1 or audio:
        raise ValueError("sample requires exactly one video stream and no audio")
    return {"video_streams": 1, "audio_streams": 0}


def audit_video(path, a):
    stream_header = audit_stream_header(path)
    reader = imageio_ffmpeg.read_frames(
        str(path), pix_fmt="rgb24", output_params=["-threads", "1"]
    )
    info = next(reader)
    if (
        info.get("codec") != "h264"
        or not info.get("pix_fmt", "").startswith("yuv420p")
        or info.get("rotate", 0) != 0
    ):
        raise ValueError("unsupported actual codec/pixel format/rotation")
    if tuple(info["size"]) != (WIDTH, HEIGHT) or abs(info["fps"] - FPS) > 1e-9:
        raise ValueError("actual media dimensions/fps mismatch")
    if abs(info["duration"] - 12) > 0.05:
        raise ValueError("actual media duration mismatch")
    count = 0
    errors = []
    maxima = []
    direction_metrics = []
    map_hashes = []
    for data in reader:
        if count >= 12:
            raise ValueError("extra media frames")
        got = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3)
        wanted = render(a[count])
        direction_metrics.append(audit_direction_colors(got, a[count]))
        map_hashes.append(sha(got[:1980].tobytes()))
        delta = np.abs(got.astype(np.int16) - wanted.astype(np.int16))
        errors.append(float(delta.mean()))
        maxima.append(int(delta.max()))
        count += 1
    if count != 12:
        raise ValueError("media frame count")
    # This bound is machine-tested on the real-source canary before formal generation.
    limits = config()["audit_limits"]
    if max(errors) > limits["whole_frame_rgb_mae"]:
        raise ValueError("RGB renderer/decode disagreement")
    for metric in direction_metrics:
        if (
            metric["speed_bin_accuracy"] < limits["minimum_speed_bin_accuracy"]
            or metric["active_rgb_mae"] > limits["active_rgb_mae"]
            or metric["brightness_mae"] > limits["brightness_mae"]
            or metric["inactive_rgb_max"] > limits["inactive_rgb_max"]
        ):
            raise ValueError("direction color fidelity failed")
    if len(set(map_hashes)) < 2 and any(not np.array_equal(a[0], f) for f in a[1:]):
        raise ValueError("video froze despite changing source")
    return {
        "frames": count,
        "width": WIDTH,
        "height": HEIGHT,
        "fps": float(info["fps"]),
        "duration": info["duration"],
        "codec": info.get("codec"),
        "mean_absolute_rgb_errors": errors,
        "maximum_rgb_errors": maxima,
        "direction_metrics": direction_metrics,
        "unique_decoded_map_frames": len(set(map_hashes)),
        "full_decode": "PASS",
        "stream_header": stream_header,
    }


def validate_sample(directory, w, commit, a):
    contract_audit = validate_sample_directory(directory, expected_commit=commit)
    m = json.loads((directory / "metadata.json").read_bytes())
    if m != metadata(w, commit):
        raise ValueError("sample identity/provenance drift")
    if (directory / "prompt.txt").read_bytes() != (
        ROOT / "config/prompt.txt"
    ).read_bytes():
        raise ValueError("prompt drift")
    audits = {
        role: audit_video(directory / (role + "_video.mp4"), a[j : j + 12])
        for role, j in [("input", 0), ("target", 12)]
    }
    return {
        "sample_id": w["sample_id"],
        "media": audits,
        "contract": contract_audit,
        "files": {
            name: {"bytes": (directory / name).stat().st_size, "sha256": sha((directory / name).read_bytes())}
            for name in sorted(FILES)
        },
    }


def publish_directory(source_path, destination_path):
    """Linux atomic rename with RENAME_NOREPLACE, including empty destinations."""
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source_path), -100, os.fsencode(destination_path), 1):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination_path))


def generate(w, out, commit):
    a = frames(w)
    dest = out / w["sample_id"]
    if dest.exists():
        audit = validate_sample(dest, w, commit, a)
        audit["action"] = "verified-existing"
        return audit
    partial = out / ".partial"
    partial.mkdir(exist_ok=True)
    container = Path(tempfile.mkdtemp(prefix=w["sample_id"] + "-", dir=partial))
    temp = container / w["sample_id"]
    temp.mkdir()
    (temp / "reference").mkdir()
    (temp / "reference/traffic_legend.png").write_bytes(reference_bytes())
    encode(temp / "input_video.mp4", a[:12])
    encode(temp / "target_video.mp4", a[12:])
    (temp / "prompt.txt").write_bytes((ROOT / "config/prompt.txt").read_bytes())
    (temp / "metadata.json").write_bytes(json_bytes(metadata(w, commit)))
    audit = validate_sample(temp, w, commit, a)
    if dest.exists():
        raise ValueError("destination appeared during generation")
    publish_directory(temp, dest)
    container.rmdir()
    audit["action"] = "created"
    return audit


def select_windows(windows, num_samples=None, ordinals=None):
    """First-N is a prefix of the same population on every run."""
    if num_samples is not None and ordinals is not None:
        raise ValueError("choose first-N or explicit ordinals")
    if num_samples is not None:
        if num_samples < 1 or num_samples > len(windows):
            raise ValueError("requested count outside eligible population")
        return windows[:num_samples]
    if ordinals is not None:
        if (
            not ordinals
            or len(ordinals) != len(set(ordinals))
            or any(i < 0 or i >= len(windows) for i in ordinals)
        ):
            raise ValueError("invalid/duplicate ordinals")
        return [windows[i] for i in ordinals]
    return windows


def compact_audit(result):
    """Keep complete per-sample identities while bounding the execution log size."""
    result = dict(result)
    media = {}
    for role, audit in result["media"].items():
        directions = audit["direction_metrics"]
        media[role] = {
            key: audit[key]
            for key in (
                "frames",
                "width",
                "height",
                "fps",
                "duration",
                "codec",
                "unique_decoded_map_frames",
                "full_decode",
                "stream_header",
            )
        }
        media[role].update(
            maximum_frame_rgb_mae=max(audit["mean_absolute_rgb_errors"]),
            maximum_pixel_rgb_error=max(audit["maximum_rgb_errors"]),
            minimum_speed_bin_accuracy=min(x["speed_bin_accuracy"] for x in directions),
            maximum_active_rgb_mae=max(x["active_rgb_mae"] for x in directions),
            maximum_brightness_mae=max(x["brightness_mae"] for x in directions),
            maximum_inactive_rgb_value=max(x["inactive_rgb_max"] for x in directions),
        )
    result["media"] = media
    return result


def generate_day_batch(windows, output, commit, s3_output, compact):
    if s3_output:
        from .s3_sink import generate_to_s3
    result = []
    for window in windows:
        audit = (
            generate_to_s3(window, output, commit, s3_output)
            if s3_output
            else generate(window, Path(output), commit)
        )
        result.append(compact_audit(audit) if compact else audit)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int)
    p.add_argument("--ordinals")
    p.add_argument("--manifest")
    p.add_argument("--s3-output")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--compact-audit", action="store_true")
    p.add_argument("--output", type=Path, default=REPO.parent / "generated")
    args = p.parse_args()
    if not 1 <= args.workers <= 4:
        p.error("--workers must be 1..4")
    if args.s3_output:
        from .s3_sink import parse_destination

        parse_destination(args.s3_output)
    if args.num_samples is not None and args.num_samples < 1:
        p.error("--num-samples must be positive")
    if args.num_samples is not None and args.ordinals:
        p.error("choose first-N or explicit review ordinals")
    commit = resolve_clean_commit(REPO)
    c = config()
    if not c.get("full_population_frozen", False):
        raise ValueError("expanded Raw census is not frozen yet")
    if not c["encoding_frozen"]:
        raise ValueError("configuration not frozen")
    manifest = load_manifest(c, args.manifest)
    ws = manifest["windows"]
    try:
        ids = [int(x) for x in args.ordinals.split(",")] if args.ordinals else None
        ws = select_windows(ws, args.num_samples, ids)
    except ValueError as error:
        p.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    # Retain at most a few day groups instead of materializing every window.
    groups = (
        list(group)
        for _, group in itertools.groupby(
            ws, key=lambda w: (w["city"], w["date"], w.get("source_release", 2021))
        )
    )
    if args.workers == 1:
        for group in groups:
            for audit in generate_day_batch(
                group, str(args.output), commit, args.s3_output, args.compact_audit
            ):
                print(json.dumps(audit, sort_keys=True), flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:

            def submit(group):
                return pool.submit(
                    generate_day_batch,
                    group,
                    str(args.output),
                    commit,
                    args.s3_output,
                    args.compact_audit,
                )

            pending = {
                submit(group) for group in itertools.islice(groups, args.workers)
            }
            while pending:
                done, pending = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done:
                    for audit in future.result():
                        print(json.dumps(audit, sort_keys=True), flush=True)
                    group = next(groups, None)
                    if group is not None:
                        pending.add(submit(group))


if __name__ == "__main__":
    main()

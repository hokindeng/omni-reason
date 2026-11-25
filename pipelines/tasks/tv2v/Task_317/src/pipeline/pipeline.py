"""Generate aligned 81-frame V2V segments from verified OpenUni Koala36M stems."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import imageio_ffmpeg

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from .config import (
    FILES,
    PIPELINE_NAME,
    PROMPT,
    RAW_PREFIX,
    SOURCE_REPOSITORY,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
    VERSION,
)


STEM = re.compile(r"^[0-9a-f]{32}$")
TEMPORAL_SCREEN_SIZE = "160:90"
MAX_TARGET_ADJACENT_P95 = 2.0
MAX_TARGET_LARGE_CHANGE_FRACTION = 0.005
LARGE_TARGET_CHANGE = 5.0
SEGMENT_FRAMES = 81
MIN_TAIL_FRAMES_EXCLUSIVE = 50


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command(arguments: list[str], deadline: float, timeout: float = 600) -> subprocess.CompletedProcess[str]:
    remaining = min(timeout, deadline - time.time() - 3)
    if remaining <= 0:
        raise TimeoutError("fixed workload deadline reached")
    result = subprocess.run(arguments, capture_output=True, text=True, timeout=remaining)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {result.stderr[-6000:]}")
    return result


def inspect_video(path: Path, deadline: float, *, regular: bool = False) -> dict[str, object]:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    result = command(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-v",
            "info",
            "-threads",
            "1",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            "showinfo",
            "-fps_mode",
            "passthrough",
            "-an",
            "-f",
            "null",
            "-",
        ],
        deadline,
    )
    if re.search(r"(?i)(error while decoding|corrupt decoded frame|invalid data found)", result.stderr):
        raise ValueError("video decode reported damaged frames")
    rate = re.search(r"config in time_base:.*frame_rate:\s*(\d+)/(\d+)", result.stderr)
    frames = re.findall(r"\bn:\s*(\d+)\s+pts:.*?pts_time:([-\d.e+]+).*?\bs:(\d+)x(\d+)", result.stderr)
    formats = re.findall(r"\bn:\s*\d+\s+pts:.*?\bfmt:(\S+)", result.stderr)
    if rate is None or not frames or len(formats) != len(frames):
        raise ValueError("missing complete decoded media evidence")
    fps_fraction = Fraction(int(rate[1]), int(rate[2]))
    fps = float(fps_fraction)
    if not 8 <= fps <= 60 or len(frames) < 24:
        raise ValueError("require a complete >=24-frame source video at 8–60fps")
    width, height = int(frames[0][2]), int(frames[0][3])
    for index, (number, timestamp, frame_width, frame_height) in enumerate(frames):
        if int(number) != index or (int(frame_width), int(frame_height)) != (width, height):
            raise ValueError("non-contiguous frames or dimension drift")
        if regular and abs(float(timestamp) - index / fps) > 0.00008:
            raise ValueError("output timestamp is not the exact regular frame timeline")
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "fps_fraction": f"{fps_fraction.numerator}/{fps_fraction.denominator}",
        "num_frames": len(frames),
        "pix_fmts": sorted(set(formats)),
        "duration": len(frames) / fps,
    }


def source_alignment(rgb: dict[str, object], depth: dict[str, object]) -> dict[str, object]:
    for field in ("width", "height", "num_frames"):
        if rgb[field] != depth[field]:
            raise ValueError(f"publisher RGB/depth {field} mismatch")
    ratio = float(depth["duration"]) / float(rgb["duration"])
    if not 0.94 <= ratio <= 1.06:
        raise ValueError("publisher RGB/depth duration mismatch exceeds bounded FPS-label repair")
    return {
        "frame_alignment": "exact one-to-one decoded frame count and geometry",
        "rgb_fps_fraction": rgb["fps_fraction"],
        "publisher_depth_fps_fraction": depth["fps_fraction"],
        "depth_output_fps_fraction": rgb["fps_fraction"],
        "publisher_duration_ratio": ratio,
    }


def segment_windows(num_frames: int) -> list[dict[str, int | bool]]:
    """Return consecutive 81-frame windows and retain only a terminal tail over 50."""
    if num_frames <= 0:
        raise ValueError("source frame count must be positive")
    windows: list[dict[str, int | bool]] = []
    full_count, remainder = divmod(num_frames, SEGMENT_FRAMES)
    for index in range(full_count):
        start = index * SEGMENT_FRAMES
        windows.append(
            {
                "index": index,
                "start_frame": start,
                "end_frame_exclusive": start + SEGMENT_FRAMES,
                "frame_count": SEGMENT_FRAMES,
                "retained_tail": False,
            }
        )
    if remainder > MIN_TAIL_FRAMES_EXCLUSIVE:
        start = full_count * SEGMENT_FRAMES
        windows.append(
            {
                "index": full_count,
                "start_frame": start,
                "end_frame_exclusive": num_frames,
                "frame_count": remainder,
                "retained_tail": True,
            }
        )
    return windows


def segment_candidate(row: dict[str, object], index: int) -> dict[str, object]:
    metadata = row.get("publisher_metadata")
    if not isinstance(metadata, dict) or not isinstance(metadata.get("frames"), int):
        raise ValueError("publisher metadata must declare an integer frame count")
    windows = segment_windows(int(metadata["frames"]))
    if not 0 <= index < len(windows):
        raise ValueError(f"segment index {index} is outside retained windows for {row['stem']}")
    return {**row, "segment": windows[index]}


def iter_segment_candidates(rows: list[dict[str, object]]):
    for row in rows:
        metadata = row.get("publisher_metadata")
        if not isinstance(metadata, dict) or not isinstance(metadata.get("frames"), int):
            raise ValueError("publisher metadata must declare an integer frame count")
        for window in segment_windows(int(metadata["frames"])):
            yield {**row, "segment": window}


def transcode_segment(
    source: Path,
    target: Path,
    properties: dict[str, object],
    segment: dict[str, int | bool],
    deadline: float,
) -> dict[str, object]:
    width, height = (int(properties[key]) for key in ("width", "height"))
    count = int(segment["frame_count"])
    start_frame = int(segment["start_frame"])
    end_frame = int(segment["end_frame_exclusive"])
    if width % 2 or height % 2:
        raise ValueError("yuv420p output requires even dimensions")
    raw_bytes = width * height * 3 // 2 * count
    if raw_bytes > 8_000_000_000:
        raise ValueError("single-video raw staging bound exceeded")
    if shutil.disk_usage(target.parent).free < raw_bytes + 8 * 1024**3:
        raise RuntimeError("insufficient free space for bounded raw staging")
    raw = target.with_suffix(".decoded.yuv")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    started = time.monotonic()
    command(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-n",
            "-threads",
            "1",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-vf",
            f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS,format=yuv420p",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-f",
            "rawvideo",
            str(raw),
        ],
        deadline,
    )
    if raw.stat().st_size != raw_bytes:
        raise ValueError("raw staging bytes do not equal every decoded publisher depth frame")
    decoded = time.monotonic()
    command(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pixel_format",
            "yuv420p",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(properties["fps_fraction"]),
            "-i",
            str(raw),
            "-map",
            "0:v:0",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "veryfast",
            "-crf",
            "8",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            str(target),
        ],
        deadline,
    )
    raw.unlink()
    return {
        "raw_staging_bytes": raw_bytes,
        "decode_seconds": decoded - started,
        "encode_seconds": time.monotonic() - decoded,
    }


def segment_psnr(
    source: Path,
    target: Path,
    fps_fraction: str,
    segment: dict[str, int | bool],
    deadline: float,
) -> float | str:
    start_frame = int(segment["start_frame"])
    end_frame = int(segment["end_frame_exclusive"])
    result = command(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-hide_banner",
            "-threads",
            "1",
            "-i",
            str(source),
            "-threads",
            "1",
            "-i",
            str(target),
            "-filter_complex_threads",
            "1",
            "-lavfi",
            (
                f"[0:v]trim=start_frame={start_frame}:end_frame={end_frame},"
                f"settb=AVTB,setpts=N/({fps_fraction}*TB)[a];"
                f"[1:v]settb=AVTB,setpts=N/({fps_fraction}*TB)[b];[a][b]psnr"
            ),
            "-an",
            "-f",
            "null",
            "-",
        ],
        deadline,
    )
    found = re.search(r"PSNR .*average:([\d.]+|inf)", result.stderr)
    if found is None:
        raise ValueError("missing depth transcode PSNR evidence")
    value = float(found[1])
    if value < 45:
        raise ValueError(f"publisher depth appearance fidelity below 45dB: {value}")
    return "inf" if math.isinf(value) else value


def percentile(values: list[float], percentage: float) -> float:
    if not values or not 0 <= percentage <= 100:
        raise ValueError("percentile requires nonempty values and a 0–100 percentage")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage / 100
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def temporal_quality(path: Path, deadline: float) -> dict[str, object]:
    """Measure visible frame-to-frame Target change and reject unstable publisher depth."""
    result = command(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            (
                f"scale={TEMPORAL_SCREEN_SIZE}:flags=area,format=rgb24,"
                "tblend=all_mode=difference,format=gray,signalstats,"
                "metadata=print:file=-"
            ),
            "-an",
            "-f",
            "null",
            "-",
        ],
        deadline,
    )
    adjacent = [
        float(value)
        for value in re.findall(r"lavfi\.signalstats\.YAVG=([\d.]+)", result.stdout)
    ]
    if len(adjacent) < 23:
        raise ValueError("temporal quality screen requires at least 24 decoded frames")
    p95 = percentile(adjacent, 95)
    large_fraction = sum(value > LARGE_TARGET_CHANGE for value in adjacent) / len(adjacent)
    quality = {
        "method": "rgb-difference-gray-yavg-160x90/1",
        "adjacent_pairs": len(adjacent),
        "median": percentile(adjacent, 50),
        "p95": p95,
        "maximum": max(adjacent),
        "large_change_threshold": LARGE_TARGET_CHANGE,
        "large_change_fraction": large_fraction,
        "maximum_p95": MAX_TARGET_ADJACENT_P95,
        "maximum_large_change_fraction": MAX_TARGET_LARGE_CHANGE_FRACTION,
    }
    if p95 > MAX_TARGET_ADJACENT_P95:
        raise ValueError(
            f"publisher depth temporal change p95 exceeds {MAX_TARGET_ADJACENT_P95}: {p95:.6f}"
        )
    if large_fraction > MAX_TARGET_LARGE_CHANGE_FRACTION:
        raise ValueError(
            "publisher depth large-change fraction exceeds "
            f"{MAX_TARGET_LARGE_CHANGE_FRACTION}: {large_fraction:.6f}"
        )
    return quality


def load_inventory(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text())
    claimed = data.pop("inventory_sha256")
    if hashlib.sha256(canonical(data)).hexdigest() != claimed:
        raise ValueError("source inventory digest mismatch")
    data["inventory_sha256"] = claimed
    if data.get("schema") != "openuni-koala36m-source-inventory/1":
        raise ValueError("wrong source inventory schema")
    if data.get("repository") != SOURCE_REPOSITORY or data.get("revision") != SOURCE_REVISION:
        raise ValueError("wrong publisher repository or revision")
    rows = data.get("items")
    if not isinstance(rows, list) or not rows:
        raise ValueError("source inventory items must be non-empty")
    seen: set[str] = set()
    for ordinal, row in enumerate(rows, 1):
        if row.get("ordinal") != ordinal or not STEM.fullmatch(str(row.get("stem", ""))):
            raise ValueError("inventory requires continuous ordinals and anonymous 32-hex stems")
        if row["stem"] in seen:
            raise ValueError("duplicate source stem")
        seen.add(row["stem"])
        for role in ("rgb", "depth"):
            item = row.get(role)
            if not isinstance(item, dict) or set(item) != {"archive", "member", "bytes", "sha256"}:
                raise ValueError("inventory source member contract mismatch")
            if not str(item["member"]).endswith("/" + row["stem"] + ".mp4"):
                raise ValueError("source member stem mismatch")
    return data


def validation_candidates(
    inventory: dict[str, object], selection: Path
) -> list[dict[str, object]]:
    rows = list(inventory["items"])
    chosen = json.loads(selection.read_text())
    if chosen.get("schema") != "openuni-validation-selection/2" or chosen.get("scope") != "validation":
        raise ValueError("wrong Validation selection contract")
    if chosen.get("inventory_sha256") != inventory["inventory_sha256"]:
        raise ValueError("Validation selection is not bound to source inventory")
    segments = chosen.get("segments")
    if not isinstance(segments, list) or not 1 <= len(segments) <= 8:
        raise ValueError("Validation selection requires 1–8 segment records")
    by_stem = {row["stem"]: row for row in rows}
    identities: set[tuple[str, int]] = set()
    selected: list[dict[str, object]] = []
    for item in segments:
        if not isinstance(item, dict) or set(item) != {"stem", "segment_index"}:
            raise ValueError("Validation segment records require only stem and segment_index")
        identity = (str(item["stem"]), int(item["segment_index"]))
        if identity in identities or identity[0] not in by_stem:
            raise ValueError("Validation selection contains a duplicate or unknown segment")
        identities.add(identity)
        selected.append(segment_candidate(by_stem[identity[0]], identity[1]))
    return selected


def sample_id(row: dict[str, object]) -> str:
    segment = row["segment"]
    return (
        f"{TASK_ID}_{TASK_NAME}_{int(row['ordinal']):09d}"
        f"_s{int(segment['index']) + 1:04d}"
    )


def source_facts(row: dict[str, object]) -> dict[str, object]:
    segment = row["segment"]
    return {
        "publisher_id": row["stem"],
        "source_members": {role: row[role] for role in ("rgb", "depth")},
        "publisher_metadata": row.get("publisher_metadata", {}),
        "source_revision": SOURCE_REVISION,
        "segment": {
            "index": int(segment["index"]),
            "start_frame": int(segment["start_frame"]),
            "end_frame_exclusive": int(segment["end_frame_exclusive"]),
            "frame_count": int(segment["frame_count"]),
            "nominal_frame_count": SEGMENT_FRAMES,
            "retained_tail": bool(segment["retained_tail"]),
            "tail_retention_rule": f"retain only when remainder > {MIN_TAIL_FRAMES_EXCLUSIVE}",
        },
        "depth_representation": "publisher relative-depth color appearance; not metric distance or sensor ground truth",
        "timeline_rule": "non-overlapping 81-frame windows; retain a terminal remainder only when it is strictly greater than 50 frames; preserve exact source frame order and retime depth without interpolation",
    }


def media_contract(item: dict[str, object]) -> dict[str, object]:
    return {key: item[key] for key in ("width", "height", "fps", "num_frames")}


def validate_sample(folder: Path, row: dict[str, object], commit: str, deadline: float) -> dict[str, object]:
    if folder.is_symlink() or {path.name for path in folder.iterdir()} != FILES:
        raise ValueError("sample must contain exactly four files")
    if any(path.is_symlink() or not path.is_file() or path.stat().st_size == 0 for path in folder.iterdir()):
        raise ValueError("sample contains unsafe or empty payload")
    if (folder / "prompt.txt").read_text() != PROMPT + "\n":
        raise ValueError("Prompt drift")
    metadata = json.loads((folder / "metadata.json").read_text())
    validate_metadata(metadata, sample_id=folder.name, expected_commit=commit, require_1_2=True)
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("task identity mismatch")
    if metadata["pipeline"] != {"name": PIPELINE_NAME, "version": VERSION, "commit": commit}:
        raise ValueError("pipeline identity mismatch")
    if metadata["optional"] != source_facts(row):
        raise ValueError("stable source facts differ")
    actual = {
        role: inspect_video(folder / f"{role}_video.mp4", deadline, regular=True)
        for role in ("input", "target")
    }
    for role in ("input", "target"):
        if metadata["media"][role] != {"file": f"{role}_video.mp4", **media_contract(actual[role])}:
            raise ValueError("metadata and decoded media disagree")
    if media_contract(actual["input"]) != media_contract(actual["target"]):
        raise ValueError("output RGB/depth timeline or geometry mismatch")
    quality = temporal_quality(folder / "target_video.mp4", deadline)
    return {
        "sample_id": folder.name,
        "stem": row["stem"],
        "media": {role: media_contract(actual[role]) for role in actual},
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in sorted(folder.iterdir())
        },
        "temporal_quality": quality,
    }


def generate_one(
    row: dict[str, object], source_root: Path, output: Path, commit: str, deadline: float
) -> dict[str, object]:
    final = output / sample_id(row)
    if final.exists():
        return {**validate_sample(final, row, commit, deadline), "status": "valid-existing"}
    source_dir = source_root / str(row["stem"])
    if source_dir.is_symlink() or {path.name for path in source_dir.iterdir()} != {"rgb.mp4", "depth.mp4"}:
        raise ValueError("normalized source pair must contain exactly rgb.mp4 and depth.mp4")
    for role in ("rgb", "depth"):
        path = source_dir / f"{role}.mp4"
        expected = row[role]
        if path.is_symlink() or path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError("normalized source pair differs from bound publisher member")
    work = Path(tempfile.mkdtemp(prefix=".task317-", dir=output.parent))
    started = time.monotonic()
    try:
        generated = work / sample_id(row)
        generated.mkdir()
        source_media = {
            role: inspect_video(source_dir / f"{role}.mp4", deadline) for role in ("rgb", "depth")
        }
        alignment = source_alignment(source_media["rgb"], source_media["depth"])
        declared_frames = int(row["publisher_metadata"]["frames"])
        if declared_frames != int(source_media["rgb"]["num_frames"]):
            raise ValueError("publisher metadata frame count differs from decoded source")
        input_transcode = transcode_segment(
            source_dir / "rgb.mp4",
            generated / "input_video.mp4",
            source_media["rgb"],
            row["segment"],
            deadline,
        )
        target_transcode = transcode_segment(
            source_dir / "depth.mp4",
            generated / "target_video.mp4",
            source_media["rgb"],
            row["segment"],
            deadline,
        )
        output_media = {
            role: inspect_video(generated / f"{role}_video.mp4", deadline, regular=True)
            for role in ("input", "target")
        }
        if media_contract(output_media["input"]) != media_contract(output_media["target"]):
            raise ValueError("generated RGB/depth alignment mismatch")
        expected_frames = int(row["segment"]["frame_count"])
        if int(output_media["input"]["num_frames"]) != expected_frames:
            raise ValueError("generated segment does not contain the declared frame window")
        input_score = segment_psnr(
            source_dir / "rgb.mp4",
            generated / "input_video.mp4",
            str(source_media["rgb"]["fps_fraction"]),
            row["segment"],
            deadline,
        )
        target_score = segment_psnr(
            source_dir / "depth.mp4",
            generated / "target_video.mp4",
            str(source_media["rgb"]["fps_fraction"]),
            row["segment"],
            deadline,
        )
        (generated / "prompt.txt").write_text(PROMPT + "\n")
        metadata = {
            "schema_version": "1.2",
            "sample_id": generated.name,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": "OpenUni / Koala36M",
                "split": "train",
                "sample_id": (
                    f"{row['stem']}:frames="
                    f"{int(row['segment']['start_frame'])}-"
                    f"{int(row['segment']['end_frame_exclusive']) - 1}"
                ),
                "uri": RAW_PREFIX + "publisher-pairs/" + str(row["stem"]) + "/",
            },
            "media": {
                role: {"file": f"{role}_video.mp4", **media_contract(output_media[role])}
                for role in ("input", "target")
            },
            "pipeline": {"name": PIPELINE_NAME, "version": VERSION, "commit": commit},
            "optional": source_facts(row),
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        (generated / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
        result = validate_sample(generated, row, commit, deadline)
        if sha256(generated / "input_video.mp4") == sha256(generated / "target_video.mp4"):
            raise ValueError("relative-depth Target unexpectedly equals RGB Input")
        os.rename(generated, final)
        return {
            **result,
            "status": "generated",
            "source_alignment": alignment,
            "input_transcode_psnr_db": input_score,
            "depth_transcode_psnr_db": target_score,
            "timings": {
                "input": input_transcode,
                "target": target_transcode,
                "total_seconds": time.monotonic() - started,
            },
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def generate(args: object, repository_root: Path) -> dict[str, object]:
    if args.num_samples is not None and args.num_samples < 0:
        raise ValueError("--num-samples must be non-negative")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if not 1 <= args.workers <= 32:
        raise ValueError("--workers must be between 1 and 32")
    deadline = float(args.deadline_epoch)
    if deadline <= time.time() + 10:
        raise ValueError("deadline must leave at least ten seconds")
    commit = resolve_clean_commit(repository_root)
    inventory = load_inventory(args.inventory)
    source_rows = list(inventory["items"])
    if args.selection is None and not args.full_authorized:
        raise PermissionError("Full enumeration requires --full-authorized after merged Gate B")
    if args.selection is not None and args.start_index:
        raise PermissionError("Validation selection must start at index zero")
    if args.start_index and not args.full_authorized:
        raise PermissionError("nonzero --start-index is reserved for authorized Full chunks")
    if args.selection is None and args.num_samples is None:
        raise ValueError("Full generation requires a bounded --num-samples chunk")
    if args.selection is not None:
        rows = validation_candidates(inventory, args.selection)
        candidate_count = len(rows)
    else:
        candidate_count = sum(
            len(segment_windows(int(row["publisher_metadata"]["frames"])))
            for row in source_rows
        )
        stop = args.start_index + int(args.num_samples)
        rows = list(islice(iter_segment_candidates(source_rows), args.start_index, stop))
    end = None if args.num_samples is None else args.start_index + args.num_samples
    selected = rows if args.selection is None else rows[args.start_index : end]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.workers == 1 or len(selected) < 2:
        results = [generate_one(row, args.source_root, args.output, commit, deadline) for row in selected]
    else:
        def run_one(row: dict[str, object]) -> dict[str, object]:
            return generate_one(row, args.source_root, args.output, commit, deadline)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run_one, selected))
    fingerprints = [result["sample_fingerprint"] for result in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("duplicate sample fingerprint")
    report = {
        "schema": "task317-generation-audit/1",
        "task": TASK_ID,
        "pipeline_commit": commit,
        "inventory_sha256": inventory["inventory_sha256"],
        "scope": "validation" if args.selection else "full",
        "candidate_count": candidate_count,
        "start_index": args.start_index,
        "requested_count": len(selected),
        "workers": args.workers,
        "sample_count": len(results),
        "samples": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report

#!/usr/bin/env python3
"""Generate MovingCables motion-segmentation TV2V samples."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageStat

from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline.config import (
    OVERLAY_CANDIDATE_COLORS_RGB,
    DEFAULT_SOURCE_PACKAGE,
    DEFAULT_SOURCE_URI,
    OVERLAY_ALPHA,
    OVERLAY_COLOR_RGB,
    OVERLAY_COLOR_NAMES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
)


def find_repository_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / ".git").exists():
            return candidate
    raise SystemExit(f"could not find repository root above {start}")


def resolve_git_commit(repository_root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(proc.stderr.strip() or "failed to resolve git commit")
    commit = proc.stdout.strip()
    if len(commit) != 40 or any(ch not in "0123456789abcdef" for ch in commit):
        raise SystemExit(f"invalid git commit: {commit}")
    return commit


def default_dataset_root() -> Path:
    repo = find_repository_root(Path(__file__).resolve())
    return repo / "datasets" / "movingcables_task471_check" / "MovingCables"


def task_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_output_dir() -> Path:
    return task_root() / "generated_samples"


def exact_flow_mask_with_optional_libs(path: Path, threshold: float) -> Image.Image | None:
    """Decode MovingCables uint16 flow PNG when numpy plus cv2/imageio exist."""
    try:
        import numpy as np
    except Exception:
        return None

    arr = None
    try:
        import cv2

        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is not None and arr.ndim == 3:
            arr = arr[:, :, ::-1]
    except Exception:
        arr = None
    if arr is None:
        try:
            import imageio.v3 as iio

            arr = iio.imread(path)
        except Exception:
            arr = None
    if arr is None or arr.ndim != 3 or arr.shape[2] < 3:
        return None

    arr = arr.astype(np.float32)
    flow_x = (arr[:, :, 0] - 32768.0) / 64.0
    flow_y = (arr[:, :, 1] - 32768.0) / 64.0
    labels = arr[:, :, 2]
    mag = np.sqrt(flow_x * flow_x + flow_y * flow_y)
    mask = ((labels > 0) & (mag >= threshold)).astype(np.uint8) * 255
    return Image.fromarray(mask, mode="L")


def pil_proxy_flow_mask(path: Path, threshold: float) -> Image.Image:
    """Fallback mask for local smoke tests when exact uint16 decoders are absent."""
    rgb = Image.open(path).convert("RGB")
    pix = rgb.load()
    width, height = rgb.size
    out = Image.new("L", (width, height), 0)
    dst = out.load()
    proxy_threshold = max(1.0, min(128.0, threshold))
    for y in range(height):
        for x in range(width):
            r, g, b = pix[x, y]
            moving = math.hypot(r - 128, g - 128)
            if b > 0 and moving >= proxy_threshold:
                dst[x, y] = 255
    return out


def label_and_motion_mask(flow_path: Path, threshold: float) -> Image.Image:
    exact = exact_flow_mask_with_optional_libs(flow_path, threshold)
    if exact is not None:
        return exact
    return pil_proxy_flow_mask(flow_path, threshold)


def choose_overlay_color(rgb_frames: list[Path], flow_frames: list[Path], threshold: float) -> list[int]:
    totals = [0.0, 0.0, 0.0]
    total_pixels = 0
    for rgb_path, flow_path in zip(rgb_frames, flow_frames):
        rgb = Image.open(rgb_path).convert("RGB")
        mask = label_and_motion_mask(flow_path, threshold)
        if mask.size != rgb.size:
            mask = mask.resize(rgb.size, Image.Resampling.NEAREST)
        masked_pixels = mask.histogram()[255]
        if masked_pixels <= 0:
            continue
        mean = ImageStat.Stat(rgb, mask).mean
        for channel in range(3):
            totals[channel] += mean[channel] * masked_pixels
        total_pixels += masked_pixels
    if total_pixels <= 0:
        return list(OVERLAY_COLOR_RGB)

    cable_mean = [value / total_pixels for value in totals]

    def distance(candidate: list[int]) -> float:
        return sum((candidate[channel] - cable_mean[channel]) ** 2 for channel in range(3))

    return list(max(OVERLAY_CANDIDATE_COLORS_RGB, key=distance))


def prompt_for_overlay_color(overlay_color_rgb: list[int]) -> str:
    color_key = tuple(overlay_color_rgb)
    color_name = OVERLAY_COLOR_NAMES.get(color_key, "specified")
    return PROMPT_TEMPLATE.format(
        overlay_color_name=color_name,
        overlay_color_rgb=json.dumps(overlay_color_rgb),
    )


def overlay_mask(
    rgb_path: Path,
    flow_path: Path,
    out_path: Path,
    threshold: float,
    overlay_color_rgb: list[int],
) -> None:
    rgb = Image.open(rgb_path).convert("RGB")
    mask = label_and_motion_mask(flow_path, threshold)
    if mask.size != rgb.size:
        mask = mask.resize(rgb.size, Image.Resampling.NEAREST)
    overlay = Image.new("RGB", rgb.size, tuple(overlay_color_rgb))
    blended = Image.composite(Image.blend(rgb, overlay, OVERLAY_ALPHA), rgb, mask)
    blended.save(out_path)


def encode_mp4(frame_dir: Path, output: Path, fps: int, ffmpeg: str) -> None:
    if ffmpeg == "auto":
        ffmpeg = shutil.which("ffmpeg") or ""
        if not ffmpeg:
            try:
                import imageio_ffmpeg

                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg = ""
        if not ffmpeg:
            encode_mp4_with_opencv(frame_dir, output, fps)
            return
    pattern = str(frame_dir / "%08d.png")
    cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        pattern,
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise SystemExit(proc.stderr[-4000:])


def encode_mp4_with_opencv(frame_dir: Path, output: Path, fps: int) -> None:
    try:
        import cv2
    except Exception as exc:
        raise SystemExit("ffmpeg not found and OpenCV video writer is unavailable") from exc

    frames = sorted(frame_dir.glob("*.png"))
    if not frames:
        raise SystemExit(f"no PNG frames found in {frame_dir}")
    first = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise SystemExit(f"failed to read frame: {frames[0]}")
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise SystemExit(f"failed to open OpenCV VideoWriter for {output}")
    try:
        for frame_path in frames:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise SystemExit(f"failed to read frame: {frame_path}")
            if frame.shape[:2] != (height, width):
                raise SystemExit(f"frame geometry mismatch: {frame_path}")
            writer.write(frame)
    finally:
        writer.release()


def contiguous_copy(src_frames: list[Path], dst_dir: Path, limit: int | None) -> list[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    selected = src_frames[:limit] if limit else src_frames
    copied = []
    for idx, src in enumerate(selected):
        dst = dst_dir / f"{idx:08d}.png"
        shutil.copyfile(src, dst)
        copied.append(dst)
    return copied


def iter_candidates(dataset_root: Path, split: str) -> list[str]:
    base = dataset_root / "sampled_compositions_small" / split / "rgb_clips"
    if not base.exists():
        raise SystemExit(f"missing split RGB directory: {base}")
    return sorted(p.name for p in base.iterdir() if p.is_dir())


def is_valid_existing_sample(sample_dir: Path, expected_commit: str) -> bool:
    required = ["input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"]
    if any(not (sample_dir / name).is_file() or (sample_dir / name).stat().st_size <= 0 for name in required):
        return False
    extra = sorted(p.name for p in sample_dir.iterdir() if p.name not in required)
    if extra:
        return False
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    try:
        validate_metadata(
            metadata,
            sample_id=sample_dir.name,
            expected_commit=expected_commit,
            require_1_2=True,
        )
    except ValueError:
        return False
    return True


def source_uri_for_package(source_package: str) -> str:
    return f"{RAW_PREFIX}/{source_package}"


def generate_one(args: argparse.Namespace, clip: str, sample_index: int, pipeline_commit: str) -> Path:
    source_uri = args.source_uri or source_uri_for_package(args.source_package)
    base = args.dataset_root / args.dataset_subdir / args.split
    rgb_dir = base / "rgb_clips" / clip
    flow_dir = base / "flow_first_back" / clip
    if not flow_dir.exists():
        flow_dir = base / "normal_flow_first_back" / clip
    if not rgb_dir.exists():
        raise SystemExit(f"missing RGB clip directory: {rgb_dir}")
    if not flow_dir.exists():
        raise SystemExit(f"missing flow clip directory: {flow_dir}")

    rgb_by_name = {p.name: p for p in rgb_dir.glob("*.png")}
    flow_by_name = {p.name: p for p in flow_dir.glob("*.png")}
    names = sorted(set(rgb_by_name) & set(flow_by_name))[:: args.frame_stride]
    shared = min(len(names), args.frame_limit)
    if shared <= 0:
        raise SystemExit(f"no aligned RGB/flow frames found for {args.split}/{clip}")
    names = names[:shared]
    rgb_frames = [rgb_by_name[name] for name in names]
    flow_frames = [flow_by_name[name] for name in names]

    sample_id = f"{TASK_ID}_{TASK_NAME}_{sample_index:09d}"
    sample_dir = args.output_dir / sample_id
    if sample_dir.exists() and is_valid_existing_sample(sample_dir, pipeline_commit):
        print(f"skip valid existing sample: {sample_dir}")
        return sample_dir
    if sample_dir.exists() and any(sample_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"refusing to overwrite invalid existing sample: {sample_dir}")
    sample_dir.mkdir(parents=True, exist_ok=True)

    temp_parent = args.output_dir / ".tmp"
    temp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="task471_", dir=temp_parent) as tmp_s:
        tmp = Path(tmp_s)
        input_frames = tmp / "input"
        target_frames = tmp / "target"
        contiguous_copy(rgb_frames, input_frames, None)
        target_frames.mkdir()
        overlay_color_rgb = choose_overlay_color(rgb_frames, flow_frames, args.motion_threshold)
        for idx, (rgb, flow) in enumerate(zip(rgb_frames, flow_frames)):
            overlay_mask(
                rgb,
                flow,
                target_frames / f"{idx:08d}.png",
                args.motion_threshold,
                overlay_color_rgb,
            )

        encode_mp4(input_frames, sample_dir / "input_video.mp4", args.fps, args.ffmpeg)
        encode_mp4(target_frames, sample_dir / "target_video.mp4", args.fps, args.ffmpeg)

    prompt = prompt_for_overlay_color(overlay_color_rgb)
    (sample_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    width, height = Image.open(rgb_frames[0]).size
    source = {
        "dataset": "MovingCables",
        "split": args.split,
        "sample_id": f"{args.split}/{clip}",
        "uri": source_uri,
    }
    task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
    optional = {
        "source_package": args.source_package,
        "dataset_subdir": args.dataset_subdir,
        "clip_id": clip,
        "frame_names": names,
        "frame_stride": args.frame_stride,
        "frame_limit": args.frame_limit,
        "motion_threshold": args.motion_threshold,
        "label_source": "flow_first_back third channel cable instance labels",
        "target_rule": "instance_label_gt_0_and_flow_magnitude_ge_threshold",
        "overlay_color_rgb": overlay_color_rgb,
        "overlay_color_name": OVERLAY_COLOR_NAMES.get(tuple(overlay_color_rgb), "specified"),
        "overlay_color_selection": "max_rgb_distance_from_masked_source_pixels",
        "overlay_alpha": OVERLAY_ALPHA,
    }
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": task,
        "source": source,
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": width,
                "height": height,
                "fps": args.fps,
                "num_frames": shared,
            },
            "target": {
                "file": "target_video.mp4",
                "width": width,
                "height": height,
                "fps": args.fps,
                "num_frames": shared,
            },
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=pipeline_commit,
        require_1_2=True,
    )
    (sample_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(sample_dir)
    return sample_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default=default_dataset_root(), type=Path)
    ap.add_argument("--output-dir", default=default_output_dir(), type=Path)
    ap.add_argument("--source-package", default=DEFAULT_SOURCE_PACKAGE)
    ap.add_argument("--source-uri", default=None)
    ap.add_argument("--dataset-subdir", default="sampled_compositions_small")
    ap.add_argument("--num-samples", type=int)
    ap.add_argument("--split", default="test")
    ap.add_argument("--clip")
    ap.add_argument("--sample-index", type=int)
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--frame-limit", type=int, default=60)
    ap.add_argument("--frame-stride", type=int, default=1)
    ap.add_argument("--motion-threshold", type=float, default=0.5)
    ap.add_argument("--pipeline-commit")
    ap.add_argument("--ffmpeg", default="auto")
    ap.add_argument("--frames-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.frames_only:
        raise SystemExit("--frames-only is for debugging only and cannot produce a canonical sample")
    if args.num_samples is not None and args.num_samples <= 0:
        raise SystemExit("--num-samples must be positive")
    if args.source_uri is None:
        args.source_uri = source_uri_for_package(args.source_package)

    repository_root = find_repository_root(Path(__file__).resolve())
    pipeline_commit = args.pipeline_commit or resolve_git_commit(repository_root)
    if args.clip:
        try:
            sample_index = args.sample_index if args.sample_index is not None else int(args.clip)
        except ValueError as exc:
            raise SystemExit("--sample-index is required for nonnumeric clip ids") from exc
        generate_one(args, args.clip, sample_index, pipeline_commit)
        return 0

    candidates = iter_candidates(args.dataset_root, args.split)
    limit = args.num_samples if args.num_samples is not None else len(candidates)
    for ordinal, clip in enumerate(candidates[:limit]):
        generate_one(args, clip, ordinal, pipeline_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

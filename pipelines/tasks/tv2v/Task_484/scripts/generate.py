import argparse
import csv
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import av
import cv2
import h5py
import numpy as np


TASK_ID = "Task_484"
TASK_NAME = "accelerated_cardiac_cine_mri_reconstruction"
DATASET_NAME = "OCMR / Open-Access Multi-Coil k-Space Dataset for Cardiovascular MRI"
SOURCE_S3_PREFIX = "s3://ocmr/data/"
SOURCE_HTTP_PREFIX = "https://ocmr.s3.amazonaws.com/data/"
FINAL_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_484_accelerated_cardiac_cine_mri_reconstruction/"
)
LICENSE = "CC BY-NC 4.0"
DEFAULT_FPS = 6
DEFAULT_ACCELERATIONS = [4, 6, 8]
DEFAULT_HEIGHT = 120
DEFAULT_WIDTH = 160
TASK_PROMPT = (
    "Given an accelerated cardiac cine MRI video reconstructed from retrospectively "
    "undersampled multi-coil k-space with zero-filling artifacts, recover the clean "
    "fully sampled cardiac cine MRI video. Preserve the heart anatomy, cardiac motion "
    "across the full cine cycle, and temporal consistency while removing undersampling artifacts."
)


@dataclass(frozen=True)
class SourceSlice:
    path: Path
    slice_id: int
    source_s3_uri: str
    source_url: str


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_sample_fingerprint(metadata: dict) -> str:
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(canonical_json(logical_identity).encode("utf-8")).hexdigest()


def resolve_pipeline_commit(explicit_commit: Optional[str]) -> str:
    if explicit_commit:
        return explicit_commit
    repo_root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def xml_text(root: ET.Element, name: str) -> Optional[str]:
    for elem in root.iter():
        if elem.tag.endswith(name):
            return elem.text
    return None


def source_uris(path: Path, source_s3_prefix: str) -> tuple[str, str]:
    source_s3_uri = source_s3_prefix.rstrip("/") + "/" + path.name
    source_url = SOURCE_HTTP_PREFIX.rstrip("/") + "/" + path.name
    return source_s3_uri, source_url


def source_files(inputs: list[Path], input_dir: Optional[Path]) -> list[Path]:
    files = [p for p in inputs if p.suffix.lower() == ".h5"]
    if input_dir:
        files.extend(sorted(input_dir.glob("fs_*.h5")))
    unique = {p.resolve(): p.resolve() for p in files}
    return [unique[key] for key in sorted(unique)]


def h5_slice_ids(path: Path) -> list[int]:
    slices = set()
    with h5py.File(path, "r") as f:
        rows = f["dataset/data"]
        if len(rows) == 0:
            return []
        samples = int(rows[0]["head"]["number_of_samples"])
        for i in range(len(rows)):
            head = rows[i]["head"]
            if int(head["number_of_samples"]) != samples:
                continue
            slices.add(int(head["idx"]["slice"]))
    return sorted(slices)


def build_plan(
    files: list[Path],
    accelerations: list[int],
    source_s3_prefix: str,
    max_samples: Optional[int],
    one_per_source_file: bool,
) -> list[tuple[SourceSlice, int]]:
    plan: list[tuple[SourceSlice, int]] = []
    for file_idx, path in enumerate(files):
        source_s3_uri, source_url = source_uris(path, source_s3_prefix)
        slice_ids = h5_slice_ids(path)
        if one_per_source_file and slice_ids:
            slice_ids = [slice_ids[len(slice_ids) // 2]]
        for slice_id in slice_ids:
            source = SourceSlice(path, slice_id, source_s3_uri, source_url)
            if one_per_source_file:
                chosen_accelerations = [accelerations[file_idx % len(accelerations)]]
            else:
                chosen_accelerations = accelerations
            for acceleration in chosen_accelerations:
                plan.append((source, acceleration))
                if max_samples is not None and len(plan) >= max_samples:
                    return plan
    return plan


def read_ocmr_ismrmrd(path: Path, slice_id: int, source_s3_uri: str, source_url: str):
    with h5py.File(path, "r") as f:
        xml_blob = f["dataset/xml"][0]
        xml = xml_blob.decode("utf-8") if isinstance(xml_blob, bytes) else str(xml_blob)
        root = ET.fromstring(xml)
        protocol = xml_text(root, "protocolName")

        rows = f["dataset/data"]
        first = rows[0]["head"]
        samples = int(first["number_of_samples"])
        channels = int(first["active_channels"])

        phases, kys, slices = set(), set(), set()
        usable_rows = []
        for i in range(len(rows)):
            head = rows[i]["head"]
            idx = head["idx"]
            phase = int(idx["phase"])
            ky = int(idx["kspace_encode_step_1"])
            slc = int(idx["slice"])
            if int(head["number_of_samples"]) != samples:
                continue
            slices.add(slc)
            if slc != slice_id:
                continue
            usable_rows.append((i, phase, ky))
            phases.add(phase)
            kys.add(ky)

        if not usable_rows:
            raise ValueError(f"slice {slice_id} not found in {path}")

        phase_list = sorted(phases)
        ky_list = sorted(kys)
        slice_list = sorted(slices)
        kspace = np.zeros((len(phase_list), channels, len(ky_list), samples), np.complex64)
        counts = np.zeros((len(phase_list), len(ky_list)), np.int16)
        phase_to_i = {v: i for i, v in enumerate(phase_list)}
        ky_to_i = {v: i for i, v in enumerate(ky_list)}

        for row_i, phase, ky in usable_rows:
            raw = rows[row_i]["data"]
            arr = raw.reshape(channels, samples, 2)
            complex_line = arr[:, :, 0] + 1j * arr[:, :, 1]
            p = phase_to_i[phase]
            y = ky_to_i[ky]
            kspace[p, :, y, :] += complex_line
            counts[p, y] += 1

        for p in range(counts.shape[0]):
            for y in range(counts.shape[1]):
                if counts[p, y] > 1:
                    kspace[p, :, y, :] /= counts[p, y]

    metadata = {
        "protocol_name": protocol,
        "source_h5": str(path),
        "source_url": source_url,
        "source_s3_uri": source_s3_uri,
        "license": LICENSE,
        "acquisitions": len(rows),
        "usable_acquisitions_for_slice": len(usable_rows),
        "kx": samples,
        "ky": len(ky_list),
        "coils": channels,
        "phases": len(phase_list),
        "slice_id": slice_id,
        "all_slice_ids_in_file": slice_list,
        "fully_sampled_check": {
            "all_phase_ky_lines_present": bool(np.all(counts > 0)),
            "min_repeats_per_phase_ky": int(counts.min()),
            "max_repeats_per_phase_ky": int(counts.max()),
        },
    }
    return kspace, metadata


def reconstruct_rss(kspace: np.ndarray) -> np.ndarray:
    frames = []
    for phase_kspace in kspace:
        img = np.fft.ifftshift(phase_kspace, axes=(-2, -1))
        img = np.fft.ifft2(img, axes=(-2, -1))
        img = np.fft.fftshift(img, axes=(-2, -1))
        frames.append(np.sqrt(np.sum(np.abs(img) ** 2, axis=0)).astype(np.float32))
    return np.stack(frames)


def reconstruct_rss_with_ky_mask(kspace: np.ndarray, mask: np.ndarray) -> np.ndarray:
    frames = []
    for phase_kspace in kspace:
        masked = phase_kspace.copy()
        masked[:, ~mask, :] = 0
        img = np.fft.ifftshift(masked, axes=(-2, -1))
        img = np.fft.ifft2(img, axes=(-2, -1))
        img = np.fft.fftshift(img, axes=(-2, -1))
        frames.append(np.sqrt(np.sum(np.abs(img) ** 2, axis=0)).astype(np.float32))
    return np.stack(frames)


def center_crop(frames: np.ndarray, height: int = DEFAULT_HEIGHT, width: int = DEFAULT_WIDTH) -> np.ndarray:
    _, h, w = frames.shape
    crop_h = min(height, h)
    crop_w = min(width, w)
    y0 = max((h - crop_h) // 2, 0)
    x0 = max((w - crop_w) // 2, 0)
    cropped = frames[:, y0 : y0 + crop_h, x0 : x0 + crop_w]
    if crop_h == height and crop_w == width:
        return cropped
    canvas = np.zeros((frames.shape[0], height, width), dtype=frames.dtype)
    dst_y = (height - crop_h) // 2
    dst_x = (width - crop_w) // 2
    canvas[:, dst_y : dst_y + crop_h, dst_x : dst_x + crop_w] = cropped
    return canvas


def normalize_video(frames: np.ndarray, ref: Optional[np.ndarray] = None) -> np.ndarray:
    base = frames if ref is None else ref
    lo, hi = np.percentile(base, [1.0, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((frames - lo) / (hi - lo), 0, 1)
    return (out * 255).astype(np.uint8)


def undersample(kspace: np.ndarray, acceleration: int, center_fraction: float):
    _, _, ky, _ = kspace.shape
    mask = np.zeros(ky, dtype=bool)
    center = ky // 2
    calib = max(8, int(round(ky * center_fraction)))
    y0 = max(center - calib // 2, 0)
    y1 = min(y0 + calib, ky)
    mask[y0:y1] = True
    mask[0::acceleration] = True
    return mask


def write_mp4(path: Path, frames: np.ndarray, fps: int = DEFAULT_FPS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:]
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    stream.options = {"movflags": "+faststart", "profile": "high", "level": "3.1"}
    for frame in frames:
        video_frame = av.VideoFrame.from_ndarray(frame, format="gray")
        for packet in stream.encode(video_frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def write_contact_sheet(path: Path, target: np.ndarray, cond: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = min(6, target.shape[0])
    picks = np.linspace(0, target.shape[0] - 1, n).round().astype(int)
    rows = []
    for frames in (cond, target):
        rows.append(np.concatenate([frames[i] for i in picks], axis=1))
    sheet = np.concatenate(rows, axis=0)
    cv2.imwrite(str(path), sheet)


def file_entry(path: Path, root: Path) -> dict:
    rel = path.relative_to(root).as_posix()
    return {"file": rel, "sha256": sha256_file(path), "size_bytes": path.stat().st_size}


def write_sample(
    sample_idx: int,
    source: SourceSlice,
    acceleration: int,
    args,
    pipeline_commit: str,
    source_sha256: str,
) -> dict:
    kspace, source_meta = read_ocmr_ismrmrd(source.path, source.slice_id, source.source_s3_uri, source.source_url)
    target = center_crop(reconstruct_rss(kspace), height=args.height, width=args.width)
    target_u8 = normalize_video(target)
    mask = undersample(kspace, acceleration=acceleration, center_fraction=args.center_fraction)
    cond = center_crop(reconstruct_rss_with_ky_mask(kspace, mask), height=args.height, width=args.width)
    cond_u8 = normalize_video(cond, ref=target)

    frame_count = int(target_u8.shape[0])
    sample_id = f"{TASK_ID}_{TASK_NAME}_{sample_idx:09d}"
    sample_dir = args.output / sample_id
    input_path = sample_dir / "input_video.mp4"
    target_path = sample_dir / "target_video.mp4"
    metadata_path = sample_dir / "metadata.json"
    prompt_path = sample_dir / "prompt.txt"
    preview_path = args.output / "previews" / f"{sample_id}_contact_sheet.png"

    write_mp4(input_path, cond_u8, fps=args.fps)
    write_mp4(target_path, target_u8, fps=args.fps)
    prompt_path.write_text(TASK_PROMPT + "\n", encoding="utf-8")
    if args.write_previews:
        write_contact_sheet(preview_path, target_u8, cond_u8)

    split = "fully_sampled_full" if args.stage == "full" else "fully_sampled_validation"
    source_sample_id = f"{source.path.stem}_slice{source.slice_id}_R{acceleration}"
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "v2v",
        },
        "source": {
            "dataset": DATASET_NAME,
            "split": split,
            "sample_id": source_sample_id,
            "uri": source.source_s3_uri,
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": int(target_u8.shape[2]),
                "height": int(target_u8.shape[1]),
                "fps": float(args.fps),
                "num_frames": frame_count,
            },
            "target": {
                "file": "target_video.mp4",
                "width": int(target_u8.shape[2]),
                "height": int(target_u8.shape[1]),
                "fps": float(args.fps),
                "num_frames": frame_count,
            },
        },
        "pipeline": {
            "name": TASK_NAME,
            "version": "0.2.0-full-runner",
            "commit": pipeline_commit,
        },
        "optional": {
            "prompt_file": "prompt.txt",
            "prompt_sha256": sha256_text(TASK_PROMPT + "\n"),
            "source_file_name": source.path.name,
            "source_url": source.source_url,
            "source_s3_uri": source.source_s3_uri,
            "source_license": LICENSE,
            "source_sha256": source_sha256,
            "source_protocol_name": source_meta["protocol_name"],
            "source_dimensions": {
                "kx": source_meta["kx"],
                "ky": source_meta["ky"],
                "coils": source_meta["coils"],
                "phases": source_meta["phases"],
                "slice_id": source_meta["slice_id"],
                "all_slice_ids_in_file": source_meta["all_slice_ids_in_file"],
            },
            "source_fully_sampled_check": source_meta["fully_sampled_check"],
            "input_construction": (
                "Deterministic retrospective undersampling along ky with stride plus centered "
                "calibration, followed by zero-filled inverse FFT and root-sum-of-squares coil combination."
            ),
            "target_construction": (
                "Fully sampled multi-coil k-space inverse FFT with root-sum-of-squares coil combination."
            ),
            "acceleration_rate": acceleration,
            "mask_type": "deterministic_cartesian_stride_plus_center_calibration",
            "center_fraction": float(args.center_fraction),
            "sampled_ky_lines": int(mask.sum()),
            "total_ky_lines": int(mask.size),
            "effective_ky_fraction": float(mask.mean()),
            "start_phase": 0,
            "end_phase_exclusive": frame_count,
            "duration_seconds": float(frame_count / args.fps),
            "uses_full_available_cine_cycle": True,
            "split": "full" if args.stage == "full" else "validation",
            "final_s3_prefix": FINAL_S3_PREFIX if args.stage == "full" else None,
            "output_sha256": {
                "input_video.mp4": sha256_file(input_path),
                "target_video.mp4": sha256_file(target_path),
                "prompt.txt": sha256_file(prompt_path),
            },
        },
        "identity": {
            "sample_fingerprint": "",
        },
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    manifest_row = {
        "sample_id": sample_id,
        "source_file_name": source.path.name,
        "slice_id": source.slice_id,
        "acceleration_rate": acceleration,
        "frame_count": frame_count,
        "fps": float(args.fps),
        "prompt_file": (sample_dir / "prompt.txt").relative_to(args.output).as_posix(),
        "input_video": input_path.relative_to(args.output).as_posix(),
        "target_video": target_path.relative_to(args.output).as_posix(),
        "metadata": metadata_path.relative_to(args.output).as_posix(),
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "input_sha256": metadata["optional"]["output_sha256"]["input_video.mp4"],
        "target_sha256": metadata["optional"]["output_sha256"]["target_video.mp4"],
        "prompt_sha256": metadata["optional"]["output_sha256"]["prompt.txt"],
    }
    if args.write_previews:
        manifest_row["preview_contact_sheet"] = preview_path.relative_to(args.output).as_posix()
    return {"metadata": metadata, "row": manifest_row}


def write_manifests(output: Path, rows: list[dict], metadata_records: list[dict], plan: list[tuple[SourceSlice, int]], args) -> None:
    task_prompt_path = output / "task_prompt.txt"
    task_prompt_path.write_text(TASK_PROMPT + "\n", encoding="utf-8")
    source_inventory = []
    for source, acceleration in plan:
        source_inventory.append(
            {
                "source_file_name": source.path.name,
                "source_s3_uri": source.source_s3_uri,
                "source_url": source.source_url,
                "slice_id": source.slice_id,
                "acceleration_rate": acceleration,
            }
        )

    generation_manifest = {
        "schema_version": "tv2v-generation-run-manifest/1",
        "workflow": "engineering-workflow/3.5.0",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "stage": args.stage,
        "task_prompt_file": "task_prompt.txt",
        "task_prompt_sha256": sha256_file(task_prompt_path),
        "code_commit": args.pipeline_commit,
        "source_inventory_sha256": sha256_text(canonical_json(source_inventory)),
        "deterministic_order": "source_file_name, slice_id, acceleration_rate",
        "entrypoint": "scripts/generate.py",
        "config": {
            "accelerations": args.accelerations,
            "fps": args.fps,
            "height": args.height,
            "width": args.width,
            "center_fraction": args.center_fraction,
            "max_samples": args.max_samples,
            "source_s3_prefix": args.source_s3_prefix,
            "final_s3_prefix": FINAL_S3_PREFIX if args.stage == "full" else None,
        },
        "outputs": {
            "local_root": str(output).replace("\\", "/"),
            "s3_prefix": FINAL_S3_PREFIX if args.stage == "full" else None,
            "sample_count": len(rows),
            "canonical_files_per_sample": ["input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"],
        },
    }

    manifest = {
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "stage": args.stage,
        "task_prompt_file": "task_prompt.txt",
        "task_prompt_sha256": sha256_file(task_prompt_path),
        "samples": metadata_records,
        "generation_run_manifest": generation_manifest,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "generation_run_manifest.json").write_text(json.dumps(generation_manifest, indent=2), encoding="utf-8")
    (output / "source_inventory.json").write_text(json.dumps(source_inventory, indent=2), encoding="utf-8")

    fieldnames = list(rows[0].keys()) if rows else []
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="*", default=[])
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/ocmr_task484_validation"))
    parser.add_argument("--stage", choices=["validation", "full"], default="validation")
    parser.add_argument("--accelerations", type=int, nargs="+", default=DEFAULT_ACCELERATIONS)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--center-fraction", type=float, default=0.10)
    parser.add_argument("--source-s3-prefix", default=SOURCE_S3_PREFIX)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--write-previews", action="store_true")
    parser.add_argument("--one-per-source-file", action="store_true")
    args = parser.parse_args()

    files = source_files(args.input, args.input_dir)
    if not files:
        raise SystemExit("provide at least one .h5 file with --input or --input-dir")

    output = args.output.resolve()
    args.output = output
    output.mkdir(parents=True, exist_ok=True)
    if args.write_previews:
        (output / "previews").mkdir(parents=True, exist_ok=True)

    pipeline_commit = resolve_pipeline_commit(args.pipeline_commit)
    args.pipeline_commit = pipeline_commit
    plan = build_plan(files, args.accelerations, args.source_s3_prefix, args.max_samples, args.one_per_source_file)
    if not plan:
        raise SystemExit("no source slices were found")

    rows = []
    metadata_records = []
    source_hash_cache: dict[Path, str] = {}
    for sample_idx, (source, acceleration) in enumerate(plan, 1):
        if source.path not in source_hash_cache:
            source_hash_cache[source.path] = sha256_file(source.path)
        result = write_sample(sample_idx, source, acceleration, args, pipeline_commit, source_hash_cache[source.path])
        rows.append(result["row"])
        metadata_records.append(result["metadata"])

    write_manifests(output, rows, metadata_records, plan, args)
    summary = {
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "stage": args.stage,
        "output_dir": str(output).replace("\\", "/"),
        "generated_samples": len(rows),
        "source_files": len(files),
        "fps": args.fps,
        "accelerations": args.accelerations,
        "final_s3_prefix": FINAL_S3_PREFIX if args.stage == "full" else None,
        "first_sample": rows[0]["sample_id"],
        "last_sample": rows[-1]["sample_id"],
    }
    (output / "generation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

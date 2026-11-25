"""Rebuild selected Task 9 v5 samples and compare them with canonical Final."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import boto3

from . import config as defaults
from .pipeline import TaskPipeline, validate_task_sample


REQUIRED_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)


def canonical_sample_id(value: str) -> str:
    value = value.strip()
    prefix = f"{defaults.TASK_SLUG}_"
    if value.startswith(prefix):
        suffix = value.removeprefix(prefix)
        if len(suffix) != 9 or not suffix.isdigit():
            raise ValueError(f"Invalid canonical sample ID: {value}")
        return value
    if not value.isdigit():
        raise ValueError(f"Sample ID must be a numeric index or canonical ID: {value}")
    index = int(value)
    if index < 0 or index >= defaults.EXPECTED_TOTAL:
        raise ValueError(f"Sample index must be in [0, {defaults.EXPECTED_TOTAL - 1}]")
    return f"{defaults.TASK_SLUG}_{index:09d}"


def parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def decoded_sha256(path: Path) -> str:
    command = [
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
        "-f", "hash", "-hash", "sha256", "-",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    value = completed.stdout.strip()
    if not value.startswith("SHA256="):
        raise RuntimeError(f"Unexpected FFmpeg hash output: {value}")
    return value.split("=", 1)[1].lower()


def video_similarity(rebuilt: Path, final: Path) -> tuple[float, float]:
    ssim_run = subprocess.run(
        [
            "ffmpeg", "-v", "info", "-i", str(rebuilt), "-i", str(final),
            "-lavfi", "ssim", "-f", "null", "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    psnr_run = subprocess.run(
        [
            "ffmpeg", "-v", "info", "-i", str(rebuilt), "-i", str(final),
            "-lavfi", "psnr", "-f", "null", "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    ssim_matches = re.findall(r"All:([0-9.]+|inf)", ssim_run.stderr)
    psnr_matches = re.findall(r"average:([0-9.]+|inf)", psnr_run.stderr)
    if not ssim_matches or not psnr_matches:
        raise RuntimeError("FFmpeg did not return aggregate SSIM/PSNR")
    return float(ssim_matches[-1]), float(psnr_matches[-1])


def compare_video(rebuilt: Path, final: Path) -> dict:
    rebuilt_file_sha = sha256_file(rebuilt)
    final_file_sha = sha256_file(final)
    rebuilt_decoded_sha = decoded_sha256(rebuilt)
    final_decoded_sha = decoded_sha256(final)
    decoded_identical = rebuilt_decoded_sha == final_decoded_sha
    ssim_all, psnr_average = video_similarity(rebuilt, final)
    visually_equivalent = decoded_identical or (ssim_all >= 0.95 and psnr_average >= 30.0)
    return {
        "byte_identical": rebuilt_file_sha == final_file_sha,
        "decoded_frames_identical": decoded_identical,
        "ssim_all": ssim_all,
        "psnr_average_db": psnr_average,
        "visually_equivalent": visually_equivalent,
        "visual_equivalence_threshold": "SSIM>=0.95 and average PSNR>=30 dB",
        "rebuilt_file_sha256": rebuilt_file_sha,
        "final_file_sha256": final_file_sha,
        "rebuilt_decoded_sha256": rebuilt_decoded_sha,
        "final_decoded_sha256": final_decoded_sha,
    }


def download_final(client, final_uri: str, sample_id: str, destination: Path) -> None:
    bucket, prefix = parse_s3(final_uri)
    destination.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_FILES:
        key = f"{prefix}/{sample_id}/{filename}"
        client.download_file(bucket, key, str(destination / filename))


def compare_sample(rebuilt: Path, final: Path) -> dict:
    validate_task_sample(rebuilt)
    validate_task_sample(final)
    rebuilt_prompt = (rebuilt / "prompt.txt").read_text(encoding="utf-8")
    final_prompt = (final / "prompt.txt").read_text(encoding="utf-8")
    rebuilt_metadata = json.loads((rebuilt / "metadata.json").read_text(encoding="utf-8"))
    final_metadata = json.loads((final / "metadata.json").read_text(encoding="utf-8"))
    input_comparison = compare_video(
        rebuilt / "input_video.mp4", final / "input_video.mp4"
    )
    target_comparison = compare_video(
        rebuilt / "target_video.mp4", final / "target_video.mp4"
    )
    result = {
        "sample_id": rebuilt.name,
        "source_dataset": rebuilt_metadata["source"]["dataset"],
        "source_sequence": rebuilt_metadata["source"]["sample_id"],
        "prompt_identical": rebuilt_prompt == final_prompt,
        "metadata_identical": rebuilt_metadata == final_metadata,
        "input_video": input_comparison,
        "target_video": target_comparison,
    }
    result["passed"] = all((
        result["prompt_identical"],
        result["metadata_identical"],
        input_comparison["visually_equivalent"],
        target_comparison["visually_equivalent"],
    ))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild selected Task 9 samples and compare canonical Final"
    )
    parser.add_argument("--profile", help="AWS profile; omit for the default credential chain")
    parser.add_argument("--region", default=defaults.REGION)
    parser.add_argument("--raw-prefix", default=defaults.RAW_S3_URI)
    parser.add_argument("--final-prefix", default=defaults.FINAL_S3_URI)
    parser.add_argument(
        "--sample-ids",
        default="0,1349,1350,9173",
        help="Comma-separated numeric indices or canonical sample IDs",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/task9-v5-final-reproducibility"),
    )
    parser.add_argument(
        "--local-archive-dir",
        type=Path,
        help="Raw root containing REDS/ and vimeo90k/; missing archives download from S3",
    )
    parser.add_argument(
        "--range-read",
        action="store_true",
        help="Use cached S3 ranges for missing archives instead of downloading them in full",
    )
    parser.add_argument("--report", type=Path, help="JSON report output path")
    args = parser.parse_args()

    sample_ids = [
        canonical_sample_id(value)
        for value in args.sample_ids.split(",")
        if value.strip()
    ]
    indices = [int(sample_id.rsplit("_", 1)[1]) for sample_id in sample_ids]
    rebuilt_root = args.work_dir / "rebuilt"
    final_root = args.work_dir / "final"
    pipeline = TaskPipeline({
        "raw_root": args.local_archive_dir or args.work_dir / "raw",
        "output_root": rebuilt_root,
        "raw_s3_uri": args.raw_prefix,
        "final_s3_uri": args.final_prefix,
        "profile": args.profile,
        "region": args.region,
        "sample_indices": indices,
        "local_only": True,
        "range_read": args.range_read,
    })
    pipeline.run()

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    client = session.client("s3", region_name=args.region)
    results = []
    for sample_id in sample_ids:
        final_dir = final_root / sample_id
        download_final(client, args.final_prefix, sample_id, final_dir)
        print(f"[verify] {sample_id}", flush=True)
        results.append(compare_sample(rebuilt_root / sample_id, final_dir))
        print(f"[verify] {sample_id} passed={results[-1]['passed']}", flush=True)

    report = {
        "schema_version": "task9-verification/3.0",
        "task_id": defaults.TASK_SLUG,
        "pipeline_version": defaults.PIPELINE_VERSION,
        "raw_prefix": args.raw_prefix,
        "final_prefix": args.final_prefix,
        "verification_mode": "current pipeline rebuild + Metadata 1.2 + decoded-video comparison",
        "sample_count": len(results),
        "all_passed": all(item["passed"] for item in results),
        "samples": results,
    }
    report_path = args.report or args.work_dir / "verification.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "all_passed": report["all_passed"]}))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

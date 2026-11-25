from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata  # noqa: E402
from src.pipeline.pipeline import build_prompt  # noqa: E402


EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decoded_gray(path: Path, crop: dict[str, int] | None = None) -> bytes:
    filters = []
    if crop is not None:
        filters.append(f"crop={crop['width']}:{crop['height']}:{crop['x']}:{crop['y']}")
    filters.append("format=gray")
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf", ",".join(filters),
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        check=True,
        capture_output=True,
    )
    return result.stdout


def percentile(values: list[int], quantile: float) -> float:
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, int(len(ordered) * quantile))])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Task 23 Validation outputs")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = []
    fingerprints: set[str] = set()
    total_bytes = 0
    for sample_dir in sorted(path for path in args.input_dir.iterdir() if path.is_dir()):
        sample_id = sample_dir.name
        if {path.name for path in sample_dir.iterdir()} != EXPECTED_FILES:
            raise ValueError(f"{sample_id}: expected exactly four canonical files")
        metadata_path = sample_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=sample_id)
        if metadata["pipeline"]["commit"] != args.expected_commit:
            raise ValueError(f"{sample_id}: pipeline commit mismatch")
        extraction = metadata["optional"]["extraction"]
        if not extraction.get("media_version_id") or not extraction.get("source_version_id"):
            raise ValueError(f"{sample_id}: missing formal S3 VersionId binding")
        known = metadata["optional"]["known_region"]
        expected_prompt = build_prompt(known, metadata["media"]["target"]) + "\n"
        if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
            raise ValueError(f"{sample_id}: prompt mismatch")
        input_video = sample_dir / "input_video.mp4"
        target_video = sample_dir / "target_video.mp4"
        input_known = decoded_gray(input_video, known)
        target_known = decoded_gray(target_video, known)
        if len(input_known) != len(target_known) or not input_known:
            raise ValueError(f"{sample_id}: decoded known-region length mismatch")
        errors = [abs(left - right) for left, right in zip(input_known, target_known)]
        mae = sum(errors) / len(errors)
        p99 = percentile(errors, 0.99)
        if mae > 4.0 or p99 > 20.0:
            raise ValueError(f"{sample_id}: known-region tolerance failed")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError(f"{sample_id}: duplicate sample fingerprint")
        fingerprints.add(fingerprint)
        files = {}
        for name in sorted(EXPECTED_FILES):
            path = sample_dir / name
            files[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
            total_bytes += path.stat().st_size
        samples.append({
            "sample_id": sample_id,
            "dataset": metadata["source"]["dataset"],
            "source_id": metadata["source"]["sample_id"],
            "crop_profile": metadata["optional"]["crop_profile"],
            "known_region_mae": round(mae, 6),
            "known_region_p99": p99,
            "media": metadata["media"],
            "files": files,
        })
    report = {
        "schema_version": "task23-validation-audit/1",
        "result": "PASS",
        "expected_commit": args.expected_commit,
        "sample_count": len(samples),
        "payload_object_count": len(samples) * 4,
        "payload_bytes": total_bytes,
        "unique_fingerprints": len(fingerprints),
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "result", "sample_count", "payload_object_count", "payload_bytes",
        "unique_fingerprints")}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import assert_clean_worktree, validate_metadata, validate_metadata_set
from src.pipeline.config import EXPECTED_FILES, HDF5_FPS, PROMPT, sample_id
from src.pipeline.pipeline import derive_hdf5_annotation, state_overlay_layout
from src.pipeline.source import load_inventory, verify_source


def repository_root() -> Path:
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    )
    return Path(result.stdout.strip())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe(path: Path) -> dict[str, object]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"unreadable generated video: {path}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        decoded_frames = 0
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            decoded_frames += 1
        return {
            "width": width,
            "height": height,
            "fps": round(fps, 6),
            "num_frames": declared_frames,
            "decoded_frames": decoded_frames,
        }
    finally:
        capture.release()


def validate_overlay_layouts() -> list[dict[str, object]]:
    records = []
    for width, height in ((256, 256), (512, 512)):
        layout = state_overlay_layout(width, height)
        for label in layout["labels"]:
            text_width = cv2.getTextSize(
                label,
                int(layout["font"]),
                float(layout["font_scale"]),
                int(layout["thickness"]),
            )[0][0]
            if int(layout["left"]) + text_width > int(layout["right"]):
                raise ValueError(f"state label exceeds {width}x{height}: {label}")
        records.append(
            {
                "width": width,
                "height": height,
                "font_scale": round(float(layout["font_scale"]), 6),
                "rightmost_text_limit": int(layout["right"]),
                "overlay_bottom": int(layout["bottom"]),
            }
        )
    return records


def validate_one(
    row: dict[str, object], source_root: Path, output_root: Path, expected_commit: str
) -> dict[str, object]:
    sid = sample_id(int(row["candidate_index"]))
    directory = output_root / sid
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    if {item.name for item in directory.iterdir()} != EXPECTED_FILES:
        raise ValueError(f"{sid} must contain exactly four canonical files")
    if any(
        not (directory / name).is_file() or (directory / name).stat().st_size <= 0
        for name in EXPECTED_FILES
    ):
        raise ValueError(f"{sid} contains an empty or non-file artifact")
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError(f"{sid} prompt is not byte-canonical")

    source = verify_source(source_root / str(row["relative_path"]), row)
    annotation = derive_hdf5_annotation(source)
    expected_annotation = (
        row["expected_outcome_class"],
        row["expected_support_lost_frame"],
        row["expected_falling_frame"],
    )
    actual_annotation = (
        annotation.outcome_class,
        annotation.support_lost_frame,
        annotation.falling_frame,
    )
    if actual_annotation != expected_annotation:
        raise ValueError(f"{sid} source annotation changed: {actual_annotation}")

    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sid,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["source"] != {
        "dataset": "Physion-NeurIPS-2021-Support",
        "split": row["split"],
        "sample_id": row["upstream_member"],
        "uri": row["s3_uri"],
    }:
        raise ValueError(f"{sid} source identity mismatch")
    optional = metadata["optional"]
    checks = {
        "outcome_class": row["expected_outcome_class"],
        "support_lost_frame": row["expected_support_lost_frame"],
        "falling_frame": row["expected_falling_frame"],
        "source_sha256": row["sha256"],
        "source_s3_version_id": row["s3_version_id"],
        "source_s3_checksum_sha256": row["s3_checksum_sha256"],
        "raw_owner_task": row["raw_owner_task"],
    }
    for key, value in checks.items():
        if optional.get(key) != value:
            raise ValueError(f"{sid} metadata mismatch for {key}")

    media = {}
    for role in ("input", "target"):
        path = directory / f"{role}_video.mp4"
        current = probe(path)
        media[role] = current
        if (
            current["width"] != annotation.width
            or current["height"] != annotation.height
            or abs(float(current["fps"]) - HDF5_FPS) > 0.01
            or current["num_frames"] != annotation.frame_count
            or current["decoded_frames"] != annotation.frame_count
        ):
            raise ValueError(f"{sid} {role} media mismatch: {current}")
        declared = metadata["media"][role]
        if (
            declared["width"] != annotation.width
            or declared["height"] != annotation.height
            or abs(float(declared["fps"]) - HDF5_FPS) > 0.01
            or declared["num_frames"] != annotation.frame_count
        ):
            raise ValueError(f"{sid} declared {role} media mismatch")
    hashes = {name: sha256_file(directory / name) for name in sorted(EXPECTED_FILES)}
    if hashes["input_video.mp4"] == hashes["target_video.mp4"]:
        raise ValueError(f"{sid} Target is byte-identical to Input")
    return {
        "sample_id": sid,
        "outcome_class": annotation.outcome_class,
        "support_lost_frame": annotation.support_lost_frame,
        "falling_frame": annotation.falling_frame,
        "frame_count": annotation.frame_count,
        "source_sha256": row["sha256"],
        "artifact_sha256": hashes,
        "media": media,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Task 352 version-pinned outputs")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if len(args.expected_commit) != 40 or any(
        character not in "0123456789abcdef" for character in args.expected_commit
    ):
        raise ValueError("--expected-commit must be a lowercase 40-character SHA")
    if args.formal:
        assert_clean_worktree(repository_root())
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=repository_root(),
        ).stdout.strip()
        if head != args.expected_commit:
            raise ValueError("formal validation expected commit does not equal clean git HEAD")
    rows = load_inventory(args.manifest.resolve())
    count = args.num_samples if args.num_samples is not None else len(rows)
    if count <= 0 or count > len(rows):
        raise ValueError("invalid --num-samples")
    expected_dirs = {sample_id(int(row["candidate_index"])) for row in rows[:count]}
    actual_dirs = {
        item.name for item in args.output_root.resolve().iterdir() if item.is_dir()
    }
    if actual_dirs != expected_dirs:
        raise ValueError("output sample set does not match requested inventory prefix")
    samples = [
        validate_one(
            row,
            args.source_root.resolve(),
            args.output_root.resolve(),
            args.expected_commit,
        )
        for row in rows[:count]
    ]
    metadata_paths = [
        args.output_root.resolve() / str(sample["sample_id"]) / "metadata.json"
        for sample in samples
    ]
    metadata_audit = validate_metadata_set(
        metadata_paths,
        expected_commit=args.expected_commit,
        require_1_2=True,
    )
    fingerprints = [
        json.loads(path.read_text(encoding="utf-8"))["identity"]["sample_fingerprint"]
        for path in metadata_paths
    ]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("duplicate sample_fingerprint detected")
    report = {
        "schema": "task-352-validation-report/1",
        "valid": True,
        "expected_commit": args.expected_commit,
        "sample_count": len(samples),
        "overlay_layouts": validate_overlay_layouts(),
        "metadata_audit": metadata_audit,
        "samples": samples,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()

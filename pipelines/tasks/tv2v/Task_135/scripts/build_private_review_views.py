#!/usr/bin/env python3
"""Build private Task 135 lens and privacy review views from authorized Raw."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from measure_spatial_quality import (  # noqa: E402
    _decode_pair,
    _load_candidates,
    _sha256,
)
from src.pipeline.config import WINDOW_FRAMES  # noqa: E402
from src.pipeline.s3_range import S3RangeReader, parse_s3_uri  # noqa: E402

PRIVATE_REVIEW_SCHEMA = "task-135-private-sequence-review-views/1"
SAMPLE_FRAME_COUNT = 12
PRIVACY_FRAME_COUNT = 6
VIEW_MAX_DIMENSION = 640
JPEG_QUALITY = 90


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build non-public lens and privacy review views for Task 135"
    )
    parser.add_argument("--inventory", action="append", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=("SDSD", "DID"))
    parser.add_argument("--sdsd-root", type=Path)
    did_source = parser.add_mutually_exclusive_group()
    did_source.add_argument("--did-zip", type=Path)
    did_source.add_argument("--did-s3-uri")
    parser.add_argument("--did-version-id")
    parser.add_argument("--did-expected-size", type=int)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--first-n-sequences", type=int)
    args = parser.parse_args()
    if args.first_n_sequences is not None and args.first_n_sequences < 1:
        parser.error("--first-n-sequences must be positive")
    if args.dataset == "SDSD" and args.sdsd_root is None:
        parser.error("--sdsd-root is required for SDSD")
    if args.dataset == "DID" and args.did_zip is None and args.did_s3_uri is None:
        parser.error("--did-zip or --did-s3-uri is required for DID")
    if args.did_s3_uri is not None:
        if args.did_version_id is None or args.did_expected_size is None:
            parser.error(
                "--did-version-id and --did-expected-size are required with --did-s3-uri"
            )
    elif args.did_version_id is not None or args.did_expected_size is not None:
        parser.error("--did-version-id/--did-expected-size require --did-s3-uri")
    return args


def _safe_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(
                f"refusing to overwrite different review artifact: {path}"
            )
        return
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
        temporary_path.unlink()
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _sequence_key(candidate: dict[str, object]) -> str:
    return str(candidate["stable_key"]).rsplit("/start-", 1)[0]


def _representative_indexes(count: int, desired: int) -> list[int]:
    if count < desired:
        raise ValueError("sequence has fewer frames than the review sample count")
    return [int(round(index * (count - 1) / (desired - 1))) for index in range(desired)]


def _resize(frame: np.ndarray, maximum: int = VIEW_MAX_DIMENSION) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, maximum / max(height, width))
    if scale == 1.0:
        return frame
    return cv2.resize(
        frame,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _labeled(frame: np.ndarray, label: str) -> np.ndarray:
    bar_height = 34
    output = cv2.copyMakeBorder(
        frame,
        bar_height,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )
    cv2.putText(
        output,
        label,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    return output


def _same_size(frames: list[np.ndarray]) -> list[np.ndarray]:
    height = min(frame.shape[0] for frame in frames)
    width = min(frame.shape[1] for frame in frames)
    return [
        frame
        if frame.shape[:2] == (height, width)
        else cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        for frame in frames
    ]


def _grid(frames: list[np.ndarray], columns: int) -> np.ndarray:
    normalized = _same_size(frames)
    rows = []
    for start in range(0, len(normalized), columns):
        row = normalized[start : start + columns]
        if len(row) < columns:
            row.extend([np.full_like(row[0], 255)] * (columns - len(row)))
        rows.append(cv2.hconcat(row))
    return cv2.vconcat(rows)


def _median_and_residual(frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    normalized = _same_size([_resize(frame) for frame in frames])
    stack = np.stack(normalized).astype(np.float32)
    median = np.median(stack, axis=0)
    residual = np.median(np.abs(stack - median), axis=0).mean(axis=2)
    upper = float(np.percentile(residual, 99.0))
    scaled = np.clip(residual * (255.0 / max(upper, 1.0)), 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    return median.astype(np.uint8), heatmap


def _jpeg(frame: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("OpenCV failed to encode review JPEG")
    return encoded.tobytes()


def _privacy_sheet(
    sequence_key: str, input_frames: list[np.ndarray], target_frames: list[np.ndarray]
) -> np.ndarray:
    indexes = _representative_indexes(len(input_frames), PRIVACY_FRAME_COUNT)
    pairs: list[np.ndarray] = []
    for display_index, source_index in enumerate(indexes, start=1):
        input_view, target_view = _same_size(
            [
                _resize(input_frames[source_index], 320),
                _resize(target_frames[source_index], 320),
            ]
        )
        pairs.append(
            _labeled(
                cv2.hconcat([input_view, target_view]),
                f"{sequence_key} sample {display_index}/{PRIVACY_FRAME_COUNT} | input / target",
            )
        )
    return _grid(pairs, columns=2)


def _lens_sheet(
    sequence_key: str, input_frames: list[np.ndarray], target_frames: list[np.ndarray]
) -> np.ndarray:
    input_median, input_residual = _median_and_residual(input_frames)
    target_median, target_residual = _median_and_residual(target_frames)
    return _grid(
        [
            _labeled(input_median, f"{sequence_key} input temporal median"),
            _labeled(target_median, f"{sequence_key} target temporal median"),
            _labeled(input_residual, "input fixed-coordinate median residual"),
            _labeled(target_residual, "target fixed-coordinate median residual"),
        ],
        columns=2,
    )


def _artifact(path: Path, payload: bytes, output_root: Path) -> dict[str, object]:
    _safe_bytes(path, payload)
    return {
        "file": path.relative_to(output_root).as_posix(),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def main() -> int:
    args = parse_args()
    candidates, inventory_identities = _load_candidates(args.inventory)
    selected = [
        candidate for candidate in candidates if candidate["dataset"] == args.dataset
    ]
    grouped: dict[str, list[dict[str, object]]] = {}
    for candidate in selected:
        grouped.setdefault(_sequence_key(candidate), []).append(candidate)
    sequence_keys = list(grouped)
    if args.first_n_sequences is not None:
        sequence_keys = sequence_keys[: args.first_n_sequences]
    if args.sdsd_root is not None and not args.sdsd_root.is_dir():
        raise ValueError("--sdsd-root must be an existing directory")
    if args.did_zip is not None and not args.did_zip.is_file():
        raise ValueError("--did-zip must be an existing file")

    did_input: dict[str, object] | None = None
    rows: list[dict[str, object]] = []
    with contextlib.ExitStack() as stack:
        did_archive: zipfile.ZipFile | None = None
        if args.dataset == "DID":
            if args.did_zip is not None:
                did_archive = stack.enter_context(zipfile.ZipFile(args.did_zip))
                did_input = {
                    "kind": "local",
                    "archive_name": args.did_zip.name,
                    "archive_size_bytes": args.did_zip.stat().st_size,
                }
            else:
                import boto3

                bucket, key = parse_s3_uri(args.did_s3_uri)
                session = boto3.Session(
                    profile_name=args.profile, region_name=args.region
                )
                reader = S3RangeReader(
                    session.client("s3"),
                    bucket=bucket,
                    key=key,
                    version_id=args.did_version_id,
                    expected_size=args.did_expected_size,
                )
                stack.callback(reader.close)
                did_archive = stack.enter_context(zipfile.ZipFile(reader))
                did_input = {
                    "kind": "s3_range",
                    "uri": reader.identity.uri,
                    "archive_name": PurePosixPath(key).name,
                    "archive_size_bytes": reader.identity.size_bytes,
                    "version_id": reader.identity.version_id,
                }
        did_name_counts: Counter[str] = (
            Counter(info.filename for info in did_archive.infolist())
            if did_archive is not None
            else Counter()
        )
        for sequence_index, sequence_key in enumerate(sequence_keys, start=1):
            frame_refs = [
                (candidate, frame_offset)
                for candidate in grouped[sequence_key]
                for frame_offset in range(WINDOW_FRAMES)
            ]
            sample_indexes = _representative_indexes(
                len(frame_refs), SAMPLE_FRAME_COUNT
            )
            input_frames: list[np.ndarray] = []
            target_frames: list[np.ndarray] = []
            sampled_candidate_frames: list[dict[str, object]] = []
            for frame_index in sample_indexes:
                candidate, frame_offset = frame_refs[frame_index]
                input_frame, target_frame, input_member, target_member, errors = (
                    _decode_pair(
                        candidate,
                        frame_offset,
                        sdsd_root=args.sdsd_root,
                        did_archive=did_archive,
                        did_name_counts=did_name_counts,
                    )
                )
                if errors or input_frame is None or target_frame is None:
                    raise ValueError(f"{sequence_key}: review frame decode failed")
                if input_frame.shape != target_frame.shape:
                    raise ValueError(f"{sequence_key}: review frame geometry mismatch")
                input_frames.append(input_frame)
                target_frames.append(target_frame)
                sampled_candidate_frames.append(
                    {
                        "candidate_key": candidate["stable_key"],
                        "frame_offset": frame_offset,
                        "input_member": input_member,
                        "target_member": target_member,
                    }
                )
            slug = sequence_key.replace("/", "_")
            privacy_payload = _jpeg(
                _privacy_sheet(sequence_key, input_frames, target_frames)
            )
            privacy_path = args.output_root / "privacy" / f"{slug}.jpg"
            row: dict[str, object] = {
                "stable_key": sequence_key,
                "dataset": args.dataset,
                "candidate_count": len(grouped[sequence_key]),
                "sampled_frame_pair_count": len(input_frames),
                "sampled_candidate_frames": sampled_candidate_frames,
                "privacy_review": {
                    "status": "unresolved",
                    "artifact": _artifact(
                        privacy_path, privacy_payload, args.output_root
                    ),
                },
                "lens_contamination_review": {
                    "status": (
                        "unresolved" if args.dataset == "DID" else "not_applicable"
                    )
                },
            }
            if args.dataset == "DID":
                lens_payload = _jpeg(
                    _lens_sheet(sequence_key, input_frames, target_frames)
                )
                lens_path = args.output_root / "lens" / f"{slug}.jpg"
                lens = row["lens_contamination_review"]
                assert isinstance(lens, dict)
                lens["artifact"] = _artifact(lens_path, lens_payload, args.output_root)
            rows.append(row)
            if sequence_index % 10 == 0:
                print(
                    f"built {sequence_index}/{len(sequence_keys)} private review views",
                    file=sys.stderr,
                )

    report = {
        "schema_version": PRIVATE_REVIEW_SCHEMA,
        "private_raw_derived_artifacts": True,
        "public_evidence_authorized": False,
        "human_disposition_complete": False,
        "dataset": args.dataset,
        "selection": {"first_n_sequences": args.first_n_sequences},
        "method": {
            "sample_frame_pair_count": SAMPLE_FRAME_COUNT,
            "privacy_display_frame_pair_count": PRIVACY_FRAME_COUNT,
            "view_maximum_dimension": VIEW_MAX_DIMENSION,
            "jpeg_quality": JPEG_QUALITY,
            "lens_views": (
                "input/target temporal medians plus fixed-coordinate median residual heatmaps"
                if args.dataset == "DID"
                else None
            ),
        },
        "implementation": [
            {
                "file": path.as_posix(),
                "sha256": _sha256(PIPELINE_ROOT / path),
            }
            for path in (
                Path("scripts/build_private_review_views.py"),
                Path("scripts/measure_spatial_quality.py"),
                Path("src/pipeline/s3_range.py"),
            )
        ],
        "inputs": {
            "inventories": inventory_identities,
            "sdsd_directory_name": (
                args.sdsd_root.name if args.sdsd_root is not None else None
            ),
            "did_archive": did_input,
        },
        "inventory_candidate_count": len(selected),
        "candidate_sequence_count": len(grouped),
        "reviewed_sequence_count": len(rows),
        "sequences": rows,
    }
    payload = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _safe_bytes(args.report, payload)
    print(
        json.dumps(
            {
                "schema_version": PRIVATE_REVIEW_SCHEMA,
                "dataset": args.dataset,
                "candidate_sequence_count": len(grouped),
                "reviewed_sequence_count": len(rows),
                "human_disposition_complete": False,
                "report": args.report.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

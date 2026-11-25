#!/usr/bin/env python3
"""Exhaustively audit the decoded static-tail invariant for Task_408."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.generator import config
from src.generator.generator import write_report
from src.generator.render import (
    _psnr,
    decode_frames,
    encoder_command,
    ffmpeg_executable,
    render_analytic_final,
    verify_locked_runtime,
)
from src.generator.scene import construct_scene, validate_scene

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def parse_indices(value: str) -> tuple[int, ...]:
    try:
        indices = tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "candidate indices must be comma-separated integers"
        ) from exc
    if not indices or indices != tuple(sorted(set(indices))):
        raise argparse.ArgumentTypeError(
            "candidate indices must be non-empty, unique, and ascending"
        )
    try:
        for candidate_index in indices:
            config.candidate_seed(candidate_index)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return indices


def chunks(values: tuple[int, ...], size: int) -> list[tuple[int, ...]]:
    return [values[start : start + size] for start in range(0, len(values), size)]


def inspect_stream(path: Path) -> str:
    result = subprocess.run(
        [ffmpeg_executable(), "-hide_banner", "-i", str(path), "-f", "null", "-"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    stream_lines = [
        line.strip() for line in result.stderr.splitlines() if "Video: h264" in line
    ]
    if (
        len(stream_lines) != 1
        or "Video: h264 (High)" not in stream_lines[0]
        or "yuv420p" not in stream_lines[0]
    ):
        raise ValueError(
            "codec census output is not one H.264 High/yuv420p video stream"
        )
    if any("Audio:" in line for line in result.stderr.splitlines()):
        raise ValueError("codec census output unexpectedly contains audio")
    return "H.264 High/yuv420p/no-audio"


def audit_chunk(candidate_chunk: tuple[int, ...]) -> dict[str, object]:
    expected_frames = []
    raw_hashes: list[str] = []
    for candidate_index in candidate_chunk:
        scene = construct_scene(candidate_index)
        validate_scene(scene)
        frame = render_analytic_final(scene)
        raw_hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
        expected_frames.extend([frame] * config.FINAL_STATIC_FRAMES)

    with tempfile.TemporaryDirectory(prefix="task408-codec-chunk-") as temporary:
        output_path = Path(temporary) / "static-repeats.mp4"
        payload = b"".join(frame.tobytes() for frame in expected_frames)
        subprocess.run(
            encoder_command(output_path),
            input=payload,
            check=True,
            capture_output=True,
        )
        decoded = decode_frames(output_path, len(expected_frames))
        observed_stream = inspect_stream(output_path)
        encoded_bytes = output_path.stat().st_size

    entries: list[dict[str, object]] = []
    for position, candidate_index in enumerate(candidate_chunk):
        start = position * config.FINAL_STATIC_FRAMES
        observed = decoded[start : start + config.FINAL_STATIC_FRAMES]
        observed_payloads = tuple(frame.tobytes() for frame in observed)
        if any(payload != observed_payloads[0] for payload in observed_payloads[1:]):
            raise ValueError(f"candidate {candidate_index} decoded static repeats differ")
        entries.append(
            {
                "candidate_index": candidate_index,
                "raw_frame_sha256": raw_hashes[position],
                "decoded_frame_sha256": hashlib.sha256(
                    observed_payloads[0]
                ).hexdigest(),
                "decoded_psnr_db": _psnr(expected_frames[start], observed[0]),
            }
        )
    return {
        "entries": entries,
        "encoded_bytes": encoded_bytes,
        "observed_stream": observed_stream,
    }


def audit(
    indices: tuple[int, ...],
    *,
    chunk_size: int,
    workers: int,
    locked_runtime: bool,
    formal: bool,
    producing_commit: str | None,
) -> dict[str, object]:
    runtime = (
        verify_locked_runtime()
        if formal or locked_runtime
        else {"mode": "development"}
    )
    raw_digest = hashlib.sha256()
    decoded_digest = hashlib.sha256()
    minimum_psnr = float("inf")
    minimum_psnr_candidate: int | None = None
    total_encoded_bytes = 0
    observed_stream = ""
    candidate_chunks = chunks(indices, chunk_size)
    if workers == 1:
        chunk_results = map(audit_chunk, candidate_chunks)
    else:
        executor = ProcessPoolExecutor(max_workers=workers)
        chunk_results = executor.map(audit_chunk, candidate_chunks)
    try:
        for chunk_position, chunk_result in enumerate(chunk_results, start=1):
            stream = str(chunk_result["observed_stream"])
            if observed_stream and stream != observed_stream:
                raise ValueError("codec census stream identity drifted across chunks")
            observed_stream = stream
            total_encoded_bytes += int(chunk_result["encoded_bytes"])
            for entry in chunk_result["entries"]:
                candidate_index = int(entry["candidate_index"])
                raw_digest.update(candidate_index.to_bytes(4, "big"))
                raw_digest.update(bytes.fromhex(str(entry["raw_frame_sha256"])))
                decoded_digest.update(candidate_index.to_bytes(4, "big"))
                decoded_digest.update(
                    bytes.fromhex(str(entry["decoded_frame_sha256"]))
                )
                psnr = float(entry["decoded_psnr_db"])
                if psnr < minimum_psnr:
                    minimum_psnr = psnr
                    minimum_psnr_candidate = candidate_index
            if chunk_position == 1 or chunk_position % 10 == 0:
                print(
                    f"codec census chunks {chunk_position}/{len(candidate_chunks)}",
                    file=sys.stderr,
                    flush=True,
                )
        if len(candidate_chunks) != 1 and len(candidate_chunks) % 10:
            print(
                f"codec census chunks {len(candidate_chunks)}/{len(candidate_chunks)}",
                file=sys.stderr,
                flush=True,
            )
    finally:
        if workers != 1:
            executor.shutdown()

    if minimum_psnr < config.MIN_DECODED_PSNR_DB:
        raise ValueError(
            f"codec census PSNR {minimum_psnr:.3f} is below "
            f"{config.MIN_DECODED_PSNR_DB}"
        )
    full_population = indices == tuple(range(config.EXPECTED_FULL_SAMPLES))
    return {
        "schema": "task408-codec-census/1",
        "status": "PASS",
        "validation_mode": (
            "formal-clean-commit"
            if formal
            else "locked-runtime-development"
            if locked_runtime
            else "development"
        ),
        "producing_commit": producing_commit,
        "pipeline_version": config.PIPELINE_VERSION,
        "encoder_spec": config.ENCODER_SPEC,
        "encoder_spec_sha256": hashlib.sha256(
            config.ENCODER_SPEC.encode("utf-8")
        ).hexdigest(),
        "candidate_count": len(indices),
        "candidate_index_first": indices[0],
        "candidate_index_last": indices[-1],
        "full_population": full_population,
        "static_repeats_per_candidate": config.FINAL_STATIC_FRAMES,
        "all_decoded_static_repeats_identical": True,
        "maximum_decoded_static_transition_abs": 0,
        "maximum_decoded_static_transition_mean_abs": 0.0,
        "minimum_decoded_psnr_db": round(minimum_psnr, 6),
        "minimum_decoded_psnr_candidate_index": minimum_psnr_candidate,
        "raw_final_hash_inventory_sha256": raw_digest.hexdigest(),
        "decoded_final_hash_inventory_sha256": decoded_digest.hexdigest(),
        "chunk_size": chunk_size,
        "worker_count": workers,
        "encoded_chunk_count": len(candidate_chunks),
        "temporary_encoded_bytes": total_encoded_bytes,
        "observed_video_stream": observed_stream,
        "runtime": runtime,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-indices",
        type=parse_indices,
        help="ascending comma-separated subset; default is the full 0..9999 census",
    )
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1)
    runtime_group = parser.add_mutually_exclusive_group()
    runtime_group.add_argument(
        "--locked-runtime",
        action="store_true",
        help="require the pinned runtime without claiming a clean formal run",
    )
    parser.add_argument(
        "--producing-commit",
        help="exact clean host commit supplied only by the formal container wrapper",
    )
    runtime_group.add_argument(
        "--formal",
        action="store_true",
        help="require both the pinned runtime and a clean producing commit",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.formal:
        host_commit = os.environ.get("TASK408_CLEAN_CHECKOUT_COMMIT")
        if (
            host_commit is None
            or args.producing_commit != host_commit
            or FULL_COMMIT.fullmatch(host_commit) is None
        ):
            parser.error(
                "formal codec census requires the wrapper-verified clean host commit"
            )
    elif args.producing_commit is not None:
        parser.error("--producing-commit is accepted only with --formal")
    indices = args.candidate_indices or tuple(range(config.EXPECTED_FULL_SAMPLES))
    report = audit(
        indices,
        chunk_size=args.chunk_size,
        workers=args.workers,
        locked_runtime=args.locked_runtime,
        formal=args.formal,
        producing_commit=args.producing_commit,
    )
    if args.report:
        write_report(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

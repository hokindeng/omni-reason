#!/usr/bin/env python3
"""Workflow 3.5 entry point for deterministic Task 243 generation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import build_metadata, clean_commit, probe_video, validate_sample  # noqa: E402
from src.generator.audit import build_render_audit, read_render_audit  # noqa: E402
from src.generator.config import PROMPT  # noqa: E402
from src.generator.procedural import (EXPECTED_UNITS, Candidate, enumerate_candidates,
                                      scene_for_candidate)  # noqa: E402
from src.generator.render import (FOV, FPS, HEIGHT, WIDTH, encode_frames, headings, plan_path,
                                  render_input, render_target, transform_for, update_observed)  # noqa: E402


MAX_WORKERS = 16


def worker_count(value: int) -> int:
    if value < 1 or value > MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}")
    return value


def render_scene(
    candidate: Candidate, output_root: Path, audit_root: Path,
    commit: str, ffmpeg: str,
) -> dict:
    scene = scene_for_candidate(candidate)
    sample_id = candidate.sample_id
    output_root.mkdir(parents=True, exist_ok=True)
    audit_root.mkdir(parents=True, exist_ok=True)
    if output_root.stat().st_dev != audit_root.stat().st_dev:
        raise ValueError("Data Units and render audits must share a filesystem for atomic rename")
    final = output_root / sample_id
    final_audit = audit_root / f"{sample_id}.json"
    if final.exists():
        result = validate_sample(final, expected_commit=commit, ffmpeg=ffmpeg)
        read_render_audit(
            final_audit, sample_id=sample_id, source_digest=scene.source_digest,
            input_video=final / "input_video.mp4",
            target_video=final / "target_video.mp4",
        )
        return result
    if final_audit.exists():
        raise FileExistsError(f"render audit exists without its Data Unit: {final_audit}")
    path = plan_path(scene)
    angle = headings(path)
    transform = transform_for(scene)
    with tempfile.TemporaryDirectory(prefix=f"task243-{scene.scene_name}-", dir=output_root.parent) as temporary:
        staging = Path(temporary)
        input_frames, target_frames = staging / "input", staging / "target"
        input_frames.mkdir(parents=True)
        target_frames.mkdir(parents=True)
        observed = np.zeros((HEIGHT, WIDTH), np.uint8)
        observed_pixels: list[int] = []
        for index, (position, heading) in enumerate(zip(path, angle)):
            input_frame, distances = render_input(scene, position, float(heading))
            update_observed(observed, transform, position, float(heading), distances)
            observed_pixels.append(int(np.count_nonzero(observed)))
            target_frame = render_target(scene, transform, observed)
            if not cv2.imwrite(str(input_frames / f"{index:06d}.png"), input_frame):
                raise RuntimeError("failed to write staged input frame")
            if not cv2.imwrite(str(target_frames / f"{index:06d}.png"), target_frame):
                raise RuntimeError("failed to write staged target frame")
        unit = staging / sample_id
        unit.mkdir()
        encode_frames(input_frames, unit / "input_video.mp4", ffmpeg)
        encode_frames(target_frames, unit / "target_video.mp4", ffmpeg)
        input_actual = probe_video(unit / "input_video.mp4", ffmpeg)
        target_actual = probe_video(unit / "target_video.mp4", ffmpeg)
        media_fields = ("width", "height", "fps", "num_frames")
        input_probe = {key: input_actual[key] for key in media_fields}
        target_probe = {key: target_actual[key] for key in media_fields}
        if input_probe != target_probe or input_probe != {"width": WIDTH, "height": HEIGHT, "fps": float(FPS), "num_frames": len(path)}:
            raise ValueError("encoded videos are not exactly frame-aligned")
        (unit / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        metadata = build_metadata(
            sample_id=sample_id, split=candidate.split, candidate_id=candidate.candidate_id,
            source_uri=f"generator://task-243/procedural-house-layout/{candidate.candidate_id}", input_probe=input_probe,
            target_probe=target_probe, pipeline_commit=commit,
            optional={
                "candidate_index": scene.scene_id,
                "candidate_config_sha256": candidate.config_sha256,
                "renderer": "deterministic-2.5d-cpu-raycaster",
                "renderer_resolution": [WIDTH, HEIGHT],
                "fps": FPS,
                "path_policy": "room-centroid-nearest-neighbor-a-star-100mm-grid",
                "observation_policy": "cumulative-horizontal-field-of-view-until-first-wall",
                "horizontal_fov_degrees": round(math.degrees(FOV), 3),
                "room_count": len(scene.rooms),
                "door_count": len(scene.doors),
                "window_count": len(scene.windows),
                "frame_count": len(path),
            },
        )
        (unit / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        validate_sample(unit, expected_commit=commit, ffmpeg=ffmpeg)
        audit = build_render_audit(
            sample_id=sample_id, scene=scene, path=path,
            observed_pixels=observed_pixels,
            input_video=unit / "input_video.mp4",
            target_video=unit / "target_video.mp4",
        )
        staged_audit = staging / "render-audit.json"
        staged_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        staged_audit.rename(final_audit)
        unit.rename(final)
    return validate_sample(final, expected_commit=commit, ffmpeg=ffmpeg)


def generate_candidates(
    candidates: list[Candidate], output_root: Path, audit_root: Path,
    commit: str, ffmpeg: str, workers: int,
) -> list[dict]:
    """Render isolated candidates concurrently while preserving manifest order."""
    workers = worker_count(workers)
    render = partial(
        render_scene, output_root=output_root, audit_root=audit_root,
        commit=commit, ffmpeg=ffmpeg,
    )
    if workers == 1 or len(candidates) < 2:
        return [render(candidate) for candidate in candidates]
    with ProcessPoolExecutor(max_workers=min(workers, len(candidates))) as executor:
        return list(executor.map(render, candidates, chunksize=1))


def write_manifest(output: Path, num_samples: int | None) -> None:
    selected = enumerate_candidates(num_samples)
    items = [{**candidate.stable_payload(), "candidate_config_sha256": candidate.config_sha256,
              "source_uri": f"generator://task-243/procedural-house-layout/{candidate.candidate_id}"}
             for candidate in selected]
    payload = {"schema": "task243-candidate-manifest/2", "expected_full_units": EXPECTED_UNITS,
               "selected_units": len(items), "order": "candidate index ascending; first N stable", "candidates": items}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def validate_output(root: Path, audit_root: Path, expected_commit: str | None, ffmpeg: str) -> dict:
    results, fingerprints = [], set()
    for sample in sorted(path for path in root.iterdir() if path.is_dir()):
        result = validate_sample(sample, expected_commit=expected_commit, ffmpeg=ffmpeg)
        metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
        read_render_audit(
            audit_root / f"{sample.name}.json", sample_id=sample.name,
            source_digest=metadata["optional"]["candidate_config_sha256"],
            input_video=sample / "input_video.mp4",
            target_video=sample / "target_video.mp4",
        )
        if result["fingerprint"] in fingerprints:
            raise ValueError("duplicate sample fingerprint")
        fingerprints.add(result["fingerprint"])
        results.append(result)
    if not results:
        raise ValueError("output contains no sample units")
    return {"schema": "task243-output-audit/1", "sample_count": len(results),
            "unique_fingerprints": len(fingerprints), "valid": True, "samples": results}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Task 243 procedural-house deterministic generator")
    result.add_argument("--num-samples", type=int)
    result.add_argument("--output-dir", type=Path, default=Path(os.environ.get("TV2V_OUTPUT_DIR", TASK_ROOT / "data/output")))
    result.add_argument("--audit-dir", type=Path)
    result.add_argument("--pipeline-commit")
    result.add_argument("--ffmpeg", default="ffmpeg")
    result.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help=f"isolated candidate workers (1-{MAX_WORKERS}; default: up to 4)")
    sub = result.add_subparsers(dest="command")
    manifest = sub.add_parser("manifest")
    manifest.add_argument("--num-samples", type=int)
    manifest.add_argument("--output", type=Path, required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--output-dir", type=Path, required=True)
    validate.add_argument("--audit-dir", type=Path)
    validate.add_argument("--expected-commit")
    validate.add_argument("--ffmpeg", default="ffmpeg")
    validate.add_argument("--report", type=Path)
    return result


def main() -> None:
    args = parser().parse_args()
    if args.command == "manifest":
        write_manifest(args.output, args.num_samples)
        return
    if args.command == "validate":
        audit_dir = args.audit_dir or args.output_dir.parent / "task243-audits"
        report = validate_output(args.output_dir, audit_dir, args.expected_commit, args.ffmpeg)
        encoded = json.dumps(report, indent=2) + "\n"
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(encoded, encoding="utf-8")
        print(encoded, end="")
        return
    if args.num_samples is None or args.num_samples < 0:
        raise SystemExit("generation requires a non-negative --num-samples during Gate B development")
    commit = clean_commit(TASK_ROOT, args.pipeline_commit)
    candidates = enumerate_candidates(args.num_samples)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = args.audit_dir or args.output_dir.parent / "task243-audits"
    try:
        generate_candidates(
            candidates, args.output_dir, audit_dir, commit, args.ffmpeg, args.workers,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()

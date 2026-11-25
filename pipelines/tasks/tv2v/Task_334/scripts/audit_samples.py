#!/usr/bin/env python3
"""Audit exact Task_334 samples and write a deterministic machine report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_BIN = PIPELINE_ROOT / "scripts" / "bin"
os.environ["PATH"] = os.pathsep.join(
    (str(Path(sys.executable).parent), str(RUNTIME_BIN), os.environ.get("PATH", ""))
)
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.candidates import candidate_from_index  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    EXPECTED_CANDIDATES,
    PERSON_DETECTOR_SHA256,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.pipeline import (  # noqa: E402
    build_candidate_context,
    validate_task_sample,
)
from src.pipeline.composition import YoloXPersonDetector  # noqa: E402

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def parse_indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if (
        not result
        or len(set(result)) != len(result)
        or any(item < 0 or item >= EXPECTED_CANDIDATES for item in result)
    ):
        raise argparse.ArgumentTypeError(
            "indices are empty, duplicated, or out of range"
        )
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--candidate-indices", type=parse_indices, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument(
        "--person-detector-model",
        type=Path,
        default=PIPELINE_ROOT / "models" / f"yolox_nano_{PERSON_DETECTOR_SHA256}.onnx",
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        raise ValueError("expected commit must be a full lowercase SHA")

    detector = YoloXPersonDetector(args.person_detector_model)
    samples: list[dict[str, object]] = []
    fingerprints: set[str] = set()
    total_payload_bytes = 0
    for index in args.candidate_indices:
        candidate = candidate_from_index(index)
        _, candidate, shot_plan, prompt = build_candidate_context(
            args.source_root, candidate, detector
        )
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index + 1:09d}"
        sample_path = args.sample_root / sample_id
        validate_task_sample(
            sample_path,
            expected_commit=args.expected_commit,
            expected_candidate=candidate,
            expected_prompt=prompt,
            expected_shot_plan=shot_plan,
        )
        metadata = json.loads(
            (sample_path / "metadata.json").read_text(encoding="utf-8")
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError(f"duplicate logical sample fingerprint: {sample_id}")
        fingerprints.add(fingerprint)
        files = {}
        for name in (
            "input_video.mp4",
            "target_video.mp4",
            "prompt.txt",
            "metadata.json",
        ):
            path = sample_path / name
            size = path.stat().st_size
            total_payload_bytes += size
            files[name] = {"bytes": size, "sha256": sha256(path)}
        samples.append(
            {
                "sample_id": sample_id,
                "candidate_index": index,
                "camera_configuration": candidate.camera_configuration,
                "scene": candidate.scene_name,
                "source_camera": candidate.source_camera,
                "shot_count": len(candidate.segments),
                "cut_before_frames_zero_based": list(candidate.cut_before_frames),
                "target_cameras": list(candidate.target_cameras),
                "composition_accepted": all(
                    composition["accepted"]
                    for composition in shot_plan["input_composition"]
                )
                and all(
                    segment["composition"]["accepted"]
                    for segment in shot_plan["segments"]
                ),
                "input_composition_checks": shot_plan["input_composition"],
                "composition_checks": [
                    segment["composition"] for segment in shot_plan["segments"]
                ],
                "sample_fingerprint": fingerprint,
                "files": files,
                "valid": True,
            }
        )

    report = {
        "schema": "task334-validation-audit-v2",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_commit": args.expected_commit,
        "source_revision": SOURCE_REVISION,
        "person_detector_sha256": PERSON_DETECTOR_SHA256,
        "candidate_indices": list(args.candidate_indices),
        "sample_count": len(samples),
        "payload_object_count": len(samples) * 4,
        "payload_bytes": total_payload_bytes,
        "duplicate_fingerprint_count": 0,
        "samples": samples,
        "valid": True,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Task_334 audit PASS: samples={len(samples)} objects={len(samples) * 4} "
        f"bytes={total_payload_bytes} report={args.report}"
    )


if __name__ == "__main__":
    main()

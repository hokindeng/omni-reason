#!/usr/bin/env python3
"""Run deterministic Task 444 contract checks without cloud writes."""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import compute_sample_fingerprint, validate_metadata
from src.pipeline.config import (
    DATASET,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_POLICY,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.direction import normalize_instruction, parse_direction
from src.pipeline.inventory import Member, load_inventory, source_exclusion_identity
from src.pipeline.pipeline import RefVideoRelightingPipeline
from src.pipeline.sample_io import (
    build_metadata,
    probe_video,
    publish_atomic_sample,
    validate_sample,
)

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


def arrow_jpeg(angle: float) -> bytes:
    image = Image.new("RGB", (640, 640), "black")
    draw = ImageDraw.Draw(image)
    radians = math.radians(angle)
    tip = (320.0, 320.0)
    vector = (math.cos(radians), math.sin(radians))
    tail = (tip[0] - 270 * vector[0], tip[1] - 270 * vector[1])
    draw.line((tail, tip), fill="white", width=14)
    for delta in (-38.0, 38.0):
        arm = math.radians(angle + 180.0 + delta)
        endpoint = (tip[0] + 65 * math.cos(arm), tip[1] + 65 * math.sin(arm))
        draw.line((tip, endpoint), fill="white", width=14)
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=95)
    return output.getvalue()


def angular_difference(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def make_video(path: Path, color: str, frames: int = 59) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=640x480:r=10",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-y",
            str(path),
        ],
        check=True,
    )


def main() -> None:
    excluded_member = Member(
        name="fixture_src_video.mp4",
        header_offset=0,
        size=14_756_826,
        crc32=2_004_283_625,
    )
    if source_exclusion_identity(excluded_member) is None:
        raise AssertionError("known noisy source Input did not match exclusion policy")
    retained_member = Member(
        name="fixture_src_video.mp4",
        header_offset=0,
        size=excluded_member.size,
        crc32=excluded_member.crc32 + 1,
    )
    if source_exclusion_identity(retained_member) is not None:
        raise AssertionError("non-matching source Input was excluded")

    inventory = load_inventory(
        PIPELINE_ROOT / "verification" / "gate_b_source_inventory.json.gz",
        purpose="validation",
    )
    if (
        inventory.source_candidate_count != 62_186
        or len(inventory.candidates) != 62_185
        or [item.index for item in inventory.excluded_candidates] != [28_651]
    ):
        raise AssertionError("Gate B source exclusion resolution differs")
    selector = object.__new__(RefVideoRelightingPipeline)
    selector.inventory = inventory
    selector.config = SimpleNamespace(sample_indices=(28_651,), num_samples=None)
    try:
        selector._selection()
    except ValueError as error:
        if "Owner source-quality policy" not in str(error):
            raise
    else:
        raise AssertionError("explicit excluded candidate index was accepted")
    selector.config = SimpleNamespace(sample_indices=(28_650,), num_samples=None)
    if [item.index for item in selector._selection()] != [28_650]:
        raise AssertionError("stable retained candidate index changed")
    selector.config = SimpleNamespace(sample_indices=None, num_samples=8)
    if 28_651 in {item.index for item in selector._selection()}:
        raise AssertionError("first-N selection retained excluded source Input")

    observed = {}
    for expected in range(0, 360, 45):
        direction = parse_direction(arrow_jpeg(float(expected)))
        if angular_difference(direction.angle_degrees, float(expected)) > 2.0:
            raise AssertionError(
                f"direction parser returned {direction.angle_degrees} for {expected}"
            )
        observed[str(expected)] = {
            "angle": direction.angle_degrees,
            "descriptor": direction.descriptor,
        }
    left = parse_direction(arrow_jpeg(180.0))
    prompt = normalize_instruction("Relight the scene with moonlight", left)
    if (
        "screen-left" not in prompt
        or f"{left.angle_degrees:.1f} degrees" not in prompt
        or not prompt.startswith("Relight the scene with moonlight.")
    ):
        raise AssertionError("Task 444 Prompt conversion differs")

    with tempfile.TemporaryDirectory(prefix="task444-self-check-") as directory:
        root = Path(directory)
        input_video = root / "input.mp4"
        target_video = root / "target.mp4"
        make_video(input_video, "blue")
        make_video(target_video, "purple")
        input_facts = probe_video(input_video)
        target_facts = probe_video(target_video)
        accepted_frame_counts = []
        for frames in (1, 59, 81, 130):
            boundary_video = root / f"frames-{frames}.mp4"
            make_video(boundary_video, "green", frames)
            if probe_video(boundary_video).num_frames != frames:
                raise AssertionError("source frame count was not preserved")
            accepted_frame_counts.append(frames)
        optional = {
            "source_revision": "fixture",
            "source_inventory_sha256": "1" * 64,
            "archive": {
                "key": "fixture.zip",
                "version_id": "v1",
                "etag": "fixture",
                "size": 1234,
            },
            "prompt_policy": PROMPT_POLICY,
            "raw_instruction": "Relight the scene with moonlight",
            "raw_instruction_sha256": "2" * 64,
            "instruction_sha256": "3" * 64,
            "reference_usage": "direction-converted-to-prompt-not-model-input",
            "direction": left.as_dict(),
            "prompt_record": {
                "member_name": "fixture_prompt.txt",
                "header_offset": 0,
                "size": 100,
                "crc32": 1,
            },
            "reference": {
                "member_name": "fixture_img_ref.jpeg",
                "header_offset": 100,
                "size": 100,
                "crc32": 2,
                "sha256": "4" * 64,
            },
            "input": {
                "member_name": "fixture_src_video.mp4",
                "header_offset": 200,
                "size": input_facts.size,
                "crc32": 3,
                "sha256": input_facts.sha256,
            },
            "target": {
                "member_name": "fixture_tgt_video.mp4",
                "header_offset": 300,
                "size": target_facts.size,
                "crc32": 4,
                "sha256": target_facts.sha256,
            },
        }
        sample_id = f"{TASK_ID}_{TASK_NAME}_000000000"
        metadata = build_metadata(
            sample_id=sample_id,
            task_id=TASK_ID,
            task_name=TASK_NAME,
            dataset=DATASET,
            split="publisher-unsplit",
            source_id="fixture-source",
            source_uri="s3://fixture/archive.zip?versionId=v1#member=fixture_prompt.txt",
            pipeline_name=PIPELINE_NAME,
            pipeline_version=PIPELINE_VERSION,
            pipeline_commit=COMMIT_A,
            optional=optional,
            input_facts=input_facts,
            target_facts=target_facts,
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        metadata_b = json.loads(json.dumps(metadata))
        metadata_b["pipeline"]["commit"] = COMMIT_B
        if compute_sample_fingerprint(metadata_b) != fingerprint:
            raise AssertionError("fingerprint changed with pipeline commit")
        validate_metadata(metadata_b, expected_commit=COMMIT_B, require_1_2=True)
        output_root = root / "output"
        sample = publish_atomic_sample(
            output_root=output_root,
            sample_id=sample_id,
            input_video=input_video,
            target_video=target_video,
            prompt=prompt,
            metadata=metadata,
        )
        validate_sample(
            sample,
            expected_prompt=prompt,
            expected_metadata=metadata,
            expected_commit=COMMIT_A,
            expected_input_sha256=input_facts.sha256,
            expected_target_sha256=target_facts.sha256,
        )
        try:
            publish_atomic_sample(
                output_root=output_root,
                sample_id=sample_id,
                input_video=input_video,
                target_video=target_video,
                prompt=prompt,
                metadata=metadata,
            )
        except FileExistsError:
            pass
        else:
            raise AssertionError("no-overwrite guard did not fail")
        mismatched_target = root / "mismatched-target.mp4"
        make_video(mismatched_target, "purple", 130)
        mismatch_facts = probe_video(mismatched_target)
        mismatch_metadata = json.loads(json.dumps(metadata))
        mismatch_metadata["media"]["target"] = mismatch_facts.metadata("target")
        mismatch_metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            mismatch_metadata
        )
        mismatch_sample = publish_atomic_sample(
            output_root=root / "mismatch",
            sample_id=sample_id,
            input_video=input_video,
            target_video=mismatched_target,
            prompt=prompt,
            metadata=mismatch_metadata,
        )
        try:
            validate_sample(
                mismatch_sample,
                expected_prompt=prompt,
                expected_metadata=mismatch_metadata,
                expected_commit=COMMIT_A,
            )
        except ValueError as error:
            if "geometry or timeline differs" not in str(error):
                raise
        else:
            raise AssertionError("mismatched source timelines were accepted")
    print(
        json.dumps(
            {
                "status": "PASS",
                "eight_direction_parser_cases": observed,
                "prompt_policy": PROMPT_POLICY,
                "metadata_1_2": True,
                "fingerprint_commit_invariance": True,
                "four_file_contract": True,
                "full_decode": True,
                "media_contract": "matched-native/positive-source-frame-count/h264/yuv420p",
                "accepted_frame_counts": accepted_frame_counts,
                "mismatched_timeline_rejected": True,
                "atomic_no_overwrite": True,
                "source_exclusion_policy": True,
                "source_candidates": inventory.source_candidate_count,
                "eligible_candidates": len(inventory.candidates),
                "excluded_candidate_indices": [
                    item.index for item in inventory.excluded_candidates
                ],
                "stable_candidate_indices": True,
                "explicit_excluded_index_rejected": True,
                "cloud_writes": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

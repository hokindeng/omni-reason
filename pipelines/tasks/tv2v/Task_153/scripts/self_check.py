#!/usr/bin/env python3
"""Run a local contract smoke without reading ReCo media or writing cloud state."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from io import BytesIO
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    DATASET,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.pipeline import ReCoPipeline  # noqa: E402
from src.pipeline.prompt_policy import (  # noqa: E402
    apply_prompt_clarification,
    load_prompt_clarifications,
)
from src.pipeline.sample_io import (  # noqa: E402
    build_metadata,
    probe_video,
    publish_atomic_sample,
    publish_sample_s3,
    validate_sample,
)


COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str, str], bytes] = {}

    def put_object(self, **request):
        if request["IfNoneMatch"] != "*" or request["Tagging"] != "Owner=task-owner":
            raise AssertionError("create-only or Owner-at-creation contract differs")
        version = f"v{len(self.objects) + 1}"
        self.objects[(request["Bucket"], request["Key"], version)] = request["Body"]
        return {"VersionId": version}

    def get_object_tagging(self, **request):
        if (request["Bucket"], request["Key"], request["VersionId"]) not in self.objects:
            raise AssertionError("tag readback did not bind the exact object version")
        return {"TagSet": [{"Key": "Owner", "Value": "task-owner"}]}

    def get_object(self, **request):
        payload = self.objects[(request["Bucket"], request["Key"], request["VersionId"])]
        return {"Body": BytesIO(payload)}


def make_video(path: Path, color: str) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=832x480:r=16:d=5.0625",
            "-frames:v",
            "81",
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
    clarification_policy = load_prompt_clarifications()
    expected_clarifications = {
        43816: (
            "Replace the left-facing profile of the woman's face in the foreground "
            "with a black dog's face."
        ),
        92115: (
            "Replace the golden retriever dog standing on its hind legs with a man "
            "wearing sunglasses and a white T-shirt, holding a black helmet."
        ),
        117796: (
            "Replace the man in a blue shirt seated behind the table with a cyan "
            "holographic humanoid figure."
        ),
        152705: (
            "Replace the deer's head with a white daisy behind its ear in the center "
            "of the frame with a woman's head with the same white daisy behind her ear."
        ),
    }
    if set(clarification_policy.records) != set(expected_clarifications):
        raise AssertionError("Prompt-clarification row identity differs")
    for config_row_index, expected_prompt in expected_clarifications.items():
        record = clarification_policy.records[config_row_index]
        prompt, rule = apply_prompt_clarification(
            config_row_index=config_row_index,
            publisher_prompt=record.expected_publisher_prompt,
            normalized_prompt=record.expected_publisher_prompt,
            policy=clarification_policy,
        )
        if prompt != expected_prompt or rule != record.clarification_kind:
            raise AssertionError("Prompt clarification differs")
    if apply_prompt_clarification(
        config_row_index=0,
        publisher_prompt="Replace the dog.",
        normalized_prompt="Replace the dog.",
        policy=clarification_policy,
    ) != ("Replace the dog.", "none"):
        raise AssertionError("unlisted Prompt changed")

    prompt_cases = {
        "Replace the dog with a cat.": (
            "Replace the dog with a cat.",
            "strip-outer-whitespace",
        ),
        "Replace the dog with a cat.`": (
            "Replace the dog with a cat.",
            "strip-trailing-markup",
        ),
        "**** Replace the dog with a cat.**": (
            "Replace the dog with a cat.",
            "strip-leading-markdown",
        ),
        "QA prose.  Replace the dog with a cat.": (
            "Replace the dog with a cat.",
            "extract-final-replace-instruction",
        ),
        (
            'of the original instruction is also good. "Replace the dog '
            'with a cat." Let us keep reasoning. "Replace'
        ): (
            "Replace the dog with a cat.",
            "extract-quoted-replace-instruction",
        ),
    }
    for raw_prompt, expected in prompt_cases.items():
        if ReCoPipeline._normalize_prompt(raw_prompt) != expected:
            raise AssertionError(f"prompt normalization differs: {raw_prompt!r}")
    if ReCoPipeline._normalize_prompt("Remove the dog.") is not None:
        raise AssertionError("Task-incompatible prompt was not excluded")

    with tempfile.TemporaryDirectory(prefix="task153-self-check-") as directory:
        root = Path(directory)
        input_video = root / "input.mp4"
        target_video = root / "target.mp4"
        make_video(input_video, "blue")
        make_video(target_video, "red")
        input_facts = probe_video(input_video)
        target_facts = probe_video(target_video)
        optional = {
            "source_revision": "fixture",
            "source_inventory_sha256": "1" * 64,
            "config_row_index": 0,
            "raw_instruction_sha256": "3" * 64,
            "instruction_sha256": "2" * 64,
            "prompt_normalization": "strip-outer-whitespace",
            "prompt_clarification": "none",
            "prompt_clarification_policy_sha256": clarification_policy.sha256,
            "input": {
                "archive_key": "fixture-input",
                "archive_version_id": "v1",
                "member_name": "a.mp4",
                "offset_data": 512,
                "size": input_facts.size,
                "sha256": input_facts.sha256,
            },
            "target": {
                "archive_key": "fixture-target",
                "archive_version_id": "v1",
                "member_name": "a.mp4",
                "offset_data": 512,
                "size": target_facts.size,
                "sha256": target_facts.sha256,
            },
        }
        sample_id = f"{TASK_ID}_{TASK_NAME}_000000000"
        prompt = "Replace the red object with a blue object."
        metadata = build_metadata(
            sample_id=sample_id,
            task_id=TASK_ID,
            task_name=TASK_NAME,
            dataset=DATASET,
            split="publisher-unsplit",
            source_id="fixture:0",
            source_uri="s3://fixture/config.json#row=0",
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
        metadata_changed = json.loads(json.dumps(metadata))
        metadata_changed["optional"]["config_row_index"] = 1
        if compute_sample_fingerprint(metadata_changed) == fingerprint:
            raise AssertionError("fingerprint did not change with stable source fact")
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
        s3_records = publish_sample_s3(FakeS3(), sample, "s3://fixture/validation/")
        if len(s3_records) != 4 or any(item["action"] != "created" for item in s3_records):
            raise AssertionError("S3 four-file publication contract differs")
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
    print(
        json.dumps(
            {
                "status": "PASS",
                "metadata_1_2": True,
                "fingerprint_commit_invariance": True,
                "fingerprint_source_sensitivity": True,
                "four_file_contract": True,
                "full_decode": True,
                "media_contract": "832x480/16fps/81frames/h264/yuv420p",
                "atomic_no_overwrite": True,
                "s3_create_only_owner_tag_readback": True,
                "prompt_normalization_fail_closed": True,
                "prompt_clarification_policy_bound": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run lightweight local Task 402 contract checks without source media or cloud writes."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.pipeline.config import DATASET, PIPELINE_NAME, PIPELINE_VERSION, TASK_ID, TASK_NAME  # noqa: E402
from src.pipeline.inventory import canonical_digest, load_inventory  # noqa: E402
from src.pipeline.pipeline import GenerationConfig  # noqa: E402
from src.pipeline.sample_io import (  # noqa: E402
    build_metadata,
    probe_video,
    publish_atomic_sample,
    transcode_input,
    validate_input_transcode,
    validate_inventory_facts,
    validate_pair,
    validate_sample,
    video_facts_record,
)


COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


def make_video(path: Path, color: str, frames: int = 81, codec: str = "libx264") -> None:
    codec_args = ["-c:v", codec]
    if codec == "mpeg4":
        codec_args.extend(["-q:v", "2"])
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=320x180:r=12",
            "-frames:v",
            str(frames),
            *codec_args,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-y",
            str(path),
        ],
        check=True,
    )


def inventory_media(facts) -> dict[str, object]:
    return {
        "codec": facts.codec,
        "pixel_format": facts.pixel_format,
        "width": facts.width,
        "height": facts.height,
        "avg_frame_rate": facts.avg_frame_rate,
        "num_frames": facts.num_frames,
        "stream_duration": facts.stream_duration,
        "format_duration": facts.format_duration,
        "timeline_sha256": facts.timeline_sha256,
        "sha256": facts.sha256,
        "size": facts.size,
        "full_decode": "PASS",
    }


def full_raw_binding(record: dict[str, object]) -> dict[str, object]:
    value = copy.deepcopy(record)
    old = "/gate-b/eligible-v2/"
    new = "/full/eligible-v1/"
    value["key"] = str(value["key"]).replace(old, new)
    value["uri"] = str(value["uri"]).replace(old, new)
    return value


def validate_full_inventory_fixture(root: Path) -> None:
    gate_b = json.loads(
        (PIPELINE_ROOT / "verification/source_inventory.json").read_text(encoding="utf-8")
    )
    full = copy.deepcopy(gate_b)
    full["schema_version"] = "task402-coinve-source-inventory/2"
    full["builder_commit"] = COMMIT_A
    full["raw_slice"] = "full/eligible-v1"
    full["archive_catalog"] = json.loads(
        (PIPELINE_ROOT / "verification/archive_catalog.json").read_text(encoding="utf-8")
    )
    full.pop("archives", None)
    full["scope"] = "full"
    full["selection_policy"] = "self-check full census fixture"
    full["metadata"]["selected_rows_s3"] = full_raw_binding(
        full["metadata"]["selected_rows_s3"]
    )
    full["metadata"]["selected_rows_sha256"] = full["metadata"]["sha256"]
    full["metadata"]["selected_rows_s3"]["size"] = full["metadata"]["bytes"]
    full["metadata"]["selected_rows_s3"]["sha256"] = full["metadata"]["sha256"]
    for sample in full["samples"]:
        sample["input"]["raw_s3"] = full_raw_binding(sample["input"]["raw_s3"])
        sample["target"]["raw_s3"] = full_raw_binding(sample["target"]["raw_s3"])
    indices = sorted(int(item["candidate_index"]) for item in full["samples"])
    receipt_key = (
        "raw/taxonomy/Task_402_compositional_multi_instruction_video_editing_data-pipeline/"
        "coinve-200k/7989adca1088928414242c57dd62ce485f740889/"
        "full/eligible-v1/_receipts/census-status.ndjson"
    )
    receipt_sha = "9" * 64
    full["census"] = {
        "metadata_rows": 200_916,
        "inspected_rows": 200_916,
        "eligible_rows": len(full["samples"]),
        "rejected_rows": 200_916 - len(full["samples"]),
        "rejection_reason_counts": {
            "fixture_rejected": 200_916 - len(full["samples"])
        },
        "accepted_indices_sha256": hashlib.sha256(
            json.dumps(indices, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "status_receipt_sha256": receipt_sha,
        "status_receipt_bytes": 1,
        "status_receipt_s3": {
            "uri": f"s3://__OMNI_TV2V_BUCKET__/{receipt_key}?versionId=fixture",
            "bucket": "__OMNI_TV2V_BUCKET__",
            "key": receipt_key,
            "version_id": "fixture",
            "etag": "fixture",
            "size": 1,
            "sha256": receipt_sha,
            "encryption": "AES256",
            "owner_tag": "task-owner",
        },
    }
    full.pop("inventory_sha256")
    full["inventory_sha256"] = canonical_digest(full)
    inventory_path = root / "source_inventory-full-fixture.json"
    inventory_path.write_text(json.dumps(full) + "\n", encoding="utf-8")
    observed = load_inventory(inventory_path)
    if observed["census"]["eligible_rows"] != 8:
        raise AssertionError("full eligible census fixture differs")
    GenerationConfig(
        repository_root=PIPELINE_ROOT.parents[2],
        inventory_path=inventory_path,
        output_root=root / "stream-output",
        expected_commit=COMMIT_A,
        stage="full",
        s3_prefix=(
            "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
            "Task_402_compositional_multi_instruction_video_editing/"
        ),
        stream_through=True,
    ).validate()


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="task402-self-check-") as directory:
        root = Path(directory)
        raw_input_video = root / "input.raw.mp4"
        input_video = root / "input.browser.mp4"
        input_video_repro = root / "input.browser.repro.mp4"
        target_video = root / "target.mp4"
        too_short = root / "too-short.mp4"
        make_video(raw_input_video, "blue", codec="mpeg4")
        make_video(target_video, "red")
        make_video(too_short, "green", 80)
        raw_input_facts = probe_video(raw_input_video)
        target_facts = probe_video(target_video)
        validate_pair(raw_input_facts, target_facts)
        raw_input_expected = inventory_media(raw_input_facts)
        target_expected = inventory_media(target_facts)
        validate_inventory_facts(raw_input_facts, raw_input_expected, role="raw Input")
        validate_inventory_facts(target_facts, target_expected, role="Target")
        input_facts = transcode_input(raw_input_video, input_video)
        input_repro_facts = transcode_input(raw_input_video, input_video_repro)
        validate_input_transcode(raw_input_facts, input_facts)
        validate_input_transcode(raw_input_facts, input_repro_facts)
        validate_pair(input_facts, target_facts)
        if input_facts.sha256 != input_repro_facts.sha256:
            raise AssertionError("Input browser transcode is not byte-reproducible")
        input_expected = video_facts_record(input_facts)
        try:
            probe_video(too_short)
        except ValueError:
            pass
        else:
            raise AssertionError("native <81-frame sample was accepted")
        instructions = [
            "Replace the blue shirt with a red shirt.",
            "Add a black hat.",
            "Remove the cup from the table.",
        ]
        prompt = "\n".join(instructions)
        optional = {
            "source_revision": "fixture",
            "source_license": "fixture",
            "commercial_use_cleared": False,
            "source_inventory_sha256": "1" * 64,
            "metadata_path": "fixture.jsonl",
            "metadata_sha256": "2" * 64,
            "metadata_line_number": 1,
            "metadata_line_sha256": "3" * 64,
            "instructions": instructions,
            "instruction_operations": ["Replace", "Add", "Remove"],
            "instruction_objects": ["subject", "subject", "object"],
            "instruction_count": 3,
            "instruction_order": "publisher-list-order",
            "prompt_policy": "publisher-verbatim-lines-in-order",
            "prompt_sha256": __import__("hashlib").sha256(prompt.encode()).hexdigest(),
            "target_provenance": "publisher-released-edited-target-from-same-metadata-row",
            "reference_required": False,
            "pair_contract": {"editing_model_run": False},
            "input": {
                "logical_path": "source.mp4",
                "transform": {
                    "source": raw_input_expected,
                    "output": input_expected,
                },
            },
            "target": {"logical_path": "target.mp4"},
        }
        sample_id = f"{TASK_ID}_{TASK_NAME}_000000000"
        metadata = build_metadata(
            sample_id=sample_id,
            task_id=TASK_ID,
            task_name=TASK_NAME,
            dataset=DATASET,
            source_id="fixture-line-1",
            source_uri="s3://fixture/metadata.jsonl?versionId=v1#line=1",
            pipeline_name=PIPELINE_NAME,
            pipeline_version=PIPELINE_VERSION,
            pipeline_commit=COMMIT_A,
            optional=optional,
            input_facts=input_facts,
            target_facts=target_facts,
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        changed_commit = json.loads(json.dumps(metadata))
        changed_commit["pipeline"]["commit"] = COMMIT_B
        if compute_sample_fingerprint(changed_commit) != fingerprint:
            raise AssertionError("fingerprint changed with producing commit")
        validate_metadata(changed_commit, expected_commit=COMMIT_B, require_1_2=True)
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
            expected_input=input_expected,
            expected_target=target_expected,
        )
        if (sample / "prompt.txt").read_text(encoding="utf-8") != prompt + "\n":
            raise AssertionError("ordered multi-instruction Prompt bytes differ")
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
        validate_full_inventory_fixture(root)
    print(
        json.dumps(
            {
                "status": "PASS",
                "metadata_1_2": True,
                "fingerprint_commit_invariance": True,
                "ordered_multi_instruction_prompt": True,
                "native_minimum_81_frames": True,
                "equal_frame_count_and_timeline": True,
                "input_h264_yuv420p": True,
                "input_transcode_byte_reproducible": True,
                "target_publisher_bytes_preserved": True,
                "no_interpolation_or_padding": True,
                "full_decode": True,
                "atomic_no_overwrite": True,
                "no_reference": True,
                "editing_model_run": False,
                "full_census_separates_eligible_and_rejected": True,
                "official_115_archive_catalog_bound": True,
                "full_stream_through_config": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

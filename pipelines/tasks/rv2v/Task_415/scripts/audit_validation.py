#!/usr/bin/env python3
"""Independently audit canonical Task_415 Validation and provenance invariants."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(TASK_ROOT), str(REPOSITORY_ROOT)]

from core.base import validate_sample_directory  # noqa: E402
from src.pipeline.contract import (  # noqa: E402
    DEPTH_COLORMAP,
    DEPTH_COLOR_LEGEND,
    DEPTH_UNIT,
    DEPTH_VALID_MAX_MM,
    DEPTH_VALID_MIN_MM,
    EVENT_WINDOW_US,
    FRAME_COUNT,
    PIPELINE_VERSION,
    PROMPT,
    TASK_ID,
    TASK_NAME,
    media_role_bindings,
    prompt_bytes,
)
from src.pipeline.identity import (  # noqa: E402
    canonical_digest,
    sha256_file,
    write_json_create_only,
)
from src.pipeline.media import ffprobe_frame_timestamps_us, ffprobe_video  # noqa: E402
from src.pipeline.official_contract import archive_activity_for_toolkit  # noqa: E402


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = _load(args.selection)
    selected = {row["sample_number"]: row for row in selection["samples"]}
    samples = sorted(
        path for path in args.validation_root.iterdir() if path.is_dir() and not path.name.startswith(".")
    )
    if len(samples) != len(selected):
        raise ValueError("Validation sample count differs from selection")
    results = []
    total_bytes = 0
    for ordinal, sample in enumerate(samples, start=1):
        expected_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        if sample.name != expected_id:
            raise ValueError(f"canonical sample order differs: {sample.name} != {expected_id}")
        validate_sample_directory(sample, expected_commit=args.expected_commit)
        metadata = _load(sample / "metadata.json")
        if metadata["pipeline"]["version"] != PIPELINE_VERSION:
            raise ValueError(f"Pipeline version differs: {sample.name}")
        selection_row = selected[ordinal]
        if metadata["source"]["sample_id"] != (
            f"{selection_row['sequence_key']}/depth-{selection_row['depth_start_index']:09d}"
        ):
            raise ValueError(f"selection/Metadata source identity differs: {sample.name}")
        source_identity = metadata["optional"]["source_identity"]
        expected_archive_activity = archive_activity_for_toolkit(
            selection_row["session"], selection_row["activity"]
        )
        expected_member_prefix = (
            f"{selection_row['session']}/{expected_archive_activity}/dataset/"
        )
        if (
            source_identity.get("sequence") != selection_row["sequence_key"]
            or source_identity.get("toolkit_activity") != selection_row["activity"]
            or source_identity.get("archive_member_activity") != expected_archive_activity
            or source_identity.get("archive_member_root")
            != f"{selection_row['session']}/{expected_archive_activity}"
            or any(
                not str(member.get("path", "")).startswith(expected_member_prefix)
                for member in source_identity.get("members", [])
            )
        ):
            raise ValueError(f"toolkit/Raw activity binding differs: {sample.name}")
        if (sample / "prompt.txt").read_bytes() != prompt_bytes() or PROMPT not in (
            sample / "prompt.txt"
        ).read_text(encoding="utf-8"):
            raise ValueError(f"Prompt differs: {sample.name}")
        rows = metadata["optional"]["clock_and_alignment"]["rows"]
        membership = metadata["optional"]["clock_and_alignment"]["event_membership"]
        depth = metadata["optional"]["measured_depth"]
        contract = metadata["optional"]["render_contract"]
        if (
            contract.get("media_roles") != media_role_bindings()
            or metadata["optional"].get("media_roles") != media_role_bindings()
        ):
            raise ValueError(f"RGB Input / event Reference roles differ: {sample.name}")
        if len(rows) != FRAME_COUNT or len(membership) != FRAME_COUNT or len(depth["facts"]) != FRAME_COUNT:
            raise ValueError(f"81-frame provenance bijection differs: {sample.name}")
        if [row["frame_number"] for row in rows] != list(range(FRAME_COUNT)):
            raise ValueError(f"frame ordinal bijection differs: {sample.name}")
        depth_indices = [row["depth_index"] for row in rows]
        if depth_indices != list(range(depth_indices[0], depth_indices[0] + FRAME_COUNT)):
            raise ValueError(f"depth source indices are not consecutive: {sample.name}")
        if len({row["rgb_index"] for row in rows}) != FRAME_COUNT:
            raise ValueError(f"DRGB source indices repeat: {sample.name}")
        for row, event in zip(rows, membership):
            if (
                row["event_end_us_exclusive"] != row["depth_timestamp_us"]
                or row["event_end_us_exclusive"] - row["event_start_us"] != EVENT_WINDOW_US
                or event["no_future_event"] is not True
                or event["end_us_exclusive"] != row["depth_timestamp_us"]
                or (
                    event["last_event_timestamp_us"] is not None
                    and event["last_event_timestamp_us"] >= row["depth_timestamp_us"]
                )
            ):
                raise ValueError(f"future-event or timestamp leakage: {sample.name}")
        if (
            depth["all_decoded_dtype_uint16"] is not True
            or len(depth["raw_frame_sha256_bijection"]) != FRAME_COUNT
            or any(
                fact["invalid_rgb_hex"] != "#000000"
                or fact["color_legend"]
                    != [
                        {"depth_mm": depth_mm, "lut_index": lut_index, "rgb_hex": rgb_hex}
                        for depth_mm, lut_index, rgb_hex in DEPTH_COLOR_LEGEND
                    ]
                for fact in depth["facts"]
            )
        ):
            raise ValueError(f"measured uint16 depth identity differs: {sample.name}")
        if (
            contract["pipeline_version"] != PIPELINE_VERSION
            or
            contract["depth"]["unit"] != DEPTH_UNIT
            or contract["depth"]["valid_range_mm"] != [DEPTH_VALID_MIN_MM, DEPTH_VALID_MAX_MM]
            or contract["depth"]["colormap"] != DEPTH_COLORMAP
            or contract["depth"]["color_legend"]
            != [
                {"depth_mm": depth_mm, "lut_index": lut_index, "rgb_hex": rgb_hex}
                for depth_mm, lut_index, rgb_hex in DEPTH_COLOR_LEGEND
            ]
            or contract["depth"]["invalid_rgb_hex"] != "#000000"
            or contract["depth"]["adaptive_normalization"] is not False
        ):
            raise ValueError(f"fixed physical depth contract differs: {sample.name}")
        timestamp_us = [int(row["depth_timestamp_us"]) for row in rows]
        expected_relative = [value - timestamp_us[0] for value in timestamp_us]
        probes = {}
        for role, relative in (
            ("input", "input_video.mp4"),
            ("target", "target_video.mp4"),
            ("reference", "reference/reference_video.mp4"),
        ):
            path = sample / relative
            probe = ffprobe_video(path)
            if (
                int(probe["width"]) != 640
                or int(probe["height"]) != 360
                or int(probe["nb_read_frames"]) != FRAME_COUNT
                or probe["pix_fmt"] != "yuv420p"
                or ffprobe_frame_timestamps_us(path) != expected_relative
            ):
                raise ValueError(f"canonical media topology/timestamps differ: {sample.name}/{role}")
            probes[role] = probe
            total_bytes += path.stat().st_size
        total_bytes += (sample / "prompt.txt").stat().st_size + (sample / "metadata.json").stat().st_size
        results.append(
            {
                "sample_id": sample.name,
                "sequence_key": selection_row["sequence_key"],
                "strata": selection_row["strata"],
                "max_abs_rgb_join_offset_us": metadata["optional"]["clock_and_alignment"][
                    "max_abs_rgb_join_offset_us"
                ],
                "invalid_depth_ratio_mean": sum(
                    float(row["invalid_ratio"]) for row in depth["facts"]
                )
                / FRAME_COUNT,
                "metadata_sha256": sha256_file(sample / "metadata.json"),
                "media": probes,
                "status": "PASS",
            }
        )
    report = {
        "schema_version": "task415-validation-audit/1",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "pipeline_commit": args.expected_commit,
        "selection_sha256": selection["selection_sha256"],
        "sample_count": len(results),
        "core_object_count": len(results) * 4,
        "reference_object_count": len(results),
        "payload_object_count": len(results) * 5,
        "payload_bytes": total_bytes,
        "checks": {
            "canonical_metadata_1_0": "PASS",
            "rgb_input_event_reference_binding": "PASS",
            "source_timestamp_frame_bijection": "PASS",
            "no_future_event_leakage": "PASS",
            "publisher_uint16_depth": "PASS",
            "fixed_physical_depth_scale": "PASS",
            "prompt_depth_color_legend": "PASS",
            "reference_fingerprint": "PASS",
            "toolkit_raw_activity_binding": "PASS",
            "media_frame_timestamps": "PASS",
        },
        "samples": results,
        "status": "PASS",
    }
    report["audit_digest"] = canonical_digest(report)
    write_json_create_only(args.output, report)
    print(report["audit_digest"])


if __name__ == "__main__":
    main()

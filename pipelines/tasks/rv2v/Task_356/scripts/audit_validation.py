#!/usr/bin/env python3
"""Create-only, complete local readback evidence for Task 356 RV2V Validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import PIL
import imageio
import imageio_ffmpeg
import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_RELATIVE_ROOT = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(TASK_ROOT))

from core.git import resolve_clean_commit  # noqa: E402
from src.pipeline.annotations import load_candidates  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    OUTPUT_FPS,
    PERSON_COLOR,
    PIPELINE_VERSION,
    PROMPT,
    RAW_MANIFEST_SHA256,
    RAW_MANIFEST_URI,
    RAW_MANIFEST_VERSION_ID,
    RAW_PAYLOAD_BYTES,
    RAW_PAYLOAD_OBJECT_COUNT,
    REFERENCE_PATH,
    REFERENCE_SCHEMA,
    RELATION_PANEL_HEIGHT,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.media import probe_video  # noqa: E402
from src.pipeline.pipeline import validate_packet  # noqa: E402
from src.pipeline.raw import sha256_file  # noqa: E402
from tools.rv2v_stage import git_tree_digest  # noqa: E402


SCHEMA = "task356-rv2v-validation-audit/1"
CORE_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
PAYLOAD_FILES = (*CORE_FILES, REFERENCE_PATH)
EXPECTED_ROOT_ENTRIES = {*CORE_FILES, "reference"}
GATE_B_SAMPLE_COUNT = 8


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def audit_sha256(value: dict[str, Any]) -> str:
    unsigned = dict(value)
    unsigned.pop("audit_sha256", None)
    return hashlib.sha256(_canonical_bytes(unsigned)).hexdigest()


def validation_run_id(value: dict[str, Any]) -> str:
    identity = {
        "schema_version": value["schema_version"],
        "task": value["task"],
        "producing_commit": value["producing_commit"],
        "task_tree_sha256": value["task_tree_sha256"],
        "source_census": value["source_census"],
        "selection": value["selection"],
        "environment": value["environment"],
        "data": value["data"],
        "sample_payloads": [
            {"sample_id": sample["sample_id"], "files": sample["files"]}
            for sample in value["samples"]
        ],
    }
    return hashlib.sha256(_canonical_bytes(identity)).hexdigest()


def seal_audit(value: dict[str, Any]) -> dict[str, Any]:
    report = json.loads(json.dumps(value))
    report["validation_run_id"] = validation_run_id(report)
    report["audit_sha256"] = audit_sha256(report)
    validate_audit(report)
    return report


def validate_audit(value: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "task",
        "producing_commit",
        "task_tree_sha256",
        "source_census",
        "selection",
        "environment",
        "data",
        "coverage",
        "samples",
        "automated_checks",
        "validation_run_id",
        "audit_sha256",
    }
    if set(value) != required or value.get("schema_version") != SCHEMA:
        raise ValueError("Validation audit fields or schema differ")
    if value.get("task") != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": "rv2v",
        "work_type": "pipeline",
    }:
        raise ValueError("Validation audit Task identity differs")
    commit = value.get("producing_commit")
    if not isinstance(commit, str) or len(commit) != 40:
        raise ValueError("Validation audit producing commit is invalid")
    tree = value.get("task_tree_sha256")
    if not isinstance(tree, str) or len(tree) != 64:
        raise ValueError("Validation audit task tree digest is invalid")
    samples = value.get("samples")
    if not isinstance(samples, list) or len(samples) != GATE_B_SAMPLE_COUNT:
        raise ValueError("Validation audit must contain eight samples")
    sample_ids = [sample.get("sample_id") for sample in samples]
    if sample_ids != value["selection"].get("sample_ids"):
        raise ValueError("Validation audit sample order differs from selection")
    if len(set(sample_ids)) != GATE_B_SAMPLE_COUNT:
        raise ValueError("Validation audit sample identities are not unique")
    data = value.get("data")
    expected_counts = {
        "sample_count": GATE_B_SAMPLE_COUNT,
        "core_object_count": GATE_B_SAMPLE_COUNT * 4,
        "reference_object_count": GATE_B_SAMPLE_COUNT,
        "payload_object_count": GATE_B_SAMPLE_COUNT * 5,
    }
    if not isinstance(data, dict) or any(
        data.get(key) != expected for key, expected in expected_counts.items()
    ):
        raise ValueError("Validation audit object counts differ")
    if not isinstance(data.get("payload_bytes"), int) or data["payload_bytes"] <= 0:
        raise ValueError("Validation audit payload byte count is invalid")
    if value.get("validation_run_id") != validation_run_id(value):
        raise ValueError("Validation run identity differs")
    if value.get("audit_sha256") != audit_sha256(value):
        raise ValueError("Validation audit digest differs")


def write_create_only(path: Path, payload: bytes) -> str:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different evidence: {path}")
        return "verified-existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise FileExistsError(f"refusing to overwrite different evidence: {path}")
            return "verified-existing"
        return "written"
    finally:
        temporary.unlink(missing_ok=True)


def _file_identity(path: Path) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _check(identifier: str, summary: str, evidence: dict[str, Any]) -> dict[str, Any]:
    return {"id": identifier, "status": "PASS", "summary": summary, "evidence": evidence}


def _ffmpeg_version() -> str:
    first_line = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()[0]
    return first_line.strip()


def _requirements_sha256() -> str:
    return sha256_file(TASK_ROOT / "requirements.txt")


def _validate_reference_structure(reference: dict[str, Any], sample_id: str) -> None:
    """Prove the model input has only grounding fields, never relation answers."""
    expected_root = {
        "schema_version",
        "coordinate_system",
        "frame_order",
        "person_display",
        "tracking",
        "display_tracks",
        "target_information_excluded",
    }
    if set(reference) != expected_root:
        raise ValueError(f"Reference root fields differ: {sample_id}")
    if set(reference["coordinate_system"]) != {
        "space",
        "origin",
        "bbox_format",
        "width",
        "height",
    }:
        raise ValueError(f"Reference coordinate fields differ: {sample_id}")
    if any(
        not isinstance(frame, dict)
        or set(frame) != {"frame_ordinal", "source_frame_number"}
        for frame in reference["frame_order"]
    ):
        raise ValueError(f"Reference frame-order fields differ: {sample_id}")
    person_display = reference["person_display"]
    if not isinstance(person_display, dict) or set(person_display) != {
        "display_id",
        "class_name",
        "display_color_rgb",
        "observations",
    }:
        raise ValueError(f"Reference person-display fields differ: {sample_id}")
    if (
        person_display["display_id"] != "person"
        or person_display["class_name"] != "person"
        or person_display["display_color_rgb"] != list(PERSON_COLOR)
    ):
        raise ValueError(f"Reference person-display identity differs: {sample_id}")
    if any(
        not isinstance(observation, dict)
        or set(observation)
        != {"frame_ordinal", "source_frame_number", "bbox_xywh"}
        for observation in person_display["observations"]
    ):
        raise ValueError(f"Reference person observation fields differ: {sample_id}")
    if set(reference["tracking"]) != {
        "identity_kind",
        "method",
        "maximum_annotated_frame_gap",
        "maximum_normalized_center_distance",
        "track_count",
        "assignment_sha256",
    }:
        raise ValueError(f"Reference tracking fields differ: {sample_id}")
    for track in reference["display_tracks"]:
        if not isinstance(track, dict) or set(track) != {
            "display_id",
            "class_name",
            "display_color_rgb",
            "observations",
        }:
            raise ValueError(f"Reference display-track fields differ: {sample_id}")
        if any(
            not isinstance(observation, dict)
            or set(observation)
            != {"frame_ordinal", "source_frame_number", "bbox_xywh"}
            for observation in track["observations"]
        ):
            raise ValueError(f"Reference observation fields differ: {sample_id}")
    if reference["target_information_excluded"] != [
        "attention_relations",
        "spatial_relations",
        "contact_relations",
    ]:
        raise ValueError(f"Reference exclusion declaration differs: {sample_id}")


def build_audit(
    selection_path: Path,
    raw_root: Path,
    output_root: Path,
    reconstruction_root: Path,
    producing_commit: str,
) -> dict[str, Any]:
    selection_payload = selection_path.read_bytes()
    selection = json.loads(selection_payload.decode("utf-8"))
    if selection.get("schema_version") != "rv2v-task356-gate-b-selection/1":
        raise ValueError("Gate B selection schema differs")
    selection_samples = selection.get("samples")
    if not isinstance(selection_samples, list) or len(selection_samples) != GATE_B_SAMPLE_COUNT:
        raise ValueError("Gate B selection must contain eight samples")
    expected_ids = [sample["sample_id"] for sample in selection_samples]
    expected_videos = [sample["source_video"] for sample in selection_samples]

    _, candidates = load_candidates(raw_root)
    by_id = {candidate.sample_id: candidate for candidate in candidates}
    if any(sample_id not in by_id for sample_id in expected_ids):
        raise ValueError("Gate B selection contains an unknown candidate")

    for root, label in ((output_root, "Validation"), (reconstruction_root, "reconstruction")):
        observed = sorted(root.iterdir(), key=lambda path: path.name)
        if any(not path.is_dir() for path in observed):
            raise ValueError(f"{label} root contains a non-directory entry")
        if len(observed) != len(expected_ids) or {path.name for path in observed} != set(
            expected_ids
        ):
            raise ValueError(f"{label} sample inventory differs from selection")

    samples: list[dict[str, Any]] = []
    payload_bytes = 0
    for selection_sample in selection_samples:
        sample_id = selection_sample["sample_id"]
        candidate = by_id[sample_id]
        directory = output_root / sample_id
        reconstruction = reconstruction_root / sample_id
        for sample_root, label in ((directory, "Validation"), (reconstruction, "reconstruction")):
            if {path.name for path in sample_root.iterdir()} != EXPECTED_ROOT_ENTRIES:
                raise ValueError(f"{label} root inventory differs: {sample_id}")
            validate_packet(
                sample_root,
                candidate=candidate,
                expected_commit=producing_commit,
            )
        if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"Prompt differs: {sample_id}")

        files = {relative: _file_identity(directory / relative) for relative in PAYLOAD_FILES}
        reconstruction_files = {
            relative: _file_identity(reconstruction / relative) for relative in PAYLOAD_FILES
        }
        if files != reconstruction_files:
            raise ValueError(f"independent deterministic reconstruction differs: {sample_id}")
        sample_bytes = sum(record["bytes"] for record in files.values())
        payload_bytes += sample_bytes
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        reference = json.loads((directory / REFERENCE_PATH).read_text(encoding="utf-8"))
        if reference.get("schema_version") != REFERENCE_SCHEMA:
            raise ValueError(f"Reference schema differs: {sample_id}")
        _validate_reference_structure(reference, sample_id)

        input_media = probe_video(directory / "input_video.mp4")
        target_media = probe_video(directory / "target_video.mp4")
        if (
            input_media["fps"] != OUTPUT_FPS
            or target_media["fps"] != OUTPUT_FPS
            or input_media["num_frames"] != target_media["num_frames"]
            or input_media["width"] != target_media["width"]
            or target_media["height"] != input_media["height"] + RELATION_PANEL_HEIGHT
        ):
            raise ValueError(f"Input/Target media contract differs: {sample_id}")

        samples.append(
            {
                "selection_rank": selection_sample["selection_rank"],
                "sample_id": sample_id,
                "source_video": selection_sample["source_video"],
                "split": selection_sample["split"],
                "strata": [selection_sample["stratum"]],
                "prompt": PROMPT,
                "metadata": metadata,
                "files": files,
                "media": {"input": input_media, "target": target_media},
                "reference": {
                    "path": REFERENCE_PATH,
                    "sha256": files[REFERENCE_PATH]["sha256"],
                    "bytes": files[REFERENCE_PATH]["bytes"],
                    "display_track_count": len(reference["display_tracks"]),
                    "contains_target_relations": False,
                },
                "automated_checks": [
                    _check(
                        "five-part-rv2v-contract",
                        "Four core objects and one JSON Reference are exact.",
                        {"core_objects": 4, "reference_objects": 1, "payload_objects": 5},
                    ),
                    _check(
                        "reference-grounded-oxx",
                        "Every person/Oxx box and Oxx display color is Reference-grounded without relation answers.",
                        {
                            "display_track_count": len(reference["display_tracks"]),
                            "person_observation_count": len(
                                reference["person_display"]["observations"]
                            ),
                            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                        },
                    ),
                    _check(
                        "deterministic-independent-reconstruction",
                        "A separate generation directory is byte-identical for all five payload objects.",
                        {"files": files},
                    ),
                    _check(
                        "non-overlapping-relation-panel",
                        "Target preserves Input geometry/timing, draws Reference-grounded boxes in the video region, and keeps relations in the separate top panel.",
                        {
                            "input": input_media,
                            "target": target_media,
                            "panel_height": RELATION_PANEL_HEIGHT,
                            "target_draws_bounding_boxes": True,
                        },
                    ),
                ],
            }
        )

    task_tree = git_tree_digest(REPOSITORY_ROOT, producing_commit, TASK_RELATIVE_ROOT)
    report = {
        "schema_version": SCHEMA,
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "rv2v",
            "work_type": "pipeline",
        },
        "producing_commit": producing_commit,
        "task_tree_sha256": task_tree,
        "source_census": {
            "inventory_uri": f"{RAW_MANIFEST_URI}?versionId={RAW_MANIFEST_VERSION_ID}",
            "inventory_sha256": RAW_MANIFEST_SHA256,
            "object_count": RAW_PAYLOAD_OBJECT_COUNT,
            "total_bytes": RAW_PAYLOAD_BYTES,
            "candidate_count": selection["candidate_inventory"]["candidate_count"],
            "renderable_candidate_count": selection["renderable_candidate_count"],
            "annotated_frame_count": selection["candidate_inventory"]["annotated_frame_count"],
            "census_sha256": selection["candidate_inventory"]["inventory_sha256"],
        },
        "selection": {
            "schema_version": selection["schema_version"],
            "file_bytes": len(selection_payload),
            "file_sha256": hashlib.sha256(selection_payload).hexdigest(),
            "sample_ids": expected_ids,
            "source_videos": expected_videos,
        },
        "environment": {
            "python": sys.version.split()[0],
            "ffmpeg": _ffmpeg_version(),
            "tools": {
                "imageio": imageio.__version__,
                "imageio-ffmpeg": imageio_ffmpeg.__version__,
                "numpy": np.__version__,
                "Pillow": PIL.__version__,
                "task356-pipeline": PIPELINE_VERSION,
            },
            "dependency_lock_sha256": _requirements_sha256(),
        },
        "data": {
            "sample_count": len(samples),
            "core_object_count": len(samples) * 4,
            "reference_object_count": len(samples),
            "payload_object_count": len(samples) * 5,
            "payload_bytes": payload_bytes,
        },
        "coverage": {
            "policy": "one unique sample per frozen complete-scan risk stratum",
            "strata": [sample["stratum"] for sample in selection_samples],
            "sample_membership": {
                sample["sample_id"]: [sample["stratum"]] for sample in selection_samples
            },
            "both_splits_present": {sample["split"] for sample in selection_samples}
            == {"train", "test"},
        },
        "samples": samples,
        "automated_checks": [
            _check(
                "complete-frozen-selection",
                "Every frozen Gate B candidate is present exactly once in canonical order.",
                {"sample_ids": expected_ids, "source_videos": expected_videos},
            ),
            _check(
                "complete-machine-readback",
                "All 40 payload files were read, hashed, and semantically validated from EBS.",
                {"payload_object_count": 40, "payload_bytes": payload_bytes},
            ),
            _check(
                "independent-byte-identical-regeneration",
                "All eight five-part samples match a separate clean generation directory.",
                {"sample_count": len(samples), "payload_object_count": 40},
            ),
        ],
    }
    return seal_audit(report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reconstruction-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    report = build_audit(
        args.selection,
        args.raw_root,
        args.output_root,
        args.reconstruction_root,
        commit,
    )
    payload = (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    status = write_create_only(args.output, payload)
    print(
        json.dumps(
            {
                "schema_version": report["schema_version"],
                "producing_commit": commit,
                "task_tree_sha256": report["task_tree_sha256"],
                "validation_run_id": report["validation_run_id"],
                "sample_count": report["data"]["sample_count"],
                "payload_object_count": report["data"]["payload_object_count"],
                "payload_bytes": report["data"]["payload_bytes"],
                "audit_sha256": report["audit_sha256"],
                "output": str(args.output),
                "write_status": status,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

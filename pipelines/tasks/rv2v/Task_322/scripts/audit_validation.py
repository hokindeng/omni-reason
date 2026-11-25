#!/usr/bin/env python3
"""Create-only, complete local readback evidence for Task 322 Validation."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import PIL
from PIL import Image


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
TASK_RELATIVE_ROOT = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(TASK_ROOT))

from core.git import resolve_clean_commit  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    DAVIS,
    FPS,
    GATE_B_SAMPLE_COUNT,
    PROMPT_TEXT,
    REFERENCE_PATH,
    RGB_STACKING,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.media import probe_mp4, write_mp4  # noqa: E402
from src.pipeline.pipeline import validate_sample  # noqa: E402
from src.pipeline.render import render_target_frames  # noqa: E402
from src.pipeline.selection import (  # noqa: E402
    selection_ordinals,
    validate_selection_manifest,
)
from src.pipeline.source import sha256_file  # noqa: E402
from src.pipeline.tapvid import (  # noqa: E402
    iter_archive_examples,
    iter_candidates,
    visible_pixel_centers,
)
from tools.rv2v_stage import git_tree_digest  # noqa: E402


SCHEMA = "task322-rv2v-validation-audit/1"
CORE_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
EXPECTED_ROOT_ENTRIES = {*CORE_FILES, "reference"}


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
            {
                "sample_id": sample["sample_id"],
                "files": sample["files"],
            }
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


def _media_identity(path: Path) -> dict[str, Any]:
    return {**_file_identity(path), **probe_mp4(path)}


def _check(identifier: str, summary: str, evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": identifier,
        "status": "PASS",
        "summary": summary,
        "evidence": evidence,
    }


def _ffmpeg_version() -> str:
    import imageio_ffmpeg

    executable = imageio_ffmpeg.get_ffmpeg_exe()
    first_line = subprocess.run(
        [executable, "-version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()[0]
    return first_line.strip()


def _selected_candidates(
    davis_archive: Path,
    rgb_stacking_archive: Path,
    ordinals: list[int],
) -> list[Any]:
    requested = set(ordinals)
    selected = []
    examples = itertools.chain(
        iter_archive_examples(davis_archive, DAVIS, verify_identity=True),
        iter_archive_examples(rgb_stacking_archive, RGB_STACKING, verify_identity=True),
    )
    for candidate in iter_candidates(examples):
        if candidate.ordinal in requested:
            selected.append(candidate)
        if candidate.ordinal >= ordinals[-1]:
            break
    if [candidate.ordinal for candidate in selected] != ordinals:
        raise ValueError("selected archive candidates differ from the frozen ordinals")
    return selected


def _reencoded_hashes(candidate: Any) -> dict[str, str]:
    with tempfile.TemporaryDirectory(prefix="task322-reencode-") as temporary_name:
        root = Path(temporary_name)
        input_path = root / "input.mp4"
        target_path = root / "target.mp4"
        write_mp4(candidate.frames, input_path, FPS)
        centers = visible_pixel_centers(candidate)
        write_mp4(render_target_frames(candidate.frames, centers), target_path, FPS)
        return {
            "input_video_sha256": sha256_file(input_path),
            "target_video_sha256": sha256_file(target_path),
        }


def build_audit(
    selection_path: Path,
    davis_archive: Path,
    rgb_stacking_archive: Path,
    output_root: Path,
    producing_commit: str,
) -> dict[str, Any]:
    import imageio_ffmpeg

    selection_payload = selection_path.read_bytes()
    selection = json.loads(selection_payload.decode("utf-8"))
    validate_selection_manifest(selection)
    ordinals = selection_ordinals(selection)
    candidates = _selected_candidates(
        davis_archive,
        rgb_stacking_archive,
        ordinals,
    )

    expected_ids = list(selection["sample_ids"])
    observed = sorted(output_root.iterdir(), key=lambda path: path.name)
    if any(not path.is_dir() for path in observed):
        raise ValueError("Validation output root contains a non-directory entry")
    if [path.name for path in observed] != expected_ids:
        raise ValueError("Validation output sample inventory differs from selection")

    samples = []
    payload_bytes = 0
    for selection_sample, candidate in zip(selection["samples"], candidates):
        sample_id = selection_sample["sample_id"]
        directory = output_root / sample_id
        if {path.name for path in directory.iterdir()} != EXPECTED_ROOT_ENTRIES:
            raise ValueError(f"sample root inventory differs: {sample_id}")
        metadata = validate_sample(
            directory,
            expected_commit=producing_commit,
            expected_candidate=candidate,
            probe_media=True,
        )
        if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT_TEXT + "\n":
            raise ValueError(f"Prompt differs: {sample_id}")
        with Image.open(directory / REFERENCE_PATH) as reference:
            reference.load()
            reference_properties = {
                "format": reference.format,
                "mode": reference.mode,
                "width": reference.width,
                "height": reference.height,
            }
        if reference_properties != {
            "format": "PNG",
            "mode": "RGB",
            "width": metadata["media"]["input"]["width"],
            "height": metadata["media"]["input"]["height"],
        }:
            raise ValueError(f"Reference media properties differ: {sample_id}")

        files = {name: _file_identity(directory / name) for name in CORE_FILES}
        reference_identity = _file_identity(directory / REFERENCE_PATH)
        files[REFERENCE_PATH] = reference_identity
        expected_hashes = _reencoded_hashes(candidate)
        observed_hashes = {
            "input_video_sha256": files["input_video.mp4"]["sha256"],
            "target_video_sha256": files["target_video.mp4"]["sha256"],
        }
        if observed_hashes != expected_hashes:
            raise ValueError(f"deterministic media reconstruction differs: {sample_id}")
        sample_bytes = sum(record["bytes"] for record in files.values())
        payload_bytes += sample_bytes
        samples.append(
            {
                "ordinal": selection_sample["ordinal"],
                "sample_id": sample_id,
                "dataset": selection_sample["dataset"],
                "source_video_id": selection_sample["source_video_id"],
                "source_track_index": selection_sample["source_track_index"],
                "strata": selection_sample["strata"],
                "selection_reason": selection_sample["selection_reason"],
                "prompt": PROMPT_TEXT,
                "metadata": metadata,
                "files": files,
                "media": {
                    "input": _media_identity(directory / "input_video.mp4"),
                    "target": _media_identity(directory / "target_video.mp4"),
                },
                "reference": {
                    "path": REFERENCE_PATH,
                    **reference_identity,
                    "properties": reference_properties,
                },
                "automated_checks": [
                    _check(
                        "five-part-contract",
                        "Four core objects and one query-frame PNG are exact.",
                        {"core_objects": 4, "reference_objects": 1, "payload_objects": 5},
                    ),
                    _check(
                        "reference-conditioned-identity",
                        "The source-derived marked query frame and Metadata fingerprint agree.",
                        {"sample_fingerprint": metadata["identity"]["sample_fingerprint"]},
                    ),
                    _check(
                        "deterministic-media-reconstruction",
                        "Fresh source-derived Input and current-visible-point Target encodes are byte-identical.",
                        expected_hashes,
                    ),
                    _check(
                        "visibility-and-history-contract",
                        "Metadata binds point-only visible rendering with no occlusion bridge or history.",
                        {
                            "visible_frames": selection_sample["visible_frames"],
                            "occluded_frames": selection_sample["occluded_frames"],
                            "visible_intervals": selection_sample["visible_intervals"],
                            "history": metadata["optional"]["render_contract"]["history"],
                            "connect_across_occlusion": metadata["optional"]["render_contract"]["connect_across_occlusion"],
                        },
                    ),
                ],
            }
        )

    task_tree = git_tree_digest(
        REPOSITORY_ROOT,
        producing_commit,
        TASK_RELATIVE_ROOT,
    )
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
        "source_census": selection["source_census"],
        "selection": {
            "schema_version": selection["schema_version"],
            "file_bytes": len(selection_payload),
            "file_sha256": hashlib.sha256(selection_payload).hexdigest(),
            "selection_sha256": selection["selection_sha256"],
            "ordinals": ordinals,
            "sample_ids": expected_ids,
        },
        "environment": {
            "python": sys.version.split()[0],
            "ffmpeg": _ffmpeg_version(),
            "tools": {
                "imageio-ffmpeg": imageio_ffmpeg.__version__,
                "numpy": np.__version__,
                "Pillow": PIL.__version__,
                "task322-pipeline": "0.1.0",
            },
        },
        "data": {
            "sample_count": len(samples),
            "core_object_count": len(samples) * 4,
            "reference_object_count": len(samples),
            "payload_object_count": len(samples) * 5,
            "payload_bytes": payload_bytes,
        },
        "coverage": selection["coverage"],
        "samples": samples,
        "automated_checks": [
            _check(
                "complete-frozen-selection",
                "Every frozen candidate is present exactly once in canonical order.",
                {"ordinals": ordinals, "sample_ids": expected_ids},
            ),
            _check(
                "balanced-distinct-sources",
                "The output contains four samples per dataset across eight distinct videos.",
                {
                    "dataset_sample_counts": selection["dataset_sample_counts"],
                    "distinct_source_videos": len(
                        {(sample["dataset"], sample["source_video_id"]) for sample in samples}
                    ),
                },
            ),
            _check(
                "complete-machine-readback",
                "All 40 payload files were read, hashed, and semantically validated from EBS.",
                {"payload_object_count": len(samples) * 5, "payload_bytes": payload_bytes},
            ),
        ],
    }
    return seal_audit(report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--davis-archive", type=Path, required=True)
    parser.add_argument("--rgb-stacking-archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    report = build_audit(
        args.selection_manifest,
        args.davis_archive,
        args.rgb_stacking_archive,
        args.output_dir,
        commit,
    )
    payload = (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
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

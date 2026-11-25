"""Task_450 deterministic candidate-to-four-file generation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from core.base import (
    compute_sample_fingerprint,
    resolve_commit,
    validate_metadata,
    validate_sample_directory,
)

from src import config
from src.assets import (
    AssetRecord,
    asset_record,
    canonical_raw_uri,
    load_population,
    resolve_asset,
)
from src.render import (
    assert_exact_decoded_prefix,
    assert_runtime_versions,
    encode_video,
    probe_video,
)


def _failure_code(exc: Exception) -> str:
    message = str(exc).lower()
    if isinstance(exc, FileNotFoundError):
        return "source_asset_missing"
    if "occupancy" in message:
        return "render_occupancy_out_of_bounds"
    if "bound" in message or "extent" in message:
        return "scene_bounds_invalid"
    if "mesh" in message or "triangle" in message:
        return "scene_mesh_invalid"
    if "texture" in message or "material" in message:
        return "scene_material_invalid"
    if "encode" in message or "ffmpeg" in message or "decode" in message:
        return "media_codec_failure"
    if "render sequence consensus" in message:
        return "render_reproducibility_consensus_failed"
    return f"unclassified_{type(exc).__name__.lower()}"


def _frame_sequence_identity(
    frame_root: Path,
    observed: dict[str, Any],
) -> str:
    digest = hashlib.sha256()
    frames = sorted(frame_root.glob("frame_*.png"))
    if len(frames) != config.TARGET_FRAMES:
        raise ValueError("render sequence has an invalid frame count")
    for frame in frames:
        digest.update(frame.name.encode("ascii"))
        digest.update(b"\0")
        digest.update(frame.read_bytes())
    digest.update(
        json.dumps(observed, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return digest.hexdigest()


def _render_consensus(
    asset_path: Path,
    *,
    trajectory_variant: int,
    staging_parent: Path,
) -> tuple[dict[str, Any], Path]:
    attempts: list[tuple[str, dict[str, Any], Path]] = []
    for attempt_index in range(config.RENDER_SEQUENCE_MAX_ATTEMPTS):
        frame_root = staging_parent / f"f{attempt_index}"
        observation_path = staging_parent / f"f{attempt_index}.json"
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parents[1] / "scripts/render_attempt.py"),
                "--asset-path",
                str(asset_path),
                "--trajectory-variant",
                str(trajectory_variant),
                "--frame-root",
                str(frame_root),
                "--observation-output",
                str(observation_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(
                f"isolated render attempt {attempt_index} failed: {detail}"
            )
        observed = json.loads(observation_path.read_text(encoding="utf-8"))
        observation_path.unlink()
        identity = _frame_sequence_identity(frame_root, observed)
        attempts.append((identity, observed, frame_root))
        matching = [attempt for attempt in attempts if attempt[0] == identity]
        if len(matching) >= config.RENDER_SEQUENCE_REQUIRED_MATCHES:
            selected = matching[0]
            for _, _, unused_root in attempts:
                if unused_root != selected[2]:
                    shutil.rmtree(unused_root)
            return selected[1], selected[2]
    raise ValueError(
        "render sequence consensus failed after "
        f"{config.RENDER_SEQUENCE_MAX_ATTEMPTS} attempts"
    )


def _failure_record(
    *,
    candidate_index: int,
    record: AssetRecord,
    commit: str,
    exc: Exception,
) -> OrderedDict[str, Any]:
    detail: OrderedDict[str, Any] = OrderedDict()
    if _failure_code(exc) == "render_occupancy_out_of_bounds":
        match = re.fullmatch(
            r"frame (?P<frame>[0-9]+) occupancy (?P<occupancy>[0-9.]+) is invalid",
            str(exc),
        )
        if match:
            detail["frame_index"] = int(match.group("frame"))
            detail["observed_occupancy"] = float(match.group("occupancy"))
    return OrderedDict(
        [
            ("schema", "task450-generation-failure/1"),
            ("sample_id", config.sample_id(candidate_index)),
            ("candidate_index", candidate_index),
            ("source_uid", record.uid),
            ("source_object_path", record.object_path),
            (
                "trajectory_variant",
                config.trajectory_variant_for_uid(record.uid),
            ),
            ("pipeline_commit", commit),
            ("error_code", _failure_code(exc)),
            ("error_type", type(exc).__name__),
            ("detail", detail),
        ]
    )


def _write_failure_create_only(
    failure_root: str | Path,
    failure: OrderedDict[str, Any],
) -> str:
    root = Path(failure_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"{failure['candidate_index']:09d}.json"
    content = json.dumps(failure, ensure_ascii=False, indent=2) + "\n"
    if destination.exists():
        if destination.read_text(encoding="utf-8") != content:
            raise ValueError("existing failure record differs from current result")
        return "resumed-known-failure"
    temporary = root / f".{destination.name}.{os.getpid()}.tmp"
    temporary.write_text(content, encoding="utf-8", newline="")
    try:
        os.link(temporary, destination)
    except FileExistsError:
        if destination.read_text(encoding="utf-8") != content:
            raise ValueError("concurrent failure record differs from current result")
    finally:
        temporary.unlink(missing_ok=True)
    return "recorded-failure"


def _resume_failure(
    *,
    failure_root: str | Path,
    output_root: str | Path,
    candidate_index: int,
    record: AssetRecord,
    commit: str,
) -> dict[str, Any] | None:
    sample = config.sample_id(candidate_index)
    failure_path = Path(failure_root) / f"{candidate_index:09d}.json"
    sample_path = Path(output_root) / sample
    if failure_path.exists() and sample_path.exists():
        raise ValueError("candidate has both a sample and a failure record")
    if not failure_path.exists():
        return None
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    expected = {
        "schema": "task450-generation-failure/1",
        "sample_id": sample,
        "candidate_index": candidate_index,
        "source_uid": record.uid,
        "source_object_path": record.object_path,
        "trajectory_variant": config.trajectory_variant_for_uid(record.uid),
        "pipeline_commit": commit,
    }
    for key, value in expected.items():
        if failure.get(key) != value:
            raise ValueError(f"existing failure record has mismatched {key}")
    if not isinstance(failure.get("error_code"), str) or not failure["error_code"]:
        raise ValueError("existing failure record has invalid error_code")
    if not isinstance(failure.get("error_type"), str) or not failure["error_type"]:
        raise ValueError("existing failure record has invalid error_type")
    if not isinstance(failure.get("detail"), dict):
        raise TypeError("existing failure record has invalid detail")
    return {
        "sample_id": sample,
        "status": "resumed-known-failure",
        "error_code": failure["error_code"],
    }


def _metadata(
    *,
    candidate_index: int,
    asset: dict[str, Any],
    trajectory_variant: int,
    observed: dict[str, Any],
    commit: str,
    input_media: dict[str, Any],
    target_media: dict[str, Any],
) -> OrderedDict[str, Any]:
    sample = config.sample_id(candidate_index)
    optional = OrderedDict(
        [
            ("candidate_index", candidate_index),
            ("source_object_path", asset["object_path"]),
            ("source_dataset_revision", config.DATASET_REVISION),
            ("asset_sha256", asset["sha256"]),
            ("asset_bytes", asset["bytes"]),
            (
                "attribution",
                OrderedDict(
                    [
                        ("title", asset["name"]),
                        ("creator", asset["author"]),
                        ("creator_profile", asset["author_profile"]),
                        ("viewer_url", asset["viewer_url"]),
                        ("license", "CC-BY-4.0"),
                    ]
                ),
            ),
            (
                "trajectory",
                config.trajectory_parameters(trajectory_variant),
            ),
            ("render", config.canonical_render_configuration()),
            ("observed_scene_bridge", observed["scene_bridge"]),
            ("minimum_occupancy", observed["minimum_occupancy"]),
            ("maximum_occupancy", observed["maximum_occupancy"]),
            (
                "minimum_frame_rgb_stdev",
                observed["minimum_frame_rgb_stdev"],
            ),
        ]
    )
    metadata: OrderedDict[str, Any] = OrderedDict(
        [
            ("schema_version", "1.2"),
            ("sample_id", sample),
            (
                "task",
                OrderedDict(
                    [
                        ("id", config.TASK_ID),
                        ("name", config.TASK_NAME),
                        ("modality", "v2v"),
                    ]
                ),
            ),
            (
                "source",
                OrderedDict(
                    [
                        ("dataset", config.SOURCE_DATASET),
                        ("split", config.SOURCE_SPLIT),
                        ("sample_id", asset["uid"]),
                        ("uri", canonical_raw_uri(asset)),
                    ]
                ),
            ),
            (
                "media",
                OrderedDict(
                    [
                        ("input", input_media),
                        ("target", target_media),
                    ]
                ),
            ),
            (
                "pipeline",
                OrderedDict(
                    [
                        ("name", config.PIPELINE_NAME),
                        ("version", config.PIPELINE_VERSION),
                        ("commit", commit),
                    ]
                ),
            ),
            ("optional", optional),
            (
                "identity",
                OrderedDict([("sample_fingerprint", "0" * 64)]),
            ),
        ]
    )
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample, expected_commit=commit)
    return metadata


def generate_candidate(
    *,
    candidate_index: int,
    record: AssetRecord,
    asset_root: str | Path,
    output_root: str | Path,
    commit: str,
) -> dict[str, Any]:
    trajectory_variant = config.trajectory_variant_for_uid(record.uid)
    asset_path, asset = resolve_asset(asset_root, record)
    sample = config.sample_id(candidate_index)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / sample
    if destination.exists():
        metadata = validate_sample_directory(
            destination,
            expected_commit=commit,
            expected_prompt=config.PROMPT,
        )
        if metadata["optional"]["candidate_index"] != candidate_index:
            raise ValueError("existing sample candidate identity mismatch")
        if metadata["optional"]["asset_sha256"] != asset["sha256"]:
            raise ValueError("existing sample asset identity mismatch")
        if metadata["source"]["sample_id"] != asset["uid"]:
            raise ValueError("existing sample source UID mismatch")
        if metadata["optional"]["source_object_path"] != asset["object_path"]:
            raise ValueError("existing sample source object path mismatch")
        if metadata["source"]["uri"] != canonical_raw_uri(asset):
            raise ValueError("existing sample canonical Raw URI mismatch")
        if metadata["optional"]["trajectory"] != config.trajectory_parameters(
            trajectory_variant
        ):
            raise ValueError("existing sample trajectory configuration mismatch")
        if metadata["optional"]["render"] != config.canonical_render_configuration():
            raise ValueError("existing sample render configuration mismatch")
        assert_exact_decoded_prefix(
            destination / "input_video.mp4",
            destination / "target_video.mp4",
        )
        return {"sample_id": sample, "status": "resumed-valid-existing"}

    # Keep the staging name short enough for Windows' legacy MAX_PATH while
    # preserving the complete canonical sample name at the atomic rename.
    staging_parent = Path(
        tempfile.mkdtemp(prefix=f".t450-{candidate_index:09d}-", dir=str(root))
    )
    sample_staging = staging_parent
    try:
        observed, frames = _render_consensus(
            asset_path,
            trajectory_variant=trajectory_variant,
            staging_parent=staging_parent,
        )
        input_path = sample_staging / "input_video.mp4"
        target_path = sample_staging / "target_video.mp4"
        encode_video(frames, input_path, num_frames=config.INPUT_FRAMES)
        encode_video(frames, target_path, num_frames=config.TARGET_FRAMES)
        input_media = probe_video(input_path)
        target_media = probe_video(target_path)
        expected_input = OrderedDict(
            [
                ("file", "input_video.mp4"),
                ("width", config.WIDTH),
                ("height", config.HEIGHT),
                ("fps", config.FPS),
                ("num_frames", config.INPUT_FRAMES),
            ]
        )
        expected_target = OrderedDict(
            [
                ("file", "target_video.mp4"),
                ("width", config.WIDTH),
                ("height", config.HEIGHT),
                ("fps", config.FPS),
                ("num_frames", config.TARGET_FRAMES),
            ]
        )
        if input_media != expected_input or target_media != expected_target:
            raise ValueError("encoded media probe differs from contract")
        assert_exact_decoded_prefix(input_path, target_path)
        shutil.rmtree(frames)
        (sample_staging / "prompt.txt").write_text(
            config.PROMPT, encoding="utf-8", newline=""
        )
        metadata = _metadata(
            candidate_index=candidate_index,
            asset=asset,
            trajectory_variant=trajectory_variant,
            observed=observed,
            commit=commit,
            input_media=input_media,
            target_media=target_media,
        )
        (sample_staging / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="",
        )
        validate_sample_directory(
            sample_staging,
            sample_id=sample,
            expected_commit=commit,
            expected_prompt=config.PROMPT,
        )
        sample_staging.replace(destination)
        return {"sample_id": sample, "status": "generated"}
    finally:
        shutil.rmtree(staging_parent, ignore_errors=True)


def generate_dataset(
    *,
    source_root: str | Path,
    asset_inventory: str | Path,
    asset_root: str | Path,
    output_root: str | Path,
    repository_root: str | Path,
    candidate_indices: Iterable[int],
    continue_on_error: bool = False,
    failure_root: str | Path | None = None,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    indices = list(candidate_indices)
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("candidate indices must be non-empty and unique")
    for candidate_index in indices:
        config.validate_candidate_index(candidate_index)
    assert_runtime_versions()
    commit = resolve_commit(repository_root, allow_dirty=allow_dirty)
    population = load_population(
        str(Path(source_root).resolve()),
        str(Path(asset_inventory).resolve()),
    )
    if continue_on_error and failure_root is None:
        raise ValueError("continue_on_error requires a failure_root")
    results = []
    for candidate_index in indices:
        record = asset_record(population, candidate_index)
        if failure_root is not None:
            resumed_failure = _resume_failure(
                failure_root=failure_root,
                output_root=output_root,
                candidate_index=candidate_index,
                record=record,
                commit=commit,
            )
            if resumed_failure is not None:
                results.append(resumed_failure)
                continue
        try:
            result = generate_candidate(
                candidate_index=candidate_index,
                record=record,
                asset_root=asset_root,
                output_root=output_root,
                commit=commit,
            )
        except Exception as exc:
            if not continue_on_error:
                raise
            failure = _failure_record(
                candidate_index=candidate_index,
                record=record,
                commit=commit,
                exc=exc,
            )
            status = _write_failure_create_only(failure_root, failure)
            result = {
                "sample_id": config.sample_id(candidate_index),
                "status": status,
                "error_code": failure["error_code"],
            }
        results.append(result)
    return OrderedDict(
        [
            ("task", f"{config.TASK_ID}_{config.TASK_NAME}"),
            ("pipeline_version", config.PIPELINE_VERSION),
            ("producing_commit", commit),
            ("requested_candidates", indices),
            ("results", results),
        ]
    )

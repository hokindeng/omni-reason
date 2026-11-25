"""Exact-version source staging and deterministic Task_454 generation."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

import h5py
import numpy as np
from boto3.s3.transfer import TransferConfig
from botocore.exceptions import ClientError

from core.base import FULL_COMMIT, compute_sample_fingerprint, validate_metadata

from .config import (
    CAMERA_DATASET,
    DATASET_NAME,
    EXPECTED_CANDIDATES,
    EXPECTED_DEMOS_PER_FILE,
    EXPECTED_HDF5_COUNT,
    EXPECTED_SUITES,
    INPUT_FRAMES,
    OUTPUT_IMAGE_CONVENTION,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_BUCKET,
    RAW_MANIFEST_DIGEST,
    RAW_MANIFEST_KEY,
    RAW_MANIFEST_VERSION_ID,
    SOURCE_FPS,
    SOURCE_HEIGHT,
    SOURCE_REVISION,
    SOURCE_TO_OUTPUT_TRANSFORM,
    SOURCE_WIDTH,
    TASK_ID,
    TASK_NAME,
)


CANONICAL_FILES = {
    "input_video.mp4",
    "prompt.txt",
    "target_video.mp4",
    "metadata.json",
}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
DEMO_NAME = re.compile(r"^demo_([0-9]+)$")


@dataclass(frozen=True)
class Selection:
    candidate_ordinal: int
    strata: tuple[str, ...]
    selection_reason: str
    source_path: str
    s3_key: str
    version_id: str
    source_bytes: int
    source_sha256: str
    demo: str
    frames: int
    instruction: str
    problem_name: str
    bddl_file_name: str

    @property
    def suite(self) -> str:
        return Path(self.source_path).parts[0]

    @property
    def demo_index(self) -> int:
        match = DEMO_NAME.fullmatch(self.demo)
        if match is None:
            raise ValueError(f"invalid demonstration name: {self.demo}")
        return int(match.group(1))

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.candidate_ordinal:09d}"

    @property
    def source_uri(self) -> str:
        version = quote(self.version_id, safe="")
        return (
            f"s3://{RAW_BUCKET}/{self.s3_key}?versionId={version}"
            f"#data/{self.demo}/obs/{CAMERA_DATASET}"
        )


@dataclass(frozen=True)
class SourceContext:
    selection: Selection
    hdf5_path: Path
    instruction: str
    total_frames: int
    macros_image_convention: str
    control_freq: int
    reward_last: int
    done_last: int


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _required_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def load_selection_document(
    path: Path,
) -> tuple[str, list[Selection], list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    schema_version = payload.get("schema_version")
    if schema_version == "task454-gate-b-selection/1":
        scope = "gate-b"
    elif schema_version == "task454-full-selection/1":
        scope = "full"
    else:
        raise ValueError("unsupported Task_454 selection schema")
    if payload.get("source_revision") != SOURCE_REVISION:
        raise ValueError("selection source revision drift")
    if payload.get("raw_manifest_version_id") != RAW_MANIFEST_VERSION_ID:
        raise ValueError("selection Raw manifest VersionId drift")
    if payload.get("raw_manifest_digest_sha256") != RAW_MANIFEST_DIGEST:
        raise ValueError("selection Raw manifest digest drift")
    rows = payload.get("selections")
    if not isinstance(rows, list):
        raise ValueError("selection records must be a list")
    if scope == "gate-b" and len(rows) != 8:
        raise ValueError("Gate B selection must contain exactly eight records")
    result: list[Selection] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"selection row {index} must be an object")
        strata = row.get("strata")
        if not isinstance(strata, list) or not strata or not all(
            isinstance(item, str) and item for item in strata
        ):
            raise ValueError(f"selection row {index} has invalid strata")
        selection = Selection(
            candidate_ordinal=int(row["candidate_ordinal"]),
            strata=tuple(strata),
            selection_reason=_required_string(row["selection_reason"], "selection_reason"),
            source_path=_required_string(row["source_path"], "source_path"),
            s3_key=_required_string(row["s3_key"], "s3_key"),
            version_id=_required_string(row["version_id"], "version_id"),
            source_bytes=int(row["source_bytes"]),
            source_sha256=_required_string(row["source_sha256"], "source_sha256"),
            demo=_required_string(row["demo"], "demo"),
            frames=int(row["frames"]),
            instruction=_required_string(row["instruction"], "instruction").strip(),
            problem_name=_required_string(row["problem_name"], "problem_name"),
            bddl_file_name=_required_string(row["bddl_file_name"], "bddl_file_name"),
        )
        if not 0 <= selection.candidate_ordinal < EXPECTED_CANDIDATES:
            raise ValueError("candidate ordinal is out of range")
        if selection.suite not in EXPECTED_SUITES:
            raise ValueError("selection suite is not canonical")
        if selection.source_bytes <= 0 or selection.frames <= INPUT_FRAMES:
            raise ValueError("selection has invalid size or frame count")
        if not HEX64.fullmatch(selection.source_sha256):
            raise ValueError("selection source SHA-256 is invalid")
        expected_ordinal = (
            selection.candidate_ordinal // EXPECTED_DEMOS_PER_FILE
        ) * EXPECTED_DEMOS_PER_FILE + selection.demo_index
        if expected_ordinal != selection.candidate_ordinal:
            raise ValueError("selection demonstration and ordinal disagree")
        result.append(selection)
    ordinals = [item.candidate_ordinal for item in result]
    if ordinals != sorted(ordinals) or len(set(ordinals)) != len(ordinals):
        raise ValueError("selections must have unique ascending ordinals")
    if scope == "gate-b":
        if {item.suite for item in result} != set(EXPECTED_SUITES):
            raise ValueError("Gate B selections do not cover all five LIBERO suites")
        if len({item.instruction for item in result}) != len(result):
            raise ValueError("Gate B instructions must be unique")
        exclusions: list[dict[str, Any]] = []
    else:
        if payload.get("candidate_count") != EXPECTED_CANDIDATES:
            raise ValueError("Full candidate count drift")
        if payload.get("eligible_count") != len(result):
            raise ValueError("Full eligible count drift")
        exclusions_value = payload.get("exclusions")
        if not isinstance(exclusions_value, list):
            raise ValueError("Full exclusions must be a list")
        exclusions = []
        excluded_ordinals: list[int] = []
        for index, exclusion in enumerate(exclusions_value):
            if not isinstance(exclusion, dict):
                raise ValueError(f"Full exclusion {index} must be an object")
            ordinal = exclusion.get("candidate_ordinal")
            reason = exclusion.get("reason")
            if (
                not isinstance(ordinal, int)
                or not 0 <= ordinal < EXPECTED_CANDIDATES
                or not isinstance(reason, str)
                or not reason
            ):
                raise ValueError(f"Full exclusion {index} is invalid")
            excluded_ordinals.append(ordinal)
            exclusions.append(exclusion)
        if excluded_ordinals != sorted(excluded_ordinals) or len(
            set(excluded_ordinals)
        ) != len(excluded_ordinals):
            raise ValueError("Full exclusions must have unique ascending ordinals")
        if sorted(ordinals + excluded_ordinals) != list(range(EXPECTED_CANDIDATES)):
            raise ValueError("Full selection and exclusions do not partition all candidates")
        expected_suite_counts = {
            suite: file_count * EXPECTED_DEMOS_PER_FILE
            for suite, file_count in EXPECTED_SUITES.items()
        }
        if payload.get("suite_candidate_counts") != expected_suite_counts:
            raise ValueError("Full suite candidate counts drift")
        observed_suite_counts: Counter[str] = Counter(item.suite for item in result)
        for exclusion in exclusions:
            source_path = exclusion.get("source_path")
            demo = exclusion.get("demo")
            if (
                not isinstance(source_path, str)
                or Path(source_path).parts[0] not in EXPECTED_SUITES
                or not isinstance(demo, str)
                or DEMO_NAME.fullmatch(demo) is None
                or not isinstance(exclusion.get("s3_key"), str)
                or not isinstance(exclusion.get("version_id"), str)
                or not isinstance(exclusion.get("source_bytes"), int)
                or exclusion["source_bytes"] <= 0
                or not isinstance(exclusion.get("source_sha256"), str)
                or HEX64.fullmatch(exclusion["source_sha256"]) is None
            ):
                raise ValueError("Full exclusion source identity is invalid")
            observed_suite_counts[Path(source_path).parts[0]] += 1
        if dict(observed_suite_counts) != expected_suite_counts:
            raise ValueError("Full observed suite candidate counts drift")
        if payload.get("exclusion_count") != len(exclusions):
            raise ValueError("Full exclusion count drift")
    return scope, result, exclusions, payload


def load_selection(path: Path) -> list[Selection]:
    return load_selection_document(path)[1]


def load_and_validate_raw_manifest(s3: Any) -> dict[str, Any]:
    response = s3.get_object(
        Bucket=RAW_BUCKET,
        Key=RAW_MANIFEST_KEY,
        VersionId=RAW_MANIFEST_VERSION_ID,
    )
    payload = json.loads(response["Body"].read())
    if payload.get("schema_version") != "tv2v-raw-source-manifest/1":
        raise ValueError("unexpected Raw manifest schema")
    if payload.get("manifest_digest_sha256") != RAW_MANIFEST_DIGEST:
        raise ValueError("Raw manifest digest drift")
    unsigned = dict(payload)
    unsigned.pop("manifest_digest_sha256", None)
    if sha256_bytes(canonical_bytes(unsigned)) != RAW_MANIFEST_DIGEST:
        raise ValueError("Raw manifest content does not match its logical digest")
    if payload.get("source", {}).get("revision") != SOURCE_REVISION:
        raise ValueError("Raw source revision drift")
    objects = [item for item in payload.get("objects", []) if item["source_path"].endswith(".hdf5")]
    if len(objects) != EXPECTED_HDF5_COUNT:
        raise ValueError("Raw manifest HDF5 count drift")
    paths = sorted(item["source_path"] for item in objects)
    if len(set(paths)) != len(paths):
        raise ValueError("Raw manifest contains duplicate source paths")
    suite_counts = {suite: 0 for suite in EXPECTED_SUITES}
    for source_path in paths:
        suite = Path(source_path).parts[0]
        if suite not in suite_counts:
            raise ValueError("Raw manifest contains unexpected suite")
        suite_counts[suite] += 1
    if suite_counts != EXPECTED_SUITES:
        raise ValueError("Raw manifest suite counts drift")
    return payload


def validate_selection_against_manifest(
    selections: Iterable[Selection], manifest: dict[str, Any]
) -> None:
    objects = {item["source_path"]: item for item in manifest["objects"]}
    hdf5_paths = sorted(path for path in objects if path.endswith(".hdf5"))
    for selection in selections:
        record = objects.get(selection.source_path)
        if record is None:
            raise ValueError(f"selection missing from Raw manifest: {selection.source_path}")
        expected = {
            "key": selection.s3_key,
            "version_id": selection.version_id,
            "size": selection.source_bytes,
            "sha256": selection.source_sha256,
        }
        if any(record.get(field) != value for field, value in expected.items()):
            raise ValueError(f"selection identity drift: {selection.source_path}")
        file_index = hdf5_paths.index(selection.source_path)
        expected_ordinal = file_index * EXPECTED_DEMOS_PER_FILE + selection.demo_index
        if expected_ordinal != selection.candidate_ordinal:
            raise ValueError(f"selection canonical ordinal drift: {selection.source_path}")


def validate_full_population_against_manifest(
    selections: Iterable[Selection],
    exclusions: Iterable[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    validate_selection_against_manifest(selections, manifest)
    objects = {item["source_path"]: item for item in manifest["objects"]}
    hdf5_paths = sorted(path for path in objects if path.endswith(".hdf5"))
    for exclusion in exclusions:
        source_path = exclusion["source_path"]
        record = objects.get(source_path)
        if record is None:
            raise ValueError(f"excluded source missing from Raw manifest: {source_path}")
        expected = {
            "key": exclusion["s3_key"],
            "version_id": exclusion["version_id"],
            "size": exclusion["source_bytes"],
            "sha256": exclusion["source_sha256"],
        }
        if any(record.get(field) != value for field, value in expected.items()):
            raise ValueError(f"excluded source identity drift: {source_path}")
        match = DEMO_NAME.fullmatch(exclusion["demo"])
        assert match is not None
        expected_ordinal = (
            hdf5_paths.index(source_path) * EXPECTED_DEMOS_PER_FILE + int(match.group(1))
        )
        if expected_ordinal != exclusion["candidate_ordinal"]:
            raise ValueError(f"excluded candidate ordinal drift: {source_path}")


def stage_sources(
    selections: Iterable[Selection],
    *,
    cache_root: Path,
    s3: Any,
) -> dict[str, Path]:
    cache_root.mkdir(parents=True, exist_ok=True)
    transfer = TransferConfig(
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        max_concurrency=8,
        use_threads=True,
    )
    result: dict[str, Path] = {}
    unique = {selection.source_path: selection for selection in selections}
    for source_path in sorted(unique):
        selection = unique[source_path]
        destination = stage_manifest_object(
            {
                "source_path": selection.source_path,
                "key": selection.s3_key,
                "version_id": selection.version_id,
                "size": selection.source_bytes,
                "sha256": selection.source_sha256,
            },
            cache_root=cache_root,
            s3=s3,
            transfer=transfer,
        )
        result[source_path] = destination
    return result


def stage_manifest_object(
    record: dict[str, Any],
    *,
    cache_root: Path,
    s3: Any,
    transfer: TransferConfig | None = None,
) -> Path:
    cache_root.mkdir(parents=True, exist_ok=True)
    if transfer is None:
        transfer = TransferConfig(
            multipart_threshold=64 * 1024 * 1024,
            multipart_chunksize=64 * 1024 * 1024,
            max_concurrency=8,
            use_threads=True,
        )
    destination = cache_root / f"{record['sha256']}.hdf5"
    if destination.exists():
        if (
            not destination.is_file()
            or destination.stat().st_size != record["size"]
            or sha256_file(destination) != record["sha256"]
        ):
            raise ValueError(f"existing source cache mismatch: {destination}")
        return destination
    temporary = cache_root / f".{record['sha256']}.partial"
    if temporary.exists():
        temporary.unlink()
    s3.download_file(
        RAW_BUCKET,
        record["key"],
        str(temporary),
        ExtraArgs={"VersionId": record["version_id"]},
        Config=transfer,
    )
    if (
        temporary.stat().st_size != record["size"]
        or sha256_file(temporary) != record["sha256"]
    ):
        temporary.unlink(missing_ok=True)
        raise ValueError(f"downloaded source mismatch: {record['source_path']}")
    temporary.rename(destination)
    return destination


def _duration_stratum(frames: int) -> str:
    if frames <= 100:
        return "duration-short"
    if frames <= 250:
        return "duration-medium"
    return "duration-long"


def build_full_selection(
    *,
    s3: Any,
    cache_root: Path,
) -> dict[str, Any]:
    """Build the complete deterministic eligible population from frozen Raw."""

    manifest = load_and_validate_raw_manifest(s3)
    records = sorted(
        (item for item in manifest["objects"] if item["source_path"].endswith(".hdf5")),
        key=lambda item: item["source_path"],
    )
    selections: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    suite_candidate_counts: Counter[str] = Counter()
    transfer = TransferConfig(
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        max_concurrency=8,
        use_threads=True,
    )
    for file_index, record in enumerate(records):
        path = stage_manifest_object(
            record,
            cache_root=cache_root,
            s3=s3,
            transfer=transfer,
        )
        source_path = record["source_path"]
        suite = Path(source_path).parts[0]
        with h5py.File(path, "r") as root:
            data = root["data"]
            problem_info = json.loads(_decode_text(data.attrs["problem_info"], "problem_info"))
            env_args = json.loads(_decode_text(data.attrs["env_args"], "env_args"))
            instruction = _required_string(
                problem_info.get("language_instruction"),
                "problem_info.language_instruction",
            ).strip()
            problem_name = _required_string(
                problem_info.get("problem_name"), "problem_info.problem_name"
            )
            bddl_file_name = _required_string(
                _decode_text(data.attrs["bddl_file_name"], "bddl_file_name"),
                "bddl_file_name",
            )
            convention = _decode_text(
                data.attrs["macros_image_convention"], "macros_image_convention"
            )
            control_freq = int(env_args["env_kwargs"]["control_freq"])
            if convention != "opengl" or control_freq != SOURCE_FPS:
                raise ValueError(f"source image convention or cadence drift: {source_path}")
            demo_names = sorted(
                (name for name in data if DEMO_NAME.fullmatch(name)),
                key=lambda name: int(DEMO_NAME.fullmatch(name).group(1)),  # type: ignore[union-attr]
            )
            expected_demo_names = [
                f"demo_{index}" for index in range(EXPECTED_DEMOS_PER_FILE)
            ]
            if demo_names != expected_demo_names:
                raise ValueError(f"source demonstration census drift: {source_path}")
            for demo_index, demo_name in enumerate(demo_names):
                ordinal = file_index * EXPECTED_DEMOS_PER_FILE + demo_index
                suite_candidate_counts[suite] += 1
                demo = data[demo_name]
                if "actions" not in demo or "obs" not in demo:
                    raise ValueError(f"source actions/observations missing: {source_path}#{demo_name}")
                rgb = demo["obs"][CAMERA_DATASET]
                wrist = demo["obs"]["eye_in_hand_rgb"]
                frames = int(demo["actions"].shape[0])
                expected_shape = (frames, SOURCE_HEIGHT, SOURCE_WIDTH, 3)
                if (
                    rgb.shape != expected_shape
                    or wrist.shape != expected_shape
                    or str(rgb.dtype) != "uint8"
                    or str(wrist.dtype) != "uint8"
                ):
                    raise ValueError(f"source RGB schema drift: {source_path}#{demo_name}")
                for field in ("dones", "rewards", "states"):
                    if field not in demo or int(demo[field].shape[0]) != frames:
                        raise ValueError(
                            f"source {field} temporal drift: {source_path}#{demo_name}"
                        )
                reasons: list[str] = []
                if frames <= INPUT_FRAMES:
                    reasons.append("no-contiguous-target")
                if int(demo["rewards"][-1]) != 1 or int(demo["dones"][-1]) != 1:
                    reasons.append("non-success-terminal-state")
                if frames > INPUT_FRAMES:
                    input_frames = np.asarray(rgb[:INPUT_FRAMES], dtype=np.uint8)
                    target_frames = np.asarray(rgb[INPUT_FRAMES:], dtype=np.uint8)
                    if not np.any(input_frames[1:] != input_frames[0]):
                        reasons.append("frozen-input")
                    if len(target_frames) < 2 or not np.any(target_frames[1:] != target_frames[0]):
                        reasons.append("frozen-target")
                if reasons:
                    exclusions.append(
                        {
                            "candidate_ordinal": ordinal,
                            "source_path": source_path,
                            "s3_key": record["key"],
                            "version_id": record["version_id"],
                            "source_bytes": record["size"],
                            "source_sha256": record["sha256"],
                            "demo": demo_name,
                            "reason": "+".join(reasons),
                        }
                    )
                    continue
                selections.append(
                    {
                        "candidate_ordinal": ordinal,
                        "strata": [f"suite-{suite}", _duration_stratum(frames)],
                        "selection_reason": "complete-frozen-population",
                        "source_path": source_path,
                        "s3_key": record["key"],
                        "version_id": record["version_id"],
                        "source_bytes": record["size"],
                        "source_sha256": record["sha256"],
                        "demo": demo_name,
                        "frames": frames,
                        "instruction": instruction,
                        "problem_name": problem_name,
                        "bddl_file_name": bddl_file_name,
                    }
                )
    expected_suite_counts = {
        suite: count * EXPECTED_DEMOS_PER_FILE
        for suite, count in EXPECTED_SUITES.items()
    }
    if dict(suite_candidate_counts) != expected_suite_counts:
        raise ValueError("complete Full suite census drift")
    if len(selections) + len(exclusions) != EXPECTED_CANDIDATES:
        raise ValueError("complete Full candidate census drift")
    return {
        "schema_version": "task454-full-selection/1",
        "source_revision": SOURCE_REVISION,
        "raw_manifest_version_id": RAW_MANIFEST_VERSION_ID,
        "raw_manifest_digest_sha256": RAW_MANIFEST_DIGEST,
        "candidate_count": EXPECTED_CANDIDATES,
        "eligible_count": len(selections),
        "exclusion_count": len(exclusions),
        "suite_candidate_counts": expected_suite_counts,
        "selections": selections,
        "exclusions": exclusions,
    }


def _decode_text(value: Any, field: str) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str):
        raise ValueError(f"{field} must be UTF-8 text")
    return value


def open_source(selection: Selection, hdf5_path: Path) -> tuple[h5py.File, SourceContext]:
    root = h5py.File(hdf5_path, "r")
    try:
        data = root["data"]
        problem_info = json.loads(_decode_text(data.attrs["problem_info"], "problem_info"))
        env_args = json.loads(_decode_text(data.attrs["env_args"], "env_args"))
        instruction = _required_string(
            problem_info.get("language_instruction"), "problem_info.language_instruction"
        ).strip()
        if instruction != selection.instruction:
            raise ValueError("publisher instruction drift")
        if problem_info.get("problem_name") != selection.problem_name:
            raise ValueError("problem name drift")
        if _decode_text(data.attrs["bddl_file_name"], "bddl_file_name") != selection.bddl_file_name:
            raise ValueError("BDDL identity drift")
        convention = _decode_text(
            data.attrs["macros_image_convention"], "macros_image_convention"
        )
        control_freq = int(env_args["env_kwargs"]["control_freq"])
        if convention != "opengl" or control_freq != SOURCE_FPS:
            raise ValueError("source image convention or cadence drift")
        if selection.demo not in data:
            raise ValueError("selected demonstration is missing")
        demo = data[selection.demo]
        if "actions" not in demo or "obs" not in demo:
            raise ValueError("selected demonstration lacks actions or observations")
        rgb = demo["obs"][CAMERA_DATASET]
        wrist = demo["obs"]["eye_in_hand_rgb"]
        length = int(demo["actions"].shape[0])
        expected_shape = (length, SOURCE_HEIGHT, SOURCE_WIDTH, 3)
        if rgb.shape != expected_shape or wrist.shape != expected_shape:
            raise ValueError("source RGB shape drift")
        if str(rgb.dtype) != "uint8" or str(wrist.dtype) != "uint8":
            raise ValueError("source RGB dtype drift")
        if length != selection.frames or length <= INPUT_FRAMES:
            raise ValueError("source frame count drift or insufficient Target")
        for field in ("dones", "rewards", "states"):
            if field in demo and int(demo[field].shape[0]) != length:
                raise ValueError(f"source {field} temporal mismatch")
        reward_last = int(demo["rewards"][-1])
        done_last = int(demo["dones"][-1])
        if reward_last != 1 or done_last != 1:
            raise ValueError("source terminal success markers are not one")
        context = SourceContext(
            selection=selection,
            hdf5_path=hdf5_path,
            instruction=instruction,
            total_frames=length,
            macros_image_convention=convention,
            control_freq=control_freq,
            reward_last=reward_last,
            done_last=done_last,
        )
        return root, context
    except BaseException:
        root.close()
        raise


def resolve_ffmpeg(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def render_video(
    rgb: h5py.Dataset,
    *,
    start: int,
    end: int,
    destination: Path,
    ffmpeg: str,
) -> None:
    if start < 0 or end <= start or end > int(rgb.shape[0]):
        raise ValueError("invalid source frame interval")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite media: {destination}")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{SOURCE_WIDTH}x{SOURCE_HEIGHT}",
        "-framerate",
        str(SOURCE_FPS),
        "-i",
        "pipe:0",
        "-map_metadata",
        "-1",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-threads",
        "1",
        "-bf",
        "0",
        "-g",
        str(SOURCE_FPS),
        "-keyint_min",
        str(SOURCE_FPS),
        "-sc_threshold",
        "0",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-fps_mode",
        "passthrough",
        "-n",
        str(destination),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    assert process.stderr is not None
    try:
        for offset in range(start, end, 64):
            block = np.asarray(rgb[offset : min(offset + 64, end)], dtype=np.uint8)
            upright = np.flip(block, axis=1)
            process.stdin.write(upright.tobytes(order="C"))
        process.stdin.close()
        error = process.stderr.read()
        process.stderr.close()
        code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if code != 0:
        raise RuntimeError(f"ffmpeg encode failed: {error.decode('utf-8', 'replace')}")
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise RuntimeError("ffmpeg did not create non-empty media")


def decode_video(path: Path, *, ffmpeg: str) -> np.ndarray:
    completed = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    frame_bytes = SOURCE_WIDTH * SOURCE_HEIGHT * 3
    if not completed.stdout or len(completed.stdout) % frame_bytes:
        raise ValueError(f"decoded byte length is invalid: {path}")
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(
        (-1, SOURCE_HEIGHT, SOURCE_WIDTH, 3)
    )


def decoded_psnr(source: np.ndarray, decoded: np.ndarray) -> float:
    if source.shape != decoded.shape:
        raise ValueError("decoded output shape differs from source")
    delta = source.astype(np.float64) - decoded.astype(np.float64)
    mse = float(np.mean(delta * delta))
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def build_metadata(context: SourceContext, *, commit: str) -> dict[str, Any]:
    selection = context.selection
    optional = {
        "source_repository": "yifengzhu-hf/LIBERO-datasets",
        "source_revision": SOURCE_REVISION,
        "raw_manifest_key": RAW_MANIFEST_KEY,
        "raw_manifest_version_id": RAW_MANIFEST_VERSION_ID,
        "raw_manifest_digest_sha256": RAW_MANIFEST_DIGEST,
        "source_path": selection.source_path,
        "source_version_id": selection.version_id,
        "source_sha256": selection.source_sha256,
        "suite": selection.suite,
        "demo": selection.demo,
        "candidate_ordinal": selection.candidate_ordinal,
        "problem_name": selection.problem_name,
        "bddl_file_name": selection.bddl_file_name,
        "language_instruction_sha256": sha256_bytes(context.instruction.encode("utf-8")),
        "camera_dataset": CAMERA_DATASET,
        "source_image_convention": context.macros_image_convention,
        "source_to_output_transform": SOURCE_TO_OUTPUT_TRANSFORM,
        "output_image_convention": OUTPUT_IMAGE_CONVENTION,
        "source_fps": context.control_freq,
        "source_total_frames": context.total_frames,
        "input_frame_range": [0, INPUT_FRAMES],
        "target_frame_range": [INPUT_FRAMES, context.total_frames],
        "terminal_reward": context.reward_last,
        "terminal_done": context.done_last,
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": selection.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET_NAME,
            "split": selection.suite,
            "sample_id": f"{selection.source_path}#{selection.demo}",
            "uri": selection.source_uri,
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": SOURCE_WIDTH,
                "height": SOURCE_HEIGHT,
                "fps": SOURCE_FPS,
                "num_frames": INPUT_FRAMES,
            },
            "target": {
                "file": "target_video.mp4",
                "width": SOURCE_WIDTH,
                "height": SOURCE_HEIGHT,
                "fps": SOURCE_FPS,
                "num_frames": context.total_frames - INPUT_FRAMES,
            },
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=selection.sample_id, expected_commit=commit)
    return metadata


def _write_new(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        written = 0
        while written < len(payload):
            count = os.write(descriptor, payload[written:])
            if count <= 0:
                raise OSError("short write")
            written += count
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def file_inventory(sample_dir: Path) -> dict[str, dict[str, Any]]:
    names = {item.name for item in sample_dir.iterdir()}
    if names != CANONICAL_FILES:
        raise ValueError(f"sample does not contain exactly four canonical files: {sample_dir}")
    result: dict[str, dict[str, Any]] = {}
    for name in sorted(CANONICAL_FILES):
        path = sample_dir / name
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"sample payload is empty or not a file: {path}")
        result[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return result


def generate_sample(
    selection: Selection,
    *,
    hdf5_path: Path,
    output_root: Path,
    commit: str,
    ffmpeg: str,
) -> Path:
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("generation commit must be a full lowercase SHA")
    output_root.mkdir(parents=True, exist_ok=True)
    root, context = open_source(selection, hdf5_path)
    try:
        destination = output_root / selection.sample_id
        expected_metadata = build_metadata(context, commit=commit)
        expected_prompt = (context.instruction + "\n").encode("utf-8")
        if destination.exists():
            files = file_inventory(destination)
            metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
            validate_metadata(metadata, sample_id=selection.sample_id, expected_commit=commit)
            if metadata != expected_metadata:
                raise ValueError(f"existing metadata differs: {selection.sample_id}")
            if (destination / "prompt.txt").read_bytes() != expected_prompt:
                raise ValueError(f"existing Prompt differs: {selection.sample_id}")
            if not files:
                raise ValueError("unreachable empty inventory")
            return destination

        temporary = Path(tempfile.mkdtemp(prefix=f".{selection.sample_id}.", dir=output_root))
        try:
            rgb = root["data"][selection.demo]["obs"][CAMERA_DATASET]
            render_video(
                rgb,
                start=0,
                end=INPUT_FRAMES,
                destination=temporary / "input_video.mp4",
                ffmpeg=ffmpeg,
            )
            render_video(
                rgb,
                start=INPUT_FRAMES,
                end=context.total_frames,
                destination=temporary / "target_video.mp4",
                ffmpeg=ffmpeg,
            )
            _write_new(temporary / "prompt.txt", expected_prompt)
            _write_new(
                temporary / "metadata.json",
                (json.dumps(expected_metadata, ensure_ascii=False, indent=2) + "\n").encode(
                    "utf-8"
                ),
            )
            file_inventory(temporary)
            temporary.rename(destination)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return destination
    finally:
        root.close()


def s3_put_create_only(
    s3: Any,
    *,
    bucket: str,
    key: str,
    path: Path,
    tags: dict[str, str],
) -> tuple[dict[str, Any], bool]:
    digest = sha256_file(path)
    size = path.stat().st_size
    try:
        head = s3.head_object(Bucket=bucket, Key=key)
        created = False
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey", "NotFound"}:
            raise
        head = None
        created = True
    if head is None:
        response = s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=path.read_bytes(),
            ServerSideEncryption="AES256",
            ContentType=(
                "video/mp4"
                if path.suffix == ".mp4"
                else "application/json"
                if path.suffix in {".json", ".jsonl"}
                else "text/plain; charset=utf-8"
            ),
            Metadata={"sha256": digest},
            Tagging="&".join(f"{quote(k)}={quote(v)}" for k, v in tags.items()),
            IfNoneMatch="*",
            ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode("ascii"),
        )
        version_id = response.get("VersionId")
    else:
        version_id = head.get("VersionId")
    verified = s3.head_object(Bucket=bucket, Key=key, VersionId=version_id)
    if (
        verified["ContentLength"] != size
        or verified.get("ServerSideEncryption") != "AES256"
        or verified.get("Metadata", {}).get("sha256") != digest
        or not version_id
    ):
        raise ValueError(f"S3 object identity mismatch: s3://{bucket}/{key}")
    tag_set = {
        item["Key"]: item["Value"]
        for item in s3.get_object_tagging(Bucket=bucket, Key=key, VersionId=version_id)[
            "TagSet"
        ]
    }
    if any(tag_set.get(key_) != value for key_, value in tags.items()):
        raise ValueError(f"S3 object tag mismatch: s3://{bucket}/{key}")
    body = s3.get_object(Bucket=bucket, Key=key, VersionId=version_id)["Body"]
    remote_digest = hashlib.sha256()
    for chunk in iter(lambda: body.read(8 * 1024 * 1024), b""):
        remote_digest.update(chunk)
    body.close()
    if remote_digest.hexdigest() != digest:
        raise ValueError(f"S3 readback digest mismatch: s3://{bucket}/{key}")
    return (
        {
            "key": key,
            "version_id": version_id,
            "bytes": size,
            "sha256": digest,
            "etag": verified["ETag"].strip('"'),
            "server_side_encryption": verified["ServerSideEncryption"],
        },
        created,
    )

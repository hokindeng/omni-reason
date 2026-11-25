from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from core.base import (
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)

from .camera import build_camera_pose_reference
from .config import (
    DURATION_SECONDS,
    FPS,
    FRAME_COUNT,
    HEIGHT,
    MODALITY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEXT,
    RAW_ARCHIVE_BYTES,
    RAW_ARCHIVE_SHA256,
    RAW_ARCHIVE_URI,
    REFERENCE_PATH,
    REFERENCE_SCHEMA,
    SOURCE_CAMERA,
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
    VIDEO_CODEC,
    WIDTH,
    candidate_ordinal,
    sample_id_for,
)
from .inventory import expand_candidates, load_inventory, sha256_file
from .mp4 import assert_decodable, probe_mp4


ROOT_ENTRIES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference",
}


def _sample_id(candidate: dict[str, Any]) -> str:
    return sample_id_for(candidate["scene_id"], candidate["target_camera"])


def _media(role: str) -> dict[str, Any]:
    return {
        "file": f"{role}_video.mp4",
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "num_frames": FRAME_COUNT,
    }


def _serialized_reference(target_camera: str, relative_pose: list[list[float]]) -> bytes:
    reference = build_camera_pose_reference(target_camera, relative_pose)
    return (json.dumps(reference, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _reference_bytes(candidate: dict[str, Any]) -> bytes:
    return _serialized_reference(
        candidate["target_camera"],
        candidate["target"]["relative_camera_pose"],
    )


def _expected_metadata(candidate: dict[str, Any], commit: str) -> dict[str, Any]:
    sample_id = _sample_id(candidate)
    reference_bytes = _reference_bytes(candidate)
    reference_sha256 = hashlib.sha256(reference_bytes).hexdigest()
    optional = {
        "candidate_ordinal": candidate_ordinal(
            candidate["scene_id"], candidate["target_camera"]
        ),
        "camera_pose_reference_schema": REFERENCE_SCHEMA,
        "camera_pose_reference_sha256": reference_sha256,
        "camera_metadata_member": candidate["camera_metadata"]["member"],
        "camera_metadata_sha256": candidate["camera_metadata"]["sha256"],
        "input_member": candidate["input"]["member"],
        "input_sha256": candidate["input"]["sha256"],
        "input_source_bytes": candidate["input"]["bytes"],
        "source_extrinsic": candidate["input"]["extrinsic"],
        "target_camera": candidate["target_camera"],
        "target_extrinsic": candidate["target"]["extrinsic"],
        "target_member": candidate["target"]["member"],
        "target_relative_c2w": candidate["target"]["relative_camera_pose"],
        "target_sha256": candidate["target"]["sha256"],
        "target_source_bytes": candidate["target"]["bytes"],
    }
    metadata = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": MODALITY},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": candidate["split"],
            "sample_id": candidate["scene_id"],
            "uri": RAW_ARCHIVE_URI,
        },
        "media": {"input": _media("input"), "target": _media("target")},
        "reference": {
            "directory": "reference",
            "assets": [
                {
                    "path": REFERENCE_PATH,
                    "mime_type": "application/json",
                    "bytes": len(reference_bytes),
                    "sha256": reference_sha256,
                    "properties": {},
                }
            ],
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _expected_prompt() -> str:
    return PROMPT_TEXT


def _assert_media_contract(
    path: Path,
    role: str,
    expected_sha256: str,
    *,
    decode_media: bool,
) -> dict[str, Any]:
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"{role} video SHA-256 differs from the sealed inventory")
    probe = probe_mp4(path)
    if probe["has_audio"]:
        raise ValueError(f"{role} video unexpectedly contains audio")
    if probe["codec"] != VIDEO_CODEC:
        raise ValueError(f"{role} video codec mismatch: {probe['codec']}")
    if (probe["width"], probe["height"], probe["num_frames"]) != (
        WIDTH,
        HEIGHT,
        FRAME_COUNT,
    ):
        raise ValueError(f"{role} video geometry/frame count mismatch")
    if abs(float(probe["fps"]) - FPS) > 1e-9:
        raise ValueError(f"{role} video FPS mismatch")
    if abs(float(probe["duration_seconds"]) - DURATION_SECONDS) > 1e-9:
        raise ValueError(f"{role} video duration mismatch")
    if decode_media:
        assert_decodable(path)
    return probe


def validate_sample(
    directory: Path,
    *,
    expected_commit: str,
    expected_candidate: dict[str, Any] | None = None,
    decode_media: bool = True,
) -> dict[str, Any]:
    names = {path.name for path in directory.iterdir()}
    if names != ROOT_ENTRIES:
        raise ValueError(f"five-part contract mismatch: {sorted(names)}")
    validate_sample_directory(directory, expected_commit=expected_commit)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    expected_sample_id = (
        _sample_id(expected_candidate) if expected_candidate is not None else directory.name
    )
    validate_metadata(
        metadata,
        sample_id=expected_sample_id,
        expected_commit=expected_commit,
    )
    if expected_candidate is not None:
        expected_metadata = _expected_metadata(expected_candidate, expected_commit)
        if metadata != expected_metadata:
            raise ValueError(f"existing sample identity collision: {directory.name}")
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if prompt != _expected_prompt() + "\n":
        raise ValueError("Prompt does not match the natural-language RV2V contract")
    reference_path = directory / REFERENCE_PATH
    expected_reference_bytes = _serialized_reference(
        metadata["optional"]["target_camera"],
        metadata["optional"]["target_relative_c2w"],
    )
    if reference_path.read_bytes() != expected_reference_bytes:
        raise ValueError("camera-pose Reference differs from the sealed candidate")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if reference.get("schema_version") != REFERENCE_SCHEMA:
        raise ValueError("camera-pose Reference schema mismatch")
    if metadata["optional"]["camera_pose_reference_schema"] != REFERENCE_SCHEMA:
        raise ValueError("camera-pose Reference schema disagrees with Metadata")
    if reference.get("stationary") is not True:
        raise ValueError("camera-pose Reference must declare a stationary camera")
    if reference.get("target_camera") != metadata["optional"]["target_camera"]:
        raise ValueError("camera-pose Reference target disagrees with Metadata")
    if reference.get("camera_to_world") != metadata["optional"]["target_relative_c2w"]:
        raise ValueError("camera-pose Reference matrix disagrees with Metadata")
    asset = metadata["reference"]["assets"]
    if (
        len(asset) != 1
        or asset[0]["path"] != REFERENCE_PATH
        or asset[0]["mime_type"] != "application/json"
        or asset[0]["properties"]
    ):
        raise ValueError("sample must declare exactly the camera-pose JSON Reference")
    if metadata["optional"]["camera_pose_reference_sha256"] != asset[0]["sha256"]:
        raise ValueError("camera-pose Reference digest disagrees with Metadata")
    input_probe = _assert_media_contract(
        directory / "input_video.mp4",
        "input",
        metadata["optional"]["input_sha256"],
        decode_media=decode_media,
    )
    target_probe = _assert_media_contract(
        directory / "target_video.mp4",
        "target",
        metadata["optional"]["target_sha256"],
        decode_media=decode_media,
    )
    for role, probe in (("input", input_probe), ("target", target_probe)):
        declared = metadata["media"][role]
        for field in ("width", "height", "num_frames"):
            if probe[field] != declared[field]:
                raise ValueError(f"{role} {field} differs from metadata")
        if abs(float(probe["fps"]) - float(declared["fps"])) > 1e-9:
            raise ValueError(f"{role} FPS differs from metadata")
    if metadata["optional"]["input_sha256"] == metadata["optional"]["target_sha256"]:
        raise ValueError("Input and Target source videos are identical")
    return metadata


def _write_sample(
    candidate: dict[str, Any],
    input_video: Path,
    target_video: Path,
    output_root: Path,
    commit: str,
    decode_media: bool,
) -> tuple[str, Path]:
    sample_id = _sample_id(candidate)
    destination = output_root / sample_id
    if destination.exists():
        validate_sample(
            destination,
            expected_commit=commit,
            expected_candidate=candidate,
            decode_media=decode_media,
        )
        return "skipped", destination
    metadata = _expected_metadata(candidate, commit)
    prompt = _expected_prompt()
    reference_bytes = _reference_bytes(candidate)
    output_root.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=".task290-rv2v.", dir=output_root))
    temporary = staging_root / sample_id
    temporary.mkdir()
    try:
        shutil.copyfile(input_video, temporary / "input_video.mp4")
        shutil.copyfile(target_video, temporary / "target_video.mp4")
        reference_root = temporary / "reference"
        reference_root.mkdir()
        (temporary / REFERENCE_PATH).write_bytes(reference_bytes)
        (temporary / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(
            temporary,
            expected_commit=commit,
            expected_candidate=candidate,
            decode_media=decode_media,
        )
        os.rename(temporary, destination)
        staging_root.rmdir()
        return "written", destination
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise


def _select_candidates(
    candidates: list[dict[str, Any]],
    num_samples: int | None,
    ordinals: list[int] | None,
) -> list[dict[str, Any]]:
    if num_samples is not None and ordinals is not None:
        raise ValueError("num_samples and ordinals are mutually exclusive")
    if num_samples is not None and num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    limit = len(candidates) if num_samples is None else num_samples
    indexes = ordinals if ordinals is not None else list(range(min(len(candidates), limit)))
    invalid_index = any(index < 0 or index >= len(candidates) for index in indexes)
    if len(indexes) != len(set(indexes)) or invalid_index:
        raise ValueError("candidate ordinals must be unique and in range")
    return [candidates[index] for index in indexes]


def _verify_archive(archive: Path, verify_sha256: bool) -> None:
    observed_bytes = archive.stat().st_size
    if not verify_sha256:
        if observed_bytes <= 0:
            raise ValueError("non-formal test archive is empty")
        return
    if observed_bytes != RAW_ARCHIVE_BYTES:
        raise ValueError("local Raw archive byte count mismatch")
    if sha256_file(archive) != RAW_ARCHIVE_SHA256:
        raise ValueError("local Raw archive SHA-256 mismatch")


def _generate_pending(
    archive: Path,
    pending: list[dict[str, Any]],
    output_root: Path,
    commit: str,
    decode_media: bool,
) -> tuple[int, int]:
    candidates_by_scene: dict[str, list[dict[str, Any]]] = {}
    required_by_scene: dict[str, set[str]] = {}
    member_lookup: dict[str, tuple[str, str, dict[str, Any]]] = {}
    for candidate in pending:
        scene = candidate["scene_id"]
        candidates_by_scene.setdefault(scene, []).append(candidate)
        required_by_scene.setdefault(scene, set()).update(
            {SOURCE_CAMERA, candidate["target_camera"]}
        )
        for camera, record in (
            (SOURCE_CAMERA, candidate["input"]),
            (candidate["target_camera"], candidate["target"]),
        ):
            existing = member_lookup.setdefault(record["member"], (scene, camera, record))
            if existing != (scene, camera, record):
                raise ValueError(f"inventory member identity collision: {record['member']}")

    written = skipped = 0
    completed: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="task290-selected-") as cache_name:
        cache = Path(cache_name)
        extracted: dict[str, dict[str, Path]] = {}
        with tarfile.open(archive, mode="r|gz") as source:
            for member in source:
                match = member_lookup.get(member.name)
                if match is None:
                    continue
                scene, camera, record = match
                if scene in completed:
                    raise ValueError(
                        f"duplicate archive member after completed scene: {member.name}"
                    )
                scene_files = extracted.setdefault(scene, {})
                if camera in scene_files:
                    raise ValueError(f"duplicate selected archive member: {member.name}")
                if not member.isfile() or member.size != record["bytes"]:
                    raise ValueError(f"selected archive member size/type mismatch: {member.name}")
                scene_dir = cache / scene
                scene_dir.mkdir(parents=True, exist_ok=True)
                destination = scene_dir / f"{camera}.mp4"
                handle = source.extractfile(member)
                if handle is None:
                    raise ValueError(f"selected archive member is unreadable: {member.name}")
                with destination.open("wb") as output:
                    shutil.copyfileobj(handle, output, 8 * 1024 * 1024)
                if sha256_file(destination) != record["sha256"]:
                    raise ValueError(f"selected archive member SHA-256 mismatch: {member.name}")
                scene_files[camera] = destination
                if set(scene_files) == required_by_scene[scene]:
                    for candidate in candidates_by_scene[scene]:
                        status, _ = _write_sample(
                            candidate,
                            scene_files[SOURCE_CAMERA],
                            scene_files[candidate["target_camera"]],
                            output_root,
                            commit,
                            decode_media,
                        )
                        written += status == "written"
                        skipped += status == "skipped"
                    completed.add(scene)
                    shutil.rmtree(scene_dir)
                    del extracted[scene]
                if len(completed) == len(candidates_by_scene):
                    break
    if completed != set(candidates_by_scene):
        missing = sorted(set(candidates_by_scene) - completed)
        raise ValueError(f"selected source scenes were not fully extracted: {missing}")
    return written, skipped


def generate(
    inventory_path: Path,
    inventory_sha256: str,
    archive: Path,
    output_root: Path,
    commit: str,
    *,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    verify_archive_sha256: bool = True,
    decode_media: bool = True,
) -> dict[str, Any]:
    candidates = expand_candidates(load_inventory(inventory_path, inventory_sha256))
    selected = _select_candidates(candidates, num_samples, ordinals)
    pending = []
    skipped = 0
    for candidate in selected:
        destination = output_root / _sample_id(candidate)
        if destination.exists():
            validate_sample(
                destination,
                expected_commit=commit,
                expected_candidate=candidate,
                decode_media=decode_media,
            )
            skipped += 1
        else:
            pending.append(candidate)
    written = 0
    if pending:
        _verify_archive(archive, verify_archive_sha256)
        new_written, race_skipped = _generate_pending(
            archive, pending, output_root, commit, decode_media
        )
        written += new_written
        skipped += race_skipped
    return {
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "written": written,
        "skipped": skipped,
        "inventory_sha256": inventory_sha256,
        "output_root": str(output_root),
    }

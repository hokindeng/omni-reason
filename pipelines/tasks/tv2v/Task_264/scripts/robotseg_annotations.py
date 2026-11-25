#!/usr/bin/env python3
"""Version-bound RobotSeg annotation inventory for Task 264.

The frozen artifact is the exact ``binary-mask.mp4`` consumed by Method F.
It is copied byte-for-byte; formal Validation and Full generation never rerun
RobotSeg and therefore reproduce from one immutable annotation identity.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any

INVENTORY_SCHEMA = "task264-robotseg-annotation-inventory/2"
ENTRY_SCHEMA = "task264-robotseg-annotation/2"
ROBOTSEG_COMMIT = "dafb8c0d507276e2f96d2b07ac3661a7b3a41a5f"
CHECKPOINT_SHA256 = (
    "1384c38c4f313487a32503025d4566ac1d815f6be983199362fc4af19aaa06a2"
)
ANNOTATION_PREFIX = (
    "s3://__OMNI_RV2V_BUCKET__/evidence/Task_264_robot_masked_action_visualization/"
    "robotseg-annotations"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decoded_video_sha256(path: Path) -> str:
    """Hash a SHA-256 manifest of decoded RGB frames, not container bytes."""
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-pix_fmt",
            "rgb24",
            "-f",
            "framemd5",
            "-hash",
            "sha256",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"failed to decode {path}: {stderr.strip()}")
    return hashlib.sha256(result.stdout).hexdigest()


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def canonical_digest(value: dict[str, Any], digest_field: str) -> str:
    payload = dict(value)
    payload.pop(digest_field, None)
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def short_name(index: int, episode: dict[str, Any]) -> str:
    return (
        f"{index:03d}_{episode['lab']}-"
        f"{episode['episode_id'].split('+')[1]}-{episode['camera_serial']}"
    )


def s3parts(uri: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def validate_entry(
    entry: dict[str, Any], *, index: int, episode: dict[str, Any]
) -> None:
    expected_short = short_name(index, episode)
    if entry.get("schema_version") != ENTRY_SCHEMA:
        raise RuntimeError(f"annotation schema mismatch at index {index}")
    if entry.get("selection_index") != index or entry.get("selection_short") != expected_short:
        raise RuntimeError(f"annotation selection identity mismatch at index {index}")
    if entry.get("episode_id") != episode.get("episode_id"):
        raise RuntimeError(f"annotation episode identity mismatch at index {index}")
    if entry.get("frames") != int(episode["frames"]):
        raise RuntimeError(f"annotation frame-count mismatch at index {index}")
    source = entry.get("source_video")
    selected = episode["source_objects"]["video"]
    if not isinstance(source, dict) or (
        source.get("key") != selected.get("Key")
        or source.get("etag") != str(selected.get("ETag", "")).strip('"')
        or source.get("bytes") != int(selected.get("Size", -1))
    ):
        raise RuntimeError(f"annotation source-video mismatch at index {index}")
    artifact = entry.get("artifact")
    if not isinstance(artifact, dict):
        raise RuntimeError(f"annotation artifact missing at index {index}")
    if not is_sha256(artifact.get("sha256")):
        raise RuntimeError(f"annotation SHA-256 invalid at index {index}")
    if not isinstance(artifact.get("bytes"), int) or artifact["bytes"] <= 0:
        raise RuntimeError(f"annotation byte count invalid at index {index}")
    artifact_uri = str(artifact.get("s3_uri", ""))
    s3parts(artifact_uri)
    if not artifact_uri.startswith(f"{ANNOTATION_PREFIX}/objects/"):
        raise RuntimeError(f"annotation namespace mismatch at index {index}")
    expected_suffix = f"/{artifact['sha256'][:2]}/{artifact['sha256']}.mp4"
    if not artifact_uri.endswith(expected_suffix):
        raise RuntimeError(f"annotation content-address mismatch at index {index}")
    if not isinstance(artifact.get("version_id"), str) or not artifact["version_id"]:
        raise RuntimeError(f"annotation VersionId missing at index {index}")
    if entry.get("robotseg_commit") != ROBOTSEG_COMMIT:
        raise RuntimeError(f"RobotSeg commit drift at index {index}")
    if entry.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise RuntimeError(f"RobotSeg checkpoint drift at index {index}")
    if not is_sha256(entry.get("source_keep_decoded_sha256")):
        raise RuntimeError(f"annotation source decoded digest invalid at index {index}")
    decoded = entry.get("decoded_media")
    if not isinstance(decoded, dict) or decoded != {
        "frames": int(episode["frames"]),
        "width": 1280,
        "height": 720,
        "fps": 15.0,
    }:
        raise RuntimeError(f"annotation decoded-media mismatch at index {index}")
    if entry.get("entry_digest") != canonical_digest(entry, "entry_digest"):
        raise RuntimeError(f"annotation entry digest mismatch at index {index}")


def load_inventory(
    path: Path,
    *,
    selection: dict[str, Any],
    required_indices: list[int],
    expected_materializer_commit: str | None = None,
) -> dict[str, Any]:
    inventory = json.loads(path.read_text(encoding="utf-8"))
    if inventory.get("schema_version") != INVENTORY_SCHEMA:
        raise RuntimeError("unexpected RobotSeg annotation inventory schema")
    if inventory.get("selection_sha256") != sha256_from_json_file_data(selection):
        raise RuntimeError("RobotSeg annotation selection digest mismatch")
    entries = inventory.get("entries")
    if not isinstance(entries, list):
        raise RuntimeError("RobotSeg annotation entries must be a list")
    by_index: dict[int, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("selection_index"), int):
            raise RuntimeError("malformed RobotSeg annotation entry")
        index = entry["selection_index"]
        if index in by_index:
            raise RuntimeError(f"duplicate RobotSeg annotation index: {index}")
        if not 0 <= index < len(selection["episodes"]):
            raise RuntimeError(f"RobotSeg annotation index out of range: {index}")
        validate_entry(entry, index=index, episode=selection["episodes"][index])
        by_index[index] = entry
    if sorted(by_index) != sorted(required_indices):
        raise RuntimeError(
            "RobotSeg annotation inventory indices do not exactly match the formal run"
        )
    if inventory.get("indices") != sorted(by_index):
        raise RuntimeError("RobotSeg annotation inventory index order mismatch")
    materializer_commit = inventory.get("materializer_commit")
    if (
        not isinstance(materializer_commit, str)
        or len(materializer_commit) != 40
        or any(entry.get("materializer_commit") != materializer_commit for entry in entries)
    ):
        raise RuntimeError("RobotSeg annotation materializer commit mismatch")
    if (
        expected_materializer_commit is not None
        and materializer_commit != expected_materializer_commit
    ):
        raise RuntimeError("RobotSeg annotation does not bind the producing commit")
    if inventory.get("entry_count") != len(entries):
        raise RuntimeError("RobotSeg annotation entry count mismatch")
    if inventory.get("inventory_digest") != canonical_digest(
        inventory, "inventory_digest"
    ):
        raise RuntimeError("RobotSeg annotation inventory digest mismatch")
    inventory["entries_by_index"] = by_index
    return inventory


def sha256_from_json_file_data(value: dict[str, Any]) -> str:
    """Match the digest of the canonical selection files written by this task."""
    rendered = json.dumps(value, indent=2, sort_keys=True) + "\n"
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


class AnnotationStore:
    def __init__(
        self,
        inventory_path: Path,
        *,
        selection: dict[str, Any],
        required_indices: list[int],
        expected_materializer_commit: str,
    ):
        self.inventory_path = inventory_path
        self.inventory = load_inventory(
            inventory_path,
            selection=selection,
            required_indices=required_indices,
            expected_materializer_commit=expected_materializer_commit,
        )
        self.entries = self.inventory["entries_by_index"]
        self.inventory_digest = self.inventory["inventory_digest"]

    def install(
        self,
        index: int,
        episode: dict[str, Any],
        prepared: dict[str, Any],
        output: Path,
    ) -> dict[str, Any]:
        entry = self.entries[index]
        validate_entry(entry, index=index, episode=episode)
        observed_source = decoded_video_sha256(prepared["keep"])
        if observed_source != entry.get("source_keep_decoded_sha256"):
            raise RuntimeError(f"annotation source decoded-frame drift at index {index}")
        artifact = entry["artifact"]
        destination = output / "binary-mask.mp4"
        binding = output / "annotation.json"
        if output.exists():
            if {path.name for path in output.iterdir()} != {
                "binary-mask.mp4",
                "annotation.json",
            }:
                raise RuntimeError(f"annotation output collision at index {index}")
            if (
                destination.stat().st_size != artifact["bytes"]
                or sha256(destination) != artifact["sha256"]
            ):
                raise RuntimeError(f"local annotation identity drift at index {index}")
            observed_binding = json.loads(binding.read_text(encoding="utf-8"))
            if (
                observed_binding.get("inventory_digest") != self.inventory_digest
                or observed_binding.get("entry_digest") != entry["entry_digest"]
            ):
                raise RuntimeError(f"local annotation binding drift at index {index}")
            return entry
        bucket, key = s3parts(artifact["s3_uri"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=output.parent,
            prefix=f".{output.name}-annotation-",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        try:
            command = [
                "aws",
                "s3api",
                "get-object",
                "--bucket",
                bucket,
                "--key",
                key,
                "--version-id",
                artifact["version_id"],
                "--region",
                "us-east-2",
                str(temporary),
            ]
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            if temporary.stat().st_size != artifact["bytes"]:
                raise RuntimeError(f"annotation byte-count mismatch at index {index}")
            if sha256(temporary) != artifact["sha256"]:
                raise RuntimeError(f"annotation readback SHA-256 mismatch at index {index}")
            output.mkdir(exist_ok=False)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        atomic_json(
            binding,
            {
                "schema_version": ENTRY_SCHEMA,
                "inventory_digest": self.inventory_digest,
                "entry_digest": entry["entry_digest"],
                "selection_index": index,
                "artifact": artifact,
            },
        )
        return entry


def install_local_artifact(source: Path, output: Path) -> None:
    """Test/development helper that preserves the artifact byte-for-byte."""
    output.mkdir(parents=True, exist_ok=False)
    try:
        os.link(source, output / "binary-mask.mp4")
    except OSError:
        shutil.copy2(source, output / "binary-mask.mp4")

"""Deterministic Task 276 sample orchestration."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata
from .media import mask_nonzero_counts, probe_video, validate_aligned_pair, validate_triplet

from .config import (
    DATASET_NAME,
    FPS,
    FRAMES,
    HEIGHT,
    HF_REVISION,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_PREFIX,
    TASK,
    TASK_ID,
    TASK_NAME,
    VITEX_LICENSE,
    VITEX_TARGET_PROVENANCE,
    VTE_RAW_PREFIX,
    WIDTH,
)


def sample_id(ordinal: int) -> str:
    """Return the one-based canonical sample identifier."""
    if ordinal < 1:
        raise ValueError("ordinal must be one-based")
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def prompt_for(record: dict[str, Any]) -> str:
    """Return the canonical natural-language edit instruction."""
    return (
        f'Replace the visible text content "{record["source_text"]}" with the literal text content '
        f'"{record["target_text"]}"; preserve all other visual content, motion, and timing.'
    )


def optional_for(record: dict[str, Any]) -> dict[str, Any]:
    """Return stable task-specific logical identity facts."""
    source_kind = record.get("source_kind", "vitex")
    if source_kind == "vitex":
        source_id = record["source_id"] if "source_id" in record else record["id"]
        revision = record.get("revision", HF_REVISION)
        license_name = record.get("license", VITEX_LICENSE)
        target_provenance = record.get("target_provenance", VITEX_TARGET_PROVENANCE)
    elif source_kind == "vte-bench":
        source_id = record["source_id"]
        revision = record["revision"]
        license_name = record["license"]
        target_provenance = record["target_provenance"]
    else:
        raise ValueError(f"unsupported source_kind: {source_kind!r}")
    return {
        "source_kind": source_kind,
        "source_id": source_id,
        "source_text": record["source_text"],
        "target_text": record["target_text"],
        "mask_sha256": record["mask_sha256"],
        "upstream_revision": revision,
        "license": license_name,
        "target_provenance": target_provenance,
    }


def _media_item(record: dict[str, Any], role: str) -> dict[str, Any]:
    source_kind = record.get("source_kind", "vitex")
    if source_kind == "vitex":
        return {
            "file": f"{role}_video.mp4",
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "num_frames": FRAMES,
        }
    if source_kind != "vte-bench":
        raise ValueError(f"unsupported source_kind: {source_kind!r}")
    facts = record["media"][role]
    fps_text = str(facts["fps"])
    numerator, separator, denominator = fps_text.partition("/")
    fps = int(numerator) / int(denominator) if separator else float(numerator)
    if fps.is_integer():
        fps = int(fps)
    return {
        "file": f"{role}_video.mp4",
        "width": int(facts["width"]),
        "height": int(facts["height"]),
        "fps": fps,
        "num_frames": int(facts["num_frames"]),
    }


def metadata_for(record: dict[str, Any], commit: str) -> dict[str, Any]:
    """Construct canonical Metadata 1.2 for one released pair."""
    identifier = sample_id(int(record["ordinal"]))
    source_kind = record.get("source_kind", "vitex")
    if source_kind == "vitex":
        source = {
            "dataset": record.get("dataset_name", DATASET_NAME),
            "split": record.get("split", "train"),
            "sample_id": record["source_id"] if "source_id" in record else record["id"],
            "uri": RAW_PREFIX + "train/" + record["file_name"],
        }
    elif source_kind == "vte-bench":
        source = {
            "dataset": record["dataset_name"],
            "split": record["split"],
            "sample_id": record["source_id"],
            "uri": VTE_RAW_PREFIX + record["input_path"],
        }
    else:
        raise ValueError(f"unsupported source_kind: {source_kind!r}")
    optional = optional_for(record)
    metadata = {
        "schema_version": "1.2",
        "sample_id": identifier,
        "task": dict(TASK),
        "source": source,
        "media": {
            "input": _media_item(record, "input"),
            "target": _media_item(record, "target"),
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=identifier, expected_commit=commit, require_1_2=True)
    return metadata


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _secure_regular_file(root: Path, path: Path, label: str) -> tuple[int, int, int]:
    """Reject symlinks and require every path component to remain below root."""
    try:
        root_mode = root.lstat().st_mode
        if stat.S_ISLNK(root_mode) or not stat.S_ISDIR(root_mode):
            raise ValueError(f"{label} root must be a real directory, not a symlink")
        relative = path.relative_to(root)
    except (OSError, ValueError) as error:
        if isinstance(error, ValueError) and "symlink" in str(error):
            raise
        raise ValueError(f"{label} escapes its root") from error
    current = root
    for component in relative.parts[:-1]:
        current = current / component
        try:
            mode = current.lstat().st_mode
        except OSError as error:
            raise ValueError(f"{label} parent is unavailable") from error
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            raise ValueError(f"{label} parent must be a real directory, not a symlink")
    try:
        info = path.lstat()
    except OSError as error:
        raise ValueError(f"{label} is unavailable") from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{label} must be a regular file, not a symlink")
    return info.st_dev, info.st_ino, info.st_size


def _stable_sha256(root: Path, path: Path, label: str) -> str:
    before = _secure_regular_file(root, path, label)
    digest = sha256_file(path)
    after = _secure_regular_file(root, path, label)
    if before != after:
        raise ValueError(f"{label} changed while hashing")
    return digest


def _asset_paths(raw_root: Path, record: dict[str, Any]) -> tuple[Path, Path, Path]:
    source_kind = record.get("source_kind", "vitex")
    if source_kind == "vitex":
        train = raw_root / "train"
        return train / record["file_name"], train / record["edited_video"], train / record["mask_video"]
    if source_kind == "vte-bench":
        return (
            raw_root / record["input_path"],
            raw_root / record["target_path"],
            raw_root / record["mask_path"],
        )
    raise ValueError(f"unsupported source_kind: {source_kind!r}")


def _validate_source_triplet(
    record: dict[str, Any], input_path: Path, target_path: Path, mask_path: Path
) -> None:
    source_kind = record.get("source_kind", "vitex")
    if source_kind == "vitex":
        counts = mask_nonzero_counts(mask_path)
        validate_triplet(
            probe_video(input_path),
            probe_video(target_path),
            probe_video(mask_path),
            mask_nonempty=any(counts),
        )
        return
    if source_kind != "vte-bench":
        raise ValueError(f"unsupported source_kind: {source_kind!r}")
    decision = validate_aligned_pair(
        input_path,
        target_path,
        mask_path,
        record["source_text"],
        record["target_text"],
    )
    decision_record = decision.record()
    if decision_record["result"] != "PASS" or decision_record["reason_codes"]:
        raise ValueError("VTE source media no longer satisfies the aligned-pair contract")
    actual_hashes = (
        decision_record["input_sha256"],
        decision_record["target_sha256"],
        decision_record["mask_sha256"],
    )
    expected_hashes = (
        record["input_sha256"],
        record["target_sha256"],
        record["mask_sha256"],
    )
    if actual_hashes != expected_hashes or decision_record["media"] != record["media"]:
        raise ValueError("VTE source media decision drift")


def _validate_existing(destination: Path, record: dict[str, Any], commit: str) -> None:
    expected_files = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    try:
        destination_mode = destination.lstat().st_mode
    except OSError as error:
        raise ValueError(f"existing sample is unavailable: {destination.name}") from error
    if stat.S_ISLNK(destination_mode) or not stat.S_ISDIR(destination_mode):
        raise ValueError(f"existing sample directory must not be a symlink: {destination.name}")
    entries = tuple(destination.iterdir())
    if {path.name for path in entries} != expected_files:
        raise ValueError(f"existing sample four-file contract mismatch: {destination.name}")
    for path in entries:
        _secure_regular_file(destination, path, f"existing sample {path.name}")
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=destination.name, expected_commit=commit, require_1_2=True)
    expected = metadata_for(record, commit)
    if metadata != expected:
        raise ValueError(f"existing sample identity collision: {destination.name}")
    if (destination / "prompt.txt").read_text(encoding="utf-8") != prompt_for(record) + "\n":
        raise ValueError(f"existing Prompt collision: {destination.name}")
    if _stable_sha256(destination, destination / "input_video.mp4", "existing Input") != record["input_sha256"]:
        raise ValueError(f"existing Input hash mismatch: {destination.name}")
    if _stable_sha256(destination, destination / "target_video.mp4", "existing Target") != record["target_sha256"]:
        raise ValueError(f"existing Target hash mismatch: {destination.name}")


def generate(
    records: list[dict[str, Any]],
    raw_root: Path,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
) -> dict[str, int]:
    """Write the deterministic first-N released pairs without overwrite."""
    if num_samples is not None and num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    selected = records[: num_samples if num_samples is not None else len(records)]
    processed = skipped = 0
    for record in selected:
        destination = output_root / sample_id(int(record["ordinal"]))
        if destination.exists():
            _validate_existing(destination, record, commit)
            skipped += 1
            continue
        input_path, target_path, mask_path = _asset_paths(raw_root, record)
        for path, field in ((input_path, "input_sha256"), (target_path, "target_sha256"), (mask_path, "mask_sha256")):
            if _stable_sha256(raw_root, path, f"source {field}") != record[field]:
                raise ValueError(f"source hash mismatch: {path}")
        _validate_source_triplet(record, input_path, target_path, mask_path)
        output_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=output_root))
        try:
            shutil.copyfile(input_path, temporary / "input_video.mp4")
            shutil.copyfile(target_path, temporary / "target_video.mp4")
            (temporary / "prompt.txt").write_text(prompt_for(record) + "\n", encoding="utf-8")
            (temporary / "metadata.json").write_text(
                json.dumps(metadata_for(record, commit), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            if sha256_file(temporary / "input_video.mp4") != record["input_sha256"]:
                raise ValueError("written Input hash mismatch")
            if sha256_file(temporary / "target_video.mp4") != record["target_sha256"]:
                raise ValueError("written Target hash mismatch")
            os.rename(temporary, destination)
            processed += 1
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    return {"selected": len(selected), "processed": processed, "skipped": skipped}

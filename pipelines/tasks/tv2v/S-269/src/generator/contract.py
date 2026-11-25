"""Task 30 metadata writer and task-specific four-file validation."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable


CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
TOP_LEVEL_ORDER = [
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
]
TASK = {"id": "S-269", "name": "temporal_rewrite", "modality": "v2v"}
PIPELINE_NAME = "calvin_temporal_rewrite_generator"
PIPELINE_VERSION = "1.4.1"
SUPPORTED_PIPELINE_VERSIONS = {
    "1.0.0",
    "1.1.0",
    "1.2.0",
    "1.3.0",
    "1.3.1",
    "1.3.2",
    "1.3.3",
    "1.4.0",
    PIPELINE_VERSION,
}
RAW_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_30_temporal_rewrite/calvin/task_D_D.zip"
RAW_VERSION_ID = "bUSJNlKRvYMG_hho35pQ40Ayv02q0wga"
RAW_ETAG = '"ce3ba3f34a15427e4e27e18c7bf4fc46-5287"'
RAW_BYTES = 177_379_436_142
RAW_LAST_MODIFIED = "2026-07-12T10:53:57+00:00"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
SAMPLE_ID = re.compile(r"^S-269_temporal_rewrite_[0-9]{9}$")


def raw_source_record() -> dict[str, Any]:
    return {
        "uri": RAW_URI,
        "version_id": RAW_VERSION_ID,
        "etag": RAW_ETAG,
        "bytes": RAW_BYTES,
        "last_modified": RAW_LAST_MODIFIED,
    }


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(canonical_json(logical_identity).encode("utf-8")).hexdigest()


def action_order_signature(
    source_order: Iterable[str], target_order: Iterable[str]
) -> str:
    """Return the cohort-level semantic identity for one temporal rewrite.

    Raw segment IDs and scene contexts intentionally do not participate.  Once
    one candidate with an exact Input/Target action ordering is accepted, later
    Raw or scene realizations of the same ordering are semantic duplicates.
    """
    source = tuple(str(task) for task in source_order)
    target = tuple(str(task) for task in target_order)
    if (
        len(source) < 2
        or len(source) != len(target)
        or len(set(source)) != len(source)
        or set(source) != set(target)
        or source == target
    ):
        raise ValueError("action-order signature requires one non-identity permutation")
    logical_identity = {
        "source_order": list(source),
        "target_order": list(target),
    }
    return hashlib.sha256(
        canonical_json(logical_identity).encode("utf-8")
    ).hexdigest()


def prompt_for_orders(source_order: Iterable[str], target_order: Iterable[str]) -> str:
    source = tuple(str(task) for task in source_order)
    target = tuple(str(task) for task in target_order)
    if len(source) < 2 or len(source) != len(target):
        raise ValueError("Task 30 prompt requires equal orders with at least two tasks")
    if len(set(source)) != len(source) or set(source) != set(target) or source == target:
        raise ValueError("Task 30 prompt requires one non-identity permutation")
    if len(source) == 2 and target == tuple(reversed(source)):
        readable_a = source[0].replace("_", " ")
        readable_b = source[1].replace("_", " ")
        return (
            "Recreate the same robot actions and scene from the input, but reverse "
            f"their temporal order: perform {readable_b} completely before "
            f"{readable_a}. Keep the initial state, camera, objects, and all other "
            "physical behavior unchanged.\n"
        )
    readable_target = " → ".join(task.replace("_", " ") for task in target)
    return (
        "Recreate the same robot actions and scene from the input, but change "
        f"their temporal order to: {readable_target}. Complete each action in "
        "that exact order. Keep the initial state, camera, objects, and all other "
        "physical behavior unchanged.\n"
    )


def prompt_for_tasks(task_a: str, task_b: str) -> str:
    return prompt_for_orders((task_a, task_b), (task_b, task_a))


def _media_record(role: str, probe: dict[str, Any]) -> dict[str, Any]:
    return {
        "file": f"{role}_video.mp4",
        "width": int(probe["width"]),
        "height": int(probe["height"]),
        "fps": float(probe["fps"]),
        "num_frames": int(probe["num_frames"]),
    }


def build_metadata(
    *,
    sample_id: str,
    source_split: str,
    candidate_id: str,
    input_probe: dict[str, Any],
    target_probe: dict[str, Any],
    pipeline_commit: str,
    optional: dict[str, Any],
) -> dict[str, Any]:
    supplied_raw = optional.get("raw_source")
    if supplied_raw is not None and supplied_raw != raw_source_record():
        raise ValueError("optional.raw_source differs from the pinned CALVIN D_D Raw")
    optional = dict(optional)
    rewrite = optional.get("temporal_rewrite")
    if isinstance(rewrite, dict):
        rewrite = dict(rewrite)
        expected_signature = action_order_signature(
            rewrite.get("source_order", ()), rewrite.get("target_order", ())
        )
        supplied_signature = rewrite.get("semantic_order_signature_sha256")
        if supplied_signature not in (None, expected_signature):
            raise ValueError("semantic action-order signature does not match declared orders")
        rewrite["semantic_order_signature_sha256"] = expected_signature
        optional["temporal_rewrite"] = rewrite
    optional = {"raw_source": raw_source_record(), **optional}
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": dict(TASK),
        "source": {
            "dataset": "CALVIN Task D_D",
            "split": source_split,
            "sample_id": candidate_id,
            "uri": RAW_URI,
        },
        "media": {
            "input": _media_record("input", input_probe),
            "target": _media_record("target", target_probe),
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=pipeline_commit)
    return metadata


def _require_exact_keys(
    value: Any, keys: list[str], *, field: str
) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"metadata.{field} must use fields in order: {', '.join(keys)}")
    return value


def validate_metadata(
    metadata: dict[str, Any],
    *,
    sample_id: str | None = None,
    expected_commit: str | None = None,
    require_1_2: bool = False,
    canonical_order: bool = True,
) -> None:
    del require_1_2
    if not canonical_order:
        raise ValueError("Task 30 metadata requires canonical presentation order")
    if not isinstance(metadata, dict) or list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical Metadata 1.2 top-level fields")
    if metadata["schema_version"] != "1.2":
        raise ValueError("new Task 30 generation requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal the sample directory")
    if not isinstance(metadata["sample_id"], str) or not SAMPLE_ID.fullmatch(
        metadata["sample_id"]
    ):
        raise ValueError("metadata.sample_id is not canonical for Task 30")
    if metadata["task"] != TASK:
        raise ValueError("metadata.task does not match Task 30")

    source = _require_exact_keys(
        metadata["source"], ["dataset", "split", "sample_id", "uri"], field="source"
    )
    if source["dataset"] != "CALVIN Task D_D" or source["uri"] != RAW_URI:
        raise ValueError("metadata source must bind the canonical CALVIN D_D Raw object")
    if source["split"] not in {"training", "validation"}:
        raise ValueError("metadata.source.split must be training or validation")
    if not all(isinstance(source[key], str) and source[key] for key in source):
        raise ValueError("metadata.source fields must be non-empty strings")

    media = _require_exact_keys(metadata["media"], ["input", "target"], field="media")
    for role in ("input", "target"):
        item = _require_exact_keys(
            media[role],
            ["file", "width", "height", "fps", "num_frames"],
            field=f"media.{role}",
        )
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        if any(float(item[key]) <= 0 for key in ("width", "height", "fps", "num_frames")):
            raise ValueError(f"metadata.media.{role} values must be positive")

    pipeline = _require_exact_keys(
        metadata["pipeline"], ["name", "version", "commit"], field="pipeline"
    )
    if (
        pipeline["name"] != PIPELINE_NAME
        or pipeline["version"] not in SUPPORTED_PIPELINE_VERSIONS
    ):
        raise ValueError("metadata pipeline identity does not match Task 30")
    commit = pipeline["commit"]
    if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
        raise ValueError("metadata.pipeline.commit must be a full lowercase Git SHA")
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("metadata.pipeline.commit does not match the producing commit")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    raw_source = metadata["optional"].get("raw_source")
    if raw_source != raw_source_record():
        raise ValueError("metadata must bind the exact immutable CALVIN D_D Raw object")
    rewrite = metadata["optional"].get("temporal_rewrite")
    if not isinstance(rewrite, dict):
        raise ValueError("metadata.optional.temporal_rewrite is required")
    source_order = rewrite.get("source_order")
    target_order = rewrite.get("target_order")
    if not (
        isinstance(source_order, list)
        and len(source_order) >= 2
        and all(isinstance(task, str) and task for task in source_order)
        and len(set(source_order)) == len(source_order)
        and isinstance(target_order, list)
        and len(target_order) == len(source_order)
        and all(isinstance(task, str) and task for task in target_order)
        and set(target_order) == set(source_order)
        and target_order != source_order
    ):
        raise ValueError("metadata must declare one non-identity task permutation")
    if rewrite.get("relationship") != "independent":
        raise ValueError("formal Task 30 output is limited to independent task sets")
    actions_per_video = rewrite.get("actions_per_video")
    if actions_per_video is not None and actions_per_video != len(source_order):
        raise ValueError("actions_per_video must equal the declared order length")
    oracle = rewrite.get("oracle")
    if not isinstance(oracle, dict) or oracle.get("valid") is not True:
        raise ValueError("metadata must contain a passing CALVIN oracle pair audit")
    if oracle.get("input", {}).get("order") != source_order:
        raise ValueError("oracle input order disagrees with temporal_rewrite")
    if oracle.get("target", {}).get("order") != target_order:
        raise ValueError("oracle target order disagrees with temporal_rewrite")
    expected_semantic_signature = action_order_signature(source_order, target_order)
    observed_semantic_signature = rewrite.get("semantic_order_signature_sha256")
    if observed_semantic_signature is not None and (
        not isinstance(observed_semantic_signature, str)
        or not FINGERPRINT.fullmatch(observed_semantic_signature)
        or observed_semantic_signature != expected_semantic_signature
    ):
        raise ValueError("semantic action-order signature does not match declared orders")
    if pipeline["version"] == PIPELINE_VERSION and (
        observed_semantic_signature != expected_semantic_signature
    ):
        raise ValueError("current pipeline metadata requires semantic action-order signature")

    identity = _require_exact_keys(
        metadata["identity"], ["sample_fingerprint"], field="identity"
    )
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint does not match task/source/optional")


def _parse_fraction(value: str) -> float:
    numerator, denominator = value.split("/", 1)
    return float(numerator) / float(denominator)


def probe_video(path: str | Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,pix_fmt,width,height,r_frame_rate,nb_frames",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    payload = json.loads(result.stdout)
    if len(payload.get("streams", [])) != 1:
        raise ValueError(f"expected exactly one media stream: {path}")
    stream = payload["streams"][0]
    if stream.get("codec_type") != "video":
        raise ValueError(f"expected the only media stream to be video: {path}")
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _parse_fraction(stream["r_frame_rate"]),
        "num_frames": int(stream["nb_frames"]),
        "codec_name": str(stream["codec_name"]),
        "pix_fmt": str(stream["pix_fmt"]),
        "duration": float(payload["format"]["duration"]),
    }


def validate_sample(
    sample_dir: str | Path,
    *,
    expected_commit: str | None = None,
    probe_media: bool = True,
) -> dict[str, Any]:
    root = Path(sample_dir)
    observed = {item.name for item in root.iterdir()}
    if observed != CANONICAL_FILES:
        raise ValueError(
            f"sample must contain exactly four canonical files; observed={sorted(observed)}"
        )
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=root.name, expected_commit=expected_commit)
    rewrite = metadata["optional"]["temporal_rewrite"]
    expected_prompt = prompt_for_orders(
        rewrite["source_order"], rewrite["target_order"]
    )
    prompt = (root / "prompt.txt").read_text(encoding="utf-8")
    if prompt != expected_prompt:
        raise ValueError("prompt does not exactly match the declared temporal rewrite")

    probes: dict[str, dict[str, Any]] = {}
    if probe_media:
        for role in ("input", "target"):
            probe = probe_video(root / f"{role}_video.mp4")
            probes[role] = probe
            declared = metadata["media"][role]
            for field in ("width", "height", "num_frames"):
                if int(probe[field]) != int(declared[field]):
                    raise ValueError(f"{role} {field} disagrees with metadata")
            if abs(float(probe["fps"]) - float(declared["fps"])) > 1e-6:
                raise ValueError(f"{role} fps disagrees with metadata")
            if probe["codec_name"] != "h264" or probe["pix_fmt"] != "yuv420p":
                raise ValueError(f"{role} must be H.264 yuv420p")
        if probes["input"]["num_frames"] != probes["target"]["num_frames"]:
            raise ValueError("paired videos must have equal frame counts")
        if (
            probes["input"]["width"],
            probes["input"]["height"],
            probes["input"]["fps"],
        ) != (
            probes["target"]["width"],
            probes["target"]["height"],
            probes["target"]["fps"],
        ):
            raise ValueError("paired videos must have equal geometry and FPS")
    return {
        "sample_id": root.name,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "valid": True,
        "media": probes,
    }


def validate_metadata_set(
    paths: Iterable[str | Path], *, expected_commit: str
) -> dict[str, Any]:
    count = 0
    fingerprints: set[str] = set()
    semantic_owners: dict[str, str] = {}
    for item in paths:
        path = Path(item)
        metadata = json.loads(path.read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=path.parent.name if path.name == "metadata.json" else None,
            expected_commit=expected_commit,
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError("metadata set contains duplicate sample fingerprints")
        fingerprints.add(fingerprint)
        rewrite = metadata["optional"]["temporal_rewrite"]
        signature = action_order_signature(
            rewrite["source_order"], rewrite["target_order"]
        )
        prior = semantic_owners.get(signature)
        if prior is not None:
            raise ValueError(
                "metadata set contains duplicate action-order semantic signature: "
                f"{prior}, {metadata['sample_id']}"
            )
        semantic_owners[signature] = metadata["sample_id"]
        count += 1
    if count == 0:
        raise ValueError("metadata set is empty")
    return {"metadata_count": count, "expected_commit": expected_commit, "valid": True}


def assert_clean_worktree(repository_root: str | Path) -> None:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repository_root),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.stdout:
        raise ValueError("formal Validation/Full generation requires a clean worktree")


def resolve_clean_commit(repository_root: str | Path) -> str:
    assert_clean_worktree(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def publish_staged_sample(
    staged_dir: str | Path,
    output_root: str | Path,
    *,
    expected_commit: str,
) -> Path:
    staged = Path(staged_dir)
    output = Path(output_root)
    destination = output / staged.name
    validate_sample(staged, expected_commit=expected_commit)
    output.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing sample: {destination}")
    staged.rename(destination)
    return destination

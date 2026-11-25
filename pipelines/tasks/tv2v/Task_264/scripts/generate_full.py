#!/usr/bin/env python3
"""Resumable Task264 Full generation and create-only S3 publication."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TEACHER_CODE = TASK_ROOT / "scripts" / "teacher"
DEFAULT_TEACHER_ROOT = Path("/data/task261")
TASK_ID = "Task_264"
TASK_NAME = "robot_masked_action_visualization"
sys.path.insert(0, str(TASK_ROOT))
from core.base import resolve_clean_commit, validate_metadata  # noqa: E402
from package_validation import (  # noqa: E402
    PROMPT,
    canonical_metadata,
    probe,
    source_head,
)
from robotseg_annotations import AnnotationStore  # noqa: E402
from teacher_workers import TeacherWorkers  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(command: list[str], **kwargs):
    return subprocess.run(command, check=True, **kwargs)


def s3parts(uri: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def aws_json(args: list[str]) -> dict[str, Any]:
    result = run(
        ["aws", *args, "--region", "us-east-2", "--output", "json"],
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout or "{}")


def head_optional(bucket: str, key: str) -> dict[str, Any] | None:
    result = subprocess.run(
        [
            "aws",
            "s3api",
            "head-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--region",
            "us-east-2",
            "--output",
            "json",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return json.loads(result.stdout)
    if any(token in result.stderr for token in ("404", "Not Found", "NoSuchKey")):
        return None
    raise RuntimeError(
        f"head-object failed s3://{bucket}/{key}: {result.stderr.strip()}"
    )


def verify_remote(
    path: Path,
    bucket: str,
    key: str,
    *,
    digest: str | None = None,
    head: dict[str, Any] | None = None,
) -> dict[str, Any]:
    digest = digest or sha256(path)
    head = head if head is not None else head_optional(bucket, key)
    if head is None:
        raise RuntimeError(f"missing remote object s3://{bucket}/{key}")
    if (
        int(head["ContentLength"]) != path.stat().st_size
        or head.get("Metadata", {}).get("sha256") != digest
    ):
        raise RuntimeError(f"remote identity mismatch s3://{bucket}/{key}")
    with tempfile.NamedTemporaryFile(
        prefix="task264-readback-", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        aws_json(
            ["s3api", "get-object", "--bucket", bucket, "--key", key, str(temporary)]
        )
        if sha256(temporary) != digest:
            raise RuntimeError(f"remote readback mismatch s3://{bucket}/{key}")
    finally:
        temporary.unlink(missing_ok=True)
    version = head.get("VersionId")
    if not isinstance(version, str) or not version:
        raise RuntimeError(f"unversioned destination s3://{bucket}/{key}")
    return {
        "key": key,
        "version_id": version,
        "etag": str(head["ETag"]).strip('"'),
        "bytes": int(head["ContentLength"]),
        "sha256": digest,
    }


def put_create_only(path: Path, uri: str) -> dict[str, Any]:
    bucket, key = s3parts(uri)
    existing = head_optional(bucket, key)
    if existing is not None:
        return verify_remote(path, bucket, key, head=existing)
    digest = sha256(path)
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    result = subprocess.run(
        [
            "aws",
            "s3api",
            "put-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--body",
            str(path),
            "--region",
            "us-east-2",
            "--server-side-encryption",
            "AES256",
            "--checksum-algorithm",
            "SHA256",
            "--content-type",
            content_type,
            "--metadata",
            f"sha256={digest}",
            "--if-none-match",
            "*",
            "--output",
            "json",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode and "PreconditionFailed" not in result.stderr:
        raise RuntimeError(f"put-object failed {uri}: {result.stderr.strip()}")
    return verify_remote(path, bucket, key, digest=digest)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def atomic_metadata(path: Path, value: dict[str, Any]) -> None:
    """Atomically write Metadata 1.2 without reordering canonical JSON keys."""
    sample_id = value.get("sample_id")
    pipeline = value.get("pipeline")
    expected_commit = pipeline.get("commit") if isinstance(pipeline, dict) else None
    validate_metadata(
        value,
        sample_id=sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    written = json.loads(temporary.read_text(encoding="utf-8"))
    validate_metadata(
        written,
        sample_id=sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    temporary.replace(path)


class CheckpointPublisher:
    """Overlap one immutable checkpoint readback with the next compute stage."""

    def __init__(self, run_root: Path, durable_prefix: str | None):
        self.run_root = run_root
        self.durable_prefix = durable_prefix
        self.executor = (
            ThreadPoolExecutor(max_workers=1) if durable_prefix is not None else None
        )
        self.pending: Future | None = None

    def flush(self) -> None:
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def publish(self, path: Path, state: dict[str, Any]) -> None:
        self.flush()
        if self.executor is None or self.durable_prefix is None:
            return
        digest = sha256(path)
        stage = str(state.get("state", "unknown")).replace("/", "_")
        snapshot = (
            self.run_root
            / "durable-checkpoints"
            / state["short"]
            / f"{stage}-{digest[:16]}.json"
        )
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if snapshot.exists():
            if sha256(snapshot) != digest:
                raise RuntimeError(f"checkpoint snapshot collision: {snapshot}")
        else:
            os.link(path, snapshot)
        uri = (
            f"{self.durable_prefix.rstrip('/')}/checkpoints/{state['short']}/"
            f"{snapshot.name}"
        )
        self.pending = self.executor.submit(put_create_only, snapshot, uri)

    def close(self) -> None:
        try:
            self.flush()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)


def short_name(index: int, episode: dict[str, Any]) -> str:
    return f"{index:03d}_{episode['lab']}-{episode['episode_id'].split('+')[1]}-{episode['camera_serial']}"


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def prepare_run_root(
    run_root: Path,
    selection_path: Path,
    summary_path: Path,
    robotseg_inventory_path: Path,
    producing_commit: str,
) -> None:
    identity = {
        "schema_version": "task264-full-run-identity/1",
        "producing_commit": producing_commit,
        "selection_sha256": sha256(selection_path),
        "selection_summary_sha256": sha256(summary_path),
        "robotseg_inventory_sha256": sha256(robotseg_inventory_path),
    }
    identity_path = run_root / "run-identity.json"
    if run_root.exists():
        if (
            not identity_path.exists()
            or json.loads(identity_path.read_text()) != identity
        ):
            raise RuntimeError(f"run-root identity drift: {run_root}")
        return
    run_root.mkdir(parents=True)
    shutil.copy2(selection_path, run_root / "selection.json")
    shutil.copy2(summary_path, run_root / "selection-summary.json")
    shutil.copy2(robotseg_inventory_path, run_root / "robotseg-inventory.json")
    code = run_root / "code"
    code.mkdir()
    for name in (
        "run_episode.py",
        "run_robotseg_method_f.py",
        "run_genesis_parts.py",
        "run_method_f.py",
    ):
        shutil.copy2(TEACHER_CODE / name, code / name)
    shutil.copy2(TASK_ROOT / "scripts" / "teacher_workers.py", code / "teacher_workers.py")
    shutil.copy2(
        TASK_ROOT / "scripts" / "robotseg_annotations.py",
        code / "robotseg_annotations.py",
    )
    shutil.copy2(TASK_ROOT / "scripts" / "build_full_selection.py", code / "select.py")
    atomic_json(identity_path, identity)


def load_driver(
    run_root: Path,
    teacher_root: Path,
    selection: dict[str, Any],
    durable_prefix: str | None,
):
    source = run_root / "code" / "run_episode.py"
    spec = importlib.util.spec_from_file_location("task264_full_teacher_driver", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {source}")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.BASE = teacher_root
    driver.ROOT = run_root
    driver.SEL = selection
    driver.PANDA = (
        teacher_root
        / "third_party/droid-33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/robot_ik/franka/panda.xml"
    )
    driver.ROBOTIQ = teacher_root / "urdf-projection/assets/robotiq_arg2f_85_model.urdf"

    checkpoint_publisher = CheckpointPublisher(run_root, durable_prefix)

    def checkpoint(path: Path, state: dict[str, Any]) -> None:
        state = dict(state)
        state["uploaded"] = False
        state["external_writes"] = bool(durable_prefix)
        atomic_json(path, state)
        checkpoint_publisher.publish(path, state)

    driver.checkpoint = checkpoint
    driver.upload_one = lambda *args, **kwargs: None
    driver.upload_tree = lambda *args, **kwargs: None
    driver.flush_checkpoints = checkpoint_publisher.flush
    driver.close_checkpoint_publisher = checkpoint_publisher.close
    return driver


def package_sample(
    run_root: Path, index: int, episode: dict[str, Any], producing_commit: str
) -> tuple[Path, dict[str, Any]]:
    short = short_name(index, episode)
    checkpoint = json.loads((run_root / "checkpoints" / f"{short}.json").read_text())
    if (
        checkpoint.get("state") != "review_only_uploaded"
        or checkpoint.get("proxy_tier") != "proxy_pass"
        or checkpoint.get("flags")
    ):
        raise RuntimeError(f"candidate did not machine-pass: {short}: {checkpoint}")
    quality = run_root / "quality" / short
    input_source = quality / "original-video.mp4"
    target_source = quality / "review-method-f-green.mp4"
    input_media = probe(input_source)
    target_media = probe(target_source)
    if input_media != target_media or input_media["num_frames"] != int(
        episode["frames"]
    ):
        raise RuntimeError(f"Input/Target media mismatch: {short}")
    heads = {
        role: source_head(episode["source_objects"][role])
        for role in ("metadata", "trajectory", "video")
    }
    sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
    sample_dir = run_root / "package" / "samples" / sample_id
    if not sample_dir.exists():
        sample_dir.mkdir(parents=True)
        link_or_copy(input_source, sample_dir / "input_video.mp4")
        link_or_copy(target_source, sample_dir / "target_video.mp4")
        (sample_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        metadata = canonical_metadata(
            episode=episode,
            sample_id=sample_id,
            input_media=input_media,
            target_media=target_media,
            source_objects=heads,
            producing_commit=producing_commit,
            robotseg_mask_sha256=checkpoint["robotseg_annotation"]["mask_sha256"],
            source_split="full-eligible-droid-1.0.1",
        )
        atomic_metadata(sample_dir / "metadata.json", metadata)
    names = {"input_video.mp4", "prompt.txt", "target_video.mp4", "metadata.json"}
    if {p.name for p in sample_dir.iterdir()} != names:
        raise RuntimeError(f"non-canonical sample files: {sample_id}")
    for filename in names:
        if not (sample_dir / filename).is_file():
            raise RuntimeError(f"missing {sample_id}/{filename}")
    return sample_dir, checkpoint


def exclusion_receipt_path(run_root: Path, sample_id: str) -> Path:
    return run_root / "package" / "exclusions" / f"{sample_id}.json"


def exclusion_receipt(
    quality: Path,
    checkpoint: dict[str, Any],
    producing_commit: str,
    quality_objects: list[dict[str, Any]],
) -> dict[str, Any]:
    index = int(checkpoint["selection_index"])
    sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
    receipt = {
        "schema_version": "task264-full-exclusion-receipt/1",
        "disposition": "excluded_machine_quality",
        "sample_id": sample_id,
        "selection_index": index,
        "source_episode_id": checkpoint["episode_id"],
        "producing_commit": producing_commit,
        "proxy_tier": checkpoint["proxy_tier"],
        "flags": checkpoint["flags"],
        "metrics": checkpoint["metrics"],
        "quality_objects": quality_objects,
    }
    path = exclusion_receipt_path(quality.parent.parent, sample_id)
    atomic_json(path, receipt)
    return receipt


def publish_exclusion(
    quality: Path,
    durable_prefix: str,
    checkpoint: dict[str, Any],
    producing_commit: str,
) -> dict[str, Any]:
    index = int(checkpoint["selection_index"])
    sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
    quality_names = tuple(
        filename
        for filename in (
            "method-f-binary-mask.mp4",
            "method-f-masked-video-gray.mp4",
            "report.json",
            "artifacts.sha256",
        )
        if (quality / filename).exists()
    )

    def publish_quality(filename: str) -> dict[str, Any]:
        return put_create_only(
            quality / filename,
            f"{durable_prefix.rstrip('/')}/quality/{sample_id}/{filename}",
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        quality_objects = list(executor.map(publish_quality, quality_names))
    receipt = exclusion_receipt(
        quality, checkpoint, producing_commit, quality_objects
    )
    path = exclusion_receipt_path(quality.parent.parent, sample_id)
    digest = sha256(path)
    put_create_only(
        path,
        f"{durable_prefix.rstrip('/')}/exclusions/{sample_id}-{digest[:16]}.json",
    )
    return receipt


def publish_sample(
    sample_dir: Path,
    quality: Path,
    destination_prefix: str,
    durable_prefix: str,
    checkpoint: dict[str, Any],
    producing_commit: str,
) -> dict[str, Any]:
    sample_id = sample_dir.name
    canonical_names = (
        "input_video.mp4",
        "prompt.txt",
        "target_video.mp4",
        "metadata.json",
    )
    quality_names = tuple(
        filename
        for filename in (
        "method-f-binary-mask.mp4",
        "method-f-masked-video-gray.mp4",
        "report.json",
        "artifacts.sha256",
        )
        if (quality / filename).exists()
    )

    def publish_canonical(filename: str) -> dict[str, Any]:
        return put_create_only(
            sample_dir / filename,
            f"{destination_prefix.rstrip('/')}/samples/{sample_id}/{filename}",
        )

    def publish_quality(filename: str) -> dict[str, Any]:
        return put_create_only(
            quality / filename,
            f"{durable_prefix.rstrip('/')}/quality/{sample_id}/{filename}",
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        canonical_futures = [
            executor.submit(publish_canonical, filename)
            for filename in canonical_names
        ]
        quality_futures = [
            executor.submit(publish_quality, filename)
            for filename in quality_names
        ]
        objects = [future.result() for future in canonical_futures]
        quality_objects = [future.result() for future in quality_futures]
    receipt = {
        "schema_version": "task264-full-sample-receipt/1",
        "sample_id": sample_id,
        "producing_commit": producing_commit,
        "proxy_tier": checkpoint["proxy_tier"],
        "flags": checkpoint["flags"],
        "canonical_objects": objects,
        "quality_objects": quality_objects,
    }
    receipt_path = sample_dir.parent.parent / "receipts" / f"{sample_id}.json"
    atomic_json(receipt_path, receipt)
    digest = sha256(receipt_path)
    put_create_only(
        receipt_path,
        f"{durable_prefix.rstrip('/')}/receipts/{sample_id}-{digest[:16]}.json",
    )
    return receipt


def verify_receipt(
    run_root: Path, index: int, destination_prefix: str
) -> dict[str, Any] | None:
    sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
    path = run_root / "package" / "receipts" / f"{sample_id}.json"
    if not path.exists():
        return None
    receipt = json.loads(path.read_text())
    identity = json.loads((run_root / "run-identity.json").read_text())
    if (
        receipt.get("schema_version") != "task264-full-sample-receipt/1"
        or receipt.get("sample_id") != sample_id
        or receipt.get("producing_commit") != identity.get("producing_commit")
    ):
        raise RuntimeError(f"receipt identity drift: {sample_id}")
    objects = receipt.get("canonical_objects")
    if not isinstance(objects, list) or len(objects) != 4:
        raise RuntimeError(f"receipt object count drift: {sample_id}")
    object_names = [Path(item.get("key", "")).name for item in objects]
    expected_names = [
        "input_video.mp4",
        "prompt.txt",
        "target_video.mp4",
        "metadata.json",
    ]
    if sorted(object_names) != sorted(expected_names):
        raise RuntimeError(f"receipt object names drift: {sample_id}")
    expected_prefix = (
        s3parts(destination_prefix)[1].rstrip("/") + "/samples/" + sample_id + "/"
    )
    sample_dir = run_root / "package" / "samples" / sample_id
    for item in objects:
        if not item["key"].startswith(expected_prefix):
            raise RuntimeError(f"receipt prefix drift: {sample_id}")
        bucket = s3parts(destination_prefix)[0]
        head = head_optional(bucket, item["key"])
        if head is None:
            raise RuntimeError(f"receipt object disappeared: {item['key']}")
        observed = {
            "key": item["key"],
            "version_id": head.get("VersionId"),
            "etag": str(head["ETag"]).strip('"'),
            "bytes": int(head["ContentLength"]),
            "sha256": head.get("Metadata", {}).get("sha256"),
        }
        if observed != item:
            raise RuntimeError(f"receipt drift: {sample_id}/{Path(item['key']).name}")
        local = sample_dir / Path(item["key"]).name
        if (
            local.exists()
            and verify_remote(local, bucket, item["key"], head=head) != item
        ):
            raise RuntimeError(f"local/remote drift: {sample_id}/{local.name}")
    return receipt


def verify_exclusion(
    run_root: Path,
    index: int,
    durable_prefix: str,
) -> dict[str, Any] | None:
    sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
    path = exclusion_receipt_path(run_root, sample_id)
    if not path.exists():
        return None
    receipt = json.loads(path.read_text())
    identity = json.loads((run_root / "run-identity.json").read_text())
    if (
        receipt.get("schema_version") != "task264-full-exclusion-receipt/1"
        or receipt.get("disposition") != "excluded_machine_quality"
        or receipt.get("sample_id") != sample_id
        or int(receipt.get("selection_index", -1)) != index
        or receipt.get("producing_commit") != identity.get("producing_commit")
        or receipt.get("proxy_tier") == "proxy_pass"
    ):
        raise RuntimeError(f"exclusion identity drift: {sample_id}")
    objects = receipt.get("quality_objects")
    if not isinstance(objects, list) or not objects:
        raise RuntimeError(f"exclusion quality evidence missing: {sample_id}")
    bucket, prefix = s3parts(durable_prefix)
    expected_prefix = prefix.rstrip("/") + "/quality/" + sample_id + "/"
    checkpoint_matches = list((run_root / "checkpoints").glob(f"{index:03d}_*.json"))
    if len(checkpoint_matches) != 1:
        raise RuntimeError(f"exclusion checkpoint identity drift: {sample_id}")
    checkpoint = json.loads(checkpoint_matches[0].read_text())
    short = checkpoint["short"]
    quality = run_root / "quality" / short
    for item in objects:
        if not item["key"].startswith(expected_prefix):
            raise RuntimeError(f"exclusion prefix drift: {sample_id}")
        head = head_optional(bucket, item["key"])
        if head is None:
            raise RuntimeError(f"exclusion object disappeared: {item['key']}")
        observed = {
            "key": item["key"],
            "version_id": head.get("VersionId"),
            "etag": str(head["ETag"]).strip('"'),
            "bytes": int(head["ContentLength"]),
            "sha256": head.get("Metadata", {}).get("sha256"),
        }
        if observed != item:
            raise RuntimeError(f"exclusion evidence drift: {sample_id}")
        local = quality / Path(item["key"]).name
        if local.exists() and verify_remote(local, bucket, item["key"], head=head) != item:
            raise RuntimeError(f"exclusion readback drift: {sample_id}/{local.name}")
    return receipt


def prune_episode(run_root: Path, short: str, sample_dir: Path | None) -> None:
    for path in (
        run_root / "work" / short,
        run_root / "genesis" / short,
        run_root / "method-f" / "results" / short,
        run_root / "quality" / short,
        *(() if sample_dir is None else (sample_dir,)),
    ):
        if path.exists():
            shutil.rmtree(path)


def finalize_disposition_manifest(
    run_root: Path,
    selection_path: Path,
    episodes: list[dict[str, Any]],
    producing_commit: str,
    durable_prefix: str | None,
) -> dict[str, Any] | None:
    receipts = {
        int(path.stem.rsplit("_", 1)[1]): path
        for path in (run_root / "package" / "receipts").glob("*.json")
    }
    exclusions = {
        int(path.stem.rsplit("_", 1)[1]): path
        for path in (run_root / "package" / "exclusions").glob("*.json")
    }
    if set(receipts) & set(exclusions):
        raise RuntimeError("candidate has both delivered and excluded receipts")
    if len(receipts) + len(exclusions) != len(episodes):
        return None
    expected = set(range(len(episodes)))
    if set(receipts) | set(exclusions) != expected:
        raise RuntimeError("disposition index coverage drift")
    entries = []
    for index, episode in enumerate(episodes):
        path = receipts.get(index) or exclusions[index]
        disposition = "delivered" if index in receipts else "excluded_machine_quality"
        entries.append(
            {
                "selection_index": index,
                "sample_id": f"{TASK_ID}_{TASK_NAME}_{index:09d}",
                "source_episode_id": episode["episode_id"],
                "disposition": disposition,
                "receipt_sha256": sha256(path),
            }
        )
    manifest = {
        "schema_version": "task264-full-disposition-manifest/1",
        "state": "complete",
        "producing_commit": producing_commit,
        "selection_sha256": sha256(selection_path),
        "candidate_count": len(episodes),
        "delivered_count": len(receipts),
        "excluded_count": len(exclusions),
        "entries": entries,
    }
    path = run_root / "package" / "disposition-manifest.json"
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != rendered:
            raise RuntimeError("disposition manifest identity drift")
    else:
        path.write_text(rendered, encoding="utf-8")
    if durable_prefix is not None:
        digest = sha256(path)
        put_create_only(
            path,
            f"{durable_prefix.rstrip('/')}/manifests/"
            f"disposition-{digest[:16]}.json",
        )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--selection-summary", type=Path, required=True)
    ap.add_argument("--robotseg-inventory", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int)
    ap.add_argument("--destination-prefix")
    ap.add_argument("--durable-prefix")
    ap.add_argument("--prune-after-upload", action="store_true")
    ap.add_argument("--teacher-root", type=Path, default=DEFAULT_TEACHER_ROOT)
    ap.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    args = ap.parse_args()
    if bool(args.destination_prefix) != bool(args.durable_prefix):
        raise ValueError("destination-prefix and durable-prefix are required together")
    if args.prune_after_upload and not args.destination_prefix:
        raise ValueError("prune requires verified S3 publication")
    producing_commit = resolve_clean_commit(args.repository_root)
    selection = json.loads(args.selection.read_text())
    episodes = selection["episodes"]
    if (
        selection.get("schema_version") != "task264-full-selection/1"
        or selection.get("candidate_count") != len(episodes)
        or len(episodes) != 3884
    ):
        raise RuntimeError("unexpected full selection contract")
    stop = len(episodes) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(episodes):
        raise ValueError("invalid [start, stop) range")
    run_indices = list(range(args.start, stop))
    annotations = AnnotationStore(
        args.robotseg_inventory,
        selection=selection,
        required_indices=run_indices,
        expected_materializer_commit=producing_commit,
    )
    prepare_run_root(
        args.run_root,
        args.selection,
        args.selection_summary,
        args.robotseg_inventory,
        producing_commit,
    )
    driver = load_driver(
        args.run_root, args.teacher_root, selection, args.durable_prefix
    )
    completed: list[dict[str, Any]] = []
    resumed = 0
    pending_publication: tuple[
        int, str, Path | None, Future[dict[str, Any]]
    ] | None = None

    def receipt_path(index: int) -> Path:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        return args.run_root / "package" / "receipts" / f"{sample_id}.json"

    def has_local_disposition(index: int) -> bool:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        return receipt_path(index).exists() or exclusion_receipt_path(
            args.run_root, sample_id
        ).exists()

    def next_local_unpublished(begin: int) -> int | None:
        for candidate in range(begin, stop):
            if not has_local_disposition(candidate):
                return candidate
        return None

    def finish_publication() -> None:
        nonlocal pending_publication
        if pending_publication is None:
            return
        index, short, sample_dir, future = pending_publication
        receipt = future.result()
        if args.prune_after_upload:
            prune_episode(args.run_root, short, sample_dir)
        completed.append(receipt)
        event = (
            "sample_excluded"
            if receipt.get("disposition") == "excluded_machine_quality"
            else "sample_complete"
        )
        print(
            json.dumps(
                {
                    "event": event,
                    "index": index,
                    "sample_id": receipt["sample_id"],
                }
            ),
            flush=True,
        )
        pending_publication = None

    publication_executor = (
        ThreadPoolExecutor(max_workers=1) if args.destination_prefix else None
    )
    prefetch_executor = ThreadPoolExecutor(max_workers=1)
    prefetch_index = next_local_unpublished(args.start)
    prefetch_future = (
        prefetch_executor.submit(driver.prepare_source, prefetch_index)
        if prefetch_index is not None
        else None
    )
    worker_context = (
        TeacherWorkers(
            args.run_root / "code", args.teacher_root, enable_robotseg=False
        )
        if prefetch_index is not None
        else nullcontext(None)
    )
    try:
        with worker_context as workers:
            if workers is not None:
                driver.genesis_runner = workers.genesis
                driver.robotseg_annotation_loader = annotations.install
            for index in range(args.start, stop):
                episode = episodes[index]
                short = short_name(index, episode)
                if args.destination_prefix:
                    receipt = verify_receipt(
                        args.run_root, index, args.destination_prefix
                    )
                    if receipt is None and args.durable_prefix is not None:
                        receipt = verify_exclusion(
                            args.run_root, index, args.durable_prefix
                        )
                    if receipt is not None:
                        finish_publication()
                        resumed += 1
                        completed.append(receipt)
                        print(
                            json.dumps(
                                {
                                    "event": "sample_resumed",
                                    "index": index,
                                    "sample_id": receipt["sample_id"],
                                }
                            ),
                            flush=True,
                        )
                        continue
                if prefetch_future is not None and prefetch_index == index:
                    prefetch_future.result()
                    prefetch_future = None
                else:
                    driver.prepare_source(index)
                next_index = next_local_unpublished(index + 1)
                if next_index is not None:
                    prefetch_index = next_index
                    prefetch_future = prefetch_executor.submit(
                        driver.prepare_source, next_index
                    )
                driver.main(index)
                driver.flush_checkpoints()
                checkpoint_path = args.run_root / "checkpoints" / f"{short}.json"
                checkpoint = json.loads(checkpoint_path.read_text())
                machine_pass = (
                    checkpoint.get("state") == "review_only_uploaded"
                    and checkpoint.get("proxy_tier") == "proxy_pass"
                    and not checkpoint.get("flags")
                )
                if not machine_pass:
                    if checkpoint.get("state") != "review_only_uploaded":
                        raise RuntimeError(
                            f"incomplete candidate cannot be excluded: {short}"
                        )
                    finish_publication()
                    quality = args.run_root / "quality" / short
                    if args.destination_prefix:
                        if publication_executor is None or args.durable_prefix is None:
                            raise RuntimeError("publication executor is unavailable")
                        future = publication_executor.submit(
                            publish_exclusion,
                            quality,
                            args.durable_prefix,
                            checkpoint,
                            producing_commit,
                        )
                        pending_publication = (index, short, None, future)
                    else:
                        receipt = exclusion_receipt(
                            quality, checkpoint, producing_commit, []
                        )
                        completed.append(receipt)
                        print(
                            json.dumps(
                                {
                                    "event": "sample_excluded",
                                    "index": index,
                                    "sample_id": receipt["sample_id"],
                                    "proxy_tier": receipt["proxy_tier"],
                                    "flags": receipt["flags"],
                                }
                            ),
                            flush=True,
                        )
                    continue
                sample_dir, checkpoint = package_sample(
                    args.run_root, index, episode, producing_commit
                )
                if args.destination_prefix:
                    finish_publication()
                    if publication_executor is None or args.durable_prefix is None:
                        raise RuntimeError("publication executor is unavailable")
                    future = publication_executor.submit(
                        publish_sample,
                        sample_dir,
                        args.run_root / "quality" / short,
                        args.destination_prefix,
                        args.durable_prefix,
                        checkpoint,
                        producing_commit,
                    )
                    pending_publication = (index, short, sample_dir, future)
                else:
                    receipt = {
                        "sample_id": sample_dir.name,
                        "local": str(sample_dir),
                    }
                    completed.append(receipt)
                    print(
                        json.dumps(
                            {
                                "event": "sample_complete",
                                "index": index,
                                "sample_id": receipt["sample_id"],
                            }
                        ),
                        flush=True,
                    )
            finish_publication()
    finally:
        try:
            finish_publication()
        finally:
            prefetch_executor.shutdown(wait=True)
            if publication_executor is not None:
                publication_executor.shutdown(wait=True)
            driver.close_checkpoint_publisher()
    disposition_manifest = finalize_disposition_manifest(
        args.run_root,
        args.selection,
        episodes,
        producing_commit,
        args.durable_prefix,
    )
    delivered = sum(
        receipt.get("schema_version") == "task264-full-sample-receipt/1"
        or "local" in receipt
        for receipt in completed
    )
    excluded = sum(
        receipt.get("disposition") == "excluded_machine_quality"
        for receipt in completed
    )
    print(
        json.dumps(
            {
                "schema_version": "task264-full-shard-summary/1",
                "producing_commit": producing_commit,
                "start": args.start,
                "stop": stop,
                "completed": len(completed),
                "delivered": delivered,
                "excluded": excluded,
                "resumed": resumed,
                "robotseg_inventory_digest": annotations.inventory_digest,
                "disposition_manifest_complete": disposition_manifest is not None,
                "destination_prefix": args.destination_prefix,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

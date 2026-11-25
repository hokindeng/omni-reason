from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import statistics
import tempfile
import urllib.parse
import zipfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import boto3
import av
from botocore.exceptions import ClientError

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    BUCKET,
    FRONT_PREFIX,
    OWNER_TAG,
    PIPELINE_VERSION,
    PROMPT,
    TASK_ID,
    TASK_NAME,
)


CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
TASK_ROOT = Path(__file__).resolve().parents[2]
ELIGIBILITY_SOURCES_PATH = TASK_ROOT / "source_records" / "eligibility_sources.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe(path: Path) -> dict[str, Any]:
    with av.open(str(path)) as container:
        videos = list(container.streams.video)
        audios = list(container.streams.audio)
        if len(videos) != 1 or audios:
            raise ValueError(f"{path} must contain exactly one video stream and no audio")
        stream = videos[0]
        frame_count = sum(1 for _ in container.decode(stream))
        rate = stream.average_rate or stream.base_rate
        if rate is None:
            raise ValueError(f"{path} has no rational frame rate")
        duration = float(stream.duration * stream.time_base) if stream.duration is not None else frame_count / float(rate)
        start_time = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
        record = {
            "codec_name": stream.codec_context.name,
            "pix_fmt": stream.codec_context.format.name if stream.codec_context.format else "",
            "width": stream.codec_context.width,
            "height": stream.codec_context.height,
            "r_frame_rate": f"{rate.numerator}/{rate.denominator}",
            "nb_read_frames": frame_count,
            "duration": duration,
            "start_time": start_time,
        }
    if record["nb_read_frames"] <= 0:
        raise ValueError(f"{path} has no decodable frames")
    if record["codec_name"] != "h264" or record["pix_fmt"] != "yuv420p":
        raise ValueError(f"{path} must be H.264 yuv420p")
    return record


def motion_metrics(path: Path) -> dict[str, float | int]:
    previous: bytes | None = None
    mean_deltas: list[float] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.base_rate
        if rate is None:
            raise ValueError(f"{path} has no rational frame rate")
        for frame in container.decode(stream):
            gray = frame.reformat(width=160, height=90, format="gray")
            plane = bytes(gray.planes[0])
            line_size = gray.planes[0].line_size
            roi = b"".join(
                plane[y * line_size + 24:y * line_size + 136]
                for y in range(5, 86)
            )
            if previous is not None:
                mean_deltas.append(statistics.fmean(
                    abs(current - prior) for current, prior in zip(roi, previous)
                ))
            previous = roi
    if not mean_deltas:
        raise ValueError(f"{path} has fewer than two decodable frames")
    ordered = sorted(mean_deltas)
    p90_index = min(len(ordered) - 1, int(len(ordered) * 0.9))
    frames = len(mean_deltas) + 1
    return {
        "frames": frames,
        "duration_seconds": round(frames / float(rate), 6),
        "mean_luma_delta": round(statistics.fmean(mean_deltas), 6),
        "p90_luma_delta": round(ordered[p90_index], 6),
    }


def assert_motion(path: Path, policy: dict[str, Any]) -> dict[str, float | int]:
    metrics = motion_metrics(path)
    checks = (
        ("duration_seconds", "minimum_duration_seconds"),
        ("mean_luma_delta", "minimum_mean_luma_delta"),
        ("p90_luma_delta", "minimum_p90_luma_delta"),
    )
    for metric, threshold in checks:
        if float(metrics[metric]) < float(policy[threshold]):
            raise ValueError(
                f"motion screen failed for {path.name}: {metric}={metrics[metric]} "
                f"< {policy[threshold]}"
            )
    return metrics


def assert_aligned(input_probe: dict[str, Any], target_probe: dict[str, Any]) -> None:
    if int(input_probe["nb_read_frames"]) != int(target_probe["nb_read_frames"]):
        raise ValueError("front/side frame-count mismatch")
    if Fraction(input_probe["r_frame_rate"]) != Fraction(target_probe["r_frame_rate"]):
        raise ValueError("front/side rational frame-rate mismatch")
    if (input_probe["width"], input_probe["height"]) != (target_probe["width"], target_probe["height"]):
        raise ValueError("front/side dimensions mismatch")
    fps = float(Fraction(input_probe["r_frame_rate"]))
    tolerance = 1.0 / fps + 1e-6
    if abs(float(input_probe.get("duration", 0)) - float(target_probe.get("duration", 0))) > tolerance:
        raise ValueError("front/side duration differs by more than one frame")
    if abs(float(input_probe.get("start_time", 0)) - float(target_probe.get("start_time", 0))) > tolerance:
        raise ValueError("front/side start time differs by more than one frame")


def media_record(stream: dict[str, Any], filename: str) -> dict[str, Any]:
    return {
        "file": filename,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(Fraction(stream["r_frame_rate"])),
        "num_frames": int(stream["nb_read_frames"]),
    }


def load_candidates(
    manifest: dict[str, Any],
    eligible: dict[tuple[str, str], dict[str, str]],
) -> list[dict[str, str]]:
    side_only = {
        split: set(manifest["split_summary"][split]["side_only"])
        for split in ("train", "val", "test")
    }
    rows: list[dict[str, str]] = []
    supported_splits = {"val", "test"}
    for shard in manifest["shards"]:
        split = shard["split"]
        if split not in supported_splits:
            continue
        for member in shard["members"]:
            clip_id = member["clip_id"]
            if clip_id in side_only[split]:
                continue
            annotation = eligible.get((split, clip_id))
            if annotation is None:
                continue
            rows.append({
                "split": split,
                "clip_id": clip_id,
                "side_shard_uri": shard["s3_uri"],
                "side_member": member["member"],
                "front_uri": (
                    f"s3://{BUCKET}/{FRONT_PREFIX}{split}/raw_videos/"
                    f"{clip_id}-rgb_front.mp4"
                ),
                "sentence": annotation["SENTENCE"].strip(),
                "start_realigned": annotation["START_REALIGNED"],
                "end_realigned": annotation["END_REALIGNED"],
            })
    order = {"train": 0, "val": 1, "test": 2}
    rows.sort(key=lambda row: (order[row["split"]], row["clip_id"]))
    expected = json.loads(ELIGIBILITY_SOURCES_PATH.read_text(encoding="utf-8"))["expected"]
    counts = {split: sum(row["split"] == split for row in rows) for split in supported_splits}
    if counts != {
        "val": int(expected["val_eligible_pairs"]),
        "test": int(expected["test_eligible_pairs"]),
    } or len(rows) != int(expected["eligible_pairs"]):
        raise ValueError(f"eligible paired candidate census mismatch: {counts}, total={len(rows)}")
    return rows


def parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"not an S3 URI: {uri}")
    bucket, key = uri[5:].split("/", 1)
    return bucket, key


def download_once(s3, uri: str, destination: Path) -> Path:
    if destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    bucket, key = parse_s3_uri(uri)
    staging = destination.with_suffix(destination.suffix + ".part")
    s3.download_file(bucket, key, str(staging))
    os.replace(staging, destination)
    return destination


def download_pinned(s3, record: dict[str, Any], destination: Path) -> Path:
    parsed = urllib.parse.urlparse(record["uri"])
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"invalid pinned S3 URI: {record['uri']}")
    version_id = urllib.parse.parse_qs(parsed.query).get("versionId", [None])[0]
    if not version_id:
        raise ValueError(f"pinned S3 URI lacks versionId: {record['uri']}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        staging = destination.with_suffix(destination.suffix + ".part")
        s3.download_file(
            parsed.netloc,
            parsed.path.lstrip("/"),
            str(staging),
            ExtraArgs={"VersionId": version_id},
        )
        os.replace(staging, destination)
    if destination.stat().st_size != int(record["bytes"]):
        raise ValueError(f"pinned source size mismatch: {destination}")
    if sha256_file(destination) != record["sha256"]:
        raise ValueError(f"pinned source hash mismatch: {destination}")
    return destination


def load_eligible_annotations(s3, cache_dir: Path) -> dict[tuple[str, str], dict[str, str]]:
    source_record = json.loads(ELIGIBILITY_SOURCES_PATH.read_text(encoding="utf-8"))
    objects = source_record["objects"]
    annotations: dict[tuple[str, str], dict[str, str]] = {}
    suffix = "-rgb_front"
    for split in ("val", "test"):
        path = download_pinned(s3, objects[f"{split}_annotations"], cache_dir / f"{split}.tsv")
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        expected_count = int(source_record["expected"][f"{split}_annotations"])
        if len(rows) != expected_count:
            raise ValueError(f"{split} annotation count mismatch: {len(rows)}")
        for row in rows:
            name = row.get("SENTENCE_NAME", "")
            if not name.endswith(suffix) or not row.get("SENTENCE", "").strip():
                raise ValueError(f"invalid {split} annotation row")
            identity = (split, name[:-len(suffix)])
            if identity in annotations:
                raise ValueError(f"duplicate annotation identity: {identity}")
            annotations[identity] = row

    excluded: set[tuple[str, str]] = set()
    for label in ("missing_exclusions", "media_exclusions"):
        path = download_pinned(s3, objects[label], cache_dir / f"{label}.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            split = row.get("split")
            name = row.get("sentence_name", "")
            if split not in {"train", "val", "test"} or not name or not row.get("reason", "").strip():
                raise ValueError(f"invalid {label} row")
            clip_id = name[:-len(suffix)] if name.endswith(suffix) else name
            identity = (split, clip_id)
            if identity in excluded:
                raise ValueError(f"duplicate exclusion identity: {identity}")
            excluded.add(identity)
    return {identity: row for identity, row in annotations.items() if identity not in excluded}


def publish_file_create_only(s3, path: Path, key: str) -> dict[str, str]:
    digest = sha256_file(path)
    try:
        with path.open("rb") as handle:
            response = s3.put_object(
                Bucket=BUCKET,
                Key=key,
                Body=handle,
                IfNoneMatch="*",
                Tagging=urllib.parse.urlencode({"Owner": OWNER_TAG, "Task": TASK_ID}),
                Metadata={"sha256": digest},
            )
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412"}:
            raise
        head = s3.head_object(Bucket=BUCKET, Key=key)
        if int(head["ContentLength"]) != path.stat().st_size or head.get("Metadata", {}).get("sha256") != digest:
            raise ValueError(f"refusing to overwrite different s3://{BUCKET}/{key}") from exc
        response = head
    head = s3.head_object(Bucket=BUCKET, Key=key)
    returned = s3.get_object(Bucket=BUCKET, Key=key, VersionId=head["VersionId"])["Body"]
    observed = hashlib.sha256()
    for chunk in iter(lambda: returned.read(8 * 1024 * 1024), b""):
        observed.update(chunk)
    if observed.hexdigest() != digest:
        raise ValueError(f"S3 readback hash mismatch: {key}")
    return {"key": key, "sha256": digest, "version_id": head["VersionId"], "bytes": path.stat().st_size}


def validate_existing(
    directory: Path,
    commit: str,
    expected_sample_id: str | None = None,
    motion_policy: dict[str, Any] | None = None,
) -> None:
    if {item.name for item in directory.iterdir()} != CANONICAL_FILES:
        raise ValueError(f"non-canonical sample directory: {directory}")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or directory.name,
        expected_commit=commit,
        require_1_2=True,
    )
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("Prompt drift")
    assert_aligned(probe(directory / "input_video.mp4"), probe(directory / "target_video.mp4"))
    if motion_policy:
        observed = {
            "input": assert_motion(directory / "input_video.mp4", motion_policy),
            "target": assert_motion(directory / "target_video.mp4", motion_policy),
        }
        if metadata.get("optional", {}).get("motion_screen") != {
            "policy": motion_policy,
            **observed,
        }:
            raise ValueError("motion-screen metadata drift")


def generate(
    manifest_path: Path,
    output_dir: Path,
    cache_dir: Path,
    commit: str,
    ordinals: list[int],
    publish_prefix: str | None,
    motion_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("--commit must be a lowercase full Git SHA")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    s3 = boto3.client("s3", region_name="us-east-2")
    eligible = load_eligible_annotations(s3, cache_dir / "eligibility")
    candidates = load_candidates(manifest, eligible)
    if not ordinals or len(ordinals) != len(set(ordinals)):
        raise ValueError("selection must contain unique ordinals")
    if min(ordinals) < 0 or max(ordinals) >= len(candidates):
        raise ValueError("selection ordinal out of range")
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for ordinal in ordinals:
        candidate = candidates[ordinal]
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal + 1:09d}"
        destination = output_dir / sample_id
        if destination.exists():
            validate_existing(destination, commit, motion_policy=motion_policy)
        else:
            front_path = cache_dir / "front" / candidate["split"] / f"{candidate['clip_id']}-rgb_front.mp4"
            shard_path = cache_dir / "side-shards" / Path(candidate["side_shard_uri"]).name
            download_once(s3, candidate["front_uri"], front_path)
            download_once(s3, candidate["side_shard_uri"], shard_path)
            staging = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=str(output_dir)))
            try:
                shutil.copyfile(front_path, staging / "input_video.mp4")
                with zipfile.ZipFile(shard_path) as archive, archive.open(candidate["side_member"]) as source, (staging / "target_video.mp4").open("wb") as target:
                    shutil.copyfileobj(source, target)
                input_probe = probe(staging / "input_video.mp4")
                target_probe = probe(staging / "target_video.mp4")
                assert_aligned(input_probe, target_probe)
                observed_motion = None
                if motion_policy:
                    observed_motion = {
                        "policy": motion_policy,
                        "input": assert_motion(staging / "input_video.mp4", motion_policy),
                        "target": assert_motion(staging / "target_video.mp4", motion_policy),
                    }
                metadata = {
                    "schema_version": "1.2",
                    "sample_id": sample_id,
                    "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    "source": {
                        "dataset": "How2Sign",
                        "split": candidate["split"],
                        "sample_id": candidate["clip_id"],
                        "uri": candidate["side_shard_uri"],
                    },
                    "media": {
                        "input": media_record(input_probe, "input_video.mp4"),
                        "target": media_record(target_probe, "target_video.mp4"),
                    },
                    "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
                    "optional": {
                        "clip_id": candidate["clip_id"],
                        "input_camera_view": "frontal",
                        "target_camera_view": "signer-right",
                        "target_view_label_basis": (
                            "task convention for the fixed How2Sign side-view stream; "
                            "How2Sign does not publish a left/right field"
                        ),
                        "front_uri": candidate["front_uri"],
                        "side_member": candidate["side_member"],
                        "mirror_revision": manifest["mirror_revision"],
                        "sentence": candidate["sentence"],
                        "start_realigned_seconds": float(candidate["start_realigned"]),
                        "end_realigned_seconds": float(candidate["end_realigned"]),
                        "eligibility_policy": "Task 22 full How2Sign alignment and media audit",
                        "release_timing": {
                            "input_duration_seconds": input_probe["duration"],
                            "target_duration_seconds": target_probe["duration"],
                            "duration_delta_seconds": target_probe["duration"] - input_probe["duration"],
                            "input_frames": input_probe["nb_read_frames"],
                            "target_frames": target_probe["nb_read_frames"],
                            "native_clips_unmodified": True,
                        },
                        **({"motion_screen": observed_motion} if observed_motion else {}),
                    },
                    "identity": {"sample_fingerprint": "0" * 64},
                }
                metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
                validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
                (staging / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8", newline="\n")
                (staging / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
                validate_existing(staging, commit, sample_id, motion_policy)
                os.replace(staging, destination)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        objects = []
        if publish_prefix:
            prefix = publish_prefix.strip("/") + "/" + sample_id + "/"
            for filename in sorted(CANONICAL_FILES):
                objects.append(publish_file_create_only(s3, destination / filename, prefix + filename))
        records.append({"ordinal": ordinal, "sample_id": sample_id, "source": candidate, "objects": objects})
    report = {
        "schema_version": "task584-validation-report/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "commit": commit,
        "candidate_count": len(candidates),
        "sample_count": len(records),
        "payload_object_count": sum(len(row["objects"]) for row in records),
        "payload_bytes": sum(item["bytes"] for row in records for item in row["objects"]),
        "samples": records,
        "status": "PASS",
    }
    return report

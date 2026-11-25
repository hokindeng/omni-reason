"""Deterministic four-file generation from an immutable paired Raw manifest."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)
from .drawing import PROMPT
from .render import inspect_video, load_points, render

TASK_ROOT = Path(__file__).resolve().parents[2]
FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def read_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("schema") != "humanvid-paired-raw/1":
        raise ValueError("Unknown Raw manifest schema")
    if manifest.get("revision") != "12ecc587e7601be0795b6d853ce15866be057266":
        raise ValueError("Source revision drift")
    rows = manifest["samples"]
    if not rows or len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate source IDs")
    if len({r["video"]["sha256"] for r in rows}) != len(rows):
        raise ValueError(
            "Exact duplicate source videos require disposition before generation"
        )
    if rows != sorted(rows, key=lambda r: r["source_id"]):
        raise ValueError("Manifest must be sorted by full source identity")
    if len({candidate_number(r["source_id"]) for r in rows}) != len(rows):
        raise ValueError("Source aliases collide in canonical numeric sample IDs")
    for row in rows:
        source_id = row["source_id"]
        if not re.fullmatch(
            r"(?:3d_video|generated_video)_[0-9]+/seq_[0-9]+", source_id
        ):
            raise ValueError("Invalid or out-of-scope source identity")
        group, sequence = source_id.split("/")
        expected = {
            "video": f"training_video/{group}/mp4/{sequence}.mp4",
            "annotation": f"2d_keypoints/{group}/{sequence}.npz",
        }
        for role in expected:
            item = row[role]
            if item["relative_path"] != expected[role]:
                raise ValueError("Paired source path mismatch")
            uri = urlsplit(item["s3_uri"])
            if (
                uri.scheme != "s3"
                or uri.netloc != "__OMNI_TV2V_BUCKET__"
                or not uri.path.startswith("/raw/taxonomy/")
            ):
                raise ValueError("Expected canonical retained Raw S3 identity")
            if ".." in uri.path.split("/") or not uri.path.endswith(
                "/" + expected[role]
            ):
                raise ValueError("Raw key does not match source path")
            if not item["version_id"] or item["version_id"] == "null":
                raise ValueError("A versioned retained Raw object is required")
            if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) or item["bytes"] <= 0:
                raise ValueError("Invalid source hash or length")
    return manifest


def candidate_number(source_id):
    """Stable across manifest expansion; never renumber a Pilot source in Full."""
    group, sequence = source_id.split("/")
    number = int(group.rsplit("_", 1)[1])
    sequence_number = int(sequence.removeprefix("seq_"))
    if not 1 <= number <= 99 or not 0 <= sequence_number < 1_000_000:
        raise ValueError("Source identity exceeds collision-free numeric domain")
    family = 100 if group.startswith("generated_video_") else 0
    return (family + number) * 1_000_000 + sequence_number


def fetch_source(item, cache):
    path = cache / item["relative_path"]
    if path.exists():
        if path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError("Raw cache mismatch; refusing overwrite")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    uri = urlsplit(item["s3_uri"])
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        partial = Path(stream.name)
    try:
        subprocess.run(
            [
                "aws",
                "s3api",
                "get-object",
                "--bucket",
                uri.netloc,
                "--key",
                uri.path.lstrip("/"),
                "--version-id",
                item["version_id"],
                str(partial),
            ],
            check=True,
            capture_output=True,
            timeout=300,
        )
        if partial.stat().st_size != item["bytes"] or sha(partial) != item["sha256"]:
            raise ValueError("Downloaded Raw identity mismatch")
        try:
            os.link(partial, path)
        except FileExistsError:
            if sha(path) != item["sha256"]:
                raise ValueError("Concurrent Raw cache mismatch") from None
    finally:
        partial.unlink(missing_ok=True)
    return path


def metadata(identity, row, sample_id, commit, media, facts, target_hash):
    optional = {
        "source_revision": "12ecc587e7601be0795b6d853ce15866be057266",
        "source_video_sha256": row["video"]["sha256"],
        "source_annotation_uri": row["annotation"]["s3_uri"],
        "source_annotation_sha256": row["annotation"]["sha256"],
        "source_video_version_id": row["video"]["version_id"],
        "source_annotation_version_id": row["annotation"]["version_id"],
        "frame_window": {"start": 0, "stop_exclusive": media["num_frames"]},
        "skeleton_sha256": sha(TASK_ROOT / "src/pipeline/skeleton.json"),
        "projection": {
            "third_column": "homogeneous_constant_1",
            "visibility": "unavailable",
            "occluded_joints_may_appear": True,
            **facts,
        },
        "target_sha256": target_hash,
    }
    result = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {
            "id": identity["task_id"],
            "name": identity["task_name"],
            "modality": "v2v",
        },
        "source": {
            "dataset": "HumanVid-UE",
            "split": "train",
            "sample_id": row["source_id"],
            "uri": row["video"]["s3_uri"],
        },
        "media": {
            role: {"file": f"{role}_video.mp4", **media} for role in ("input", "target")
        },
        "pipeline": {
            "name": identity["task_name"],
            "version": "0.1.0",
            "commit": commit,
        },
        "optional": optional,
        "identity": {},
    }
    result["identity"]["sample_fingerprint"] = compute_sample_fingerprint(result)
    validate_metadata(
        result, sample_id=sample_id, expected_commit=commit, require_1_2=True
    )
    return result


def validate_sample(path, expected_commit):
    if {p.name for p in path.iterdir()} != FILES:
        raise ValueError("Sample must contain exactly four files")
    if any(
        not (path / name).is_file() or (path / name).stat().st_size == 0
        for name in FILES
    ):
        raise ValueError("Empty or non-file sample member")
    record = json.loads((path / "metadata.json").read_text())
    validate_metadata(
        record, sample_id=path.name, expected_commit=expected_commit, require_1_2=True
    )
    if (path / "prompt.txt").read_bytes() != (PROMPT + "\n").encode():
        raise ValueError("Prompt bytes differ from producing code")
    for role in ("input", "target"):
        media = inspect_video(path / f"{role}_video.mp4")
        if {"file": f"{role}_video.mp4", **media} != record["media"][role]:
            raise ValueError("Decoded media differs from metadata")
    if sha(path / "input_video.mp4") != record["optional"]["source_video_sha256"]:
        raise ValueError("Input must retain exact source bytes")
    if sha(path / "target_video.mp4") != record["optional"]["target_sha256"]:
        raise ValueError("Target hash drift")
    if record["optional"]["target_sha256"] == record["optional"]["source_video_sha256"]:
        raise ValueError("Target unexpectedly equals input")
    return record


def generate(args):
    identity = json.loads((TASK_ROOT / "task.json").read_text())
    if not re.fullmatch(r"Task_[0-9]+", identity["task_id"]):
        raise ValueError("Formal Task ID is unresolved")
    if (
        identity["task_name"]
        != "synthetic_human_rgb_to_publisher_2d_pose_projection_overlay"
    ):
        raise ValueError("Unexpected output contract")
    repository = subprocess.check_output(
        ["git", "-C", str(TASK_ROOT), "rev-parse", "--show-toplevel"], text=True
    ).strip()
    commit = resolve_clean_commit(repository)
    manifest = read_manifest(args.manifest)
    rows = manifest["samples"]
    if args.num_samples is not None:
        if args.num_samples <= 0 or args.num_samples > len(rows):
            raise ValueError("num-samples must be in 1..manifest candidate count")
        rows = rows[: args.num_samples]
    output = args.output.resolve()
    if Path(repository).resolve() in output.parents:
        raise ValueError("Generation output must be outside the code checkout")
    output.mkdir(parents=True, exist_ok=True)
    cache = args.source_root.resolve()
    if getattr(args, "publish_prefix", None):
        from .storage import prefix_parts

        prefix_parts(args.publish_prefix)
    reports = []
    with (output.parent / (output.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for row in rows:
            index = candidate_number(row["source_id"])
            sid = f"{identity['task_id']}_{identity['task_name']}_{index:09d}"
            video = fetch_source(row["video"], cache)
            annotation = fetch_source(row["annotation"], cache)
            destination = output / sid
            if destination.exists():
                old = validate_sample(destination, commit)
                media = inspect_video(video)
                points = load_points(annotation, media["num_frames"])
                omitted = int(
                    (
                        (points[:, :, 0] < 0)
                        | (points[:, :, 0] >= media["width"])
                        | (points[:, :, 1] < 0)
                        | (points[:, :, 1] >= media["height"])
                    ).sum()
                )
                expected = metadata(
                    identity,
                    row,
                    sid,
                    commit,
                    media,
                    {
                        "projected_joint_count": len(points) * 144,
                        "offscreen_point_centers_omitted": omitted,
                    },
                    sha(destination / "target_video.mp4"),
                )
                if old != expected:
                    raise ValueError(
                        "Existing sample identity/config differs; no overwrite"
                    )
                status = "skipped-valid"
            else:
                temporary = Path(tempfile.mkdtemp(prefix=f".{sid}.", dir=output.parent))
                # Keep failed staging outside the canonical samples for diagnosis.
                media, facts = render(video, annotation, temporary / "target_video.mp4")
                shutil.copyfile(video, temporary / "input_video.mp4")
                (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
                record = metadata(
                    identity,
                    row,
                    sid,
                    commit,
                    media,
                    facts,
                    sha(temporary / "target_video.mp4"),
                )
                (temporary / "metadata.json").write_text(
                    json.dumps(record, indent=2) + "\n"
                )
                # Validate with the canonical directory name before atomic commit.
                staging_parent = temporary.parent / (temporary.name + "-checked")
                staging_parent.mkdir()
                staged = staging_parent / sid
                temporary.rename(staged)
                validate_sample(staged, commit)
                if destination.exists():
                    raise FileExistsError(destination)
                staged.rename(destination)
                staging_parent.rmdir()
                status = "generated"
            report = {
                "sample_id": sid,
                "source_id": row["source_id"],
                "status": status,
                "sha256": {name: sha(destination / name) for name in sorted(FILES)},
            }
            if getattr(args, "publish_prefix", None):
                from .storage import publish_sample

                report["s3_objects"] = publish_sample(
                    destination, args.publish_prefix, commit
                )
            reports.append(report)
            print(json.dumps(report), flush=True)
    return {"commit": commit, "candidate_count": len(rows), "samples": reports}

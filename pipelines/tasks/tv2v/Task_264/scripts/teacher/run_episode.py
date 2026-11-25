#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import shlex
import shutil
import subprocess
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any, Callable

BASE = Path("/data/task261")
ROOT = BASE / "scale-canary-v1"
SEL = json.loads((ROOT / "selection.json").read_text())
S3 = "s3://__OMNI_RV2V_BUCKET__/Task_261/droid-three-condition-preprocess"
PANDA = (
    BASE
    / "third_party/droid-33ae6a67274f36d2e29525b86f23a56616ef43a7/"
    "droid/robot_ik/franka/panda.xml"
)
ROBOTIQ = BASE / "urdf-projection/assets/robotiq_arg2f_85_model.urdf"
robotseg_runner: Callable[..., dict[str, Any]] | None = None
robotseg_annotation_loader: Callable[..., dict[str, Any]] | None = None
genesis_runner: Callable[..., dict[str, Any]] | None = None
_prepared_sources: dict[int, dict[str, Any]] = {}
_prepared_sources_lock = Lock()


def run(command: list[str], **kwargs):
    return subprocess.run(command, check=True, **kwargs)


def run_login(command: list[str]):
    return run(
        ["runuser", "-l", "root", "-c", shlex.join([str(x) for x in command])]
    )


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def s3parts(uri: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(uri)
    return parsed.netloc, parsed.path.lstrip("/")


def verify_remote(src: Path, bucket: str, key: str, digest: str) -> None:
    head = json.loads(
        run(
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
        ).stdout
    )
    if (
        int(head["ContentLength"]) != src.stat().st_size
        or head.get("Metadata", {}).get("sha256") != digest
    ):
        raise RuntimeError(f"create-only collision s3://{bucket}/{key}")
    temporary = src.with_name(f".{src.name}.s3verify-{os.getpid()}")
    try:
        run(
            [
                "aws",
                "s3api",
                "get-object",
                "--bucket",
                bucket,
                "--key",
                key,
                "--region",
                "us-east-2",
                str(temporary),
            ],
            stdout=subprocess.DEVNULL,
        )
        if sha(temporary) != digest:
            raise RuntimeError(f"full GET mismatch s3://{bucket}/{key}")
    finally:
        temporary.unlink(missing_ok=True)


def upload_one(src: Path, dst: str) -> None:
    src = Path(src)
    bucket, key = s3parts(dst)
    digest = sha(src)
    head = subprocess.run(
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
        ],
        capture_output=True,
        text=True,
    )
    if head.returncode == 0:
        verify_remote(src, bucket, key, digest)
        return
    if not any(token in head.stderr for token in ("404", "Not Found", "NoSuchKey")):
        raise RuntimeError(f"head failed {dst} {head.stderr.strip()}")
    content_type = mimetypes.guess_type(src.name)[0] or "application/octet-stream"
    put = subprocess.run(
        [
            "aws",
            "s3api",
            "put-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--body",
            str(src),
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
            "--tagging",
            "Task=Task_261&Purpose=droid-three-condition-preprocess",
            "--if-none-match",
            "*",
        ],
        capture_output=True,
        text=True,
    )
    if put.returncode:
        if "PreconditionFailed" in put.stderr:
            verify_remote(src, bucket, key, digest)
            return
        raise RuntimeError(f"put failed {dst} {put.stderr.strip()}")
    verify_remote(src, bucket, key, digest)


def upload_tree(src: Path, dst: str) -> None:
    for path in sorted(item for item in Path(src).rglob("*") if item.is_file()):
        upload_one(path, dst.rstrip("/") + "/" + path.relative_to(src).as_posix())


def checkpoint(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    digest = sha(path)
    stage = str(state.get("state", "unknown")).replace("/", "_")
    upload_one(
        path,
        f"{S3}/checkpoints/scale-canary-v1/{state['short']}/"
        f"{stage}-{digest[:16]}.json",
    )


def download_source(obj: dict[str, Any], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    bucket = "__OMNI_TV2V_BUCKET__"
    key = obj["Key"]
    expected_size = int(obj["Size"])
    expected_etag = str(obj["ETag"]).strip('"')
    head = json.loads(
        run(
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
        ).stdout
    )
    if (
        int(head["ContentLength"]) != expected_size
        or str(head["ETag"]).strip('"') != expected_etag
    ):
        raise RuntimeError(f"source inventory drift s3://{bucket}/{key}")
    if dst.exists() and dst.stat().st_size == expected_size:
        return
    temporary = Path(str(dst) + ".part")
    temporary.unlink(missing_ok=True)
    run(
        [
            "aws",
            "s3api",
            "get-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--region",
            "us-east-2",
            str(temporary),
        ],
        stdout=subprocess.DEVNULL,
    )
    if temporary.stat().st_size != expected_size:
        raise RuntimeError(f"source size mismatch {key}")
    os.replace(temporary, dst)


def probe(path: Path) -> tuple[int, int, int, str]:
    stream = json.loads(
        run(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames,width,height,avg_frame_rate",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
        ).stdout
    )["streams"][0]
    return (
        int(stream["nb_read_frames"]),
        int(stream["width"]),
        int(stream["height"]),
        stream["avg_frame_rate"],
    )


def episode_paths(index: int) -> tuple[dict[str, Any], str, Path, Path]:
    episode = SEL["episodes"][index]
    short = (
        f"{index:03d}_{episode['lab']}-"
        f"{episode['episode_id'].split('+')[1]}-{episode['camera_serial']}"
    )
    work = ROOT / "work" / short
    return episode, short, work, ROOT / "checkpoints" / f"{short}.json"


def _prepare_source(index: int) -> dict[str, Any]:
    """Download and transcode one episode."""
    episode, short, work, _checkpoint_path = episode_paths(index)
    work.mkdir(parents=True, exist_ok=True)
    source = work / "source"
    source.mkdir(exist_ok=True)
    video = source / f"{episode['camera_serial']}.mp4"
    trajectory = source / "trajectory.h5"
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = (
            executor.submit(download_source, episode["source_objects"]["video"], video),
            executor.submit(
                download_source,
                episode["source_objects"]["trajectory"],
                trajectory,
            ),
        )
        for future in futures:
            future.result()
    inventory = work / "inventory.json"
    inventory.write_text(json.dumps(episode, indent=2, sort_keys=True) + "\n")
    ranges = episode["keep_ranges"]
    frames = sum(stop - start for start, stop in ranges)
    expression = "+".join(
        f"between(n\\,{start}\\,{stop - 1})" for start, stop in ranges
    )
    keep = source / "keep-range.mkv"
    if not keep.exists():
        run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video),
                "-vf",
                f"select='{expression}',setpts=N/60/TB",
                "-r",
                "60",
                "-an",
                "-c:v",
                "ffv1",
                "-level",
                "3",
                "-pix_fmt",
                "yuv420p",
                str(keep),
            ]
        )
    observed_frames = probe(keep)[0]
    if observed_frames != frames:
        raise RuntimeError(f"source frame mismatch {observed_frames}!={frames}")
    original = work / "original-video.mp4"
    if not original.exists():
        run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(keep),
                "-vf",
                "setpts=N/15/TB",
                "-r",
                "15",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(original),
            ]
        )
    original_probe = probe(original)
    if original_probe != (frames, 1280, 720, "15/1"):
        raise RuntimeError(f"original contract {original_probe!r}")
    return {
        "episode": episode,
        "short": short,
        "work": work,
        "source": source,
        "video": video,
        "trajectory": trajectory,
        "inventory": inventory,
        "keep": keep,
        "original": original,
        "frames": frames,
    }


def prepare_source(index: int) -> dict[str, Any]:
    """Prepare and cache one episode for a later GPU-stage consumer."""
    prepared = _prepare_source(index)
    with _prepared_sources_lock:
        _prepared_sources[index] = prepared
    return prepared


def consume_prepared_source(index: int) -> dict[str, Any]:
    with _prepared_sources_lock:
        prepared = _prepared_sources.pop(index, None)
    return prepared if prepared is not None else _prepare_source(index)


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main(index: int) -> None:
    episode, short, _work, checkpoint_path = episode_paths(index)
    state: dict[str, Any] = {
        "schema_version": "task264-validation-candidate-v3",
        "selection_index": index,
        "episode_id": episode["episode_id"],
        "short": short,
        "method_locked": "method-f:robotseg+fixed-genesis+boundary-veto",
        "frozen_experiment_run_id": (
            "36e31a3bfad2cdb02876dcfe51818c90f2c941e799a67bc5772cb17f60fee55d"
        ),
        "state": "starting",
        "uploaded": False,
        "timings_seconds": {},
    }
    if checkpoint_path.exists() and json.loads(
        checkpoint_path.read_text()
    ).get("uploaded"):
        print(json.dumps({"skip": short}))
        return
    checkpoint(checkpoint_path, state)
    try:
        stage_started = time.monotonic()
        prepared = consume_prepared_source(index)
        work = prepared["work"]
        frames = prepared["frames"]
        original = prepared["original"]
        state["timings_seconds"]["source"] = time.monotonic() - stage_started
        state.update(
            state="source_ready", frames=frames, source_sha256=sha(prepared["keep"])
        )
        checkpoint(checkpoint_path, state)

        stage_started = time.monotonic()
        robotseg_root = work / "robotseg"
        output = robotseg_root / "robot"
        if robotseg_annotation_loader is not None:
            annotation = robotseg_annotation_loader(index, episode, prepared, output)
            state["robotseg_annotation"] = {
                "entry_digest": annotation["entry_digest"],
                "mask_sha256": annotation["artifact"]["sha256"],
                "artifact": annotation["artifact"],
            }
        elif not (output / "binary-mask.mp4").exists():
            if robotseg_runner is not None:
                robotseg_runner(prepared["keep"], output, "robot", 15.0)
            else:
                raise RuntimeError(
                    "formal Task264 generation requires a frozen RobotSeg annotation"
                )
        robotseg_probe = probe(output / "binary-mask.mp4")
        if robotseg_probe != (frames, 1280, 720, "15/1"):
            raise RuntimeError(f"robotseg contract robot {robotseg_probe!r}")
        state["timings_seconds"]["robotseg"] = time.monotonic() - stage_started
        state["state"] = "robotseg_ready"
        checkpoint(checkpoint_path, state)

        stage_started = time.monotonic()
        genesis = ROOT / "genesis" / short
        if not (genesis / "report.json").exists():
            if genesis.exists():
                raise RuntimeError(f"incomplete create-only Genesis output {genesis}")
            if genesis_runner is not None:
                genesis_runner(short, work, genesis)
            else:
                run_login(
                    [
                        str(BASE / "venvs/genesis-white-model/bin/python"),
                        str(ROOT / "code/run_genesis_parts.py"),
                        short,
                        str(work),
                        str(genesis),
                    ]
                )
        state["timings_seconds"]["genesis"] = time.monotonic() - stage_started
        state["state"] = "genesis_ready"
        checkpoint(checkpoint_path, state)

        stage_started = time.monotonic()
        method_root = ROOT / "method-f"
        method = method_root / "results" / short
        if not (method / "report.json").exists():
            if method.exists():
                raise RuntimeError(f"incomplete create-only Method F output {method}")
            run_login(
                [
                    str(BASE / "venvs/urdf-projection/bin/python"),
                    str(ROOT / "code/run_method_f.py"),
                    short,
                    str(ROOT / "work"),
                    str(ROOT / "genesis"),
                    str(method_root),
                ]
            )
        report = json.loads((method / "report.json").read_text())
        state["timings_seconds"]["method_f"] = time.monotonic() - stage_started
        state["state"] = "method_f_ready"
        checkpoint(checkpoint_path, state)

        stage_started = time.monotonic()
        expected = {
            "original-video.mp4": original,
            "review-method-f-green.mp4": method / "review-method-f-green.mp4",
            "method-f-binary-mask.mp4": method / "method-f-binary-mask.mp4",
            "method-f-masked-video-gray.mp4": (
                method / "method-f-masked-video-gray.mp4"
            ),
        }

        def validate_media(item: tuple[str, Path]) -> None:
            name, path = item
            observed = probe(path)
            if observed != (frames, 1280, 720, "15/1"):
                raise RuntimeError(f"final contract {name} {observed!r}")
            run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"])

        with ThreadPoolExecutor(max_workers=4) as executor:
            for _unused in executor.map(validate_media, expected.items()):
                pass
        quality = ROOT / "quality" / short
        copies = {
            **expected,
            "review-keyframes.jpg": method / "review-keyframes.jpg",
            "report.json": method / "report.json",
            "inventory.json": prepared["inventory"],
            "genesis-report.json": genesis / "report.json",
        }
        with ThreadPoolExecutor(max_workers=4) as executor:
            digest_values = executor.map(sha, copies.values())
            digests = dict(zip(copies, digest_values))
        manifest = "".join(
            f"{digests[name]}  {name}\n" for name in sorted(copies)
        )
        if not quality.exists():
            quality.mkdir(parents=True)
            for name, source in copies.items():
                link_or_copy(source, quality / name)
            (quality / "artifacts.sha256").write_text(manifest)
        else:
            if {path.name for path in quality.iterdir()} != {
                *copies,
                "artifacts.sha256",
            }:
                raise RuntimeError(f"quality create-only collision {quality}")
            for name, source in copies.items():
                if sha(quality / name) != digests[name] or sha(source) != digests[name]:
                    raise RuntimeError(f"quality identity drift {quality / name}")
            if (quality / "artifacts.sha256").read_text() != manifest:
                raise RuntimeError(f"quality manifest drift {quality}")
        upload_tree(quality, f"{S3}/quality/scale-canary-v1/{short}/")
        source_files = [
            ROOT / "selection.json",
            ROOT / "selection-summary.json",
            ROOT / "code/select.py",
            ROOT / "code/run_episode.py",
            ROOT / "code/run_robotseg_method_f.py",
            ROOT / "code/run_genesis_parts.py",
            ROOT / "code/run_method_f.py",
            ROOT / "code/teacher_workers.py",
        ]
        for source in source_files:
            stem, extension = source.name.rsplit(".", 1)
            upload_one(
                source,
                f"{S3}/source-inventory/scale-canary-v1/"
                f"{stem}-{sha(source)[:16]}.{extension}",
            )
        state["timings_seconds"]["quality"] = time.monotonic() - stage_started
        artifact_digests = dict(digests)
        artifact_digests["artifacts.sha256"] = sha(quality / "artifacts.sha256")
        state.update(
            state="review_only_uploaded",
            uploaded=True,
            proxy_tier=report["quality"]["proxy_tier"],
            flags=report["quality"]["flags"],
            metrics=report["metrics"],
            artifacts=artifact_digests,
        )
        checkpoint(checkpoint_path, state)
        print(
            json.dumps(
                {
                    "episode": short,
                    "state": state["state"],
                    "frames": frames,
                    "proxy_tier": state["proxy_tier"],
                    "flags": state["flags"],
                    "timings_seconds": state["timings_seconds"],
                }
            ),
            flush=True,
        )
    except Exception as error:
        state.update(state="blocked", error=repr(error))
        checkpoint(checkpoint_path, state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int)
    arguments = parser.parse_args()
    if not 0 <= arguments.index < len(SEL.get("episodes", [])):
        raise SystemExit("index outside selection")
    main(arguments.index)

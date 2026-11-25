"""Run untrusted dataset-supplied Manim code in a bounded container."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


MANIM_IMAGE = (
    "manimcommunity/manim@sha256:"
    "fcfbe690ac5d7bf051fa3ec641adc95e1a280a82df46dbd1aee775c0fb56a660"
)
PLATFORM = "linux/amd64"
OUTPUT_LIMIT_BYTES = 2 * 1024 * 1024 * 1024
RENDER_COMPLETE_MARKER = "/output/.task595-render-complete"


@dataclass(frozen=True)
class RenderResult:
    video_path: Path
    logs: str


def extract_output_archive(archive_path: Path, render_dir: Path) -> None:
    """Extract regular files/directories without permitting archive path escapes."""
    destination = render_dir.resolve()
    seen: set[PurePosixPath] = set()
    total_bytes = 0
    with tarfile.open(archive_path, mode="r:") as archive:
        members = archive.getmembers()
        for member in members:
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError("container output archive contains an unsafe path")
            normalized = PurePosixPath(*(part for part in relative.parts if part != "."))
            if normalized in seen:
                raise RuntimeError("container output archive contains duplicate paths")
            seen.add(normalized)
            if not (member.isfile() or member.isdir()):
                raise RuntimeError("container output archive contains a non-regular entry")
            total_bytes += member.size
            if total_bytes > OUTPUT_LIMIT_BYTES:
                raise RuntimeError("container output exceeded the declared 2 GiB bound")
            target = destination.joinpath(*normalized.parts).resolve()
            if not target.is_relative_to(destination):
                raise RuntimeError("container output archive escapes the render directory")
        archive.extractall(render_dir, members=members)


def assert_image_available(docker_executable: str = "docker") -> None:
    if shutil.which(docker_executable) is None:
        raise RuntimeError(f"container runtime is unavailable: {docker_executable}")
    result = subprocess.run(
        [docker_executable, "image", "inspect", MANIM_IMAGE, "--format", "{{json .RepoDigests}}"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    digests = json.loads(result.stdout)
    if MANIM_IMAGE not in digests:
        raise RuntimeError("the exact pinned Manim image is not present locally")


def container_create_command(
    job_dir: Path,
    scene_class: str,
    container_name: str,
    *,
    docker_executable: str = "docker",
) -> list[str]:
    manim_command = [
        "manim",
        "--disable_caching",
        "--renderer",
        "cairo",
        "--fps",
        "30",
        "--resolution",
        "1920,1080",
        "--format",
        "mp4",
        "--media_dir",
        "/output",
        "--output_file",
        "full_video.mp4",
        "/job/scene.py",
        scene_class,
    ]
    render_and_hold = (
        f"{shlex.join(manim_command)} && "
        f"touch {shlex.quote(RENDER_COMPLETE_MARKER)} && sleep infinity"
    )
    return [
        docker_executable,
        "create",
        "--name",
        container_name,
        "--platform",
        PLATFORM,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "128",
        "--memory",
        "4g",
        "--cpus",
        "2",
        "--user",
        "1000:1000",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=1g",
        "--tmpfs",
        "/output:rw,nosuid,nodev,noexec,size=2g",
        "--env",
        "HOME=/tmp/home",
        "--env",
        "XDG_CACHE_HOME=/tmp/cache",
        "--env",
        "PATH=/usr/local/texlive/bin/x86_64-linux:/usr/local/bin:/usr/bin:/bin",
        "--volume",
        f"{job_dir.resolve()}:/job:ro",
        "--workdir",
        "/job",
        MANIM_IMAGE,
        "bash",
        "-c",
        render_and_hold,
    ]


def render_scene(
    *,
    job_dir: Path,
    render_dir: Path,
    scene_class: str,
    timeout_seconds: int,
    docker_executable: str = "docker",
) -> RenderResult:
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    assert_image_available(docker_executable)
    if render_dir.exists():
        if any(render_dir.iterdir()):
            raise FileExistsError(f"refusing to overwrite render directory: {render_dir}")
    else:
        render_dir.mkdir(parents=True)
    name = f"task595-{uuid.uuid4().hex}"
    created = False
    logs_text = ""
    try:
        subprocess.run(
            container_create_command(
                job_dir, scene_class, name, docker_executable=docker_executable
            ),
            check=True,
        )
        created = True
        subprocess.run(
            [docker_executable, "start", name],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + timeout_seconds
        while True:
            marker = subprocess.run(
                [docker_executable, "exec", name, "test", "-f", RENDER_COMPLETE_MARKER],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if marker.returncode == 0:
                break
            state = subprocess.run(
                [docker_executable, "inspect", name, "--format", "{{.State.Running}}"],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.strip()
            if state != "true":
                logs = subprocess.run(
                    [docker_executable, "logs", name],
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                detail = (logs.stdout + logs.stderr)[-8000:]
                raise RuntimeError(f"Manim container exited before completion:\n{detail}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Manim render exceeded {timeout_seconds} seconds")
            time.sleep(0.5)
        logs = subprocess.run(
            [docker_executable, "logs", name],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        logs_text = logs.stdout + logs.stderr
        output_archive = tempfile.NamedTemporaryFile(
            prefix="task595-output-", suffix=".tar", dir=render_dir.parent, delete=False
        )
        archive_path = Path(output_archive.name)
        try:
            with output_archive:
                subprocess.run(
                    [docker_executable, "exec", name, "tar", "-C", "/output", "-cf", "-", "."],
                    check=True,
                    stdout=output_archive,
                    timeout=120,
                )
            extract_output_archive(archive_path, render_dir)
        finally:
            archive_path.unlink(missing_ok=True)
    finally:
        if created:
            subprocess.run(
                [docker_executable, "rm", "--force", name],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    marker_path = render_dir / RENDER_COMPLETE_MARKER.rsplit("/", 1)[-1]
    if marker_path.exists():
        marker_path.unlink()
    files = list(render_dir.rglob("full_video.mp4"))
    if len(files) != 1:
        raise RuntimeError(f"expected exactly one full_video.mp4, found {len(files)}")
    if files[0].stat().st_size <= 0:
        raise RuntimeError("rendered full video is empty")
    total_bytes = sum(path.stat().st_size for path in render_dir.rglob("*") if path.is_file())
    if total_bytes > OUTPUT_LIMIT_BYTES:
        raise RuntimeError("container output exceeded the declared 2 GiB bound")
    return RenderResult(files[0], logs_text)

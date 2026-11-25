from __future__ import annotations

import asyncio
import base64
import json
import math
import uuid
from pathlib import Path

from .models import Config


async def process(*args: str, timeout: float = 60, limit: int = 64_000) -> dict:
    child = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )

    async def drain(stream):
        kept = bytearray()
        count = 0
        while chunk := await stream.read(65536):
            count += len(chunk)
            kept.extend(chunk[: max(0, limit - len(kept))])
        return kept.decode("utf-8", errors="replace"), count > limit

    try:
        async with asyncio.timeout(timeout):
            stdout, stderr = await asyncio.gather(drain(child.stdout), drain(child.stderr))
            code = await child.wait()
    except BaseException:
        if child.returncode is None:
            child.kill()
        await child.wait()
        raise
    return {
        "returncode": code,
        "stdout": stdout[0],
        "stderr": stderr[0],
        "truncated": stdout[1] or stderr[1],
    }


async def docker(*args: str, **kwargs) -> dict:
    result = await process("docker", *args, **kwargs)
    if result["returncode"]:
        raise RuntimeError(f"Docker failed: {result['stderr'][:2000]}")
    return result


# Executed in the isolated container, never against the host filesystem.
IMAGE_READER = """
import base64, io, json, pathlib, sys
from PIL import Image
p = pathlib.Path(sys.argv[1]).resolve(strict=True)
if not any(p.is_relative_to(root) for root in ('/input', '/work')):
    raise ValueError('Image outside task directories')
limit = int(sys.argv[2])
if not p.is_file() or p.stat().st_size > limit:
    raise ValueError('Image is not a regular file or exceeds image limit')
raw = p.read_bytes()
Image.MAX_IMAGE_PIXELS = 25000000
with Image.open(io.BytesIO(raw)) as im:
    if im.width * im.height > 25000000 or im.format not in ('PNG', 'JPEG', 'WEBP'):
        raise ValueError('Unsupported image format/dimensions')
    im.verify()
    mime = Image.MIME[im.format]
print(json.dumps({'mime': mime, 'data': base64.b64encode(raw).decode()}))
"""

MANIFEST_READER = """
import json, pathlib
result = []
for p in pathlib.Path('/work').rglob('*'):
    if p.is_file() and not p.is_symlink():
        result.append({'path': str(p), 'bytes': p.stat().st_size})
        if len(result) >= 5000:
            break
print(json.dumps(result))
"""


class DockerSandbox:
    def __init__(self, config: Config, input_dir: Path, run_id: str):
        self.config = config
        self.input_dir = input_dir.resolve()
        self.name = "videoeval-" + uuid.uuid4().hex
        self.run_id = run_id

    def create_args(self) -> list[str]:
        c = self.config
        threads = str(max(1, math.floor(c.cpus)))
        args = [
            "create",
            "--name",
            self.name,
            "--label",
            f"videoeval.run={self.run_id}",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "1000:1000",
            "--cpus",
            str(c.cpus),
            "--memory",
            f"{c.memory_mb}m",
            "--memory-swap",
            f"{c.memory_mb}m",
            "--pids-limit",
            str(c.pids),
            "--ulimit",
            "nofile=256:256",
            "--ulimit",
            f"fsize={c.work_mb * 1048576}",
            "--tmpfs",
            f"/work:rw,noexec,nosuid,nodev,size={c.work_mb}m,uid=1000,gid=1000",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=64m,uid=1000,gid=1000",
            "--shm-size",
            "16m",
            "--log-driver",
            "none",
            "--workdir",
            "/work",
            "--mount",
            f"type=bind,src={self.input_dir},dst=/input,readonly",
            "--env",
            f"OMP_NUM_THREADS={threads}",
            "--env",
            f"OPENBLAS_NUM_THREADS={threads}",
            "--env",
            f"MKL_NUM_THREADS={threads}",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
        ]
        if c.runtime:
            args += ["--runtime", c.runtime]
        return args + [c.image, "sleep", "infinity"]

    async def __aenter__(self):
        try:
            await docker(*self.create_args())
            await docker("start", self.name)
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def close(self):
        result = await process("docker", "rm", "-f", self.name)
        if result["returncode"] and "No such container" not in result["stderr"]:
            raise RuntimeError(f"Container cleanup failed: {result['stderr'][:1000]}")

    async def execute(self, argv: list[str], *, limit=64_000) -> dict:
        try:
            return await process(
                "docker", "exec", self.name, *argv, timeout=self.config.command_timeout, limit=limit
            )
        except TimeoutError as exc:
            await self.close()
            raise TimeoutError(
                f"Command exceeded {self.config.command_timeout:g} seconds; sandbox stopped"
            ) from exc
        except asyncio.CancelledError:
            # Killing the docker exec client does not kill processes inside the container.
            await self.close()
            raise

    async def image(self, path: str) -> tuple[bytes, str]:
        limit = self.config.max_image_mb * 1048576
        response = await self.execute(
            ["python", "-I", "-c", IMAGE_READER, path, str(limit)], limit=limit * 2
        )
        if response["returncode"] or response["truncated"]:
            raise ValueError(response["stderr"] or "Image output truncated")
        data = json.loads(response["stdout"])
        return base64.b64decode(data["data"], validate=True), data["mime"]

    async def manifest(self) -> list:
        response = await self.execute(["python", "-I", "-c", MANIFEST_READER], limit=1024 * 1024)
        if response["returncode"] or response["truncated"]:
            raise RuntimeError("Cannot record sandbox artifact inventory")
        return json.loads(response["stdout"])


async def preflight(config: Config) -> str:
    await docker("version", "--format", "{{.Server.Version}}")
    for attempt in range(3):
        try:
            result = await docker("image", "inspect", config.image, "--format", "{{.Id}}")
        except RuntimeError as exc:
            if "no such image" not in str(exc).lower():
                raise
            if attempt == 2:
                raise RuntimeError(
                    f"Sandbox image {config.image!r} was not found after 3 checks. "
                    "Verify the Docker context and build it with videoeval install --image "
                    + config.image
                ) from exc
            await asyncio.sleep(1)
        else:
            return result["stdout"].strip()


async def capacity(config: Config) -> dict:
    """Plan against the Docker daemon, including Docker Desktop's VM allocation."""
    result = await docker("info", "--format", "{{json .}}")
    info = json.loads(result["stdout"])
    memory_workers = int(info["MemTotal"] * 0.8 / (config.memory_mb * 1048576))
    if memory_workers < 1:
        raise ValueError("Docker memory budget cannot fit one sandbox; increase Docker memory")
    requested = 32 if config.workers == "auto" else config.workers
    workers = min(requested, memory_workers)
    return {
        "workers": workers,
        "docker_cpus": info["NCPU"],
        "docker_memory_bytes": info["MemTotal"],
        "memory_budget_fraction": 0.8,
    }


async def cleanup_run(run_id: str) -> None:
    result = await docker("ps", "-aq", "--filter", f"label=videoeval.run={run_id}")
    for container in result["stdout"].split():
        await docker("rm", "-f", container)

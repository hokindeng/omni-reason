#!/usr/bin/env python3
"""Persistent process adapters for the two isolated Task 264 GPU environments."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

RESULT_PREFIX = "TASK264_WORKER_RESULT "


class JsonLineWorker:
    def __init__(self, command: list[str], name: str):
        self.name = name
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def request(self, value: dict[str, Any]) -> dict[str, Any]:
        if self.process.poll() is not None:
            raise RuntimeError(
                f"{self.name} worker exited before request: {self.process.returncode}"
            )
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError(f"{self.name} worker pipes are unavailable")
        self.process.stdin.write(json.dumps(value, sort_keys=True) + "\n")
        self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                code = self.process.wait()
                raise RuntimeError(f"{self.name} worker exited without result: {code}")
            if not line.startswith(RESULT_PREFIX):
                print(f"[{self.name}] {line}", end="", file=sys.stderr, flush=True)
                continue
            result = json.loads(line[len(RESULT_PREFIX) :])
            if result.get("status") == "error":
                raise RuntimeError(f"{self.name} worker failed: {result.get('error')}")
            if result.get("status") != "ok":
                raise RuntimeError(f"unexpected {self.name} worker result: {result}")
            return result

    def close(self) -> None:
        if self.process.poll() is not None:
            if self.process.returncode:
                raise RuntimeError(
                    f"{self.name} worker exited unexpectedly: {self.process.returncode}"
                )
            return
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError(f"{self.name} worker pipes are unavailable")
        self.process.stdin.write('{"command":"stop"}\n')
        self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                break
            if line.startswith(RESULT_PREFIX):
                result = json.loads(line[len(RESULT_PREFIX) :])
                if result.get("status") == "stopped":
                    break
            else:
                print(f"[{self.name}] {line}", end="", file=sys.stderr, flush=True)
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError(f"{self.name} worker failed during shutdown")


class TeacherWorkers:
    def __init__(
        self, code_root: Path, teacher_root: Path, *, enable_robotseg: bool = True
    ):
        self.robotseg_worker = (
            JsonLineWorker(
                [
                    str(teacher_root / "venvs/robotseg-py310/bin/python"),
                    str(code_root / "run_robotseg_method_f.py"),
                    "--serve",
                ],
                "robotseg",
            )
            if enable_robotseg
            else None
        )
        genesis_command = [
            str(teacher_root / "venvs/genesis-white-model/bin/python"),
            str(code_root / "run_genesis_parts.py"),
            "--serve",
        ]
        self.genesis_worker = JsonLineWorker(
            ["runuser", "-l", "root", "-c", shlex.join(genesis_command)],
            "genesis",
        )

    def robotseg(
        self, video: Path, output: Path, category: str = "robot", fps: float = 15.0
    ) -> dict[str, Any]:
        if self.robotseg_worker is None:
            raise RuntimeError("RobotSeg worker is disabled for frozen-annotation generation")
        return self.robotseg_worker.request(
            {
                "video": str(video),
                "output": str(output),
                "category": category,
                "fps": fps,
            }
        )

    def genesis(self, item: str, root: Path, output: Path) -> dict[str, Any]:
        return self.genesis_worker.request(
            {"item": item, "root": str(root), "output": str(output)}
        )

    def close(self) -> None:
        errors = []
        for worker in (self.genesis_worker, self.robotseg_worker):
            if worker is None:
                continue
            try:
                worker.close()
            except Exception as error:
                errors.append(error)
        if errors:
            raise errors[0]

    def __enter__(self) -> "TeacherWorkers":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

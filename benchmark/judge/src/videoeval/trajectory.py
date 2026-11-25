from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agents import RunHooks
from pydantic import BaseModel


def plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    return value


def redact(value: Any) -> Any:
    value = plain(value)
    if isinstance(value, dict):
        return {
            k: "[REDACTED]"
            if re.search(
                r"api.?key|token$|password|secret|authorization|cookie|encrypted_content", k, re.I
            )
            and k not in {"input_tokens", "output_tokens", "total_tokens"}
            else redact(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, str):
        value = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}", "[REDACTED]", value)
        value = re.sub(r"(?i)(https?://[^\s?]+)\?[^\s\"']+", r"\1?[REDACTED]", value)
        value = re.sub(r"(?i)Bearer\s+[\w.\-]+", "Bearer [REDACTED]", value)
        value = re.sub(r"data:image/[^;]+;base64,[A-Za-z0-9+/=]+", "[IMAGE_DATA]", value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(redact(value), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Recorder:
    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "events.jsonl"
        self.viewed: list[dict] = []
        self.usage: list[dict] = []

    def emit(self, kind: str, **data: Any) -> None:
        record = {"time": datetime.now(UTC).isoformat(), "kind": kind, **data}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(redact(record), ensure_ascii=False) + "\n")
            stream.flush()

    def save_image(self, path: str, content: bytes, mime: str) -> str:
        sha = hashlib.sha256(content).hexdigest()
        extension = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[mime]
        relative = f"images/{sha}{extension}"
        target = self.directory / relative
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(content)
        event = {"sandbox_path": path, "artifact": relative, "sha256": sha, "bytes": len(content)}
        self.viewed.append(event)
        self.emit("image_viewed", **event)
        return relative


class TraceHooks(RunHooks):
    def __init__(self, recorder: Recorder, role: str):
        self.recorder, self.role = recorder, role
        self.last_input = []
        self.last_response = None

    async def on_llm_start(self, context, agent, system_prompt, input_items):
        self.last_input = copy.deepcopy(input_items)
        self.recorder.emit("model_input", role=self.role, system=system_prompt, items=input_items)

    async def on_llm_end(self, context, agent, response):
        self.last_response = response
        usage = {"role": self.role, **plain(response.usage)}
        self.recorder.usage.append(usage)
        self.recorder.emit("model_output", role=self.role, output=response.output, usage=usage)

    async def on_tool_start(self, context, agent, tool):
        self.recorder.emit(
            "tool_start",
            tool=tool.name,
            call_id=getattr(context, "tool_call_id", None),
            arguments=getattr(context, "tool_arguments", None),
        )

    async def on_tool_end(self, context, agent, tool, result):
        self.recorder.emit(
            "tool_end",
            tool=tool.name,
            call_id=getattr(context, "tool_call_id", None),
            result=result,
        )

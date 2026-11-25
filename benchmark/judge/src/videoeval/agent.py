from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import time

from agents import (
    Agent,
    AgentsException,
    ModelBehaviorError,
    RunConfig,
    Runner,
    function_tool,
)
from agents.tool import ToolOutputImage
from openai.types.shared import Reasoning
from pydantic import ValidationError

from .guard import CommandGuard, task_path
from .models import Config
from .prompts import task_messages
from .reviewer import Reviewer
from .scheduler import TerminalJobError
from .sdk import cached_run_config, model_settings
from .trajectory import Recorder, TraceHooks, plain


class HumanReviewRequired(AgentsException):
    """Preserve this signal through SDK tools so runtime can mark the sample terminal."""


class OutputRepairFailed(TerminalJobError):
    """The one in-context output correction failed; do not restart the sample automatically."""


async def run_agent(
    agent: Agent,
    payload: dict,
    recorder: Recorder,
    max_turns: int,
    output_model,
    *,
    run_config: RunConfig | None = None,
    cache_prefix: str = "",
):
    hooks = TraceHooks(recorder, "judge")
    run_config = cached_run_config(run_config, agent, cache_prefix)
    try:
        return await Runner.run(
            agent,
            task_messages(payload),
            max_turns=max_turns,
            hooks=hooks,
            run_config=run_config,
        )
    except ModelBehaviorError:
        # Only repair invalid final JSON/schema, never tool errors or safety refusals.
        response = hooks.last_response
        if response is None or any(item.type == "function_call" for item in response.output):
            raise
        text = "".join(
            content.text
            for item in response.output
            if item.type == "message"
            for content in item.content
            if content.type == "output_text"
        )
        if not text:
            raise
        try:
            output_model.model_validate_json(text, strict=True)
        except ValidationError as invalid:
            errors = invalid.errors(include_input=False, include_url=False)
        else:
            raise
        correction = (
            "Your final output failed JSON/schema validation. Correct that answer once, using "
            "the same task and all visual evidence already in this conversation. Do not restart "
            "analysis or call tools. Return only a complete "
            + output_model.__name__
            + " JSON object. Errors:\n"
            + json.dumps(errors, ensure_ascii=False)
        )
        history = [
            *hooks.last_input,
            *(item.model_dump(exclude_unset=True) for item in response.output),
            {"role": "user", "content": correction},
        ]
        recorder.emit("output_repair", errors=errors, correction=correction, attempt=1)
        try:
            result = await Runner.run(
                agent.clone(tools=[]),
                history,
                max_turns=1,
                hooks=hooks,
                run_config=run_config,
            )
        except Exception as exc:
            recorder.emit("output_repair_failed", reason=str(exc), retry=False)
            raise OutputRepairFailed(f"One output correction failed: {exc}") from exc
        recorder.emit("output_repaired", attempt=1)
        return result


class AgentTools:
    def __init__(
        self,
        sandbox,
        guard: CommandGuard,
        reviewer: Reviewer,
        recorder: Recorder,
        payload: dict,
        config: Config,
    ):
        self.sandbox, self.guard, self.reviewer = sandbox, guard, reviewer
        self.recorder, self.payload, self.config = recorder, payload, config
        self.lock = asyncio.Lock()

    async def shell(self, command: str, purpose: str) -> str:
        """Run task-local commands; unrecognized operations get independent safety review."""
        # Serialize review and execution so approved operations cannot race other tool calls.
        async with self.lock:
            started = time.monotonic()
            decision = self.guard.check(command)
            self.recorder.emit(
                "security", command=command, purpose=purpose, **dataclasses.asdict(decision)
            )
            if decision.action == "deny":
                return json.dumps({"blocked": True, "reason": decision.reason})
            if decision.action == "review":
                reviewed = await self.reviewer.review(
                    {
                        "command": command,
                        "purpose": purpose,
                        "permissions": {
                            "read": ["/input", "/work"],
                            "write": ["/work"],
                            "network": False,
                            "root": False,
                        },
                        "limits": self.config.model_dump(
                            include={"cpus", "memory_mb", "work_mb", "pids", "command_timeout"}
                        ),
                        "policy": self.guard.policy,
                    }
                )
                self.recorder.emit(
                    "security",
                    command=command,
                    action=reviewed.decision,
                    reason=reviewed.reason,
                    reviewed=True,
                    human_required=reviewed.decision in {"ask", "uncertain"},
                )
                if reviewed.decision in {"ask", "uncertain"}:
                    raise HumanReviewRequired(reviewed.reason)
                if reviewed.decision != "allow":
                    return json.dumps({"blocked": True, "reason": reviewed.reason})
                # Review never bypasses the hard layer.
                if self.guard.check(command).action == "deny":
                    raise RuntimeError("Policy changed during command review")
            response = await self.sandbox.execute(decision.argv)
            self.recorder.emit(
                "command_result",
                command=command,
                result=response,
                seconds=time.monotonic() - started,
            )
            return json.dumps(response, ensure_ascii=False)

    async def view_image(self, path: str) -> ToolOutputImage:
        """Actually view a PNG/JPEG/WebP from /input or /work through the vision model."""
        async with self.lock:
            if not task_path(path):
                raise ValueError("Image must be under /input or /work")
            content, mime = await self.sandbox.image(path)
            self.recorder.save_image(path, content, mime)
            return ToolOutputImage(
                image_url=f"data:{mime};base64,{base64.b64encode(content).decode()}", detail="high"
            )

    def definitions(self):
        return [
            function_tool(self.shell, failure_error_function=None),
            function_tool(self.view_image, failure_error_function=None),
        ]


def build_agent(
    name: str,
    instructions: str,
    config: Config,
    tools: list,
    output_type,
    cache_namespace: str,
    *,
    cache_prefix: str | None = None,
) -> Agent:
    """One Agent factory for every scoring mode, so model settings cannot drift."""
    settings = model_settings(config, cache_namespace, cache_prefix or instructions)
    settings.reasoning = Reasoning(effort=config.reasoning_effort)
    settings.parallel_tool_calls = False
    return Agent(
        name=name,
        instructions=instructions,
        model=config.model,
        model_settings=settings,
        tools=tools,
        output_type=output_type,
    )


def usage_summary(recorder: Recorder, config: Config) -> dict:
    total = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_input_tokens": 0,
    }
    cost = 0.0
    known = True
    for usage in recorder.usage:
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            total[key] += usage[key]
        prefix = "review_" if usage["role"] == "review" else ""
        inp = getattr(config, prefix + "input_price")
        cached_price = getattr(config, prefix + "cached_input_price")
        out = getattr(config, prefix + "output_price")
        details = plain(usage["input_tokens_details"])
        cached = details.get("cached_tokens", 0)
        written = details.get("cache_write_tokens", 0)
        total["cached_input_tokens"] += cached
        total["cache_write_input_tokens"] += written
        if inp is None or out is None or (cached and cached_price is None) or written:
            known = False
        else:
            cost += (
                (usage["input_tokens"] - cached) * inp
                + cached * (cached_price or 0)
                + usage["output_tokens"] * out
            ) / 1_000_000
    return {
        **total,
        "estimated_cost_usd": cost if known else None,
        "pricing": "user-provided per-million rates; null means unknown (including cache writes)",
    }

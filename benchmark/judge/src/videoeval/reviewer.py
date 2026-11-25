from __future__ import annotations

import json

from agents import Agent, RunConfig, Runner

from .models import Config, ReviewDecision
from .sdk import cached_run_config, model_settings
from .trajectory import Recorder, TraceHooks


class Reviewer:
    def __init__(
        self,
        config: Config,
        instructions: str,
        recorder: Recorder,
        run_config: RunConfig | None = None,
    ):
        self.recorder = recorder
        self.agent = Agent(
            name="command-review",
            instructions=instructions,
            model=config.review_model or config.model,
            tools=[],
            model_settings=model_settings(config, "videoeval:review:", instructions),
            output_type=ReviewDecision,
        )
        self.run_config = cached_run_config(run_config, self.agent, instructions)

    async def review(self, request: dict) -> ReviewDecision:
        self.recorder.emit("review_input", request=request)
        result = await Runner.run(
            self.agent,
            json.dumps(request, ensure_ascii=False),
            max_turns=1,
            run_config=self.run_config,
            hooks=TraceHooks(self.recorder, "review"),
        )
        decision = result.final_output
        self.recorder.emit("review_output", decision=decision)
        return decision

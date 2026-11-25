"""SDK configuration shared by scoring modes, without sharing their conversations."""

from dataclasses import replace

from agents import ModelSettings, RunConfig
from agents.retry import ModelRetrySettings, retry_policies
from agents.run_config import ModelInputData

from .api_concurrency import QUOTA_ERRORS
from .models import Config
from .trajectory import digest


def model_settings(config: Config, namespace: str, prefix: str) -> ModelSettings:
    return ModelSettings(
        store=False,
        extra_args={"prompt_cache_key": namespace + digest(prefix)[:32]},
        prompt_cache_options=(
            {"mode": "implicit", "ttl": config.prompt_cache_ttl}
            if config.prompt_cache_ttl != "provider"
            else None
        ),
    )


def run_config(config: Config, provider) -> RunConfig:
    # The caller supplies a shared AsyncOpenAI(max_retries=0): only the Runner retries.
    return RunConfig(
        tracing_disabled=True,
        model_provider=provider,
        model_settings=ModelSettings(
            retry=ModelRetrySettings(
                max_retries=config.api_retries,
                policy=retry_policies.all(
                    lambda context: context.normalized.error_code not in QUOTA_ERRORS,
                    retry_policies.provider_suggested(),
                ),
                backoff={"initial_delay": 1, "max_delay": 60, "multiplier": 2, "jitter": True},
            )
        ),
    )


def cached_run_config(config: RunConfig | None, agent, prefix: str) -> RunConfig:
    config = config or RunConfig(tracing_disabled=True)
    if agent.model_settings.prompt_cache_options is None:
        return config

    def cache_prefix(data):
        instructions = data.model_data.instructions or ""
        # Keep the exact instructions and their priority; only add cache boundaries.
        parts = [prefix, instructions[len(prefix) :]] if prefix else [instructions]
        blocks = [
            {"type": "input_text", "text": part, "prompt_cache_breakpoint": {"mode": "explicit"}}
            for part in parts
            if part
        ]
        developer = {"role": "developer", "content": blocks}
        items = list(data.model_data.input)
        # Output repair uses the recorded, already-filtered input. Do not duplicate it.
        if items and items[0] == developer:
            items = items[1:]
        return ModelInputData(input=[developer, *items], instructions=None)

    return replace(config, call_model_input_filter=cache_prefix)

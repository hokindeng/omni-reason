from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal

from openai.types.shared.reasoning_effort import ReasoningEffort
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Sample(BaseModel):
    model_config = ConfigDict(extra="allow")
    task_id: str = Field(min_length=1)
    task_name: str | None = None
    sample_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    input: Any = None
    reference: Any = None
    target: Any = None
    output: Any
    criteria: Any = None

    @model_validator(mode="before")
    @classmethod
    def normalize_target(cls, data):
        if isinstance(data, dict) and "ground_truth" in data:
            if "target" in data and data["target"] != data["ground_truth"]:
                raise ValueError("target and ground_truth are aliases; their values must agree")
            data = {**data, "target": data["ground_truth"]}
            del data["ground_truth"]
        return data

    @property
    def key(self) -> str:
        # IDs are labels, never filesystem paths.
        return hashlib.sha256(json.dumps([self.task_id, self.sample_id]).encode()).hexdigest()[:24]


class Evidence(BaseModel):
    timestamp_seconds: float | None = None
    image: str | None = None
    observation: str


class ReviewDecision(BaseModel):
    decision: Literal["allow", "deny", "ask", "uncertain"]
    reason: str


class Config(BaseModel):
    """Run configuration.

    The core program knows nothing about any scoring mode: `protocol` selects
    one, and `protocol_options` carries that mode's own settings.
    """

    model_config = ConfigDict(extra="forbid")
    model: str
    reasoning_effort: ReasoningEffort = "high"
    protocol: str = "gpt-as-judge"
    protocol_options: dict[str, str] = Field(default_factory=dict)
    review_model: str | None = None
    workers: Annotated[int, Field(ge=1)] | Literal["auto"] = "auto"
    cpus: float = Field(default=1, gt=0)
    memory_mb: int = Field(default=2048, ge=256)
    work_mb: int = Field(default=512, ge=16)
    pids: int = Field(default=128, ge=16)
    timeout: float = Field(default=600, gt=0)
    command_timeout: float = Field(default=120, gt=0)
    max_turns: int = Field(default=30, ge=1)
    retries: int = Field(default=1, ge=0)
    api_retries: int = Field(default=5, ge=0)
    prompt_cache_ttl: Literal["30m", "12h", "provider"] = "30m"
    image: str = "videoeval-sandbox:0.1.0"
    runtime: str | None = None
    max_media_mb: int = Field(default=2048, ge=1)
    max_image_mb: int = Field(default=10, ge=1, le=20)
    input_price: float | None = Field(default=None, ge=0)
    cached_input_price: float | None = Field(default=None, ge=0)
    output_price: float | None = Field(default=None, ge=0)
    review_input_price: float | None = Field(default=None, ge=0)
    review_cached_input_price: float | None = Field(default=None, ge=0)
    review_output_price: float | None = Field(default=None, ge=0)


def load_dataset(path: Path) -> list[Sample]:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        records = json.loads(text)
        if isinstance(records, dict):
            records = records["samples"]
    samples = [Sample.model_validate(record) for record in records]
    keys = [sample.key for sample in samples]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate (task_id, sample_id) in dataset")
    if not samples:
        raise ValueError("Dataset is empty")
    return samples

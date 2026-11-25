"""Versioned human-verified Prompt clarifications for ambiguous ReCo rows."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .config import (
    EXPECTED_PROMPT_CLARIFICATIONS,
    EXPECTED_PROMPT_CLARIFICATIONS_SHA256,
)


POLICY_PATH = Path(__file__).resolve().parents[2] / "verification" / "prompt_clarifications.json"


@dataclass(frozen=True)
class PromptClarification:
    config_row_index: int
    expected_publisher_prompt: str
    clarified_prompt: str
    clarification_kind: str
    visual_basis: str


@dataclass(frozen=True)
class PromptClarificationPolicy:
    sha256: str
    policy: str
    coordinate_convention: str
    records: dict[int, PromptClarification]


def load_prompt_clarifications(path: Path = POLICY_PATH) -> PromptClarificationPolicy:
    payload_bytes = path.read_bytes()
    digest = hashlib.sha256(payload_bytes).hexdigest()
    if digest != EXPECTED_PROMPT_CLARIFICATIONS_SHA256:
        raise ValueError("Task 153 Prompt-clarification policy digest differs")
    payload = json.loads(payload_bytes)
    if set(payload) != {
        "schema_version",
        "policy",
        "coordinate_convention",
        "records",
    } or payload["schema_version"] != "task153-prompt-clarifications/1":
        raise ValueError("Task 153 Prompt-clarification policy schema differs")
    if not isinstance(payload["policy"], str) or not payload["policy"]:
        raise ValueError("Task 153 Prompt-clarification policy statement is empty")
    if not isinstance(payload["coordinate_convention"], str) or not payload[
        "coordinate_convention"
    ]:
        raise ValueError("Task 153 Prompt coordinate convention is empty")
    rows = payload["records"]
    if not isinstance(rows, list) or len(rows) != EXPECTED_PROMPT_CLARIFICATIONS:
        raise ValueError("Task 153 Prompt-clarification count differs")
    records: dict[int, PromptClarification] = {}
    required = {
        "config_row_index",
        "expected_publisher_prompt",
        "clarified_prompt",
        "clarification_kind",
        "visual_basis",
    }
    for row in rows:
        if not isinstance(row, dict) or set(row) != required:
            raise ValueError("Task 153 Prompt-clarification record schema differs")
        record = PromptClarification(**row)
        if (
            not isinstance(record.config_row_index, int)
            or record.config_row_index < 0
            or not record.expected_publisher_prompt.startswith("Replace ")
            or not record.clarified_prompt.startswith("Replace ")
            or record.expected_publisher_prompt == record.clarified_prompt
            or not record.clarification_kind
            or not record.visual_basis
            or record.config_row_index in records
        ):
            raise ValueError("invalid Task 153 Prompt-clarification record")
        records[record.config_row_index] = record
    return PromptClarificationPolicy(
        sha256=digest,
        policy=payload["policy"],
        coordinate_convention=payload["coordinate_convention"],
        records=records,
    )


def apply_prompt_clarification(
    *,
    config_row_index: int,
    publisher_prompt: str,
    normalized_prompt: str,
    policy: PromptClarificationPolicy,
) -> tuple[str, str]:
    record = policy.records.get(config_row_index)
    if record is None:
        return normalized_prompt, "none"
    if (
        publisher_prompt != record.expected_publisher_prompt
        or normalized_prompt != record.expected_publisher_prompt
    ):
        raise ValueError(
            f"Task 153 publisher Prompt drifted at config row {config_row_index}"
        )
    return record.clarified_prompt, record.clarification_kind

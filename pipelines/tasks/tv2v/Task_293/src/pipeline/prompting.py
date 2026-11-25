"""Human-readable Prompt construction with source-derived action auditing."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Sequence

from .config import DEFAULT_CONFIG, PipelineConfig
from .manifests import ProprioSpec


def _finite_vector(
    value: Sequence[Any], *, expected: int, label: str
) -> tuple[float, ...]:
    if len(value) != expected:
        raise ValueError(f"{label} must contain exactly {expected} values")
    result: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{label}[{index}] is not numeric")
        parsed = float(item)
        if not math.isfinite(parsed):
            raise ValueError(f"{label}[{index}] is not finite")
        result.append(parsed)
    return tuple(result)


@dataclass(frozen=True)
class PromptRecord:
    task_language: str
    state_t: tuple[float, ...]
    future_actions: tuple[tuple[float, ...], ...]
    text: str
    sha256: str


def build_prompt(
    *,
    task_language: str,
    state_t: Sequence[Any],
    future_actions: Sequence[Sequence[Any]],
    proprio: ProprioSpec,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> PromptRecord:
    """Build the model-facing Prompt and separately audit native numeric arrays.

    The publisher's 14-D ``/action/joint/position`` values equal observed joint
    state. They remain source-audit evidence, but putting all 420 future values
    in the model-facing Prompt would be unreadable and would leak target-period
    pose. The action-config text is publisher-authored, horizon-bound, and is
    therefore the actual action condition presented to the model.
    """

    config.validate()
    if (
        not isinstance(task_language, str)
        or not task_language
        or task_language != task_language.strip()
    ):
        raise ValueError("task language instruction must be non-empty and trimmed")
    state = _finite_vector(state_t, expected=config.state_dim, label="state_t")
    if len(future_actions) != config.action_frames:
        raise ValueError(
            f"future_actions must contain exactly {config.action_frames} rows"
        )
    actions = tuple(
        _finite_vector(
            row,
            expected=config.action_dim,
            label=f"future_actions[{index}]",
        )
        for index, row in enumerate(future_actions)
    )
    if proprio.action_semantics != "released-joint-position-action-equals-state":
        raise ValueError("unexpected publisher action semantics")

    text = (
        f"Using the preceding {config.input_frames} synchronized frames "
        f"({config.input_seconds:.1f} seconds) in the fixed head | left wrist | "
        "right wrist layout, predict the immediately following "
        f"{config.target_frames} frames ({config.target_seconds:.1f} seconds) "
        f"at the native {config.rate_hz} FPS.\n\n"
        f"Planned robot action: {task_language}\n\n"
        "Preserve the same episode, scene identity, three-view layout, geometry, "
        "motion continuity, framing, frame order, and timing. Do not add overlays, "
        "labels, or invented camera views."
    )
    return PromptRecord(
        task_language=task_language,
        state_t=state,
        future_actions=actions,
        text=text,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def validate_prompt_bytes(
    value: bytes,
    *,
    expected: PromptRecord,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("prompt.txt must be valid UTF-8 text") from error
    if text != expected.text:
        raise ValueError("prompt.txt differs from the source-derived action Prompt")
    if "Planned robot action: " + expected.task_language not in text:
        raise ValueError("prompt.txt omits the publisher action instruction")
    if "future_actions" in text or "state_t" in text:
        raise ValueError("prompt.txt exposes numeric source-audit arrays")
    observed_sha256 = hashlib.sha256(value).hexdigest()
    if observed_sha256 != expected.sha256:
        raise ValueError("Prompt SHA-256 mismatch")
    return {
        "schema": config.prompt_schema,
        "action_instruction": expected.task_language,
        "source_audit_state_dim": len(expected.state_t),
        "source_audit_action_shape": [
            len(expected.future_actions),
            len(expected.future_actions[0]),
        ],
        "sha256": observed_sha256,
        "valid": True,
    }

"""Operator-selected evaluation protocols.

The scheduler never interprets a result schema: every mode owns its own
output format. The core program only provides the generic run interface, so a
mode can be added, changed or removed without touching another mode.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Protocol

from agents import RunConfig

from .models import Config
from .trajectory import Recorder, digest

@dataclass
class EvaluationContext:
    payload: dict
    sandbox: object
    recorder: Recorder
    config: Config
    skill: str
    policy: dict
    review_prompt: str
    snapshots: dict[str, str] = field(default_factory=dict)
    task_skill: str | None = None
    run_config: RunConfig | None = None


class EvaluationProtocol(Protocol):
    """A scoring mode.

    Required: ``name``, ``version`` and ``async evaluate(context) -> dict``.

    Optional hooks a mode may implement:
    - ``instruction_file() -> str``: the name of its own instruction file.
    - ``default_instruction() -> str``: its packaged instruction text.
    - ``snapshots(config) -> dict[str, str]``: extra data files it needs,
      written into the run snapshots and hash-bound with the run.
    - ``instructions(context) -> str | None``: the instruction text it will
      really use, when that differs from the packaged one.
    - ``summarize(rows, run, manifest) -> dict``: its own report aggregation.
    - ``review_checklist() -> str``: its own candidate instruction checklist.
    """

    name: str
    version: str

    async def evaluate(self, context: EvaluationContext) -> dict: ...


def load_protocol(spec: str) -> EvaluationProtocol:
    if ":" not in spec:
        matches = list(entry_points(group="videoeval.protocols", name=spec))
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous protocol {spec!r}; install its plugin")
        spec = matches[0].value
    module, separator, name = spec.partition(":")
    if not separator:
        raise ValueError("Protocol must be a registered name or module:ProtocolClass")
    # This is operator configuration, never a field chosen by a sample or an agent.
    protocol = getattr(importlib.import_module(module), name)()
    if not callable(protocol.evaluate) or not protocol.name or not protocol.version:
        raise ValueError("Protocol must supply name, version and async evaluate(context)")
    return protocol


def protocol_hash(protocol: EvaluationProtocol) -> str:
    """Fingerprint only the selected mode's Python package, including its helpers."""
    module = importlib.import_module(type(protocol).__module__)
    root = Path(module.__file__).parent
    return digest(
        "\n".join(
            path.relative_to(root).as_posix() + ":" + path.read_text(encoding="utf-8")
            for path in sorted(root.rglob("*.py"))
        )
    )

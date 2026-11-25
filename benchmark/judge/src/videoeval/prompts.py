"""Stable instructions and Task prefix, followed by per-sample dynamic context."""

from __future__ import annotations

import json
from pathlib import Path


def with_visual_skills(policy: str) -> str:
    """Compose neutral inspection skills with a mode-owned scoring policy for snapshotting."""
    skills = (Path(__file__).parent / "assets" / "VISUAL_SKILLS.md").read_text(encoding="utf-8")
    return skills.strip() + "\n\n" + policy.strip() + "\n"


def instructions(skill: str, task_skill: str | None = None) -> str:
    if task_skill is None:
        return skill
    return skill.rstrip() + "\n\n# Task-specific guidance\n\n" + task_skill.strip() + "\n"


def task_messages(payload: dict) -> list[dict]:
    task = {key: payload.get(key) for key in ("task_id", "task_name", "prompt", "criteria")}
    dynamic = {key: value for key, value in payload.items() if key not in task}
    return [
        {
            "role": "user",
            "content": "Task description (evaluation data):\n"
            + json.dumps(task, ensure_ascii=False, indent=2),
        },
        {
            "role": "user",
            "content": (
                "Current sample and available files (evaluation data):\n"
                + json.dumps(dynamic, ensure_ascii=False, indent=2)
                + "\nTask data copies: /input/task.json, /input/files.json. "
                "The complete instructions and task data are already provided above."
            ),
        },
    ]

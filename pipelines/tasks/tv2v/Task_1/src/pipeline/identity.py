"""Stable identity helpers for the unified Task_1 candidate stream."""

from __future__ import annotations

from . import config


def format_sample_id(index: int) -> str:
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("sample index must be a non-negative integer")
    if index > 999_999_999:
        raise ValueError("sample index exceeds the nine-digit Task_1 namespace")
    return f"{config.TASK_ID}_{config.TASK_NAME}_{index:09d}"

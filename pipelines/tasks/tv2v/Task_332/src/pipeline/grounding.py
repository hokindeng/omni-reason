"""Scene-level Prompt policy for 1:2 future prediction."""

from __future__ import annotations

import hashlib
from typing import Any

from . import config


def prompt_for_record(record: dict[str, Any]) -> str:
    del record
    return config.PROMPT_TEMPLATE


def prompt_sha256(record: dict[str, Any]) -> str:
    return hashlib.sha256((prompt_for_record(record) + "\n").encode("utf-8")).hexdigest()

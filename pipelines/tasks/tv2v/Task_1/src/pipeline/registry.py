"""Load and cross-check the frozen Task_1 source/profile registries."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config


@dataclass(frozen=True)
class RegistryBundle:
    source_registry: dict[str, Any]
    profile_registry: dict[str, Any]
    sources_by_id: dict[str, dict[str, Any]]
    profiles_by_id: dict[str, dict[str, Any]]


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: registry root must be an object")
    return value


def load_registries(
    source_path: Path = config.SOURCE_REGISTRY,
    profile_path: Path = config.PROFILE_REGISTRY,
) -> RegistryBundle:
    source_registry = _load(source_path)
    profile_registry = _load(profile_path)
    sources = source_registry["source_families"]
    profiles = profile_registry["profiles"]
    sources_by_id = {row["source_id"]: row for row in sources}
    profiles_by_id = {row["profile_id"]: row for row in profiles}
    if len(sources_by_id) != len(sources):
        raise ValueError("source registry contains duplicate source_id values")
    if len(profiles_by_id) != len(profiles):
        raise ValueError("profile registry contains duplicate profile_id values")
    if set(row["source_id"] for row in profiles) - sources_by_id.keys():
        raise ValueError("profile registry references an unknown source family")
    if profile_registry["task"]["id"] != config.TASK_ID:
        raise ValueError("profile registry task.id does not match pipeline config")
    if profile_registry["task"]["name"] != config.TASK_NAME:
        raise ValueError("profile registry task.name does not match pipeline config")
    return RegistryBundle(
        source_registry=source_registry,
        profile_registry=profile_registry,
        sources_by_id=sources_by_id,
        profiles_by_id=profiles_by_id,
    )

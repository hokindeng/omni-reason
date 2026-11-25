"""Versioned, fail-closed semantic prompts for TCOW Rubric source clips.

TCOW's distributed PNG names encode temporal roles and keyframes, not object or action language.
This manifest supplies the reviewed source-level semantics needed to make each canonical prompt
request the target action without leaking the tracked object's hidden state or later reappearance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping


SEMANTIC_PROMPT_SCHEMA_VERSION = "1.2"
MANIFEST_PATH = Path(__file__).with_name("tcow_rubric_semantics.json")


class SemanticManifestError(ValueError):
    """Raised when source semantics are incomplete, malformed, or ambiguous."""


@dataclass(frozen=True)
class SemanticPrompt:
    """Stable, human-reviewed, temporally ordered semantics for one Raw source video."""

    source_relative_path: str
    tracked_object: str
    occluder: str
    target_actions: tuple[str, ...]


def _nonempty_string(value: object, field: str, source_relative_path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SemanticManifestError(f"{source_relative_path}: {field} must be a non-empty string")
    return value.strip()


def _action_sequence(value: object, source_relative_path: str) -> tuple[str, ...]:
    """Validate one or more complete, ordered target actions."""

    if not isinstance(value, list) or not value:
        raise SemanticManifestError(f"{source_relative_path}: target_actions must be a non-empty list")
    return tuple(
        _nonempty_string(action, f"target_actions[{index}]", source_relative_path)
        for index, action in enumerate(value)
    )


def load_semantic_manifest(path: Path = MANIFEST_PATH) -> dict[str, SemanticPrompt]:
    """Read the reviewed manifest and reject duplicate or malformed source records."""

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SemanticManifestError(f"semantic prompt manifest is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SemanticManifestError(f"semantic prompt manifest is invalid JSON: {path}") from exc
    if not isinstance(payload, Mapping) or payload.get("schema_version") != SEMANTIC_PROMPT_SCHEMA_VERSION:
        raise SemanticManifestError(
            f"semantic prompt manifest must declare schema_version {SEMANTIC_PROMPT_SCHEMA_VERSION!r}"
        )
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise SemanticManifestError("semantic prompt manifest must contain a non-empty records list")
    result: dict[str, SemanticPrompt] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise SemanticManifestError("semantic prompt manifest records must be objects")
        source_relative_path = _nonempty_string(record.get("source_relative_path"), "source_relative_path", "<record>")
        if source_relative_path in result:
            raise SemanticManifestError(f"duplicate semantic prompt record: {source_relative_path}")
        result[source_relative_path] = SemanticPrompt(
            source_relative_path=source_relative_path,
            tracked_object=_nonempty_string(record.get("tracked_object"), "tracked_object", source_relative_path),
            occluder=_nonempty_string(record.get("occluder"), "occluder", source_relative_path),
            target_actions=_action_sequence(record.get("target_actions"), source_relative_path),
        )
    return result


def validate_manifest_coverage(
    candidate_paths: Iterable[str], semantic_prompts: Mapping[str, SemanticPrompt]
) -> None:
    """Require exactly one semantic record for every currently eligible Raw candidate."""

    candidates = set(candidate_paths)
    missing = sorted(candidates - set(semantic_prompts))
    extra = sorted(set(semantic_prompts) - candidates)
    if missing or extra:
        fragments: list[str] = []
        if missing:
            fragments.append(f"missing semantics for {missing}")
        if extra:
            fragments.append(f"semantics have no eligible candidate {extra}")
        raise SemanticManifestError("; ".join(fragments))


def render_prompt(semantic: SemanticPrompt) -> str:
    """Render the complete visible target-action sequence, never the hidden outcome."""

    return f"Continue the video: {', then '.join(semantic.target_actions)}."


def metadata_semantics(semantic: SemanticPrompt) -> dict[str, object]:
    """Return the stable structured facts recorded under metadata.optional."""

    return {
        "schema_version": SEMANTIC_PROMPT_SCHEMA_VERSION,
        "source_relative_path": semantic.source_relative_path,
        "tracked_object": semantic.tracked_object,
        "occluder": semantic.occluder,
        "target_actions": list(semantic.target_actions),
    }


def semantic_from_metadata(value: object) -> SemanticPrompt:
    """Validate semantic facts already stored in one generated sample."""

    if not isinstance(value, Mapping):
        raise SemanticManifestError("metadata.optional.semantic_prompt must be an object")
    if value.get("schema_version") != SEMANTIC_PROMPT_SCHEMA_VERSION:
        raise SemanticManifestError(
            f"metadata.optional.semantic_prompt.schema_version must be {SEMANTIC_PROMPT_SCHEMA_VERSION!r}"
        )
    return SemanticPrompt(
        source_relative_path=_nonempty_string(
            value.get("source_relative_path"), "source_relative_path", "metadata.semantic_prompt"
        ),
        tracked_object=_nonempty_string(value.get("tracked_object"), "tracked_object", "metadata.semantic_prompt"),
        occluder=_nonempty_string(value.get("occluder"), "occluder", "metadata.semantic_prompt"),
        target_actions=_action_sequence(value.get("target_actions"), "metadata.semantic_prompt"),
    )

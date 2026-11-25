"""Composition rules for Task 276's source-neutral candidate manifest."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import config


def compose_unified_records(
    vitex_records: Sequence[Mapping[str, Any]],
    vte_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve ViTeX order, append numeric VTE order, and assign ordinals."""
    if len(vitex_records) != config.VITEX_EXPECTED_RECORDS:
        raise ValueError(f"expected {config.VITEX_EXPECTED_RECORDS} ViTeX records")
    if len(vte_records) != config.VTE_EXPECTED_RECORDS:
        raise ValueError(f"expected {config.VTE_EXPECTED_RECORDS} VTE-Bench records")

    vitex = [dict(record) for record in vitex_records]
    vte = [dict(record) for record in vte_records]
    for record in vitex:
        if record.get("source_kind") != "vitex":
            raise ValueError("ViTeX record has invalid source_kind")
    for record in vte:
        source_id = record.get("source_id")
        if record.get("source_kind") != "vte-bench":
            raise ValueError("VTE-Bench record has invalid source_kind")
        if not isinstance(source_id, str) or not source_id.isascii() or not source_id.isdigit():
            raise ValueError("VTE-Bench source_id must contain only ASCII digits")

    combined = vitex + sorted(vte, key=lambda record: (int(record["source_id"]), record["source_id"]))
    identities = [(record.get("source_kind"), record.get("source_id")) for record in combined]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate source identity")

    return [record | {"ordinal": ordinal} for ordinal, record in enumerate(combined, 1)]

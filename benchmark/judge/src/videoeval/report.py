"""Run reports.

The core only knows the generic run facts. A scoring mode owns its own
aggregation and returns it through the protocol's ``summarize`` hook, so a
mode's report never depends on another mode's fields.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .protocols import load_protocol
from .runtime import export_results
from .scheduler import Store


def run_manifest(run: Path) -> dict:
    manifest_path = run / "run.json"
    if not manifest_path.is_file():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def run_protocol(run: Path):
    """The protocol of a finished run, when its package is still importable."""
    manifest = run_manifest(run)
    spec = (manifest.get("protocol") or {}).get("spec")
    if not spec:
        return None
    return load_protocol(spec)


def default_summary(rows: list[dict]) -> dict:
    """Generic run facts, used when the mode's own aggregation is unavailable."""
    return {
        "mode": "unknown",
        "states": dict(Counter(r["status"] for r in rows)),
        "tasks": {},
        "attempts": sum(r["attempts"] for r in rows),
        "human_required": sum(r["terminal"] for r in rows),
    }


def report(run: Path) -> dict:
    store = Store(run / "state.sqlite")
    try:
        rows = store.rows()
    finally:
        store.close()
    protocol = run_protocol(run)
    summarizer = getattr(protocol, "summarize", None)
    manifest = run_manifest(run)
    summary = summarizer(rows, run, manifest) if callable(summarizer) else default_summary(rows)
    summary["mode"] = (manifest.get("protocol") or {}).get("name", "unknown")
    # Generic run facts that no mode owns.
    summary["protocols"] = {
        key: value
        for key, value in Counter(
            (row["result"] or {}).get("protocol") for row in rows if row["result"]
        ).items()
        if key
    }
    return summary


def events(run: Path, sample: str | None = None, task: str | None = None):
    store = Store(run / "state.sqlite")
    try:
        rows = store.rows()
    finally:
        store.close()
    for row in rows:
        payload = row["payload"]
        if sample and sample != payload["sample_id"]:
            continue
        if task and task != payload["task_id"]:
            continue
        for path in sorted((run / "samples" / row["key"]).glob("attempt-*/events.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                yield {
                    "task_id": payload["task_id"],
                    "sample_id": payload["sample_id"],
                    "attempt": path.parent.name,
                    **item,
                }


def export(run: Path):
    store = Store(run / "state.sqlite")
    try:
        export_results(run, store.rows())
    finally:
        store.close()

"""Offline diagnostics and opt-in candidate experiments.

The flow is generic: it reads the run's own events, proposes a candidate
instruction file built from the instruction the run actually used, and the
mode supplies its own review checklist. Nothing here knows what a score or a
verdict means, so one mode's diagnostics never shape another mode's.
"""

from __future__ import annotations

import json
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from .models import Sample
from .report import events, run_manifest, run_protocol
from .scheduler import Store
from .trajectory import digest, write_json

DEFAULT_CHECKLIST = (
    "\n## Candidate review checklist\n"
    "Before repeating a command, identify what new evidence it will provide. Track inspected\n"
    "timestamps and unresolved criteria. Before finishing, check that each conclusion has\n"
    "visible support. Keep Python sources short and bounded to make independent safety review\n"
    "easier.\n"
)


def findings_for(run: Path) -> list[dict]:
    findings = []
    grouped = defaultdict(list)
    for event in events(run):
        grouped[(event["task_id"], event["sample_id"], event["attempt"])].append(event)
    for (task, sample, attempt), history in grouped.items():
        counts = Counter(e["kind"] for e in history)
        commands = [e["command"] for e in history if e["kind"] == "command_result"]
        issues = []
        if counts["final"] and not counts["image_viewed"]:
            issues.append("Final answer without any viewed images")
        if len(commands) != len(set(commands)):
            issues.append("Repeated identical commands; inspect whether repeat was useful")
        if counts["review_input"] > max(3, len(commands) // 2):
            issues.append("Frequent safety reviews; inspect source patterns before changing policy")
        denied = [e for e in history if e["kind"] == "security" and e["action"] == "deny"]
        if denied:
            issues.append(
                f"{len(denied)} denied commands; inspect task relevance and policy reasons"
            )
        if issues:
            findings.append(
                {"task_id": task, "sample_id": sample, "attempt": attempt, "issues": issues}
            )
    return findings


def optimize(run: Path) -> Path:
    """Propose a candidate instruction file for the run's own mode."""
    protocol = run_protocol(run)
    manifest = run_manifest(run)
    name = manifest["instruction_file"]
    checklist = (
        protocol.review_checklist()
        if protocol is not None and hasattr(protocol, "review_checklist")
        else DEFAULT_CHECKLIST
    )
    base_path = run / "snapshots" / name
    if not base_path.is_file():
        raise ValueError(f"Run has no {name} snapshot to build a candidate from")
    candidate = base_path.read_text(encoding="utf-8") + checklist
    directory = run / "optimization" / digest(candidate)[:12]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(candidate, encoding="utf-8")
    write_json(
        directory / "analysis.json",
        {
            "method": "deterministic diagnostics; human validation required",
            "limitations": (
                "No claim of ground-truth accuracy, temporal coverage or semantic correctness"
            ),
            "mode": (manifest.get("protocol") or {}).get("name"),
            "base_instruction": name,
            "findings": findings_for(run),
            "candidate_sha256": digest(candidate),
            "activated": False,
        },
    )
    return directory


def experiment(baseline: Path, candidate_skill: Path, output: Path) -> None:
    """Prepare a same-sample experiment that uses the candidate instructions."""
    manifest = run_manifest(baseline)
    store = Store(baseline / "state.sqlite")
    try:
        samples = [row["payload"] for row in store.rows()]
    finally:
        store.close()
    # An experiment inherits the frozen inputs, never reloads external paths.
    texts = {}
    for name, expected in manifest["snapshots"].items():
        text = (baseline / "snapshots" / name).read_text(encoding="utf-8")
        if digest(text) != expected:
            raise ValueError(f"Run snapshot modified: {name}")
        texts[name] = text
    texts[manifest["instruction_file"]] = candidate_skill.read_text(encoding="utf-8")
    output.mkdir(parents=True, exist_ok=False)
    snapshots = output / "snapshots"
    snapshots.mkdir()
    for name, text in texts.items():
        (snapshots / name).write_text(text, encoding="utf-8")
    current = {
        **manifest,
        "run_id": uuid.uuid4().hex,
        "baseline_run": str(baseline.resolve()),
        "snapshots": {name: digest(text) for name, text in texts.items()},
    }
    write_json(output / "run.json", current)
    store = Store(output / "state.sqlite")
    try:
        parsed = [Sample.model_validate(item) for item in samples]
        store.add((sample.key, sample.model_dump()) for sample in parsed)
    finally:
        store.close()


def compare(left: Path, right: Path, labels: Path | None = None) -> dict:
    def read(path):
        store = Store(path / "state.sqlite")
        try:
            return {row["key"]: row for row in store.rows()}
        finally:
            store.close()

    def protocol_of(path) -> str:
        return str((run_manifest(path).get("protocol") or {}).get("name") or "judge")

    a, b = read(left), read(right)
    if protocol_of(left) != protocol_of(right):
        raise ValueError(
            "The two runs use different scoring modes; their results are independent "
            "and must not be compared"
        )
    if set(a) != set(b):
        raise ValueError("Comparison requires the same (task_id, sample_id) set")
    for key in a:
        if a[key]["payload"] != b[key]["payload"]:
            raise ValueError("Comparison payloads differ")
        for base in (left, right):
            if not (base / "samples" / key / "media.json").exists():
                raise ValueError("Both runs must have staged media before comparison")
        if (left / "samples" / key / "media.json").read_bytes() != (
            right / "samples" / key / "media.json"
        ).read_bytes():
            raise ValueError("Comparison media hashes differ")
    truth = {}
    if labels:
        for line in labels.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                truth[(row["task_id"], row["sample_id"])] = row["verdict"]

    def metrics(rows, base):
        finished = [r["result"] for r in rows.values() if r["status"] == "Completed"]
        labeled = [r for r in finished if (r["task_id"], r["sample_id"]) in truth]
        # Include failed/retried attempts, not only the last successful call.
        ended = [e for e in events(base) if e["kind"] == "finished"]
        costs = [e["usage"]["estimated_cost_usd"] for e in ended]
        return {
            "completed": len(finished),
            "labeled_completed": len(labeled),
            "seconds_all_attempts": sum(e["seconds"] for e in ended),
            "tokens_all_attempts": sum(e["usage"]["total_tokens"] for e in ended),
            "estimated_cost_usd": sum(costs) if all(c is not None for c in costs) else None,
        }

    pairs = [
        (a[key]["result"], b[key]["result"])
        for key in a
        if a[key]["status"] == b[key]["status"] == "Completed"
    ]
    summary = {
        "mode": protocol_of(left),
        "baseline": metrics(a, left),
        "candidate": metrics(b, right),
        "paired": len(pairs),
        "agreement": sum(x["evaluation"] == y["evaluation"] for x, y in pairs) / len(pairs)
        if pairs
        else None,
    }
    # The mode decides what its own results mean, including whether verdict
    # labels apply at all.
    protocol = run_protocol(left)
    provider = getattr(protocol, "compare_summary", None)
    if callable(provider):
        summary.update(provider(pairs, truth))
    return summary

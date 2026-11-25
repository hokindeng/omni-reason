"""Build the exact Full publish-window manifest from sealed audit artifacts."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

WindowIdentity = tuple[str, int, int]


def _rows(paths: Iterable[Path]) -> Iterable[dict[str, object]]:
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


def _window_identity(row: dict[str, object]) -> WindowIdentity:
    return _canonical_source_uri(row), int(row["start_frame"]), int(row["end_frame"])


def _canonical_source_uri(row: dict[str, object]) -> str:
    """Repair the audited NUS basename fragments to their exact ZIP member paths."""
    uri = str(row["source_uri"])
    parsed = urlsplit(uri)
    if str(row.get("dataset", "")) != "NUS" or not parsed.fragment or "/" in parsed.fragment:
        return uri
    split = str(row.get("split", ""))
    if not split:
        raise ValueError(f"NUS source URI basename requires split-qualified member path: {uri}")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, parsed.query, f"{split}/{parsed.fragment}"))


def build_publish_rows(
    candidate_ledgers: list[Path],
    source_manifests: list[Path],
    exclusion_ledgers: list[Path],
    capacity_audit: Path,
    expected_count: int,
    candidate_source_ledgers: list[Path] | None = None,
) -> list[dict[str, object]]:
    audit_sha256 = hashlib.sha256(capacity_audit.read_bytes()).hexdigest()
    bindings: dict[str, dict[str, object]] = {}
    for row in _rows(source_manifests):
        uri = _canonical_source_uri(row)
        binding = {key: row[key] for key in ("sha256", "object_sha256", "member_sha256") if key in row}
        if not binding or not any(len(str(value)) == 64 for value in binding.values()):
            raise ValueError(f"source manifest lacks a SHA-256 binding: {uri}")
        if uri in bindings and bindings[uri] != binding:
            raise ValueError(f"conflicting source-manifest binding: {uri}")
        bindings[uri] = binding

    candidate_sources: dict[str, dict[str, object]] = {}
    for row in _rows(candidate_source_ledgers or []):
        source_id = str(row["source_id"])
        metadata = {
            key: row[key]
            for key in ("dataset", "split", "source_uri", "correlation_unit")
        }
        if source_id in candidate_sources and candidate_sources[source_id] != metadata:
            raise ValueError(f"conflicting candidate-source metadata: {source_id}")
        candidate_sources[source_id] = metadata

    excluded = {_window_identity(row) for row in _rows(exclusion_ledgers)}
    accepted: dict[WindowIdentity, dict[str, object]] = {}
    for row in _rows(candidate_ledgers):
        if row.get("status") != "accepted":
            continue
        if "source_uri" not in row:
            source_id = str(row["source_id"])
            if source_id not in candidate_sources:
                raise ValueError(f"accepted window lacks candidate-source metadata: {source_id}")
            row = {**row, **candidate_sources[source_id]}
        identity = _window_identity(row)
        if identity in excluded:
            continue
        if identity in accepted:
            raise ValueError(f"duplicate accepted audit window: {identity}")
        uri = identity[0]
        if uri not in bindings:
            raise ValueError(f"accepted window lacks sealed source binding: {uri}")
        accepted[identity] = row

    ordered = sorted(
        accepted.values(),
        key=lambda row: (
            str(row["dataset"]), str(row["split"]), str(row["source_id"]),
            str(row["source_uri"]), int(row["start_frame"]), int(row["end_frame"]),
        ),
    )
    if len(ordered) != expected_count:
        raise ValueError(f"publish count mismatch: expected {expected_count}, observed {len(ordered)}")

    result = []
    for rank, row in enumerate(ordered):
        uri = _canonical_source_uri(row)
        output = {
            "selection_rank": rank,
            "decision": "publish",
            "capacity_audit_sha256": audit_sha256,
            "dataset": str(row["dataset"]),
            "split": str(row["split"]),
            "source_id": str(row["source_id"]),
            "source_uri": uri,
            "correlation_unit": str(row["correlation_unit"]),
            "start_frame": int(row["start_frame"]),
            "end_frame": int(row["end_frame"]),
            **bindings[uri],
        }
        result.append(output)
    return result


def write_publish_manifest(rows: list[dict[str, object]], output: Path) -> str:
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8", newline="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

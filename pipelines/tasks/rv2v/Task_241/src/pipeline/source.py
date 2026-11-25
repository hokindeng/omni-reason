"""Load exact CLRS-30 inputs, hints, outputs, and lengths."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from .config import PROBE_SCHEMAS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def source_sample_id(algorithm: str, split: str, index: int) -> str:
    return f"{algorithm}/{split}/{index}"


@dataclass(frozen=True)
class TraceRecord:
    algorithm: str
    index: int
    inputs: dict[str, np.ndarray]
    hints: dict[str, np.ndarray]
    outputs: dict[str, np.ndarray]
    length: int
    spec: dict[str, tuple[Any, Any, Any]]

    def identity(self) -> dict[str, Any]:
        def digest_group(group: dict[str, np.ndarray]) -> dict[str, str]:
            return {
                key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                for key, value in sorted(group.items())
            }
        return {
            "algorithm": self.algorithm,
            "record_index": self.index,
            "length": self.length,
            "input_tensor_sha256": digest_group(self.inputs),
            "hint_tensor_sha256": digest_group(self.hints),
            "output_tensor_sha256": digest_group(self.outputs),
        }


def _strip_batch(value: Any, hint: bool) -> np.ndarray:
    array = np.asarray(value)
    if hint:
        # create_dataset returns T x B x ...
        return np.asarray(array[:, 0])
    # Inputs and outputs return B x ...
    return np.asarray(array[0])


def _validate_probe_schema(algorithm: str, spec: dict[str, tuple[Any, Any, Any]]) -> None:
    if algorithm not in PROBE_SCHEMAS:
        raise ValueError(f"algorithm is outside frozen CLRS-30 census: {algorithm}")
    observed = {
        stage: {name for name, (probe_stage, _, _) in spec.items() if probe_stage == stage}
        for stage in ("input", "hint", "output")
    }
    expected = dict(zip(("input", "hint", "output"), map(set, PROBE_SCHEMAS[algorithm])))
    if any(not expected[stage].issubset(observed[stage]) for stage in expected):
        raise ValueError(f"official probe schema differs from frozen contract: {algorithm}")


def _trace_record(
    algorithm: str,
    index: int,
    feedback: Any,
    spec: dict[str, tuple[Any, Any, Any]],
) -> TraceRecord:
    length = int(np.asarray(feedback.features.lengths)[0])
    inputs = {point.name: _strip_batch(point.data, False) for point in feedback.features.inputs}
    hints = {
        point.name: _strip_batch(point.data, True)[:length]
        for point in feedback.features.hints
    }
    outputs = {point.name: _strip_batch(point.data, False) for point in feedback.outputs}
    actual = (set(inputs), set(hints), set(outputs))
    expected = tuple(map(set, PROBE_SCHEMAS[algorithm]))
    if actual != expected:
        raise ValueError(f"materialized probe schema differs from frozen contract: {algorithm}")
    if any(value.shape[0] != length for value in hints.values()):
        raise ValueError("official hint time axis does not match lengths")
    return TraceRecord(algorithm, index, inputs, hints, outputs, length, spec)


def dataset_count(raw_root: Path, algorithm: str, split: str = "train") -> int:
    import clrs

    _, count, spec = clrs.create_dataset(
        folder=str(raw_root), algorithm=algorithm, split=split, batch_size=1
    )
    _validate_probe_schema(algorithm, spec)
    return int(count)


def iter_algorithm_records(
    raw_root: Path,
    algorithm: str,
    split: str = "train",
):
    """Stream one official split once; do not rebuild/skip the dataset per record."""
    import clrs

    dataset, count, spec = clrs.create_dataset(
        folder=str(raw_root), algorithm=algorithm, split=split, batch_size=1
    )
    _validate_probe_schema(algorithm, spec)
    for index, feedback in enumerate(dataset.take(count).as_numpy_iterator()):
        yield _trace_record(algorithm, index, feedback, spec)


def load_record(raw_root: Path, algorithm: str, index: int, split: str = "train") -> TraceRecord:
    import clrs

    dataset, count, spec = clrs.create_dataset(
        folder=str(raw_root), algorithm=algorithm, split=split, batch_size=1
    )
    _validate_probe_schema(algorithm, spec)
    if not 0 <= index < count:
        raise ValueError(f"record index outside official split: {algorithm}/{index}")
    feedback = next(dataset.skip(index).take(1).as_numpy_iterator())
    return _trace_record(algorithm, index, feedback, spec)


def validate_raw_manifest(raw_root: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    archive = raw_root / "CLRS30_v1.0.0.tar.gz"
    observed = {
        "archive": {
            "name": archive.name,
            "bytes": archive.stat().st_size,
            "sha256": sha256_file(archive),
        }
    }
    if manifest.get("source") != observed:
        raise ValueError("CLRS-30 archive identity differs from frozen manifest")
    return observed

"""Deterministic target eligibility, anchor reservation, and isolation checks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .config import ANCHORS_PER_ALGORITHM, MINIMUM_TRAJECTORY_LENGTH
from .source import TraceRecord


def _tensor_fingerprint(values: dict[str, np.ndarray], *, quantized: bool) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        array = np.ascontiguousarray(value)
        if quantized and np.issubdtype(array.dtype, np.floating):
            array = np.ascontiguousarray(np.round(array.astype(np.float64), 4))
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def input_fingerprint(record: TraceRecord) -> str:
    return _tensor_fingerprint(record.inputs, quantized=False)


def near_input_fingerprint(record: TraceRecord) -> str:
    return _tensor_fingerprint(record.inputs, quantized=True)


@dataclass(frozen=True)
class Anchor:
    record: TraceRecord
    input_sha256: str
    near_input_sha256: str

    @property
    def source_id(self) -> str:
        return f"{self.record.algorithm}/train/{self.record.index}"


def reserve_anchors(records: Iterable[TraceRecord]) -> tuple[Anchor, ...]:
    anchors: list[Anchor] = []
    exact_seen: set[str] = set()
    near_seen: set[str] = set()
    for record in records:
        if record.length < MINIMUM_TRAJECTORY_LENGTH:
            continue
        exact = input_fingerprint(record)
        near = near_input_fingerprint(record)
        if exact in exact_seen or near in near_seen:
            continue
        anchors.append(Anchor(record, exact, near))
        exact_seen.add(exact)
        near_seen.add(near)
        if len(anchors) == ANCHORS_PER_ALGORITHM:
            return tuple(anchors)
    raise ValueError("algorithm does not provide eight isolated eligible anchors")


def target_is_eligible(record: TraceRecord, anchors: tuple[Anchor, ...]) -> bool:
    if record.length < MINIMUM_TRAJECTORY_LENGTH:
        return False
    if any(record.index == anchor.record.index for anchor in anchors):
        return False
    exact = input_fingerprint(record)
    near = near_input_fingerprint(record)
    return all(
        exact != anchor.input_sha256 and near != anchor.near_input_sha256
        for anchor in anchors
    )


def choose_anchor(record: TraceRecord, anchors: tuple[Anchor, ...]) -> Anchor:
    if not target_is_eligible(record, anchors):
        raise ValueError("target is ineligible or collides with the reserved anchor bank")
    identity = f"{record.algorithm}/train/{record.index}"
    start = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big") % len(anchors)
    for offset in range(len(anchors)):
        anchor = anchors[(start + offset) % len(anchors)]
        if anchor.record.index != record.index:
            return anchor
    raise ValueError("no compatible isolated Reference anchor")

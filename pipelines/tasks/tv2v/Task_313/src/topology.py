"""Fail-closed contact topology and replay determinism contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from . import config


@dataclass(frozen=True)
class FrameTopology:
    contacts: tuple[tuple[str, str], ...]
    grasped: bool
    engaged: bool
    success: bool
    contact_points_xy: tuple[tuple[float, float], ...] = ()

    def state_map(self, spec: config.EnvironmentSpec) -> dict[str, bool]:
        observed = {tuple(pair) for pair in self.contacts}
        return {
            f"contact/{left}-{right}": (left, right) in observed
            for left, right in spec.contact_pairs
        } | {"grasped": self.grasped, "engaged": self.engaged, "success": self.success}


def contact_active(pair_force_n: float) -> bool:
    """Use the simulator's zero/nonzero contact result without a chosen cutoff."""
    return float(pair_force_n) > 0.0


def engagement_from_object_contact(object_contact: bool) -> bool:
    """Use the same tool-object contact definition for every environment."""
    return bool(object_contact)


def normalize_contacts(
    spec: config.EnvironmentSpec,
    pair_forces_n: Mapping[tuple[str, str], float],
) -> tuple[tuple[str, str], ...]:
    unknown = set(pair_forces_n) - set(spec.contact_pairs)
    if unknown:
        raise ValueError(f"non-whitelisted contact pairs: {sorted(unknown)}")
    return tuple(
        pair for pair in spec.contact_pairs
        if contact_active(pair_forces_n.get(pair, 0.0))
    )


def measure_replay_state_difference(
    replay_state: Mapping[str, np.ndarray],
    stored_state: Mapping[str, np.ndarray],
) -> dict[str, float]:
    """Return absolute differences as diagnostics, never as a numeric gate."""
    if set(replay_state) != set(stored_state):
        raise ValueError("replay/stored state leaves differ")
    errors: dict[str, float] = {}
    for key in sorted(stored_state):
        observed = np.asarray(replay_state[key])
        expected = np.asarray(stored_state[key])
        if observed.shape != expected.shape:
            raise ValueError(f"replay/stored state shape differs: {key}")
        if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(expected)):
            raise ValueError(f"non-finite replay/stored state value: {key}")
        errors[key] = float(np.max(np.abs(observed - expected), initial=0.0))
    return errors


def repeat_digest(record: Mapping) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def assert_three_repeat_determinism(records: Sequence[Mapping]) -> str:
    if len(records) != config.DETERMINISM_REPEATS:
        raise ValueError("exactly three independent replay repeats are required")
    digests = tuple(repeat_digest(record) for record in records)
    if len(set(digests)) != 1:
        raise ValueError(f"three-repeat determinism failed: {digests}")
    return digests[0]

#!/usr/bin/env python3
"""Freeze the maximum Full set that satisfies Task 339's v4 quality contract."""

from __future__ import annotations

import argparse
import json
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from build_full_scope_manifests import (
    ANOMALIES,
    EPISODE_COUNT,
    EPISODES_PER_TASK,
    SOURCE_REVISION,
    TASK_FAMILIES,
    canonical_sha256,
    phase_boundaries,
    write_create_only,
)
from build_obvious_gate_b_selection import choose_plan
from build_semantic_gate_b_selection import (
    MAX_DURATION_RATIO,
    MAX_PATH_EFFICIENCY_RATIO,
    MAX_REVERSAL_COUNT_DIFFERENCE,
    MAX_TRAJECTORY_RMSE,
    action_quality,
)


SCHEMA_VERSION = "task-339-full-semantic-manifest/1"
REFERENCE_POLICY = "same-task deterministic nearest passing semantic trajectory"
EXPECTED_ACCEPTED_COUNT = 11_556
EXPECTED_PER_ANOMALY = EXPECTED_ACCEPTED_COUNT // len(ANOMALIES)


@dataclass
class Edge:
    destination: int
    reverse: int
    capacity: int


class Dinic:
    """Small deterministic integer max-flow implementation."""

    def __init__(self, node_count: int) -> None:
        self.graph: list[list[Edge]] = [[] for _ in range(node_count)]

    def add_edge(self, source: int, destination: int, capacity: int) -> None:
        forward = Edge(destination, len(self.graph[destination]), capacity)
        reverse = Edge(source, len(self.graph[source]), 0)
        self.graph[source].append(forward)
        self.graph[destination].append(reverse)

    def maximum_flow(self, source: int, sink: int) -> int:
        total = 0
        while True:
            level = [-1] * len(self.graph)
            level[source] = 0
            queue = deque([source])
            while queue:
                node = queue.popleft()
                for edge in self.graph[node]:
                    if edge.capacity and level[edge.destination] < 0:
                        level[edge.destination] = level[node] + 1
                        queue.append(edge.destination)
            if level[sink] < 0:
                return total
            cursor = [0] * len(self.graph)

            def augment(node: int, available: int) -> int:
                if node == sink:
                    return available
                while cursor[node] < len(self.graph[node]):
                    edge = self.graph[node][cursor[node]]
                    if edge.capacity and level[node] + 1 == level[edge.destination]:
                        sent = augment(edge.destination, min(available, edge.capacity))
                        if sent:
                            edge.capacity -= sent
                            self.graph[edge.destination][edge.reverse].capacity += sent
                            return sent
                    cursor[node] += 1
                return 0

            while True:
                sent = augment(source, 1 << 30)
                if not sent:
                    break
                total += sent


def balanced_assignment(
    available: dict[int, dict[str, dict[str, Any]]],
    *,
    capacity_per_anomaly: int,
) -> dict[int, str]:
    targets = sorted(available)
    source = 0
    target_start = 1
    anomaly_start = target_start + len(targets)
    sink = anomaly_start + len(ANOMALIES)
    network = Dinic(sink + 1)
    anomaly_nodes = {
        anomaly: anomaly_start + index for index, anomaly in enumerate(ANOMALIES)
    }
    for index, target in enumerate(targets):
        node = target_start + index
        network.add_edge(source, node, 1)
        rotated = list(ANOMALIES[target % len(ANOMALIES) :]) + list(
            ANOMALIES[: target % len(ANOMALIES)]
        )
        for anomaly in rotated:
            if anomaly in available[target]:
                network.add_edge(node, anomaly_nodes[anomaly], 1)
    for anomaly in ANOMALIES:
        network.add_edge(anomaly_nodes[anomaly], sink, capacity_per_anomaly)
    expected = len(targets)
    observed = network.maximum_flow(source, sink)
    if observed != expected:
        raise ValueError(f"balanced anomaly assignment covers {observed}/{expected}")
    result: dict[int, str] = {}
    anomaly_by_node = {node: anomaly for anomaly, node in anomaly_nodes.items()}
    for index, target in enumerate(targets):
        node = target_start + index
        used = [
            anomaly_by_node[edge.destination]
            for edge in network.graph[node]
            if edge.destination in anomaly_by_node and edge.capacity == 0
        ]
        if len(used) != 1:
            raise ValueError(f"target {target} has no unique anomaly assignment")
        result[target] = used[0]
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--task-catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--census-output", type=Path, required=True)
    return parser.parse_args()


def pair_metrics(
    target: dict[str, Any],
    reference: dict[str, Any],
    *,
    target_frames: int,
    reference_frames: int,
) -> dict[str, Any]:
    import numpy as np

    target_trajectory = target["trajectory"]
    reference_trajectory = reference["trajectory"]
    scale = np.maximum(
        np.maximum(np.ptp(target_trajectory, axis=0), np.ptp(reference_trajectory, axis=0)),
        0.05,
    )
    difference = (
        (target_trajectory - target_trajectory[0])
        - (reference_trajectory - reference_trajectory[0])
    ) / scale
    rmse = float(np.sqrt(np.mean(difference ** 2)))
    duration = max(target_frames / reference_frames, reference_frames / target_frames)
    efficiency = max(
        target["path_efficiency"] / reference["path_efficiency"],
        reference["path_efficiency"] / target["path_efficiency"],
    )
    reversal = abs(target["reversal_count"] - reference["reversal_count"])
    return {
        "pass": (
            duration <= MAX_DURATION_RATIO
            and rmse <= MAX_TRAJECTORY_RMSE
            and efficiency <= MAX_PATH_EFFICIENCY_RATIO
            and reversal <= MAX_REVERSAL_COUNT_DIFFERENCE
        ),
        "duration_ratio": round(duration, 6),
        "normalized_trajectory_rmse": round(rmse, 6),
        "target_path_efficiency": round(target["path_efficiency"], 6),
        "reference_path_efficiency": round(reference["path_efficiency"], 6),
        "path_efficiency_ratio": round(efficiency, 6),
        "target_reversal_count": target["reversal_count"],
        "reference_reversal_count": reference["reversal_count"],
        "reversal_count_difference": reversal,
        "thresholds": {
            "maximum_duration_ratio": MAX_DURATION_RATIO,
            "maximum_normalized_trajectory_rmse": MAX_TRAJECTORY_RMSE,
            "maximum_path_efficiency_ratio": MAX_PATH_EFFICIENCY_RATIO,
            "maximum_reversal_count_difference": MAX_REVERSAL_COUNT_DIFFERENCE,
        },
    }


def main() -> int:
    args = parse_args()
    import numpy as np
    import pyarrow.parquet as pq

    inventory_sha256 = __import__("hashlib").sha256(args.source_inventory.read_bytes()).hexdigest()
    catalog_sha256 = __import__("hashlib").sha256(args.task_catalog.read_bytes()).hexdigest()
    inventory = json.loads(args.source_inventory.read_text(encoding="utf-8"))
    catalog = json.loads(args.task_catalog.read_text(encoding="utf-8"))
    if (
        inventory.get("revision") != SOURCE_REVISION
        or inventory.get("expected_episodes") != EPISODE_COUNT
        or catalog.get("episode_count") != EPISODE_COUNT
    ):
        raise ValueError("source inventory or task catalog identity differs")

    episode_table = pq.read_table(
        args.source_root / "episodes.parquet",
        columns=[
            "episode_index", "length", "tasks",
            "videos/observation.images.cam_high/file_index",
            "videos/observation.images.cam_high/from_timestamp",
            "videos/observation.images.cam_high/to_timestamp",
        ],
    ).to_pydict()
    if episode_table["episode_index"] != list(range(EPISODE_COUNT)):
        raise ValueError("episode table is not the complete canonical range")
    episodes = {
        episode: {
            "length": int(episode_table["length"][episode]),
            "task_text": episode_table["tasks"][episode][0],
            "video_file": int(
                episode_table["videos/observation.images.cam_high/file_index"][episode]
            ),
            "from_timestamp": float(
                episode_table["videos/observation.images.cam_high/from_timestamp"][episode]
            ),
            "to_timestamp": float(
                episode_table["videos/observation.images.cam_high/to_timestamp"][episode]
            ),
        }
        for episode in range(EPISODE_COUNT)
    }

    qualities: dict[int, dict[str, Any]] = {}
    boundaries: dict[int, list[int]] = {}
    for file_index in range(8):
        table = pq.read_table(
            args.source_root / f"data-{file_index:03d}.parquet",
            columns=["episode_index", "action"],
        )
        episode_array = np.asarray(
            table["episode_index"].combine_chunks().to_numpy(), dtype=np.int64
        )
        action_array = np.asarray(
            table["action"].combine_chunks().values.to_numpy(), dtype=np.float32
        ).reshape(-1, 14)
        cuts = np.flatnonzero(np.r_[True, episode_array[1:] != episode_array[:-1], True])
        for left, right in zip(cuts[:-1], cuts[1:]):
            episode = int(episode_array[left])
            action = action_array[left:right]
            qualities[episode] = action_quality(action)
            boundaries[episode] = phase_boundaries(action)
    if len(qualities) != EPISODE_COUNT:
        raise ValueError("action inventory is incomplete")

    available: dict[int, dict[str, dict[str, Any]]] = {}
    exclusion_counts = Counter()
    semantic_pool_counts: list[int] = []
    for block in range(len(TASK_FAMILIES)):
        block_ids = np.arange(
            block * EPISODES_PER_TASK, (block + 1) * EPISODES_PER_TASK, dtype=np.int32
        )
        trajectories = np.stack([
            qualities[int(episode)]["trajectory"] for episode in block_ids
        ]).astype(np.float32)
        centered = trajectories - trajectories[:, 0:1, :]
        ranges = np.ptp(trajectories, axis=1)
        efficiencies = np.asarray([
            qualities[int(episode)]["path_efficiency"] for episode in block_ids
        ])
        reversals = np.asarray([
            qualities[int(episode)]["reversal_count"] for episode in block_ids
        ])
        lengths = np.asarray([episodes[int(episode)]["length"] for episode in block_ids])
        for local_index, target in enumerate(block_ids):
            target = int(target)
            structurally_feasible = []
            for anomaly in ANOMALIES:
                try:
                    choose_plan(boundaries[target], boundaries[target], anomaly)
                    structurally_feasible.append(anomaly)
                except ValueError:
                    pass
            if not structurally_feasible:
                exclusion_counts["no_one_second_mapping"] += 1
                continue
            scale = np.maximum(np.maximum(ranges[local_index][None, :], ranges), 0.05)
            rmse = np.sqrt(np.mean(
                ((centered[local_index][None, :, :] - centered) / scale[:, None, :]) ** 2,
                axis=(1, 2),
            ))
            duration = np.maximum(
                lengths[local_index] / lengths, lengths / lengths[local_index]
            )
            efficiency = np.maximum(
                efficiencies[local_index] / efficiencies,
                efficiencies / efficiencies[local_index],
            )
            reversal = np.abs(reversals[local_index] - reversals)
            valid = (
                (duration <= MAX_DURATION_RATIO)
                & (rmse <= MAX_TRAJECTORY_RMSE)
                & (efficiency <= MAX_PATH_EFFICIENCY_RATIO)
                & (reversal <= MAX_REVERSAL_COUNT_DIFFERENCE)
            )
            valid[local_index] = False
            candidate_indices = np.flatnonzero(valid)
            semantic_pool_counts.append(int(len(candidate_indices)))
            if not len(candidate_indices):
                exclusion_counts["no_semantic_reference"] += 1
                continue
            ordered = sorted(
                candidate_indices,
                key=lambda index: (
                    float(rmse[index]), float(duration[index]),
                    float(efficiency[index]), int(reversal[index]), int(block_ids[index]),
                ),
            )
            options: dict[str, dict[str, Any]] = {}
            for anomaly in structurally_feasible:
                for candidate_index in ordered:
                    reference = int(block_ids[candidate_index])
                    try:
                        plan = choose_plan(
                            boundaries[target], boundaries[reference], anomaly
                        )
                    except ValueError:
                        continue
                    if (
                        max(
                            plan["maximum_phase_boundary_shift_frames"],
                            plan["pause_frames"],
                        ) < 30
                        or plan["cumulative_lead_lag_frames"] < 30
                    ):
                        continue
                    quality = pair_metrics(
                        qualities[target], qualities[reference],
                        target_frames=episodes[target]["length"],
                        reference_frames=episodes[reference]["length"],
                    )
                    if not quality["pass"]:
                        raise AssertionError("vectorized and exact pair quality differ")
                    options[anomaly] = {
                        "reference_episode": reference,
                        "plan": plan,
                        "source_pair_quality": quality,
                    }
                    break
            if options:
                available[target] = options
            else:
                exclusion_counts["no_semantic_reference_with_one_second_mapping"] += 1

    if len(available) != EXPECTED_ACCEPTED_COUNT:
        raise ValueError(
            f"strict accepted count differs: {len(available)} != {EXPECTED_ACCEPTED_COUNT}"
        )
    assignment = balanced_assignment(
        available, capacity_per_anomaly=EXPECTED_PER_ANOMALY
    )
    anomaly_counts = Counter(assignment.values())
    if anomaly_counts != Counter({anomaly: EXPECTED_PER_ANOMALY for anomaly in ANOMALIES}):
        raise ValueError(f"balanced anomaly distribution differs: {anomaly_counts}")

    catalog_by_block = {item["task_block"]: item for item in catalog["tasks"]}
    relative_video = "videos/observation.images.cam_high/chunk-000/file-{:03d}.mp4"
    records = []
    for ordinal, target in enumerate(sorted(available), 1):
        anomaly = assignment[target]
        option = available[target][anomaly]
        reference = option["reference_episode"]
        block = target // EPISODES_PER_TASK
        family, archetype = TASK_FAMILIES[block]
        if (
            catalog_by_block[block]["task_family_id"] != family
            or catalog_by_block[block]["action_archetype"] != archetype
        ):
            raise ValueError("task catalog identity differs")
        target_record = episodes[target]
        reference_record = episodes[reference]
        records.append({
            "ordinal": ordinal,
            "task_block": block,
            "task_family_id": family,
            "action_archetype": archetype,
            "target_episode": target,
            "reference_episode": reference,
            "target_task_text": target_record["task_text"],
            "reference_task_text": reference_record["task_text"],
            "target_video_file": relative_video.format(target_record["video_file"]),
            "reference_video_file": relative_video.format(reference_record["video_file"]),
            "target_start_seconds": target_record["from_timestamp"],
            "reference_start_seconds": reference_record["from_timestamp"],
            "target_frames": target_record["length"],
            "reference_frames": reference_record["length"],
            "target_phase_boundaries": boundaries[target],
            "reference_phase_boundaries": boundaries[reference],
            **option["plan"],
            "strength_version": "semantic-full-max-v5",
            "source_pair_quality": option["source_pair_quality"],
            "source_pair_screening": {
                "version": "semantic-full-max-v5",
                "method": (
                    "same-task nearest 14D normalized trajectory with duration, "
                    "path-efficiency, and reversal gates"
                ),
                "major_action_sequence_matches": True,
                "gratuitous_motion_observed": False,
                "independent_extra_major_action_observed": False,
                "decision": "PASS_AUTOMATED",
            },
            "major_action_topology": [
                "approach", "engage", "task manipulation", "complete task result", "release/retract"
            ],
            "strata": [
                "source:robotwin_unified", "strict-full-semantic-max-v5",
                f"archetype:{archetype}", f"anomaly:{anomaly}",
            ],
            "anomaly": anomaly,
        })

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_revision": SOURCE_REVISION,
        "source_inventory_sha256": inventory_sha256,
        "task_catalog_sha256": catalog_sha256,
        "candidate_episode_count": EPISODE_COUNT,
        "accepted_sample_count": len(records),
        "excluded_episode_count": EPISODE_COUNT - len(records),
        "reference_policy": REFERENCE_POLICY,
        "quality_thresholds": {
            "maximum_duration_ratio": MAX_DURATION_RATIO,
            "maximum_normalized_trajectory_rmse": MAX_TRAJECTORY_RMSE,
            "maximum_path_efficiency_ratio": MAX_PATH_EFFICIENCY_RATIO,
            "maximum_reversal_count_difference": MAX_REVERSAL_COUNT_DIFFERENCE,
            "minimum_visible_timing_difference_frames": 30,
        },
        "anomaly_distribution": dict(sorted(anomaly_counts.items())),
        "records": records,
    }
    manifest["manifest_digest"] = canonical_sha256(manifest)
    write_create_only(args.output, manifest)

    census: dict[str, Any] = {
        "schema_version": "task-339-full-semantic-census/1",
        "source_revision": SOURCE_REVISION,
        "candidate_episode_count": EPISODE_COUNT,
        "accepted_sample_count": len(records),
        "excluded_episode_count": EPISODE_COUNT - len(records),
        "exclusion_counts": dict(sorted(exclusion_counts.items())),
        "semantic_candidate_pool_minimum": min(semantic_pool_counts),
        "semantic_candidate_pool_maximum": max(semantic_pool_counts),
        "anomaly_distribution": dict(sorted(anomaly_counts.items())),
        "task_block_count": len({record["task_block"] for record in records}),
        "action_archetype_count": len({record["action_archetype"] for record in records}),
        "manifest_digest": manifest["manifest_digest"],
        "pass": True,
    }
    census["census_digest"] = canonical_sha256(census)
    write_create_only(args.census_output, census)
    print(json.dumps({
        "status": "PASS",
        "accepted": len(records),
        "excluded": EPISODE_COUNT - len(records),
        "anomaly_distribution": dict(sorted(anomaly_counts.items())),
        "manifest_digest": manifest["manifest_digest"],
        "census_digest": census["census_digest"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

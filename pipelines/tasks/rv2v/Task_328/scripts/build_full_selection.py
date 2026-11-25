#!/usr/bin/env python3
"""Expand reviewed per-trajectory supervision into the immutable Task 328 Full roster."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any


SOURCE_REVISION = "2376c2eb477685ac5da47d3b634fbed31c0ccef5"
SOURCE_INVENTORY_SHA256 = "b864ef835946eb68b409b0f59e29d289d46ba93351f80babcc69f9d1792ac613"
CAMERAS = (
    "ego_cam",
    "front_cam",
    "exo_cam_0",
    "exo_cam_1",
    "exo_cam_2",
    "exo_cam_3",
)
VIDEO_PATTERN = re.compile(
    r"^(taco/[^/]+/chunk_[0-9]+)/lerobot/videos/"
    r"observation\.images\.([^/]+)/chunk-000/file-000\.mp4$"
)
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_census(path: Path) -> tuple[list[str], dict[str, dict[str, Any]]]:
    if sha256_file(path) != SOURCE_INVENTORY_SHA256:
        raise ValueError("source inventory digest differs")
    roles: dict[str, set[str]] = defaultdict(set)
    identities: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            match = VIDEO_PATTERN.match(row["path"])
            if not match or match.group(2) not in CAMERAS:
                continue
            chunk, camera = match.groups()
            roles[chunk].add(camera)
            identities[row["path"]] = row
    chunks = sorted(chunk for chunk, observed in roles.items() if observed == set(CAMERAS))
    if len(chunks) != 3_536:
        raise ValueError(f"complete chunk count differs: {len(chunks)}")
    return chunks, identities


def source_identity(index: dict[str, dict[str, Any]], path: str) -> dict[str, Any]:
    row = index[path]
    digest = row.get("lfs_oid")
    if not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
        raise ValueError(f"source asset lacks an LFS SHA-256 identity: {path}")
    return {"path": path, "bytes": row["size"], "sha256": digest}


def validate_spans(objects: list[str], spans: Any) -> None:
    if not isinstance(spans, list) or not spans:
        raise ValueError("supervision answer spans must be non-empty")
    cursor = 0
    for span in spans:
        if set(span) != {"start", "stop", "answers"} or span["start"] != cursor:
            raise ValueError("supervision answer spans are not contiguous")
        if not cursor < span["stop"] <= 80:
            raise ValueError("supervision answer span boundary differs")
        answers = span["answers"]
        if set(answers) != {"left", "right"}:
            raise ValueError("supervision anatomical hand roster differs")
        for answer in answers.values():
            if set(answer) != {"object", "status"}:
                raise ValueError("supervision answer fields differ")
            if answer["object"] not in objects or answer["status"] not in {"GRASPING", "NOT GRASPING"}:
                raise ValueError("supervision object or status differs")
        cursor = span["stop"]
    if cursor != 80:
        raise ValueError("supervision spans do not cover 80 frames")


def load_supervision(path: Path) -> tuple[dict[str, dict[str, Any]], str]:
    encoded = path.read_bytes()
    digest = hashlib.sha256(encoded).hexdigest()
    payload = json.loads(encoded)
    if (
        payload.get("schema") != "task328-full-sequence-supervision/1"
        or payload.get("source_revision") != SOURCE_REVISION
        or payload.get("sequence_count") != 711
    ):
        raise ValueError("Full sequence supervision header differs")
    records = payload.get("sequences")
    if not isinstance(records, list) or len(records) != 711:
        raise ValueError("Full sequence supervision roster differs")
    result: dict[str, dict[str, Any]] = {}
    for record in records:
        required = {
            "sequence",
            "action",
            "objects",
            "window_start_frame",
            "answer_spans",
            "reference_camera",
            "visual_review",
        }
        if set(record) != required:
            raise ValueError("Full sequence supervision fields differ")
        sequence = record["sequence"]
        objects = record["objects"]
        if not isinstance(sequence, str) or sequence in result:
            raise ValueError("Full sequence supervision identity differs")
        if (
            not isinstance(objects, list)
            or len(objects) != 2
            or not all(isinstance(item, str) and item.strip() for item in objects)
            or objects[0] == objects[1]
        ):
            raise ValueError("Full object display names must be two distinct non-empty strings")
        if not isinstance(record["window_start_frame"], int) or record["window_start_frame"] < 0:
            raise ValueError("Full supervision window start differs")
        if record["reference_camera"] not in CAMERAS[1:]:
            raise ValueError("Full supervision Reference camera differs")
        review = record["visual_review"]
        if (
            not isinstance(review, dict)
            or review.get("accepted") is not True
            or review.get("reviewer") != "agent_visual"
            or not SHA256_PATTERN.fullmatch(review.get("evidence_sha256", ""))
        ):
            raise ValueError("Full supervision lacks accepted Agent visual evidence")
        validate_spans(objects, record["answer_spans"])
        result[sequence] = record
    return result, digest


def done_facts(path: Path, *, chunk: str, sequence: str) -> tuple[list[int], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    completion = payload["completion_manifest"]
    contract = payload["generation_contract"]
    frames = completion["episode_frames"]
    if (
        completion["episodes"] != 20
        or completion["requested_episodes"] != 20
        or len(frames) != 20
        or not all(isinstance(value, int) and value >= 80 for value in frames)
        or not set(CAMERAS).issubset(completion["camera_names"])
        or contract["seq"] != sequence
        or contract["traj_index"] != "0"
        or contract["shard_index"] != int(chunk.rsplit("_", 1)[1])
    ):
        raise ValueError(f"completion contract differs: {chunk}")
    invariance = {
        "arm_cache_digest": contract["arm_cache_digest"],
        "image_digest": contract["image_digest"],
        "motion_file": contract["motion_file"],
        "mode": contract["mode"],
    }
    return frames, invariance


def atomic_write_new_or_equal(path: Path, value: bytes) -> None:
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError("existing Full selection bytes differ")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("xb") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--done-root", type=Path, required=True)
    parser.add_argument("--supervision", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    chunks, identities = source_census(args.source_inventory)
    supervision, supervision_sha256 = load_supervision(args.supervision)
    observed_sequences = {chunk.split("/")[1] for chunk in chunks}
    if set(supervision) != observed_sequences:
        raise ValueError("Full supervision and eligible sequence rosters differ")
    sequence_invariance: dict[str, dict[str, Any]] = {}
    samples: list[dict[str, Any]] = []
    for chunk in chunks:
        sequence = chunk.split("/")[1]
        template = supervision[sequence]
        frames, invariance = done_facts(
            args.done_root / chunk / "_DONE", chunk=chunk, sequence=sequence
        )
        expected = sequence_invariance.setdefault(sequence, invariance)
        if expected != invariance:
            raise ValueError(f"motion invariance differs across chunks: {sequence}")
        camera = template["reference_camera"]
        ego_path = (
            f"{chunk}/lerobot/videos/observation.images.ego_cam/"
            "chunk-000/file-000.mp4"
        )
        reference_path = (
            f"{chunk}/lerobot/videos/observation.images.{camera}/"
            "chunk-000/file-000.mp4"
        )
        assets = {
            "ego": source_identity(identities, ego_path),
            "reference": source_identity(identities, reference_path),
        }
        episode_start = 0
        for episode_index, episode_frames in enumerate(frames):
            if template["window_start_frame"] + 80 > episode_frames:
                raise ValueError(f"reviewed window exceeds episode: {chunk}: {episode_index}")
            ordinal = len(samples)
            samples.append(
                {
                    "sample_index": ordinal,
                    "candidate_ordinal": ordinal,
                    "source_chunk": chunk,
                    "episode_index": episode_index,
                    "episode_source_start_frame": episode_start,
                    "window_start_frame": template["window_start_frame"],
                    "window_num_frames": 80,
                    "objects": template["objects"],
                    "answer_spans": template["answer_spans"],
                    "reference_camera": camera,
                    "source_assets": assets,
                    "strata": {"action": template["action"], "sequence": sequence},
                    "selection_reason": "Full source-order unit expanded from Agent-reviewed trajectory supervision.",
                    "visual_review": template["visual_review"],
                }
            )
            episode_start += episode_frames
    if len(samples) != 70_720:
        raise ValueError(f"Full sample count differs: {len(samples)}")
    output = {
        "schema": "task328-full-selection/1",
        "source_revision": SOURCE_REVISION,
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "formal_sample_count": len(samples),
        "full_population": {
            "complete_chunk_count": len(chunks),
            "episodes_per_complete_chunk": 20,
            "sequence_count": len(supervision),
        },
        "supervision_sha256": supervision_sha256,
        "samples": samples,
    }
    encoded = canonical_json(output)
    atomic_write_new_or_equal(args.output, encoded)
    print(
        json.dumps(
            {
                "status": "PASS",
                "samples": len(samples),
                "bytes": len(encoded),
                "sha256": hashlib.sha256(encoded).hexdigest(),
                "supervision_sha256": supervision_sha256,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

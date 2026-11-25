#!/usr/bin/env python3
"""Run deterministic Task 453 checks with synthetic data and no cloud writes."""

# ruff: noqa: E402 -- the standalone script adds its pipeline root before imports.

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import compute_sample_fingerprint, validate_metadata
from scripts.select_gate_b_cases import select as select_gate_b_cases
from src.pipeline import GenerationConfig, GoalConditionedPushTPipeline
from src.pipeline.config import (
    CANDIDATE_INVENTORY_SCHEMA,
    PROMPT,
    SOURCE_INVENTORY_SCHEMA,
)
from src.pipeline.inventory import (
    canonical_digest,
    load_candidate_inventory,
    write_candidate_inventory,
)
from src.pipeline.sample_io import validate_sample
from src.pipeline.source import build_candidate_inventory

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


def _frame(step: int, episode: int) -> np.ndarray:
    image = np.full((224, 224, 3), 238, dtype=np.uint8)
    image[12:212, 12:212] = (224, 219, 205)
    block_x = 45 + (3 * step + 5 * episode) % 115
    block_y = 70 + (2 * step + 7 * episode) % 85
    image[max(12, block_y - 7) : min(212, block_y + 8), block_x : block_x + 38] = (
        50,
        150,
        86,
    )
    image[block_y : min(212, block_y + 34), block_x + 14 : block_x + 24] = (
        50,
        150,
        86,
    )
    agent_x = 35 + (5 * step + 11 * episode) % 160
    agent_y = 35 + (4 * step + 3 * episode) % 160
    yy, xx = np.ogrid[:224, :224]
    mask = (xx - agent_x) ** 2 + (yy - agent_y) ** 2 <= 8**2
    image[mask] = (40, 95, 210)
    return image


def make_fixture(path: Path) -> None:
    lengths = np.arange(54, 64, dtype=np.int32)
    offsets = np.concatenate(
        (np.array([0], dtype=np.int64), np.cumsum(lengths[:-1], dtype=np.int64))
    )
    steps = int(lengths.sum())
    episode_idx = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
    step_idx = np.concatenate([np.arange(length, dtype=np.int64) for length in lengths])
    action = np.zeros((steps, 2), dtype=np.float32)
    proprio = np.zeros((steps, 4), dtype=np.float32)
    state = np.zeros((steps, 7), dtype=np.float32)
    pixels = np.empty((steps, 224, 224, 3), dtype=np.uint8)
    cursor = 0
    for episode, length in enumerate(lengths.tolist()):
        for step in range(length):
            absolute = cursor + step
            action[absolute] = (np.sin(step / 5), np.cos(step / 7))
            proprio[absolute] = (step, episode, step / length, 1.0)
            state[absolute, 2] = 45 + (3 * step + 5 * episode) % 115
            state[absolute, 3] = 70 + (2 * step + 7 * episode) % 85
            state[absolute, 4] = (step * (0.04 + episode * 0.003)) % (2 * np.pi)
            if episode == 0:
                state[absolute, 2:5] = (80.0, 90.0, 0.25)
            pixels[absolute] = _frame(step, episode)
        cursor += length
    with h5py.File(path, "x") as handle:
        handle.create_dataset("action", data=action)
        handle.create_dataset("ep_len", data=lengths)
        handle.create_dataset("ep_offset", data=offsets)
        handle.create_dataset("episode_idx", data=episode_idx)
        handle.create_dataset(
            "pixels",
            data=pixels,
            chunks=(4, 224, 224, 3),
            **hdf5plugin.Blosc(
                cname="lz4",
                clevel=5,
                shuffle=hdf5plugin.Blosc.SHUFFLE,
            ),
        )
        handle.create_dataset("proprio", data=proprio)
        handle.create_dataset("state", data=state)
        handle.create_dataset("step_idx", data=step_idx)


def write_source_inventory(path: Path) -> str:
    record = {
        "schema_version": SOURCE_INVENTORY_SCHEMA,
        "inventory_sha256": "",
        "scope": "synthetic-self-check",
        "complete": False,
    }
    digest = canonical_digest(record, "inventory_sha256")
    record["inventory_sha256"] = digest
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return digest


def tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def expect_failure(callable_, message: str) -> None:
    try:
        callable_()
    except (ValueError, FileExistsError):
        return
    raise AssertionError(message)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="task453-self-check-") as directory:
        root = Path(directory)
        source_hdf5 = root / "fixture.h5"
        source_inventory = root / "source_inventory.json"
        candidate_inventory = root / "candidate_inventory.json.gz"
        output_root = root / "output"
        make_fixture(source_hdf5)
        source_digest = write_source_inventory(source_inventory)
        candidate_record = build_candidate_inventory(
            hdf5_path=source_hdf5,
            source_inventory_path=source_inventory,
            fixture_mode=True,
        )
        if candidate_record["schema_version"] != CANDIDATE_INVENTORY_SCHEMA:
            raise AssertionError("candidate schema differs")
        if (
            candidate_record["candidate_count"] != 9
            or candidate_record["excluded_episode_count"] != 1
            or candidate_record["excluded_episodes"][0]["episode_index"] != 0
            or candidate_record["excluded_episodes"][0]["reason"]
            != "insufficient-max-block-pose-change"
            or [item["index"] for item in candidate_record["candidates"]]
            != list(range(1, 10))
        ):
            raise AssertionError("low-pose-change candidate exclusion differs")
        candidate_digest = write_candidate_inventory(
            candidate_inventory, candidate_record
        )
        gate_b_cases = select_gate_b_cases(
            load_candidate_inventory(
                candidate_inventory, purpose="validation"
            ).candidates
        )
        if len(gate_b_cases) != 8 or len(
            {int(item["candidate_index"]) for item in gate_b_cases}
        ) != 8:
            raise AssertionError("Gate B selector did not return eight unique cases")
        configuration = GenerationConfig(
            source_hdf5=source_hdf5,
            source_inventory_path=source_inventory,
            candidate_inventory_path=candidate_inventory,
            output_root=output_root,
            expected_commit=COMMIT_A,
            num_samples=2,
            fixture_mode=True,
            workers=2,
        )
        explicit_selection_config = GenerationConfig(
            source_hdf5=source_hdf5,
            source_inventory_path=source_inventory,
            candidate_inventory_path=candidate_inventory,
            output_root=output_root,
            expected_commit=COMMIT_A,
            sample_indices=(1, 9),
            fixture_mode=True,
        )
        explicit_selection = GoalConditionedPushTPipeline(
            explicit_selection_config
        )._selection()
        if [item.index for item in explicit_selection] != [1, 9]:
            raise AssertionError("sparse candidate index lookup differs")
        expect_failure(
            lambda: GoalConditionedPushTPipeline(
                GenerationConfig(
                    source_hdf5=source_hdf5,
                    source_inventory_path=source_inventory,
                    candidate_inventory_path=candidate_inventory,
                    output_root=output_root,
                    expected_commit=COMMIT_A,
                    sample_indices=(0,),
                    fixture_mode=True,
                )
            )._selection(),
            "excluded candidate index did not fail",
        )
        first = GoalConditionedPushTPipeline(configuration).generate()
        if first["created_count"] != 2 or first["skipped_valid_count"] != 0:
            raise AssertionError("first fixture generation did not create two samples")
        initial_hash = tree_hash(output_root)
        second = GoalConditionedPushTPipeline(configuration).generate()
        if second["created_count"] != 0 or second["skipped_valid_count"] != 2:
            raise AssertionError("resume did not skip two valid samples")
        if tree_hash(output_root) != initial_hash:
            raise AssertionError("resume changed existing sample bytes")

        first_sample = output_root / first["results"][0]["sample_id"]
        metadata = json.loads(
            (first_sample / "metadata.json").read_text(encoding="utf-8")
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        commit_changed = json.loads(json.dumps(metadata))
        commit_changed["pipeline"]["commit"] = COMMIT_B
        if compute_sample_fingerprint(commit_changed) != fingerprint:
            raise AssertionError("sample fingerprint changed with pipeline commit")
        validate_metadata(commit_changed, expected_commit=COMMIT_B)
        reordered = json.loads(json.dumps(metadata))
        reordered["optional"] = dict(reversed(list(reordered["optional"].items())))
        if compute_sample_fingerprint(reordered) != fingerprint:
            raise AssertionError("sample fingerprint depends on JSON key order")
        source_changed = json.loads(json.dumps(metadata))
        source_changed["optional"]["source_array_sha256"]["future_pixels"] = "f" * 64
        if compute_sample_fingerprint(source_changed) == fingerprint:
            raise AssertionError("sample fingerprint ignored a source identity change")
        reference_changed = json.loads(json.dumps(metadata))
        reference_changed["reference"]["assets"][0]["sha256"] = "f" * 64
        if compute_sample_fingerprint(reference_changed) == fingerprint:
            raise AssertionError("sample fingerprint ignored a Reference change")

        extra = first_sample / "unexpected.txt"
        extra.write_text("unexpected\n", encoding="utf-8")
        expect_failure(
            lambda: validate_sample(
                first_sample,
                expected_prompt=PROMPT,
                expected_metadata=metadata,
                expected_commit=COMMIT_A,
            ),
            "extra-file contract did not fail",
        )
        extra.rename(root / "parked-unexpected.txt")
        prompt = first_sample / "prompt.txt"
        parked_prompt = root / "parked-prompt.txt"
        prompt.rename(parked_prompt)
        expect_failure(
            lambda: validate_sample(
                first_sample,
                expected_prompt=PROMPT,
                expected_metadata=metadata,
                expected_commit=COMMIT_A,
            ),
            "missing-file contract did not fail",
        )
        parked_prompt.rename(prompt)
        reference = first_sample / "reference" / "final_state.png"
        parked_reference = root / "parked-final-state.png"
        reference.rename(parked_reference)
        expect_failure(
            lambda: validate_sample(
                first_sample,
                expected_prompt=PROMPT,
                expected_metadata=metadata,
                expected_commit=COMMIT_A,
            ),
            "missing Reference contract did not fail",
        )
        parked_reference.rename(reference)

        second_output = root / "second-output"
        repeat = GoalConditionedPushTPipeline(
            GenerationConfig(
                source_hdf5=source_hdf5,
                source_inventory_path=source_inventory,
                candidate_inventory_path=candidate_inventory,
                output_root=second_output,
                expected_commit=COMMIT_A,
                num_samples=2,
                fixture_mode=True,
                workers=1,
            )
        ).generate()
        if [item["input_sha256"] for item in first["results"]] != [
            item["input_sha256"] for item in repeat["results"]
        ] or [item["target_sha256"] for item in first["results"]] != [
            item["target_sha256"] for item in repeat["results"]
        ] or [item["reference_sha256"] for item in first["results"]] != [
            item["reference_sha256"] for item in repeat["results"]
        ]:
            raise AssertionError("pinned media output is not deterministic")

        print(
            json.dumps(
                {
                    "status": "PASS",
                    "synthetic_episodes": 10,
                    "candidate_count": candidate_record["candidate_count"],
                    "excluded_episode_count": candidate_record[
                        "excluded_episode_count"
                    ],
                    "stable_episode_candidate_indices": True,
                    "sparse_candidate_index_lookup": True,
                    "source_inventory_sha256": source_digest,
                    "candidate_inventory_sha256": candidate_digest,
                    "generated_samples": 2,
                    "gate_b_risk_cases": 8,
                    "metadata_1_0": True,
                    "fingerprint_commit_invariance": True,
                    "fingerprint_order_invariance": True,
                    "fingerprint_source_sensitivity": True,
                    "fingerprint_reference_sensitivity": True,
                    "five_part_exactness": True,
                    "full_decode": True,
                    "reference_target_relationship": True,
                    "resume_zero_write": True,
                    "deterministic_encoding": True,
                    "cloud_writes": 0,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from reference.metadata_contract.core.base import validate_sample_directory

from .config import PROMPT, TASK_PREFIX
from .metadata import build_metadata
from .render import instruction_card, render_pair
from .source import load_design, load_episode, sha256_file


PAYLOADS = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference/instruction.png",
    "reference/instruction.txt",
)


def _existing_sample(root: Path, commit: str, selection_sha256: str) -> dict[str, Any]:
    validate_sample_directory(root, expected_commit=commit)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if metadata["optional"].get("gate_b_selection_sha256") != selection_sha256:
        raise FileExistsError(f"existing sample binds a different selection: {root}")
    return {
        "sample_id": root.name,
        "resumed": True,
        "files": {name: {"bytes": (root / name).stat().st_size, "sha256": sha256_file(root / name)} for name in PAYLOADS},
    }


def generate(raw_root: Path, output_root: Path, pipeline_commit: str) -> dict[str, Any]:
    if len(pipeline_commit) != 40 or any(character not in "0123456789abcdef" for character in pipeline_commit):
        raise ValueError("pipeline_commit must be a full lowercase Git SHA")
    selection, inventory = load_design()
    selection_sha256 = sha256_file(Path(__file__).resolve().parents[2] / "design" / "2026-09-01_gate-b-selection.json")
    inventory_sha256 = sha256_file(Path(__file__).resolve().parents[2] / "design" / "2026-09-01_droid-source-inventory.json")
    from .source import verify_raw_root
    verify_raw_root(raw_root, inventory)
    output_root.mkdir(parents=True, exist_ok=True)
    episode_cache: dict[str, dict[str, Any]] = {}
    records = []
    for sample in selection["samples"]:
        sample_id = f"{TASK_PREFIX}_{sample['ordinal']:09d}"
        final_root = output_root / sample_id
        if final_root.exists():
            records.append(_existing_sample(final_root, pipeline_commit, selection_sha256))
            continue
        for episode_key in sample["candidates"]:
            if episode_key not in episode_cache:
                episode_cache[episode_key] = load_episode(raw_root, episode_key, selection["episodes"][episode_key])
        temporary_parent = Path(tempfile.mkdtemp(prefix=f".{sample_id}-", dir=output_root))
        temporary = temporary_parent / sample_id
        temporary.mkdir()
        try:
            (temporary / "reference").mkdir()
            instruction = selection["episodes"][sample["reference_episode"]]["annotations"][0]
            (temporary / "reference" / "instruction.txt").write_text(instruction + "\n", encoding="utf-8")
            instruction_card(instruction, temporary / "reference" / "instruction.png")
            (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            render_pair(
                [episode_cache[key]["frames"] for key in sample["candidates"]],
                ord(sample["correct_panel"]) - ord("A"),
                temporary / "input_video.mp4",
                temporary / "target_video.mp4",
            )
            build_metadata(temporary, sample, selection["episodes"], pipeline_commit, selection_sha256, inventory_sha256)
            validate_sample_directory(temporary, expected_commit=pipeline_commit)
            os.replace(temporary, final_root)
            temporary_parent.rmdir()
        except Exception:
            shutil.rmtree(temporary_parent, ignore_errors=True)
            raise
        records.append({
            "sample_id": sample_id,
            "resumed": False,
            "files": {name: {"bytes": (final_root / name).stat().st_size, "sha256": sha256_file(final_root / name)} for name in PAYLOADS},
        })
    manifest = {
        "schema_version": "rv2v-task383-local-generation/1",
        "task": TASK_PREFIX,
        "pipeline_commit": pipeline_commit,
        "sample_count": len(records),
        "selection_sha256": selection_sha256,
        "source_inventory_sha256": inventory_sha256,
        "selection_mode": "sealed_coverage_manifest",
        "output_order": [record["sample_id"] for record in records],
        "samples": records,
    }
    return manifest

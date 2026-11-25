from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    DATASET_NAME,
    FPS,
    HEIGHT,
    MAX_SELECTED_SNAPSHOTS,
    MIN_SEGMENT_MOTION_A,
    MIN_SEGMENT_SNAPSHOTS,
    PIPELINE_VERSION,
    PROMPT,
    SOURCE_SPLIT,
    SOURCE_URI,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)
from .media import probe_video, scene_geometry, write_video
from .source import (
    load_inventory,
    load_trajectory,
    segment_max_rms_motion,
    selected_segments,
    unwrap_trajectory,
)


CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_locations(segment) -> list[dict[str, int]]:
    return [
        {
            "frame_number": snapshot.frame_number,
            "shard": snapshot.shard,
            "row": snapshot.row,
        }
        for snapshot in segment
    ]


def _media_record(role: str, observed: dict[str, int | float]) -> dict:
    return {
        "file": f"{role}_video.mp4",
        "width": int(observed["width"]),
        "height": int(observed["height"]),
        "fps": float(observed["fps"]),
        "num_frames": int(observed["num_frames"]),
    }


def _validate_task_relationship(metadata: dict) -> None:
    optional = metadata["optional"]
    input_frames = optional["input_frame_numbers"]
    target_frames = optional["target_frame_numbers"]
    if (
        len(input_frames) < MIN_SEGMENT_SNAPSHOTS
        or len(target_frames) < MIN_SEGMENT_SNAPSHOTS
    ):
        raise ValueError(
            "Input and Target must each contain at least "
            f"{MIN_SEGMENT_SNAPSHOTS} frames"
        )
    if input_frames != sorted(set(input_frames)):
        raise ValueError("Input source frame numbers must be unique and increasing")
    if target_frames != sorted(set(target_frames)):
        raise ValueError("Target source frame numbers must be unique and increasing")
    if set(input_frames) & set(target_frames) or input_frames[-1] >= target_frames[0]:
        raise ValueError("Input and Target source windows overlap or are out of order")
    if optional["interpolation_used"] is not False:
        raise ValueError("interpolation is forbidden")
    if optional["optimization_steps_are_not_physical_time"] is not True:
        raise ValueError("optimization-step semantics must be explicit")
    if min(
        optional["input_max_rms_motion_A"],
        optional["target_max_rms_motion_A"],
    ) < MIN_SEGMENT_MOTION_A:
        raise ValueError("Input and Target must both contain atomic motion")


def validate_sample(
    sample_dir: str | Path,
    expected_commit: str,
    *,
    expected_sample_id: str | None = None,
) -> dict:
    sample_dir = Path(sample_dir)
    expected_sample_id = expected_sample_id or sample_dir.name
    observed_names = {path.name for path in sample_dir.iterdir() if path.is_file()}
    if observed_names != CANONICAL_FILES:
        raise ValueError(f"sample must contain exactly {sorted(CANONICAL_FILES)}")
    if any((sample_dir / name).stat().st_size == 0 for name in CANONICAL_FILES):
        raise ValueError("sample contains an empty canonical file")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id,
        expected_commit=expected_commit,
    )
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("sample task identity differs from Task_598")
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("prompt bytes differ from the task contract")
    _validate_task_relationship(metadata)
    probes = {}
    for role in ("input", "target"):
        probes[role] = probe_video(sample_dir / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if probes[role][key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata")
        if abs(float(probes[role]["fps"]) - float(declared["fps"])) > 1e-6:
            raise ValueError(f"{role} fps differs from metadata")
    if _sha256(sample_dir / "input_video.mp4") == _sha256(sample_dir / "target_video.mp4"):
        raise ValueError("continuation Target must not be byte-identical to Input")
    return {
        "sample_id": expected_sample_id,
        "input": probes["input"],
        "target": probes["target"],
        "valid": True,
    }


def _build_metadata(
    *,
    sample_id: str,
    sid: str,
    input_segment,
    target_segment,
    center: np.ndarray,
    span: float,
    input_probe: dict,
    target_probe: dict,
    pipeline_commit: str,
    inventory_sha256: str,
) -> dict:
    symbols = input_segment[0].symbols
    tags = input_segment[0].tags
    adsorbate_mask = tags == 2
    if not np.any(adsorbate_mask):
        adsorbate_mask = tags > 0
    if not np.any(adsorbate_mask):
        adsorbate_mask = np.ones(len(tags), dtype=bool)
    displacement = target_segment[-1].positions - input_segment[0].positions
    input_motion = segment_max_rms_motion(input_segment, adsorbate_mask)
    target_motion = segment_max_rms_motion(target_segment, adsorbate_mask)
    adsorbate_rms = float(
        np.sqrt(np.mean(np.sum(displacement[adsorbate_mask] ** 2, axis=1)))
    )
    optional = {
        "source_inventory_sha256": inventory_sha256,
        "input_frame_numbers": [item.frame_number for item in input_segment],
        "target_frame_numbers": [item.frame_number for item in target_segment],
        "input_source_locations": _source_locations(input_segment),
        "target_source_locations": _source_locations(target_segment),
        "input_energies_eV": [round(float(item.energy), 10) for item in input_segment],
        "target_energies_eV": [round(float(item.energy), 10) for item in target_segment],
        "atom_count": len(symbols),
        "adsorbate_atom_count": int(np.count_nonzero(tags == 2)),
        "elements": dict(sorted(Counter(symbols).items())),
        "adsorbate_rms_displacement_A": round(adsorbate_rms, 8),
        "input_max_rms_motion_A": round(input_motion, 8),
        "target_max_rms_motion_A": round(target_motion, 8),
        "scene_center_A": [round(float(value), 8) for value in center],
        "scene_span_A": round(float(span), 8),
        "interpolation_used": False,
        "optimization_steps_are_not_physical_time": True,
        "burned_in_text": False,
        "adsorbate_outline_color": "cyan",
    }
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET_NAME,
            "split": SOURCE_SPLIT,
            "sample_id": sid,
            "uri": SOURCE_URI,
        },
        "media": {
            "input": _media_record("input", input_probe),
            "target": _media_record("target", target_probe),
        },
        "pipeline": {
            "name": TASK_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def generate_one(
    *,
    database: str | Path,
    candidate: dict,
    sample_index: int,
    output_dir: str | Path,
    pipeline_commit: str,
    inventory_sha256: str,
) -> str:
    sample_id = f"{TASK_ID}_{TASK_NAME}_{sample_index:09d}"
    destination = Path(output_dir) / sample_id
    if destination.exists():
        validate_sample(destination, pipeline_commit)
        return "skipped"
    temporary = destination.with_name(f".{destination.name}.partial-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"temporary sample path already exists: {temporary}")
    temporary.mkdir(parents=True)
    try:
        trajectory = unwrap_trajectory(load_trajectory(database, candidate["system_id"]))
        input_segment, target_segment = selected_segments(
            trajectory, MAX_SELECTED_SNAPSHOTS
        )
        center, span = scene_geometry([*input_segment, *target_segment])
        write_video(
            temporary / "input_video.mp4",
            input_segment,
            center=center,
            span=span,
        )
        write_video(
            temporary / "target_video.mp4",
            target_segment,
            center=center,
            span=span,
        )
        (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        input_probe = probe_video(temporary / "input_video.mp4")
        target_probe = probe_video(temporary / "target_video.mp4")
        if input_probe != {
            "width": WIDTH,
            "height": HEIGHT,
            "fps": float(FPS),
            "num_frames": len(input_segment),
        }:
            raise ValueError("encoded Input properties differ from the task contract")
        if target_probe != {
            "width": WIDTH,
            "height": HEIGHT,
            "fps": float(FPS),
            "num_frames": len(target_segment),
        }:
            raise ValueError("encoded Target properties differ from the task contract")
        metadata = _build_metadata(
            sample_id=sample_id,
            sid=candidate["system_id"],
            input_segment=input_segment,
            target_segment=target_segment,
            center=center,
            span=span,
            input_probe=input_probe,
            target_probe=target_probe,
            pipeline_commit=pipeline_commit,
            inventory_sha256=inventory_sha256,
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        validate_sample(
            temporary,
            pipeline_commit,
            expected_sample_id=sample_id,
        )
        temporary.replace(destination)
        return "processed"
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def run(
    *,
    database: str | Path,
    inventory_path: str | Path,
    output_dir: str | Path,
    pipeline_commit: str,
    num_samples: int | None,
    selection_path: str | Path | None = None,
) -> dict:
    if num_samples is not None and num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    if num_samples is not None and selection_path is not None:
        raise ValueError("--num-samples and --selection are mutually exclusive")
    inventory = load_inventory(inventory_path)
    candidates = inventory["candidates"]
    if selection_path is not None:
        selection = json.loads(Path(selection_path).read_text(encoding="utf-8"))
        if selection.get("schema") != "task598-gate-b-selection/1":
            raise ValueError("unsupported Gate B selection")
        if selection.get("source_inventory_sha256") != inventory["inventory_sha256"]:
            raise ValueError("Gate B selection differs from source inventory")
        if selection.get("sample_count") != len(selection.get("samples", [])):
            raise ValueError("Gate B selection count is inconsistent")
        if selection["sample_count"] != 8:
            raise ValueError("Task_598 Gate B selection must contain exactly eight samples")
        selected = []
        seen_indexes = set()
        for row in selection.get("samples", []):
            sample_index = row.get("sample_index")
            if (
                not isinstance(sample_index, int)
                or sample_index <= 0
                or sample_index > len(candidates)
                or sample_index in seen_indexes
            ):
                raise ValueError("Gate B selection contains an invalid sample index")
            candidate = candidates[sample_index - 1]
            if row.get("system_id") != candidate["system_id"]:
                raise ValueError("Gate B selection system/index identity mismatch")
            selected.append((sample_index, candidate))
            seen_indexes.add(sample_index)
        if not selected:
            raise ValueError("Gate B selection is empty")
    elif num_samples is not None:
        selected = list(enumerate(candidates[:num_samples], start=1))
    else:
        selected = list(enumerate(candidates, start=1))
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    result = {
        "candidate_count": len(candidates),
        "requested_count": len(selected),
        "processed": 0,
        "skipped": 0,
        "failed": 0,
        "failures": [],
        "inventory_sha256": inventory["inventory_sha256"],
        "pipeline_commit": pipeline_commit,
    }
    for sample_index, candidate in selected:
        try:
            disposition = generate_one(
                database=database,
                candidate=candidate,
                sample_index=sample_index,
                output_dir=output_dir,
                pipeline_commit=pipeline_commit,
                inventory_sha256=inventory["inventory_sha256"],
            )
            result[disposition] += 1
        except Exception as error:
            result["failed"] += 1
            result["failures"].append(
                {"sample_index": sample_index, "system_id": candidate["system_id"], "error": str(error)}
            )
            raise
    return result

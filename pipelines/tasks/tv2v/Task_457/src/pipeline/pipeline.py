"""Atomic Task 457 sample generation and exact resume validation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from core.base import compute_sample_fingerprint, validate_metadata

from .candidates import sha256_file
from .config import DEFAULT_CONFIG, PipelineConfig
from .models import Candidate, ObjectProperty
from .video import VideoProbe, probe_video, render_target_video

CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def _load_raw_snapshot(task_root: Path) -> dict[str, Any]:
    path = task_root / "config" / "2026-09-05_raw-snapshot.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != "task457-raw-snapshot/1":
        raise ValueError("Raw snapshot schema is invalid")
    return value


def _raw_object(snapshot: Mapping[str, Any], relative_path: str) -> dict[str, Any]:
    matches = [
        item
        for item in snapshot.get("objects", [])
        if item.get("relative_path") == relative_path
    ]
    if len(matches) != 1:
        raise ValueError(f"Raw snapshot binding is missing: {relative_path}")
    return dict(matches[0])


def _archive_paths(split: str) -> dict[str, str]:
    suffix = "train" if split == "train" else "validation"
    return {
        "video": f"videos/{split}/video_{suffix}.zip",
        "annotation": f"annotations/{split}/annotation_{suffix}.zip",
        "questions": f"questions/{suffix}.json",
    }


def _metadata(
    candidate: Candidate,
    *,
    input_probe: VideoProbe,
    target_probe: VideoProbe,
    source_sha256: str,
    commit: str,
    task_root: Path,
    config: PipelineConfig,
) -> dict[str, Any]:
    snapshot = _load_raw_snapshot(task_root)
    archives = _archive_paths(candidate.split)
    raw_bindings = {
        role: _raw_object(snapshot, relative_path)
        for role, relative_path in archives.items()
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": config.modality,
        },
        "source": {
            "dataset": "CLEVRER",
            "split": candidate.split,
            "sample_id": candidate.source_sample_id,
            "uri": (
                config.raw_prefix
                + archives["video"]
                + f"#video_filename={candidate.video_filename}"
            ),
        },
        "media": {
            "input": input_probe.metadata(role="input"),
            "target": target_probe.metadata(role="target"),
        },
        "pipeline": {
            "name": config.pipeline_name,
            "version": config.pipeline_version,
            "commit": commit,
        },
        "optional": {
            "question": {
                "question_id": candidate.question_id,
                "text": candidate.question,
                "type": "counterfactual",
                "program": list(candidate.question_program),
                "choices": [
                    {
                        "event_number": event_number,
                        "choice_id": item.choice_id,
                        "text": item.text,
                        "program": list(item.program),
                        "answer": item.answer,
                        "referenced_object_ids": list(item.referenced_object_ids),
                        "event_object_ids": list(item.event_object_ids),
                        "canonical_event": candidate.canonical_event_label(item),
                        "event_happens": candidate.event_happens(item),
                        "target_tile_color": (
                            "green" if candidate.event_happens(item) else "red"
                        ),
                        "observed_event_happens": candidate.observed_event_happens(
                            item
                        ),
                        "counterfactual_delta": candidate.counterfactual_delta(item),
                        "removed_object_observed_graph_distance": (
                            candidate.removed_to_event_graph_distance(item)
                        ),
                        "visible_interaction_topology": (
                            candidate.visible_interaction_topology(item)
                        ),
                    }
                    for event_number, item in enumerate(candidate.choices, start=1)
                ],
            },
            "objects": {
                "removed_object_id": candidate.removed_object_id,
                "affected_object_ids": list(candidate.affected_object_ids),
                "properties": [item.record() for item in candidate.object_properties],
                "canonical_labels": [
                    item.label for item in candidate.object_properties
                ],
            },
            "observed_collision_count": candidate.observed_collision_count,
            "observed_collision_pairs": [
                list(pair) for pair in candidate.observed_collision_pairs
            ],
            "removed_object_observed_collision_count": (
                candidate.removed_object_observed_collision_count
            ),
            "counterfactual_delta_count": candidate.counterfactual_delta_count,
            "direct_visible_choice_count": candidate.direct_visible_choice_count,
            "multi_hop_visible_choice_count": candidate.multi_hop_visible_choice_count,
            "source_files": {
                "video_relative_path": candidate.video_relative_path,
                "video_sha256": source_sha256,
                "annotation_relative_path": candidate.annotation_relative_path,
                "annotation_sha256": candidate.annotation_sha256,
                "questions_sha256": candidate.questions_sha256,
            },
            "raw_bindings": raw_bindings,
            "prompt_sha256": hashlib.sha256(
                candidate.prompt.encode("utf-8")
            ).hexdigest(),
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def validate_sample_dir(
    sample_dir: str | Path,
    *,
    candidate: Candidate,
    source_path: Path,
    expected_commit: str,
    task_root: str | Path,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    root = Path(sample_dir)
    observed = {item.name for item in root.iterdir() if item.is_file()}
    if observed != CANONICAL_FILES or any(
        (root / name).stat().st_size <= 0 for name in observed
    ):
        raise ValueError(
            "sample does not contain exactly four canonical non-empty files"
        )
    if (root / "prompt.txt").read_bytes() != candidate.prompt.encode("utf-8"):
        raise ValueError(
            "sample Prompt differs from official question/choice reconstruction"
        )
    input_sha256 = sha256_file(root / "input_video.mp4")
    source_sha256 = sha256_file(source_path)
    if input_sha256 != source_sha256:
        raise ValueError("Input is not byte-identical to the official source MP4")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["optional"]["source_files"]["video_sha256"] != source_sha256:
        raise ValueError("Metadata source video digest differs")
    input_probe = probe_video(root / "input_video.mp4")
    target_probe = probe_video(root / "target_video.mp4")
    if (
        input_probe.width,
        input_probe.height,
        input_probe.num_frames,
        round(input_probe.fps, 9),
    ) != (
        target_probe.width,
        target_probe.height,
        target_probe.num_frames,
        round(target_probe.fps, 9),
    ):
        raise ValueError("Input/Target media facts differ")
    if metadata["media"] != {
        "input": input_probe.metadata(role="input"),
        "target": target_probe.metadata(role="target"),
    }:
        raise ValueError("Metadata media facts differ from complete probes")
    expected_metadata = _metadata(
        candidate,
        input_probe=input_probe,
        target_probe=target_probe,
        source_sha256=source_sha256,
        commit=expected_commit,
        task_root=Path(task_root).resolve(),
        config=config,
    )
    if metadata != expected_metadata:
        raise ValueError("Metadata differs from the frozen candidate and Raw binding")
    target_sha256 = sha256_file(root / "target_video.mp4")
    if target_sha256 == input_sha256:
        raise ValueError("Target is unexpectedly byte-identical to Input")
    return {
        "sample_id": candidate.sample_id,
        "candidate_index": candidate.index,
        "split": candidate.split,
        "scene_index": candidate.scene_index,
        "question_id": candidate.question_id,
        "removed_object_observed_collision_count": (
            candidate.removed_object_observed_collision_count
        ),
        "counterfactual_delta_count": candidate.counterfactual_delta_count,
        "direct_visible_choice_count": candidate.direct_visible_choice_count,
        "multi_hop_visible_choice_count": candidate.multi_hop_visible_choice_count,
        "source_video_sha256": source_sha256,
        "input_video_sha256": input_sha256,
        "target_video_sha256": target_sha256,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "num_frames": input_probe.num_frames,
        "fps": input_probe.fps,
        "width": input_probe.width,
        "height": input_probe.height,
        "valid": True,
    }


def generate_candidate(
    candidate: Candidate,
    *,
    raw_root: str | Path,
    output_root: str | Path,
    commit: str,
    task_root: str | Path,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    candidate.validate()
    source_path = Path(raw_root).resolve() / candidate.video_relative_path
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sample_dir = output / candidate.sample_id
    if sample_dir.exists():
        return {
            "state": "verified-existing",
            **validate_sample_dir(
                sample_dir,
                candidate=candidate,
                source_path=source_path,
                expected_commit=commit,
                task_root=task_root,
                config=config,
            ),
        }

    stage_parent = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=output))
    stage = stage_parent / candidate.sample_id
    stage.mkdir()
    try:
        input_path = stage / "input_video.mp4"
        shutil.copyfile(source_path, input_path)
        input_probe = probe_video(input_path)
        target_probe = render_target_video(
            input_path,
            stage / "target_video.mp4",
            candidate=candidate,
            probe=input_probe,
            config=config,
        )
        (stage / "prompt.txt").write_bytes(candidate.prompt.encode("utf-8"))
        metadata = _metadata(
            candidate,
            input_probe=input_probe,
            target_probe=target_probe,
            source_sha256=sha256_file(source_path),
            commit=commit,
            task_root=Path(task_root).resolve(),
            config=config,
        )
        (stage / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        result = validate_sample_dir(
            stage,
            candidate=candidate,
            source_path=source_path,
            expected_commit=commit,
            task_root=task_root,
            config=config,
        )
        if sample_dir.exists():
            raise FileExistsError(f"refusing to overwrite raced sample: {sample_dir}")
        os.rename(stage, sample_dir)
        return {"state": "generated", **result}
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent)


def _choice_pattern(candidate: Candidate) -> str:
    outcomes = [candidate.event_happens(choice) for choice in candidate.choices]
    if all(outcomes):
        return "all-happen"
    if not any(outcomes):
        return "none-happen"
    return "mixed"


def gate_b_selection_coverage(
    *,
    candidates: Sequence[Candidate],
    selected: Sequence[Candidate],
) -> dict[str, Any]:
    """Audit the fixed eight-sample Gate B difficulty and coverage policy."""

    if not candidates:
        raise ValueError("candidate inventory is empty")
    population_bands = ("early", "middle", "late")

    def population_band(candidate: Candidate) -> str:
        return population_bands[min(2, candidate.index * 3 // len(candidates))]

    def removed_property(candidate: Candidate) -> ObjectProperty:
        matches = [
            item
            for item in candidate.object_properties
            if item.object_id == candidate.removed_object_id
        ]
        if len(matches) != 1:
            raise ValueError("removed object property is not unique")
        return matches[0]

    collision_counts = sorted(item.observed_collision_count for item in candidates)
    low_threshold = collision_counts[len(collision_counts) // 4]
    high_threshold = collision_counts[(3 * len(collision_counts)) // 4]
    longest_candidate = max(
        candidates,
        key=lambda item: (
            max(len(choice.text) for choice in item.choices),
            -item.index,
        ),
    )
    available_patterns = {_choice_pattern(item) for item in candidates}
    available_colors = {removed_property(item).color for item in candidates}
    available_materials = {removed_property(item).material for item in candidates}
    available_shapes = {removed_property(item).shape for item in candidates}
    selected_removed = [removed_property(item) for item in selected]
    selected_patterns = {_choice_pattern(item) for item in selected}
    zero_interaction_count = sum(
        item.removed_object_observed_collision_count == 0 for item in selected
    )
    interacting_count = len(selected) - zero_interaction_count
    delta_count = sum(item.counterfactual_delta_count > 0 for item in selected)
    direct_visible_count = sum(
        item.direct_visible_choice_count > 0 for item in selected
    )
    multi_hop_visible_count = sum(
        item.multi_hop_visible_choice_count > 0 for item in selected
    )
    selected_collision_counts = [item.observed_collision_count for item in selected]
    checks = {
        "exactly_eight_samples": len(selected) == 8,
        "unique_source_videos": len(
            {(item.split, item.scene_index) for item in selected}
        )
        == len(selected),
        "both_splits": {item.split for item in selected}
        == {item.split for item in candidates},
        "all_population_thirds": {population_band(item) for item in selected}
        == set(population_bands),
        "removed_object_interacts_in_at_least_six": interacting_count >= 6,
        "zero_interaction_negative_controls_at_most_two": (
            0 < zero_interaction_count <= 2
        ),
        "counterfactual_delta_in_at_least_six": delta_count >= 6,
        "direct_visible_interaction_present": direct_visible_count >= 1,
        "multi_hop_visible_interaction_present": multi_hop_visible_count >= 1,
        "observed_collision_low_and_high": (
            min(selected_collision_counts, default=10**9) <= low_threshold
            and max(selected_collision_counts, default=-1) >= high_threshold
        ),
        "longest_official_choice_text": longest_candidate in selected,
        "choice_pattern_coverage": len(selected_patterns)
        >= min(3, len(available_patterns)),
        "removed_color_coverage": len({item.color for item in selected_removed})
        >= min(4, len(available_colors)),
        "removed_material_coverage": len({item.material for item in selected_removed})
        >= min(2, len(available_materials)),
        "removed_shape_coverage": len({item.shape for item in selected_removed})
        >= min(3, len(available_shapes)),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Gate B representative selection failed: {', '.join(failed)}")
    return {
        "policy": "task457-gate-b-representative/2",
        "checks": checks,
        "removed_object_interacting_sample_count": interacting_count,
        "zero_interaction_negative_control_count": zero_interaction_count,
        "counterfactual_delta_sample_count": delta_count,
        "direct_visible_interaction_sample_count": direct_visible_count,
        "multi_hop_visible_interaction_sample_count": multi_hop_visible_count,
        "split_counts": dict(sorted(Counter(item.split for item in selected).items())),
        "population_band_counts": dict(
            sorted(Counter(population_band(item) for item in selected).items())
        ),
        "choice_patterns": sorted(selected_patterns),
        "observed_collision_quartile_thresholds": {
            "low": low_threshold,
            "high": high_threshold,
        },
        "longest_official_choice_text_candidate_index": longest_candidate.index,
        "valid": True,
    }


def generation_audit(
    *,
    inventory: Mapping[str, Any],
    candidates: Sequence[Candidate],
    selected: Sequence[Candidate],
    results: Sequence[Mapping[str, Any]],
    commit: str,
    gate_b_representative: bool,
) -> dict[str, Any]:
    fingerprints = [str(item["sample_fingerprint"]) for item in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("generated samples contain duplicate logical fingerprints")
    selection_coverage = (
        gate_b_selection_coverage(candidates=candidates, selected=selected)
        if gate_b_representative
        else None
    )
    return {
        "schema_version": "task457-generation-audit/2",
        "task": {
            "id": "Task_457",
            "name": "clevrer_counterfactual_event_visualization",
            "modality": "v2v",
        },
        "formal": True,
        "generation_commit": commit,
        "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
        "candidate_count": len(inventory["candidates"]),
        "selected_count": len(selected),
        "selected_unique_source_video_count": len(
            {(item.split, item.scene_index) for item in selected}
        ),
        "selection": {
            "candidate_indices": [item.index for item in selected],
            "sample_ids": [item.sample_id for item in selected],
            "gate_b_representative": gate_b_representative,
            "coverage": selection_coverage,
        },
        "states": {
            state: sum(item["state"] == state for item in results)
            for state in ("generated", "verified-existing")
        },
        "results": list(results),
        "valid": True,
    }

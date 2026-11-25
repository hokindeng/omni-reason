"""Generate deterministic reference-conditioned CLRS-30 continuation samples."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any, Iterable

from core.base import TaskSample, validate_sample, write_sample

from .config import (
    CLRS_30_ALGORITHMS,
    COLOR_LEGEND,
    DETAILED_RENDERERS,
    FPS,
    INPUT_FRAME_COUNT,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PUBLISHER_RECORDS_PER_ALGORITHM,
    REFERENCE_FRAME_COUNT,
    SOURCE_DATASET,
    SOURCE_REVISION,
    SOURCE_URI,
    TARGET_FRAME_COUNT,
    TASK_ID,
    TASK_NAME,
    candidate_ordinal,
    sample_id_for,
)
from .full import validate_full_manifest
from .pairing import (
    Anchor,
    choose_anchor,
    input_fingerprint,
    near_input_fingerprint,
    reserve_anchors,
    target_is_eligible,
)
from .render import encode_video, render_probe_legend, render_timeline
from .semantics import build_prompt
from .source import (
    TraceRecord,
    dataset_count,
    iter_algorithm_records,
    load_record,
    source_sample_id,
    validate_raw_manifest,
)
from .timeline import (
    input_frame_map,
    ratio_for_candidate,
    reference_frame_map,
    semantic_cut,
    target_frame_map,
    validate_frame_map,
)


def _official_census(raw_root: Path, split: str) -> tuple[dict[str, int], dict[str, int]]:
    counts = {
        algorithm: dataset_count(raw_root, algorithm, split)
        for algorithm in CLRS_30_ALGORITHMS
    }
    if any(count != PUBLISHER_RECORDS_PER_ALGORITHM for count in counts.values()):
        raise ValueError("publisher train count differs from frozen 1,000-record contract")
    offsets: dict[str, int] = {}
    offset = 0
    for algorithm in CLRS_30_ALGORITHMS:
        offsets[algorithm] = offset
        offset += counts[algorithm]
    return counts, offsets


def build_anchor_banks(raw_root: Path, split: str) -> dict[str, tuple[Anchor, ...]]:
    return {
        algorithm: reserve_anchors(iter_algorithm_records(raw_root, algorithm, split))
        for algorithm in CLRS_30_ALGORITHMS
    }


def _preview_record(
    raw_root: Path,
    split: str,
    algorithm: str,
    anchors: tuple[Anchor, ...],
) -> TraceRecord:
    desired_length = 4 if algorithm == "dag_shortest_paths" else (188 if algorithm == "jarvis_march" else None)
    fallback = None
    for record in iter_algorithm_records(raw_root, algorithm, split):
        if not target_is_eligible(record, anchors):
            continue
        if fallback is None:
            fallback = record
        if desired_length is None or record.length == desired_length:
            return record
    if fallback is None:
        raise ValueError(f"no eligible preview target for {algorithm}")
    if desired_length is not None:
        raise ValueError(f"preview risk target length {desired_length} not found for {algorithm}")
    return fallback


def _selected_records(
    raw_root: Path,
    split: str,
    anchors: dict[str, tuple[Anchor, ...]],
    requested_pairs: list[tuple[str, int]] | None,
    *,
    full: bool,
    gate_b_preview: bool,
    full_selection: list[dict[str, Any]] | None = None,
) -> Iterable[TraceRecord]:
    if full:
        if full_selection is not None:
            wanted_by_algorithm: dict[str, dict[int, dict[str, Any]]] = {}
            for row in full_selection:
                wanted_by_algorithm.setdefault(row["algorithm"], {})[row["record_index"]] = row
            emitted = 0
            for algorithm in CLRS_30_ALGORITHMS:
                wanted = wanted_by_algorithm.get(algorithm)
                if not wanted:
                    continue
                seen: set[int] = set()
                for record in iter_algorithm_records(raw_root, algorithm, split):
                    if record.index not in wanted:
                        continue
                    if not target_is_eligible(record, anchors[algorithm]):
                        raise ValueError(f"Full manifest selected an ineligible target: {algorithm}/{record.index}")
                    yield record
                    emitted += 1
                    seen.add(record.index)
                missing = sorted(set(wanted) - seen)
                if missing:
                    raise ValueError(f"Full manifest records are absent for {algorithm}: {missing[:5]}")
            if emitted != len(full_selection):
                raise ValueError("Full manifest range was not emitted exactly once")
            return
        for algorithm in CLRS_30_ALGORITHMS:
            for record in iter_algorithm_records(raw_root, algorithm, split):
                if target_is_eligible(record, anchors[algorithm]):
                    yield record
        return
    if gate_b_preview:
        for algorithm in CLRS_30_ALGORITHMS:
            yield _preview_record(raw_root, split, algorithm, anchors[algorithm])
        return
    if not requested_pairs:
        raise ValueError("bounded generation requires explicit pairs or --gate-b-preview")
    for algorithm, index in requested_pairs:
        if algorithm not in anchors:
            raise ValueError(f"unsupported Task 241 algorithm: {algorithm}")
        record = load_record(raw_root, algorithm, index, split)
        if not target_is_eligible(record, anchors[algorithm]):
            raise ValueError(f"requested target is short, reserved, or Reference-colliding: {algorithm}/{index}")
        yield record


def _reference_assets(
    anchor: Anchor,
    cache_root: Path,
    cache: dict[str, dict[str, Path]],
) -> dict[str, Path]:
    key = anchor.source_id.replace("/", "__")
    if key in cache:
        return cache[key]
    root = cache_root / key
    root.mkdir(parents=True)
    demo = root / "algorithm_demo.mp4"
    legend = root / "probe_legend.png"
    frame_map = reference_frame_map(anchor.record.length)
    validate_frame_map(frame_map, REFERENCE_FRAME_COUNT)
    encode_video(render_timeline(anchor.record, frame_map), demo, REFERENCE_FRAME_COUNT)
    render_probe_legend(anchor.record, legend)
    cache[key] = {
        "reference/algorithm_demo.mp4": demo,
        "reference/probe_legend.png": legend,
    }
    return cache[key]


def _optional_identity(
    record: TraceRecord,
    anchor: Anchor,
    candidate_ordinal: int,
    cut: dict[str, int],
    input_map: list[dict[str, object]],
    target_map: list[dict[str, object]],
    reference_map: list[dict[str, object]],
    prompt: str,
    generation_scope: str,
) -> dict[str, Any]:
    return {
        "source_revision": SOURCE_REVISION,
        "algorithm": record.algorithm,
        "record_index": record.index,
        "candidate_ordinal": candidate_ordinal,
        "trajectory_length": record.length,
        "official_probe_identity": record.identity(),
        "target_input_tensor_sha256": input_fingerprint(record),
        "target_near_input_tensor_sha256": near_input_fingerprint(record),
        "semantic_cut": cut,
        "frame_maps": {
            "input": input_map,
            "target": target_map,
            "reference_algorithm_demo": reference_map,
        },
        "reference_anchor": {
            "source_sample_id": anchor.source_id,
            "record_index": anchor.record.index,
            "trajectory_length": anchor.record.length,
            "input_tensor_sha256": anchor.input_sha256,
            "near_input_tensor_sha256": anchor.near_input_sha256,
            "official_probe_identity": anchor.record.identity(),
        },
        "reference_isolation": {
            "same_algorithm": anchor.record.algorithm == record.algorithm,
            "different_record_index": anchor.record.index != record.index,
            "different_input_tensor": anchor.input_sha256 != input_fingerprint(record),
            "different_near_input_tensor": anchor.near_input_sha256 != near_input_fingerprint(record),
            "anchor_excluded_from_targets": True,
        },
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "renderer": "task241-clrs30-rv2v-v0.4.0",
        "renderer_contract": "detailed" if record.algorithm in DETAILED_RENDERERS else "schema-bound-probe-view",
        "timeline": {
            "fps": FPS,
            "input_frames": INPUT_FRAME_COUNT,
            "target_frames": TARGET_FRAME_COUNT,
            "reference_frames": REFERENCE_FRAME_COUNT,
            "boundary_overlap_is_declared": True,
        },
        "color_legend": COLOR_LEGEND,
        "generation_scope": generation_scope,
    }


def generate(
    raw_root: Path,
    output_root: Path,
    commit: str,
    split: str = "train",
    requested_pairs: list[tuple[str, int]] | None = None,
    raw_manifest: Path | None = None,
    *,
    full: bool = False,
    gate_b_preview: bool = False,
    num_samples: int | None = None,
    full_manifest: dict[str, Any] | None = None,
    range_start: int | None = None,
    range_end: int | None = None,
) -> dict[str, Any]:
    if full and (requested_pairs is not None or gate_b_preview):
        raise ValueError("Full cannot be combined with bounded selections")
    if gate_b_preview and requested_pairs is not None:
        raise ValueError("Gate B preview cannot be combined with explicit pairs")
    if num_samples is not None and num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if full_manifest is not None and not full:
        raise ValueError("Full manifest requires --full")
    if full_manifest is not None and num_samples is not None:
        raise ValueError("Full manifest ranges cannot use num_samples truncation")
    full_rows: list[dict[str, Any]] | None = None
    resolved_start = resolved_end = None
    if full_manifest is not None:
        validate_full_manifest(full_manifest)
        resolved_start = 0 if range_start is None else range_start
        resolved_end = len(full_manifest["samples"]) if range_end is None else range_end
        if not 0 <= resolved_start < resolved_end <= len(full_manifest["samples"]):
            raise ValueError("Full range must satisfy 0 <= start < end <= full_sample_count")
        full_rows = full_manifest["samples"][resolved_start:resolved_end]
    elif range_start is not None or range_end is not None:
        raise ValueError("Full range requires a Full manifest")
    raw_audit = (
        validate_raw_manifest(raw_root, raw_manifest)
        if raw_manifest
        else {"verification": "skipped only for explicitly dirty local pilot"}
    )
    counts, offsets = _official_census(raw_root, split)
    anchor_banks = build_anchor_banks(raw_root, split)
    selected = []
    written = skipped = 0
    selection = "full" if full else ("gate-b-preview" if gate_b_preview else "explicit")

    with tempfile.TemporaryDirectory(prefix="task241-rv2v-") as workspace_name:
        workspace = Path(workspace_name)
        reference_cache: dict[str, dict[str, Path]] = {}
        records = _selected_records(
            raw_root,
            split,
            anchor_banks,
            requested_pairs,
            full=full,
            gate_b_preview=gate_b_preview,
            full_selection=full_rows,
        )
        for record in records:
            if num_samples is not None and len(selected) >= num_samples:
                break
            if not 0 <= record.index < counts[record.algorithm]:
                raise ValueError("record index outside frozen publisher census")
            source_id = source_sample_id(record.algorithm, split, record.index)
            ratio = ratio_for_candidate(source_id)
            cut = semantic_cut(record.length, ratio)
            anchor = choose_anchor(record, anchor_banks[record.algorithm])
            if full_rows is not None:
                expected = full_rows[len(selected)]
                observed = {
                    "sample_id": sample_id_for(record.algorithm, record.index),
                    "algorithm": record.algorithm,
                    "record_index": record.index,
                    "trajectory_length": record.length,
                    "ratio_percent": ratio,
                    "reference_source_sample_id": anchor.source_id,
                }
                for field, value in observed.items():
                    if expected[field] != value:
                        raise ValueError(f"Full manifest drifted at {field}: {observed['sample_id']}")
            input_map = input_frame_map(cut["boundary_hint"])
            target_map = target_frame_map(cut["boundary_hint"], record.length)
            validate_frame_map(input_map, INPUT_FRAME_COUNT)
            validate_frame_map(target_map, TARGET_FRAME_COUNT)
            reference_map = reference_frame_map(anchor.record.length)
            references = _reference_assets(anchor, workspace / "reference-cache", reference_cache)
            prompt = build_prompt(record.algorithm, cut["boundary_hint"])
            ordinal = candidate_ordinal(record.algorithm, record.index)
            if ordinal != offsets[record.algorithm] + record.index:
                raise ValueError("candidate ordinal differs from observed publisher census")
            sample_id = sample_id_for(record.algorithm, record.index)
            task = {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"}
            source = {
                "dataset": SOURCE_DATASET,
                "split": split,
                "sample_id": source_id,
                "uri": SOURCE_URI,
            }
            pipeline = {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit}
            optional = _optional_identity(
                record,
                anchor,
                ordinal,
                cut,
                input_map,
                target_map,
                reference_map,
                prompt,
                selection,
            )
            destination = output_root / sample_id
            if destination.exists():
                sample = TaskSample(
                    sample_id,
                    Path("unused"),
                    Path("unused"),
                    prompt,
                    references,
                    task,
                    source,
                    pipeline,
                    optional,
                )
            else:
                media_root = workspace / "samples" / sample_id
                media_root.mkdir(parents=True)
                input_video = media_root / "input_video.mp4"
                target_video = media_root / "target_video.mp4"
                encode_video(render_timeline(record, input_map), input_video, INPUT_FRAME_COUNT)
                encode_video(render_timeline(record, target_map), target_video, TARGET_FRAME_COUNT)
                sample = TaskSample(
                    sample_id,
                    input_video,
                    target_video,
                    prompt,
                    references,
                    task,
                    source,
                    pipeline,
                    optional,
                )
            status, destination = write_sample(sample, output_root)
            validate_sample(destination, commit)
            written += status == "written"
            skipped += status == "skipped"
            selected.append({
                "sample_id": sample_id,
                "algorithm": record.algorithm,
                "record_index": record.index,
                "trajectory_length": record.length,
                "ratio_percent": ratio,
                "boundary_hint": cut["boundary_hint"],
                "reference_source_sample_id": anchor.source_id,
            })

    if gate_b_preview and not num_samples:
        if {row["algorithm"] for row in selected} != set(CLRS_30_ALGORITHMS):
            raise ValueError("Gate B preview must cover all 30 algorithms")
        if {row["ratio_percent"] for row in selected} != {35, 50, 65}:
            raise ValueError("Gate B preview must cover every cut ratio")
        if 4 not in {row["trajectory_length"] for row in selected}:
            raise ValueError("Gate B preview is missing the minimum eligible trajectory")
        if 188 not in {row["trajectory_length"] for row in selected}:
            raise ValueError("Gate B preview is missing the observed maximum trajectory")
    return {
        "schema": "task241-rv2v-generation/1",
        "split": split,
        "selection": selection,
        "official_algorithm_count": len(counts),
        "official_candidate_count": sum(counts.values()),
        "anchor_count": sum(len(bank) for bank in anchor_banks.values()),
        "selected_count": len(selected),
        "written": written,
        "skipped": skipped,
        "selected": selected,
        "raw_audit": raw_audit,
        "range_start": resolved_start,
        "range_end": resolved_end,
    }

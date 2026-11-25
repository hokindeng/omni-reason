"""Generate PlotQA chart videos with deterministic numeric evidence overlays."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

from core.base import TaskSample, validate_sample, write_sample
from .config import (
    FPS, FRAME_COUNT, GATE_B_PAIRS, PIPELINE_NAME, PIPELINE_VERSION,
    PROMPT_TEMPLATE, RAW_PREFIX, SOURCE_DATASET, SOURCE_REPOSITORY_COMMIT,
    SOURCE_REVISION, TASK_ID, TASK_NAME,
)
from .render import (
    READABILITY_MARGINS,
    SOURCE_AXIS_FONT_SIZE,
    SOURCE_LEGEND_FONT_SIZE,
    SOURCE_TICK_FONT_SIZE,
    SOURCE_TITLE_FONT_SIZE,
    encode_video,
    enlarge_source_typography,
    pad_even,
    repeated_frames,
    target_frames,
)
from .source import (
    canonical_sha256, load_annotations, load_qas, paired_records, resolve_trace, sha256_file,
)


def format_sample_id(ordinal: int) -> str:
    if ordinal < 0:
        raise ValueError("sample ordinal must be non-negative")
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def build_raw_identity(
    raw_root: Path,
    annotations_path: Path,
    qa_path: Path,
) -> dict[str, Any]:
    observed = {
        "annotations.json": {
            "bytes": annotations_path.stat().st_size,
            "sha256": sha256_file(annotations_path),
        },
        "qa_pairs_V2.json": {
            "bytes": qa_path.stat().st_size,
            "sha256": sha256_file(qa_path),
        },
    }
    png_paths = sorted((raw_root / "png").glob("*.png"), key=lambda path: int(path.stem))
    observed["png"] = {
        "count": len(png_paths),
        "bytes": sum(path.stat().st_size for path in png_paths),
        "inventory_sha256": canonical_sha256(
            [
                {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in png_paths
            ]
        ),
    }
    return observed


def validate_raw_manifest(
    raw_root: Path,
    annotations_path: Path,
    qa_path: Path,
    manifest_path: Path,
    expected_split: str | None = None,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "task240-plotqa-raw-manifest/1":
        raise ValueError("unsupported PlotQA Raw manifest schema")
    if manifest.get("dataset") != SOURCE_DATASET:
        raise ValueError("PlotQA Raw manifest dataset mismatch")
    if expected_split is not None and manifest.get("split") != expected_split:
        raise ValueError("PlotQA Raw manifest split mismatch")
    observed = build_raw_identity(raw_root, annotations_path, qa_path)
    if manifest.get("files") != observed:
        raise ValueError("complete PlotQA Raw identity differs from frozen manifest")
    return observed


def _trace_metadata(trace: Any) -> dict[str, Any]:
    return {
        "operation": trace.operation,
        "answer": trace.answer,
        "expression": trace.expression,
        "operands": [
            {
                "model": operand.model,
                "category": operand.category,
                "value": operand.value,
                "bbox": operand.bbox,
                "legend_bbox": operand.legend_bbox,
                "category_bbox": operand.category_bbox,
            }
            for operand in trace.operands
        ],
    }


def generate(
    raw_root: Path,
    output_root: Path,
    commit: str,
    split: str = "validation",
    requested_pairs: list[tuple[int, int]] | None = None,
    num_samples: int | None = None,
    raw_manifest: Path | None = None,
    start_ordinal: int = 0,
) -> dict[str, Any]:
    if start_ordinal < 0:
        raise ValueError("start_ordinal must be non-negative")
    annotations_path = raw_root / "annotations.json"
    qa_path = raw_root / "qa_pairs_V2.json"
    raw_audit = (
        validate_raw_manifest(
            raw_root,
            annotations_path,
            qa_path,
            raw_manifest,
            expected_split=split,
        )
        if raw_manifest is not None
        else {"verification": "complete frozen Raw validation explicitly skipped for local smoke"}
    )
    requested = requested_pairs
    requested_ids = {image_id for image_id, _ in requested} if requested is not None else None
    annotations, annotation_count = load_annotations(annotations_path, requested_ids)
    qas, qa_count, qa_plot_count = load_qas(qa_path, requested_ids)
    records = list(paired_records(annotations, qas, requested=requested))
    if requested is None and num_samples is not None:
        records = records[:num_samples]
    if not records:
        raise ValueError("at least one resolvable PlotQA pair is required")
    written = skipped = 0
    selected: list[dict[str, Any]] = []
    for local_ordinal, (image_index, annotation, qa, trace) in enumerate(records):
        png_path = raw_root / "png" / f"{image_index}.png"
        if not png_path.is_file():
            raise ValueError(f"paired PlotQA PNG is missing: {png_path}")
        question_id = int(qa["question_id"])
        output_ordinal = start_ordinal + local_ordinal
        sample_id = format_sample_id(output_ordinal)
        prompt = PROMPT_TEMPLATE.format(question=str(qa["question_string"]).strip())
        with Image.open(png_path) as image:
            source_chart = pad_even(image)
        clean, visual_annotation = enlarge_source_typography(source_chart, annotation)
        visual_trace = resolve_trace(visual_annotation, qa)
        trace_metadata = _trace_metadata(trace)
        task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
        source = {
            "dataset": SOURCE_DATASET,
            "split": split,
            "sample_id": f"{split}/plot/{image_index}/question/{question_id}",
            "uri": f"{RAW_PREFIX}/{split}/",
        }
        optional = {
            "source_revision": SOURCE_REVISION,
            "source_repository_commit": SOURCE_REPOSITORY_COMMIT,
            "plot_image_index": image_index,
            "plot_type": annotation["type"],
            "question_id": question_id,
            "output_ordinal": output_ordinal,
            "qid": qa["qid"],
            "qa_template": qa["template"],
            "question": qa["question_string"],
            "upstream_answer": qa["answer"],
            "png_sha256": sha256_file(png_path),
            "annotation_sha256": canonical_sha256(annotation),
            "qa_sha256": canonical_sha256(qa),
            "reasoning_trace": trace_metadata,
            "rendered_reasoning_trace": _trace_metadata(visual_trace),
            "readability_transform": {
                "kind": "annotation-guided-source-typography-enlargement",
                "canvas_offset": {
                    "x": READABILITY_MARGINS[0],
                    "y": READABILITY_MARGINS[1],
                },
                "source_canvas": {"width": source_chart.width, "height": source_chart.height},
                "rendered_canvas": {"width": clean.width, "height": clean.height},
                "font_sizes": {
                    "title": SOURCE_TITLE_FONT_SIZE,
                    "axis_title": SOURCE_AXIS_FONT_SIZE,
                    "tick_label": SOURCE_TICK_FONT_SIZE,
                    "legend": SOURCE_LEGEND_FONT_SIZE,
                },
                "preserves": ["data-mark-pixels", "values", "relationships"],
                "enlarges": ["title", "axis-titles", "tick-labels", "legend-text", "numbers"],
            },
            "renderer": "task240-plotqa-readable-reasoning-v0.4.0",
            "timeline": {
                "fps": FPS,
                "frames": FRAME_COUNT,
                "clean_chart": [0, 11],
                "locate_series_and_axis": [12, 29],
                "collect_operands": [30, 59],
                "compare_values": [60, 77],
                "compute_answer": [78, 95],
            },
        }
        pipeline = {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit}
        destination = output_root / sample_id
        if destination.exists():
            status, destination = write_sample(
                TaskSample(
                    sample_id, Path("unused-input"), Path("unused-target"), prompt,
                    task, source, pipeline, optional,
                ),
                output_root,
            )
            validate_sample(destination, commit)
            if status != "skipped":
                raise ValueError("existing sample was not safely skipped")
            skipped += 1
        else:
            with tempfile.TemporaryDirectory(prefix="task240-") as temporary_name:
                temporary = Path(temporary_name)
                encode_video(repeated_frames(clean), clean.size, temporary / "input_video.mp4")
                encode_video(
                    target_frames(clean, visual_annotation, visual_trace), clean.size,
                    temporary / "target_video.mp4",
                )
                status, destination = write_sample(
                    TaskSample(
                        sample_id, temporary / "input_video.mp4", temporary / "target_video.mp4",
                        prompt, task, source, pipeline, optional,
                    ),
                    output_root,
                )
                validate_sample(destination, commit)
                written += int(status == "written")
                skipped += int(status == "skipped")
        selected.append(
            {
                "sample_id": sample_id,
                "image_index": image_index,
                "question_id": question_id,
                "qid": qa["qid"],
                "operation": trace.operation,
                "plot_type": annotation["type"],
            }
        )
    return {
        "split": split,
        "annotation_count": annotation_count,
        "qa_count": qa_count,
        "qa_plot_count": qa_plot_count,
        "retained_supported_qa_count": sum(len(values) for values in qas.values()),
        "selected_paired_plot_count": len(set(annotations) & set(qas)),
        "selected_count": len(selected),
        "start_ordinal": start_ordinal,
        "stop_ordinal_exclusive": start_ordinal + len(selected),
        "written": written,
        "skipped": skipped,
        "selected": selected,
        "raw_audit": raw_audit,
    }


def gate_b_pairs() -> list[tuple[int, int]]:
    return list(GATE_B_PAIRS)

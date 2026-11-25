"""Task 239 generation orchestration."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from core.sample import TaskSample, validate_sample, write_sample
from src.pipeline.config import (
    DATASET_NAME,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    ROLE_COLOR_DESCRIPTIONS,
    TASK,
)
from src.pipeline.render import (
    expected_frame_count,
    load_page,
    present_roles,
    render_pair,
    role_annotation_counts,
    stage_badge_corner,
)
from src.pipeline.source import load_manifest, resolve_image, validate_frozen_source_uri


def sample_id(ordinal: int) -> str:
    return f"Task_239_document_layout_role_visualization_{ordinal:09d}"


def prompt_for_annotations(annotations: list[dict[str, Any]]) -> str:
    counts = role_annotation_counts(annotations)
    ordered_descriptions = []
    for role, count in counts.items():
        ordered_descriptions.append(
            f"{role} — {ROLE_COLOR_DESCRIPTIONS[role]}, temporary legend label "
            f"at the {stage_badge_corner(annotations, role, count)}"
        )
    schedule = "; ".join(ordered_descriptions)
    return (
        "Visualize every official DocLayNet layout annotation on this unchanged "
        "page as an axis-aligned rectangular bounding box; these boxes mark region "
        "extents, not segmentation masks or reading-order links. Add roles one at "
        f"a time in this explicit order: {schedule}. During each role stage, add all "
        "identified boxes of that role and show one temporary legend label with the "
        "current role, color, and the number of boxes actually added in that stage. "
        "When the next stage begins, remove the old label but keep all earlier boxes. "
        "At the final stage, remove the temporary legend label and retain only all "
        "identified rectangular boxes. "
        "Do not change the page, infer order, add regions, or omit official "
        "annotations."
    )


def generate(
    manifest_path: Path,
    raw_root: Path,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
) -> dict[str, Any]:
    records = load_manifest(manifest_path)
    if num_samples is not None:
        records = records[:num_samples]
    if ordinals is not None:
        wanted = set(ordinals)
        if len(wanted) != len(ordinals) or any(value <= 0 for value in ordinals):
            raise ValueError("--ordinals must contain unique positive integers")
        by_ordinal = {record["ordinal"]: record for record in records}
        missing = wanted - set(by_ordinal)
        if missing:
            raise ValueError(f"unknown ordinals: {sorted(missing)}")
        records = [by_ordinal[value] for value in ordinals]

    processed = 0
    skipped = 0
    output_ids: list[str] = []
    for record in records:
        validate_frozen_source_uri(record)
        ordinal = record["ordinal"]
        identifier = sample_id(ordinal)
        image = resolve_image(record, raw_root)
        roles = present_roles(record["annotations"])
        role_counts = role_annotation_counts(record["annotations"])
        source = {
            "dataset": DATASET_NAME,
            "split": record["split"],
            "sample_id": Path(record["file_name"]).stem,
            "uri": record["source_uri"],
        }
        optional = {
            "image_id": record["image_id"],
            "image_sha256": record["image_sha256"],
            "annotations_sha256": record["annotations_sha256"],
            "doc_category": record["doc_category"],
            "collection": record["collection"],
            "document_name": record["doc_name"],
            "page_number": record["page_no"],
            "annotation_count": len(record["annotations"]),
            "present_roles": roles,
            "role_annotation_counts": role_counts,
        }
        pipeline = {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        }
        with tempfile.TemporaryDirectory(prefix=f"{identifier}.") as temporary:
            temp = Path(temporary)
            frame_count = render_pair(
                load_page(image),
                record["annotations"],
                temp / "input_video.mp4",
                temp / "target_video.mp4",
            )
            if frame_count != expected_frame_count(record["annotations"]):
                raise ValueError("Task 239 frame schedule mismatch")
            status, destination = write_sample(
                TaskSample(
                    sample_id=identifier,
                    input_video=temp / "input_video.mp4",
                    target_video=temp / "target_video.mp4",
                    prompt=prompt_for_annotations(record["annotations"]),
                    task=TASK,
                    source=source,
                    pipeline=pipeline,
                    optional=optional,
                ),
                output_root,
            )
        validate_sample(destination, commit, identifier)
        if status == "written":
            processed += 1
        else:
            skipped += 1
        output_ids.append(identifier)
    return {
        "candidate_count": len(records),
        "processed": processed,
        "skipped": skipped,
        "failed": 0,
        "sample_ids": output_ids,
    }

#!/usr/bin/env python3
"""Assemble complete Task 135 spatial and temporal facts into final JSONL rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_DID_CANDIDATES,
    EXPECTED_PREQUALITY_CANDIDATES,
    EXPECTED_SDSD_CANDIDATES,
    WINDOW_FRAMES,
)
from src.pipeline.measurement import SPATIAL_MEASUREMENTS_SCHEMA  # noqa: E402
from src.pipeline.quality import FRAME_METRICS_SCHEMA, FramePairMetric  # noqa: E402
from src.pipeline.temporal import TEMPORAL_MEASUREMENTS_SCHEMA  # noqa: E402

ASSEMBLY_VERIFICATION_SCHEMA = "task-135-frame-metrics-assembly-verification/2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine complete Task 135 spatial and temporal reports"
    )
    parser.add_argument("--spatial", action="append", required=True, type=Path)
    parser.add_argument("--temporal", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verification-output", required=True, type=Path)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: top-level JSON must be an object")
    return payload


def _dataset(report: dict[str, object], path: Path) -> str:
    selected = report.get("selected_datasets")
    if (
        not isinstance(selected, list)
        or len(selected) != 1
        or selected[0] not in {"SDSD", "DID"}
    ):
        raise ValueError(f"{path.name}: report must cover exactly one dataset")
    return str(selected[0])


def _load_spatial(
    paths: list[Path],
) -> tuple[dict[tuple[str, int], dict[str, object]], list[dict[str, object]]]:
    if len(paths) != 2:
        raise ValueError("exactly two --spatial reports are required")
    rows: dict[tuple[str, int], dict[str, object]] = {}
    identities: list[dict[str, object]] = []
    datasets: set[str] = set()
    for path in paths:
        report = _load_object(path)
        if report.get("schema_version") != SPATIAL_MEASUREMENTS_SCHEMA:
            raise ValueError(f"{path.name}: unsupported spatial schema")
        dataset = _dataset(report, path)
        if dataset in datasets:
            raise ValueError("duplicate spatial dataset")
        datasets.add(dataset)
        if (
            report.get("covers_selected_datasets") is not True
            or report.get("coverage_complete_for_selected_candidates") is not True
        ):
            raise ValueError(f"{path.name}: spatial coverage is incomplete")
        measurements = report.get("measurements")
        if not isinstance(measurements, list):
            raise ValueError(f"{path.name}: missing spatial measurements")
        for row in measurements:
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}: invalid spatial row")
            key = row.get("candidate_key")
            offset = row.get("frame_offset")
            if (
                not isinstance(key, str)
                or isinstance(offset, bool)
                or not isinstance(offset, int)
                or not 0 <= offset < WINDOW_FRAMES
            ):
                raise ValueError(f"{path.name}: invalid spatial identity")
            identity = (key, offset)
            if identity in rows:
                raise ValueError("duplicate spatial candidate/frame identity")
            rows[identity] = row
        identities.append(
            {
                "dataset": dataset,
                "file": path.name,
                "sha256": _sha256(path),
                "candidate_count": report.get("measured_candidate_count"),
                "frame_pair_count": report.get("measured_frame_pair_count"),
            }
        )
    if datasets != {"SDSD", "DID"}:
        raise ValueError("spatial reports must cover SDSD and DID")
    return rows, sorted(identities, key=lambda item: item["dataset"] == "DID")


def _load_temporal(
    paths: list[Path],
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]]]:
    if len(paths) != 2:
        raise ValueError("exactly two --temporal reports are required")
    rows: dict[str, dict[str, object]] = {}
    identities: list[dict[str, object]] = []
    datasets: set[str] = set()
    for path in paths:
        report = _load_object(path)
        if report.get("schema_version") != TEMPORAL_MEASUREMENTS_SCHEMA:
            raise ValueError(f"{path.name}: unsupported temporal schema")
        dataset = _dataset(report, path)
        if dataset in datasets:
            raise ValueError("duplicate temporal dataset")
        datasets.add(dataset)
        if (
            report.get("covers_selected_datasets") is not True
            or report.get("coverage_complete_for_selected_candidates") is not True
        ):
            raise ValueError(f"{path.name}: temporal coverage is incomplete")
        measurements = report.get("measurements")
        if not isinstance(measurements, list):
            raise ValueError(f"{path.name}: missing temporal measurements")
        for row in measurements:
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}: invalid temporal row")
            key = row.get("candidate_key")
            if not isinstance(key, str) or not key:
                raise ValueError(f"{path.name}: invalid temporal identity")
            if key in rows:
                raise ValueError("duplicate temporal candidate identity")
            rows[key] = row
        identities.append(
            {
                "dataset": dataset,
                "file": path.name,
                "sha256": _sha256(path),
                "candidate_count": report.get("measured_candidate_count"),
            }
        )
    if datasets != {"SDSD", "DID"}:
        raise ValueError("temporal reports must cover SDSD and DID")
    return rows, sorted(identities, key=lambda item: item["dataset"] == "DID")


def _required_bool(row: dict[str, object], key: str, label: str) -> bool:
    value = row.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{label}: {key} must be boolean")
    return value


def _offset_set(row: dict[str, object], key: str, label: str) -> frozenset[int]:
    value = row.get(key)
    if not isinstance(value, list) or any(
        isinstance(item, bool)
        or not isinstance(item, int)
        or not 0 <= item < WINDOW_FRAMES
        for item in value
    ):
        raise ValueError(f"{label}: invalid {key}")
    if len(value) != len(set(value)):
        raise ValueError(f"{label}: duplicate {key}")
    return frozenset(value)


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different output: {path}")
        return
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
        temporary_path.unlink()
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    spatial, spatial_inputs = _load_spatial(args.spatial)
    temporal, temporal_inputs = _load_temporal(args.temporal)
    candidate_keys = sorted(
        {identity[0] for identity in spatial},
        key=lambda key: (
            0 if key.startswith("SDSD/") else 1,
            next(index for index, identity in enumerate(spatial) if identity[0] == key),
        ),
    )
    if len(candidate_keys) != EXPECTED_PREQUALITY_CANDIDATES:
        raise ValueError("spatial reports do not contain exactly 700 candidates")
    if set(candidate_keys) != set(temporal):
        raise ValueError("spatial and temporal candidate coverage differs")
    source_counts = {
        dataset: sum(key.startswith(f"{dataset}/") for key in candidate_keys)
        for dataset in ("SDSD", "DID")
    }
    if source_counts != {
        "SDSD": EXPECTED_SDSD_CANDIDATES,
        "DID": EXPECTED_DID_CANDIDATES,
    }:
        raise ValueError("unexpected per-source candidate counts")

    serialized_rows: list[bytes] = []
    reason_counts = {
        "temporal_indeterminate_candidate_count": 0,
        "temporal_nonzero_offset_candidate_count": 0,
        "hard_cut_mismatch_candidate_count": 0,
        "mixed_scene_candidate_count": 0,
    }
    for candidate_key in candidate_keys:
        temporal_row = temporal[candidate_key]
        label = candidate_key
        indeterminate = _required_bool(
            temporal_row, "temporal_alignment_indeterminate", label
        )
        best_offset = temporal_row.get("best_offset_frames")
        if best_offset is not None and (
            isinstance(best_offset, bool) or not isinstance(best_offset, int)
        ):
            raise ValueError(f"{label}: invalid best_offset_frames")
        if temporal_row.get("error_codes"):
            raise ValueError(f"{label}: temporal measurement contains errors")
        cut_offsets = _offset_set(temporal_row, "hard_cut_mismatch_offsets", label)
        mixed_offsets = _offset_set(temporal_row, "mixed_scene_offsets", label)
        reason_counts["temporal_indeterminate_candidate_count"] += indeterminate
        reason_counts["temporal_nonzero_offset_candidate_count"] += (
            not indeterminate and best_offset not in (None, 0)
        )
        reason_counts["hard_cut_mismatch_candidate_count"] += bool(cut_offsets)
        reason_counts["mixed_scene_candidate_count"] += bool(mixed_offsets)
        for frame_offset in range(WINDOW_FRAMES):
            spatial_row = spatial.get((candidate_key, frame_offset))
            if spatial_row is None:
                raise ValueError(f"{label}: missing spatial frame {frame_offset}")
            if spatial_row.get("error_codes"):
                raise ValueError(
                    f"{label}: spatial frame {frame_offset} contains errors"
                )
            output_row = {
                "schema_version": FRAME_METRICS_SCHEMA,
                "candidate_key": candidate_key,
                "frame_offset": frame_offset,
                "preprocessing_method": spatial_row.get(
                    "preprocessing_method"
                ),
                "registration_attempted": _required_bool(
                    spatial_row, "registration_attempted", label
                ),
                "output_width": spatial_row.get("output_width"),
                "output_height": spatial_row.get("output_height"),
                "output_crop_fraction": spatial_row.get(
                    "output_crop_fraction"
                ),
                "decode_ok": _required_bool(spatial_row, "decode_ok", label),
                "geometry_match": _required_bool(spatial_row, "geometry_match", label),
                "input_target_identical": _required_bool(
                    spatial_row, "input_target_identical", label
                ),
                "global_displacement_px": spatial_row.get("global_displacement_px"),
                "local_median_displacement_px": spatial_row.get(
                    "local_median_displacement_px"
                ),
                "local_p95_displacement_px": spatial_row.get(
                    "local_p95_displacement_px"
                ),
                "textured_cell_count": spatial_row.get("textured_cell_count"),
                "textured_quadrant_count": spatial_row.get("textured_quadrant_count"),
                "temporal_offset_frames": (None if indeterminate else best_offset),
                "temporal_alignment_indeterminate": indeterminate,
                "hard_cut_detected": frame_offset in cut_offsets,
                "mixed_scene_detected": frame_offset in mixed_offsets,
                "sdsd_clipped_rgb_fraction": spatial_row.get(
                    "sdsd_clipped_rgb_fraction"
                ),
                "sdsd_largest_clipped_component_fraction": spatial_row.get(
                    "sdsd_largest_clipped_component_fraction"
                ),
            }
            FramePairMetric.from_dict(output_row)
            serialized_rows.append(
                (
                    json.dumps(
                        output_row,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                ).encode("utf-8")
            )
    if len(serialized_rows) != EXPECTED_PREQUALITY_CANDIDATES * WINDOW_FRAMES:
        raise ValueError("assembled frame-row count is not exactly 42,000")
    output_payload = b"".join(serialized_rows)
    _atomic_write(args.output, output_payload)
    verification = {
        "schema_version": ASSEMBLY_VERIFICATION_SCHEMA,
        "complete": True,
        "implementation": {
            "file": "scripts/assemble_frame_metrics.py",
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "inputs": {
            "spatial": spatial_inputs,
            "temporal": temporal_inputs,
        },
        "candidate_count": len(candidate_keys),
        "frame_pair_count": len(serialized_rows),
        "source_candidate_counts": source_counts,
        **reason_counts,
        "output": {
            "file": args.output.name,
            "bytes": len(output_payload),
            "sha256": hashlib.sha256(output_payload).hexdigest(),
            "schema_version": FRAME_METRICS_SCHEMA,
        },
    }
    verification_payload = (
        json.dumps(verification, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    _atomic_write(args.verification_output, verification_payload)
    print(json.dumps(verification, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

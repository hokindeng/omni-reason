#!/usr/bin/env python3
"""Upgrade one complete spatial report and apply exact candidate crop remeasurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    REGISTRATION_OUTPUT_CENTRAL_FRACTION,
    WINDOW_FRAMES,
)
from src.pipeline.measurement import SPATIAL_MEASUREMENTS_SCHEMA  # noqa: E402

BASE_SCHEMA = "task-135-spatial-frame-measurements/2"
PLAN_SCHEMA = "task-135-candidate-output-crop-plan/1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--overlay", action="append", default=[], type=Path)
    parser.add_argument("--crop-plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _load(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: top level must be an object")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_write(path: Path, payload: dict[str, object]) -> None:
    encoded = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != encoded:
            raise FileExistsError(f"refusing to overwrite different report: {path}")
        return
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        temporary.unlink()
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _dataset(report: dict[str, object], label: str) -> str:
    selected = report.get("selected_datasets")
    if (
        not isinstance(selected, list)
        or len(selected) != 1
        or selected[0] not in {"SDSD", "DID"}
    ):
        raise ValueError(f"{label}: report must cover exactly one dataset")
    return str(selected[0])


def _rows(
    report: dict[str, object], label: str
) -> dict[tuple[str, int], dict[str, object]]:
    values = report.get("measurements")
    if not isinstance(values, list):
        raise ValueError(f"{label}: report has no measurements")
    output: dict[tuple[str, int], dict[str, object]] = {}
    for value in values:
        if not isinstance(value, dict):
            raise ValueError(f"{label}: invalid measurement")
        stable_key = value.get("candidate_key")
        offset = value.get("frame_offset")
        if (
            not isinstance(stable_key, str)
            or isinstance(offset, bool)
            or not isinstance(offset, int)
            or not 0 <= offset < WINDOW_FRAMES
            or (stable_key, offset) in output
        ):
            raise ValueError(f"{label}: invalid or duplicate identity")
        output[(stable_key, offset)] = dict(value)
    return output


def _expected_crop_dimension(source: int, fraction: float) -> int:
    result = int(math.floor(source * fraction))
    return result - result % 2


def main() -> int:
    args = parse_args()
    base = _load(args.base)
    if (
        base.get("schema_version") != BASE_SCHEMA
        or base.get("coverage_complete_for_selected_candidates") is not True
        or base.get("covers_selected_datasets") is not True
    ):
        raise ValueError("base spatial report is incomplete or unsupported")
    dataset = _dataset(base, args.base.name)
    base_rows = _rows(base, args.base.name)
    candidate_keys = {identity[0] for identity in base_rows}
    if len(base_rows) != len(candidate_keys) * WINDOW_FRAMES:
        raise ValueError("base report lacks complete candidate frame coverage")

    plan = _load(args.crop_plan)
    if (
        plan.get("schema_version") != PLAN_SCHEMA
        or plan.get("default_output_crop_fraction")
        != REGISTRATION_OUTPUT_CENTRAL_FRACTION
    ):
        raise ValueError("unsupported crop plan")
    plan_rows = plan.get("candidates")
    if not isinstance(plan_rows, list):
        raise ValueError("crop plan has no candidates")
    planned: dict[str, float] = {}
    for row in plan_rows:
        if not isinstance(row, dict):
            raise ValueError("invalid crop plan row")
        if row.get("dataset") != dataset:
            continue
        stable_key = row.get("stable_key")
        fraction = row.get("output_crop_fraction")
        if (
            not isinstance(stable_key, str)
            or stable_key not in candidate_keys
            or stable_key in planned
            or isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
        ):
            raise ValueError("invalid planned candidate")
        planned[stable_key] = float(fraction)

    upgraded = {
        identity: {**row, "output_crop_fraction": REGISTRATION_OUTPUT_CENTRAL_FRACTION}
        for identity, row in base_rows.items()
    }
    overlay_inputs: list[dict[str, object]] = []
    observed_overlay_keys: set[str] = set()
    for path in args.overlay:
        overlay = _load(path)
        if overlay.get("schema_version") != SPATIAL_MEASUREMENTS_SCHEMA:
            raise ValueError(f"{path.name}: unsupported overlay schema")
        if _dataset(overlay, path.name) != dataset:
            raise ValueError(f"{path.name}: overlay dataset mismatch")
        inputs = overlay.get("inputs")
        if not isinstance(inputs, dict) or inputs.get("crop_plan") != {
            "file": args.crop_plan.name,
            "sha256": _sha256(args.crop_plan),
            "candidate_count": len(plan_rows),
        }:
            raise ValueError(f"{path.name}: overlay is not bound to the crop plan")
        overlay_rows = _rows(overlay, path.name)
        for identity, row in overlay_rows.items():
            stable_key, _ = identity
            if stable_key not in planned or identity not in base_rows:
                raise ValueError(f"{path.name}: overlay identity is outside plan")
            if row.get("output_crop_fraction") != planned[stable_key]:
                raise ValueError(f"{path.name}: overlay crop fraction mismatch")
            if row.get("decode_ok") is not True or row.get("geometry_match") is not True:
                raise ValueError(f"{path.name}: overlay contains invalid media")
            base_width = base_rows[identity].get("output_width")
            base_height = base_rows[identity].get("output_height")
            if (
                isinstance(base_width, bool)
                or not isinstance(base_width, int)
                or isinstance(base_height, bool)
                or not isinstance(base_height, int)
            ):
                raise ValueError("base output geometry is invalid")
            source_width = round(base_width / REGISTRATION_OUTPUT_CENTRAL_FRACTION)
            source_height = round(base_height / REGISTRATION_OUTPUT_CENTRAL_FRACTION)
            if row.get("output_width") != _expected_crop_dimension(
                source_width, planned[stable_key]
            ) or row.get("output_height") != _expected_crop_dimension(
                source_height, planned[stable_key]
            ):
                raise ValueError(f"{path.name}: overlay output geometry mismatch")
            upgraded[identity] = row
            observed_overlay_keys.add(stable_key)
        overlay_inputs.append(
            {
                "file": path.name,
                "sha256": _sha256(path),
                "candidate_count": len({key for key, _ in overlay_rows}),
                "frame_pair_count": len(overlay_rows),
            }
        )
    if observed_overlay_keys != set(planned):
        raise ValueError("overlays do not exactly cover planned candidates")
    if any(
        sum(identity[0] == stable_key for identity in upgraded) != WINDOW_FRAMES
        for stable_key in planned
    ):
        raise ValueError("planned candidate frame coverage is incomplete")

    ordered_identities = list(base_rows)
    ordered_rows = [upgraded[identity] for identity in ordered_identities]
    fraction_counts = Counter(
        f"{float(row['output_crop_fraction']):.2f}" for row in ordered_rows
    )
    output = {
        **{
            key: value
            for key, value in base.items()
            if key
            not in {
                "schema_version",
                "method",
                "implementation",
                "inputs",
                "selection",
                "merge_inputs",
                "measurements",
            }
        },
        "schema_version": SPATIAL_MEASUREMENTS_SCHEMA,
        "method": {
            **dict(base.get("method", {})),
            "preprocessing": (
                "candidate_crop_then_identity_else_safe_passing_homography"
            ),
            "default_output_crop_fraction": REGISTRATION_OUTPUT_CENTRAL_FRACTION,
            "candidate_output_crop_fraction_counts": {
                fraction: fraction_counts[fraction]
                for fraction in sorted(fraction_counts, reverse=True)
            },
        },
        "implementation": {
            "base": base.get("implementation"),
            "overlay_reports": [
                _load(path).get("implementation") for path in args.overlay
            ],
            "overlay_builder": {
                "file": f"scripts/{Path(__file__).name}",
                "sha256": _sha256(Path(__file__).resolve()),
            },
        },
        "inputs": {
            "base_report": {
                "file": args.base.name,
                "sha256": _sha256(args.base),
            },
            "crop_plan": {
                "file": args.crop_plan.name,
                "sha256": _sha256(args.crop_plan),
                "candidate_count": len(plan_rows),
            },
            "overlay_reports": overlay_inputs,
            "original_inputs": base.get("inputs"),
        },
        "selection": {"complete_base_plus_candidate_crop_overlays": True},
        "overlay_candidate_count": len(planned),
        "measurements": ordered_rows,
    }
    _safe_write(args.output, output)
    print(
        json.dumps(
            {
                "schema_version": SPATIAL_MEASUREMENTS_SCHEMA,
                "dataset": dataset,
                "measured_candidate_count": len(candidate_keys),
                "measured_frame_pair_count": len(ordered_rows),
                "overlay_candidate_count": len(planned),
                "output_crop_fraction_counts": output["method"][
                    "candidate_output_crop_fraction_counts"
                ],
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

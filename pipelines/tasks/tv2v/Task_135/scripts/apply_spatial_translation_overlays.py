#!/usr/bin/env python3
"""Apply complete translation-plan candidate remeasurements to a spatial report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

BASE_SCHEMA = "task-135-spatial-frame-measurements/3"
PLAN_SCHEMA = "task-135-candidate-translation-plan/1"
WINDOW_FRAMES = 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--overlay", required=True, type=Path)
    parser.add_argument("--translation-plan", required=True, type=Path)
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


def _dataset(payload: dict[str, object], label: str) -> str:
    selected = payload.get("selected_datasets")
    if (
        not isinstance(selected, list)
        or len(selected) != 1
        or selected[0] not in {"SDSD", "DID"}
    ):
        raise ValueError(f"{label}: expected one selected dataset")
    return str(selected[0])


def _rows(
    payload: dict[str, object], label: str
) -> dict[tuple[str, int], dict[str, object]]:
    values = payload.get("measurements")
    if not isinstance(values, list):
        raise ValueError(f"{label}: no measurements")
    result: dict[tuple[str, int], dict[str, object]] = {}
    for row in values:
        if not isinstance(row, dict):
            raise ValueError(f"{label}: invalid measurement")
        stable_key = row.get("candidate_key")
        offset = row.get("frame_offset")
        identity = (stable_key, offset)
        if (
            not isinstance(stable_key, str)
            or isinstance(offset, bool)
            or not isinstance(offset, int)
            or not 0 <= offset < WINDOW_FRAMES
            or identity in result
        ):
            raise ValueError(f"{label}: invalid measurement identity")
        result[(stable_key, offset)] = dict(row)
    return result


def main() -> int:
    args = parse_args()
    base = _load(args.base)
    overlay = _load(args.overlay)
    plan = _load(args.translation_plan)
    if (
        base.get("schema_version") != BASE_SCHEMA
        or base.get("coverage_complete_for_selected_candidates") is not True
        or base.get("covers_selected_datasets") is not True
    ):
        raise ValueError("base spatial report is incomplete or unsupported")
    if overlay.get("schema_version") != BASE_SCHEMA:
        raise ValueError("unsupported overlay")
    if plan.get("schema_version") != PLAN_SCHEMA:
        raise ValueError("unsupported translation plan")
    dataset = _dataset(base, args.base.name)
    if _dataset(overlay, args.overlay.name) != dataset:
        raise ValueError("overlay dataset differs from base")
    base_rows = _rows(base, args.base.name)
    overlay_rows = _rows(overlay, args.overlay.name)
    base_candidate_keys = {stable_key for stable_key, _ in base_rows}
    if len(base_rows) != len(base_candidate_keys) * WINDOW_FRAMES:
        raise ValueError("base report lacks complete candidate coverage")

    plan_rows = plan.get("candidates")
    if not isinstance(plan_rows, list):
        raise ValueError("translation plan has no candidates")
    planned: dict[str, tuple[float, frozenset[int]]] = {}
    for row in plan_rows:
        if not isinstance(row, dict) or row.get("dataset") != dataset:
            continue
        stable_key = row.get("stable_key")
        fraction = row.get("output_crop_fraction")
        offsets = row.get("frame_offsets")
        if (
            not isinstance(stable_key, str)
            or stable_key not in base_candidate_keys
            or stable_key in planned
            or isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not isinstance(offsets, list)
            or not offsets
            or offsets != sorted(set(offsets))
        ):
            raise ValueError("invalid translation-plan candidate")
        planned[stable_key] = (float(fraction), frozenset(offsets))
    if not planned:
        raise ValueError("translation plan has no candidates for base dataset")
    expected_overlay_keys = {
        (stable_key, offset)
        for stable_key in planned
        for offset in range(WINDOW_FRAMES)
    }
    if set(overlay_rows) != expected_overlay_keys:
        raise ValueError("overlay does not exactly cover planned candidates")
    expected_plan_identity = {
        "file": args.translation_plan.name,
        "sha256": _sha256(args.translation_plan),
        "candidate_count": int(plan["candidate_count"]),
        "frame_count": int(plan["frame_count"]),
    }
    overlay_inputs = overlay.get("inputs")
    if (
        not isinstance(overlay_inputs, dict)
        or overlay_inputs.get("translation_plan") != expected_plan_identity
    ):
        raise ValueError("overlay is not bound to the translation plan")

    for (stable_key, offset), row in overlay_rows.items():
        fraction, planned_offsets = planned[stable_key]
        if row.get("output_crop_fraction") != fraction:
            raise ValueError("overlay crop fraction differs from plan")
        if offset in planned_offsets:
            if (
                row.get("preprocessing_method") != "translation"
                or row.get("registration_safety_violations") != []
                or row.get("decode_ok") is not True
                or row.get("geometry_match") is not True
                or float(row["global_displacement_px"]) > 1.0
                or float(row["local_median_displacement_px"]) > 1.0
                or float(row["local_p95_displacement_px"]) > 2.0
                or int(row["textured_cell_count"]) < 16
                or int(row["textured_quadrant_count"]) < 4
            ):
                raise ValueError(
                    f"{stable_key}/{offset}: planned translation output does not pass"
                )
        elif row.get("preprocessing_method") == "translation":
            raise ValueError(f"{stable_key}/{offset}: unplanned translation output")

    upgraded = dict(base_rows)
    upgraded.update(overlay_rows)
    ordered_rows = [upgraded[key] for key in sorted(upgraded)]
    output = {
        **base,
        "implementation": overlay.get("implementation"),
        "inputs": {
            **dict(base.get("inputs", {})),
            "translation_plan": expected_plan_identity,
            "translation_overlay": {
                "file": args.overlay.name,
                "sha256": _sha256(args.overlay),
                "candidate_count": len(planned),
                "frame_count": len(overlay_rows),
            },
            "translation_overlay_base": {
                "file": args.base.name,
                "sha256": _sha256(args.base),
            },
        },
        "method": {
            **dict(base.get("method", {})),
            "preprocessing": (
                "candidate_crop_then_identity_else_safe_passing_homography_"
                "then_plan_gated_similarity_or_translation"
            ),
            "translation_candidate_count": len(planned),
            "translation_frame_count": sum(
                len(offsets) for _, offsets in planned.values()
            ),
        },
        "measurements": ordered_rows,
    }
    _safe_write(args.output, output)
    print(
        json.dumps(
            {
                "schema_version": BASE_SCHEMA,
                "dataset": dataset,
                "measured_candidate_count": output["measured_candidate_count"],
                "measured_frame_pair_count": output["measured_frame_pair_count"],
                "translation_candidate_count": len(planned),
                "translation_frame_count": sum(
                    len(offsets) for _, offsets in planned.values()
                ),
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate and validate canonical Task 379 four-file samples."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    DATASET_NAME,
    FPS,
    FROZEN_INVALID_SOURCE_RASTER_EXCLUSIONS,
    FRAME_COUNT,
    HEIGHT,
    INPUT_WIDTH,
    MAX_NATIVE_CLOUD_FRACTION,
    MIN_SYNTHETIC_CLOUD_CHANGED_FRACTION,
    MIN_SYNTHETIC_CLOUD_RESTORATION_MAE,
    OFFICIAL_TOOLBOX_COMMIT,
    PATCH_SIZE,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_MANIFEST_SHA256,
    RAW_MANIFEST_URI,
    SYNTHETIC_CLOUD_CHANGED_PIXEL_DELTA,
    SYNTHETIC_CLOUD_RECIPE,
    TARGET_WIDTH,
    TASK,
)
from .renderer import decode_rgb, encode_rgb, render_pair
from .source import Candidate, SEN12MSTestSource, Selection

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class InsufficientSyntheticCloudMateriality(ValueError):
    """A newly rendered candidate is unsuitable but does not invalidate the run."""

    def __init__(self, *, restoration_mae: float, changed_fraction: float):
        self.evidence = {
            "input_target_restoration_mae": round(restoration_mae, 6),
            "minimum_input_target_restoration_mae": (
                MIN_SYNTHETIC_CLOUD_RESTORATION_MAE
            ),
            "input_target_changed_fraction": round(changed_fraction, 6),
            "minimum_input_target_changed_fraction": (
                MIN_SYNTHETIC_CLOUD_CHANGED_FRACTION
            ),
            "changed_pixel_delta": SYNTHETIC_CLOUD_CHANGED_PIXEL_DELTA,
        }
        super().__init__(
            "synthetic clouds are not visibly material: "
            f"mae={restoration_mae:.4f} changed={changed_fraction:.4f}"
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def publish_directory_create_only(temporary: Path, destination: Path) -> None:
    """Publish validated files without replacing any existing path."""
    destination.mkdir()
    for filename in sorted(FILES):
        os.link(temporary / filename, destination / filename)
    shutil.rmtree(temporary)


def select_candidates(
    candidates: tuple[Candidate, ...],
    *,
    num_samples: int | None = None,
    ordinals: Iterable[int] | None = None,
) -> tuple[Candidate, ...]:
    if num_samples is not None and ordinals is not None:
        raise ValueError("num_samples and ordinals are mutually exclusive")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        return candidates[:num_samples]
    if ordinals is None:
        return candidates
    requested = tuple(ordinals)
    if len(set(requested)) != len(requested) or any(value < 0 for value in requested):
        raise ValueError("ordinals must be unique non-negative integers")
    by_ordinal = {candidate.ordinal: candidate for candidate in candidates}
    missing = sorted(set(requested) - set(by_ordinal))
    if missing:
        raise ValueError(f"unknown candidate ordinals: {missing}")
    return tuple(by_ordinal[value] for value in requested)


class Task379Pipeline:
    def __init__(
        self,
        *,
        source: SEN12MSTestSource,
        output_root: Path,
        commit: str,
    ):
        if not FULL_COMMIT.fullmatch(commit):
            raise ValueError("commit must be a full lowercase Git SHA")
        self.source = source
        self.output_root = output_root
        self.commit = commit
        self.candidates, self.source_inventory = source.inventory()

    def _optional(
        self,
        selection: Selection,
        render_info: dict[str, Any],
    ) -> dict[str, Any]:
        candidate = selection.candidate
        return {
            "source_region": candidate.region,
            "source_roi_family": candidate.roi_family,
            "source_roi": candidate.roi,
            "source_patch_id": candidate.patch_id,
            "selected_time_indices": [
                item.time_index for item in selection.observations
            ],
            "s1_relative_paths": [
                item.s1.relative_path for item in selection.observations
            ],
            "s2_relative_paths": [
                item.s2.relative_path for item in selection.observations
            ],
            "s1_acquisition_dates": [
                item.s1.acquisition_date for item in selection.observations
            ],
            "s2_acquisition_dates": [
                item.s2.acquisition_date for item in selection.observations
            ],
            "s1_s2_acquisition_day_offsets": [
                item.acquisition_day_offset for item in selection.observations
            ],
            "selected_native_cloud_fractions": [
                round(item.native_cloud_fraction, 8) for item in selection.observations
            ],
            "all_30_native_cloud_fractions": [
                round(item, 8) for item in selection.all_native_cloud_fractions
            ],
            "maximum_selected_native_cloud_fraction": MAX_NATIVE_CLOUD_FRACTION,
            "native_cloud_detector": (
                "official-toolbox-spectral-score-adaptation-threshold-0.2@"
                + OFFICIAL_TOOLBOX_COMMIT
            ),
            "target_selection_rule": (
                "six-lowest-qualifying-by-cloud-fraction-then-time-rendered-chronologically"
            ),
            "synthetic_cloud_recipe": SYNTHETIC_CLOUD_RECIPE,
            "synthetic_cloud_seeds": render_info["synthetic_cloud_seeds"],
            "synthetic_cloud_target_fractions": render_info[
                "synthetic_cloud_target_fractions"
            ],
            "synthetic_cloud_observed_fractions": render_info[
                "synthetic_cloud_observed_fractions"
            ],
            "panel_layout": {
                "input_left": "sentinel-1-sar-false-color",
                "input_right": "synthetic-clouded-sentinel-2-true-color",
                "target_left": "sentinel-1-sar-false-color-preserved",
                "target_right": "clear-sentinel-2-true-color",
            },
            "input_reference_sha256": render_info["input_reference_sha256"],
            "target_reference_sha256": render_info["target_reference_sha256"],
            "alpha_reference_sha256": render_info["alpha_reference_sha256"],
            "raster_geometry": render_info["raster_geometry"],
            "source_inventory_sha256": self.source_inventory["inventory_sha256"],
            "raw_manifest_sha256": RAW_MANIFEST_SHA256,
        }

    def _metadata(
        self,
        selection: Selection,
        render_info: dict[str, Any],
    ) -> dict[str, Any]:
        candidate = selection.candidate
        value = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": dict(TASK),
            "source": {
                "dataset": DATASET_NAME,
                "split": "test",
                "sample_id": candidate.source_id,
                "uri": f"{RAW_MANIFEST_URI}#{candidate.source_id}",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": INPUT_WIDTH,
                    "height": HEIGHT,
                    "fps": FPS,
                    "num_frames": FRAME_COUNT,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": TARGET_WIDTH,
                    "height": HEIGHT,
                    "fps": FPS,
                    "num_frames": FRAME_COUNT,
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.commit,
            },
            "optional": self._optional(selection, render_info),
            "identity": {"sample_fingerprint": ""},
        }
        value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
        return value

    def _references(
        self, selection: Selection
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        return render_pair(self.source, selection)

    def validate(
        self,
        directory: Path,
        selection: Selection,
        *,
        references: tuple[np.ndarray, np.ndarray, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        names = {path.name for path in directory.iterdir() if path.is_file()}
        if names != FILES:
            raise ValueError(f"four-file contract mismatch: {sorted(names)}")
        if any((directory / name).stat().st_size <= 0 for name in FILES):
            raise ValueError("sample contains an empty canonical file")
        input_reference, target_reference, render_info = (
            references if references is not None else self._references(selection)
        )
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=selection.candidate.sample_id,
            expected_commit=self.commit,
            require_1_2=True,
        )
        if metadata != self._metadata(selection, render_info):
            raise ValueError("metadata differs from the exact selected source facts")
        if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError("Prompt mismatch")

        input_probe, input_frames = decode_rgb(directory / "input_video.mp4")
        target_probe, target_frames = decode_rgb(directory / "target_video.mp4")
        for role, probe, frames, width in (
            ("input", input_probe, input_frames, INPUT_WIDTH),
            ("target", target_probe, target_frames, TARGET_WIDTH),
        ):
            if probe.get("size") != (width, HEIGHT) or probe.get("codec") != "h264":
                raise ValueError(f"{role} codec/geometry mismatch: {probe}")
            if abs(float(probe.get("fps", 0.0)) - FPS) > 1e-6:
                raise ValueError(f"{role} FPS mismatch: {probe}")
            if len(frames) != FRAME_COUNT:
                raise ValueError(f"{role} frame count mismatch: {len(frames)}")

        input_error = np.abs(
            input_frames.astype(np.int16) - input_reference.astype(np.int16)
        )
        target_error = np.abs(
            target_frames.astype(np.int16) - target_reference.astype(np.int16)
        )
        input_mae = float(input_error.mean())
        target_mae = float(target_error.mean())
        input_left = input_frames[:, :, :PATCH_SIZE, :]
        cloudy_right = input_frames[:, :, PATCH_SIZE:, :]
        target_left = target_frames[:, :, :PATCH_SIZE, :]
        clear_right = target_frames[:, :, PATCH_SIZE:, :]
        preserved_sar_delta = np.abs(
            input_left.astype(np.int16) - target_left.astype(np.int16)
        )
        preserved_sar_mae = float(preserved_sar_delta.mean())
        restoration_delta = np.abs(
            cloudy_right.astype(np.int16) - clear_right.astype(np.int16)
        )
        restoration_mae = float(restoration_delta.mean())
        changed_fraction = float(
            np.mean(
                np.max(restoration_delta, axis=-1)
                >= SYNTHETIC_CLOUD_CHANGED_PIXEL_DELTA
            )
        )
        if input_mae > 10.0 or target_mae > 10.0:
            raise ValueError(
                f"encoded frames differ from deterministic references: "
                f"input={input_mae:.4f} target={target_mae:.4f}"
            )
        if (
            restoration_mae < MIN_SYNTHETIC_CLOUD_RESTORATION_MAE
            or changed_fraction < MIN_SYNTHETIC_CLOUD_CHANGED_FRACTION
        ):
            raise InsufficientSyntheticCloudMateriality(
                restoration_mae=restoration_mae,
                changed_fraction=changed_fraction,
            )
        if preserved_sar_mae > 3.0:
            raise ValueError(
                f"target does not preserve the SAR guidance panel: "
                f"mae={preserved_sar_mae:.4f}"
            )
        observed = render_info["synthetic_cloud_observed_fractions"]
        requested = render_info["synthetic_cloud_target_fractions"]
        if any(abs(a - b) > 0.14 for a, b in zip(observed, requested, strict=True)):
            raise ValueError("synthetic cloud coverage differs from requested strata")
        return {
            "status": "PASS",
            "sample_id": selection.candidate.sample_id,
            "input_reference_mae": round(input_mae, 6),
            "target_reference_mae": round(target_mae, 6),
            "input_target_restoration_mae": round(restoration_mae, 6),
            "input_target_changed_fraction": round(changed_fraction, 6),
            "input_target_preserved_sar_mae": round(preserved_sar_mae, 6),
            "minimum_native_cloud_fraction": round(
                min(item.native_cloud_fraction for item in selection.observations), 8
            ),
            "maximum_native_cloud_fraction": round(
                max(item.native_cloud_fraction for item in selection.observations), 8
            ),
            "input_sha256": _sha256(directory / "input_video.mp4"),
            "target_sha256": _sha256(directory / "target_video.mp4"),
            "prompt_sha256": _sha256(directory / "prompt.txt"),
            "metadata_sha256": _sha256(directory / "metadata.json"),
        }

    def _write(self, selection: Selection) -> tuple[str, dict[str, Any]]:
        destination = self.output_root / selection.candidate.sample_id
        if destination.exists():
            return "SKIP_VALID", self.validate(destination, selection)
        self.output_root.mkdir(parents=True, exist_ok=True)
        temporary = self.output_root / f".{selection.candidate.sample_id}.tmp"
        if temporary.exists():
            raise FileExistsError(f"refusing stale temporary directory: {temporary}")
        temporary.mkdir()
        try:
            references = self._references(selection)
            input_frames, target_frames, render_info = references
            encode_rgb(input_frames, temporary / "input_video.mp4")
            encode_rgb(target_frames, temporary / "target_video.mp4")
            (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            (temporary / "metadata.json").write_text(
                json.dumps(
                    self._metadata(selection, render_info),
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            evidence = self.validate(temporary, selection, references=references)
            publish_directory_create_only(temporary, destination)
            return "GENERATED", evidence
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    def generate(
        self,
        *,
        num_samples: int | None = None,
        ordinals: Iterable[int] | None = None,
    ) -> dict[str, Any]:
        selected = select_candidates(
            self.candidates, num_samples=num_samples, ordinals=ordinals
        )
        results = []
        for candidate in selected:
            invalid_source = FROZEN_INVALID_SOURCE_RASTER_EXCLUSIONS.get(
                candidate.ordinal
            )
            if invalid_source is not None:
                if candidate.source_id != invalid_source["source_id"]:
                    raise ValueError(
                        "frozen source exclusion identity drift: "
                        f"ordinal={candidate.ordinal} source={candidate.source_id}"
                    )
                results.append(
                    {
                        "status": "EXCLUDED_INVALID_SOURCE_RASTER",
                        "sample_id": candidate.sample_id,
                        "candidate_ordinal": candidate.ordinal,
                        "source_id": candidate.source_id,
                        "evidence": dict(invalid_source),
                    }
                )
                continue
            selection = self.source.selection(candidate)
            if selection is None:
                results.append(
                    {
                        "status": "EXCLUDED_INSUFFICIENT_LOW_CLOUD_TARGETS",
                        "sample_id": candidate.sample_id,
                        "candidate_ordinal": candidate.ordinal,
                        "source_id": candidate.source_id,
                    }
                )
                continue
            destination = self.output_root / candidate.sample_id
            try:
                status, evidence = self._write(selection)
            except InsufficientSyntheticCloudMateriality as exc:
                if destination.exists():
                    raise ValueError(
                        "existing sample fails synthetic-cloud materiality and "
                        f"cannot be removed or overwritten: {destination}"
                    ) from exc
                results.append(
                    {
                        "status": "EXCLUDED_INSUFFICIENT_SYNTHETIC_CLOUD_MATERIALITY",
                        "sample_id": candidate.sample_id,
                        "candidate_ordinal": candidate.ordinal,
                        "source_id": candidate.source_id,
                        "evidence": exc.evidence,
                    }
                )
                continue
            results.append(
                {
                    "status": status,
                    "sample_id": candidate.sample_id,
                    "candidate_ordinal": candidate.ordinal,
                    "source_id": candidate.source_id,
                    "evidence": evidence,
                }
            )
        return {
            "schema": "task379-generation-result/1",
            "pipeline_commit": self.commit,
            "source_inventory": self.source_inventory,
            "inspected_candidates": len(selected),
            "generated": sum(item["status"] == "GENERATED" for item in results),
            "skipped_valid": sum(item["status"] == "SKIP_VALID" for item in results),
            "excluded": sum(item["status"].startswith("EXCLUDED_") for item in results),
            "failed": 0,
            "results": results,
        }

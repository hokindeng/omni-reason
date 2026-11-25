from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)

from .config import (
    CITIES_RAW_URI,
    CITIES_SHA256,
    DATASET_NAME,
    EXPECTED_CANDIDATES,
    EXPECTED_SAMPLE_FILES,
    FONT_RELATIVE_PATH,
    FONT_SHA256,
    FPS,
    HEIGHT,
    NUM_FRAMES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    TEXTURE_RAW_URI,
    TEXTURE_SHA256,
    WIDTH,
    PipelineConfig,
)
from .media import decoded_frames, encode_pair, probe_video
from .render import GlobeRenderer, MarkerFrame, project_coordinate, prompt_sha256
from .source import Candidate, GeoNamesSource, NaturalEarthTexture, file_sha256


SAMPLE_ID = re.compile(rf"^{TASK_ID}_{TASK_NAME}_[0-9]{{9}}$")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _raw_marker_summary(markers: Iterable[MarkerFrame]) -> dict[str, Any]:
    records = tuple(markers)
    if len(records) != NUM_FRAMES:
        raise ValueError(f"Expected {NUM_FRAMES} marker records, got {len(records)}")
    visible = [record for record in records if record.visible]
    hidden = [record for record in records if not record.visible]
    if len(visible) != NUM_FRAMES // 2 or len(hidden) != NUM_FRAMES // 2:
        raise ValueError(
            f"Marker visibility must be {NUM_FRAMES // 2}/{NUM_FRAMES // 2}, "
            f"got {len(visible)}/{len(hidden)}"
        )
    if any(record.changed_outside_ring_pixels != 0 for record in records):
        raise ValueError("Target renderer changed pixels outside the ring mask")
    if any(record.changed_ring_pixels <= 0 for record in visible):
        raise ValueError("A visible marker frame contains no red ring pixels")
    if any(record.changed_ring_pixels != 0 for record in hidden):
        raise ValueError("A hidden marker frame changes source pixels")
    quantization = max(record.quantization_error_px or 0.0 for record in visible)
    latitude_error = max(record.latitude_error_deg or 0.0 for record in visible)
    longitude_error = max(record.longitude_error_deg or 0.0 for record in visible)
    if quantization > math.sqrt(0.5) + 1e-12:
        raise ValueError(
            f"Marker center quantization error is too large: {quantization}"
        )
    if latitude_error > 1e-9 or longitude_error > 1e-9:
        raise ValueError(
            f"Projection inverse error is too large: {latitude_error}, {longitude_error}"
        )
    return {
        "visible_frames": len(visible),
        "hidden_frames": len(hidden),
        "max_center_quantization_error_px": round(quantization, 12),
        "max_inverse_latitude_error_deg": round(latitude_error, 12),
        "max_inverse_longitude_error_deg": round(longitude_error, 12),
        "changed_outside_ring_pixels": 0,
        "min_visible_ring_pixels": min(
            record.changed_ring_pixels for record in visible
        ),
        "max_visible_ring_pixels": max(
            record.changed_ring_pixels for record in visible
        ),
    }


def _decoded_marker_audit(
    input_path: Path, target_path: Path, candidate: Candidate
) -> dict[str, Any]:
    input_iterator = decoded_frames(input_path)
    target_iterator = decoded_frames(target_path)
    visible_errors: list[float] = []
    visible_pixels: list[int] = []
    hidden_marker_pixels: list[int] = []
    frame_count = 0
    for frame_index, (input_frame, target_frame) in enumerate(
        zip(input_iterator, target_iterator, strict=True)
    ):
        delta = target_frame.astype(np.int16) - input_frame.astype(np.int16)
        marker_pixels = (
            (target_frame[:, :, 0] >= 150)
            & (target_frame[:, :, 1] <= 145)
            & (target_frame[:, :, 2] <= 145)
            & (delta[:, :, 0] >= 20)
        )
        count = int(np.count_nonzero(marker_pixels))
        visible, expected_x, expected_y = project_coordinate(
            candidate.latitude, candidate.longitude, frame_index
        )
        if visible:
            if count < 40:
                raise ValueError(
                    f"Decoded visible ring has too few pixels at frame {frame_index}: {count}"
                )
            ys, xs = np.nonzero(marker_pixels)
            observed_x = (float(xs.min()) + float(xs.max())) / 2.0
            observed_y = (float(ys.min()) + float(ys.max())) / 2.0
            error = math.hypot(
                observed_x - round(expected_x), observed_y - round(expected_y)
            )
            if error > 1.5:
                raise ValueError(
                    f"Decoded ring center error at frame {frame_index}: {error:.3f}px"
                )
            visible_errors.append(error)
            visible_pixels.append(count)
        else:
            if count > 8:
                raise ValueError(
                    f"Decoded hidden frame contains marker-like residuals at frame "
                    f"{frame_index}: {count}"
                )
            hidden_marker_pixels.append(count)
        frame_count += 1
    if frame_count != NUM_FRAMES:
        raise ValueError(f"Decoded marker audit saw {frame_count} frames")
    return {
        "visible_frames": len(visible_errors),
        "hidden_frames": len(hidden_marker_pixels),
        "max_center_error_px": round(max(visible_errors), 6),
        "min_detected_visible_ring_pixels": min(visible_pixels),
        "max_hidden_marker_like_pixels": max(hidden_marker_pixels),
        "red_threshold": {
            "target_r_min": 150,
            "target_g_max": 145,
            "target_b_max": 145,
            "target_minus_input_r_min": 20,
        },
    }


class TaskPipeline:
    def __init__(
        self,
        config: PipelineConfig,
        source: GeoNamesSource,
        texture_source: NaturalEarthTexture,
    ):
        config.validate()
        self.config = config
        self.source = source
        self.texture_source = texture_source
        status = subprocess.run(
            [
                "git",
                "-C",
                str(config.repository_root),
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
        self.local_dirty = bool(status)
        self.generation_commit = (
            resolve_clean_commit(config.repository_root)
            if config.formal
            else subprocess.run(
                ["git", "-C", str(config.repository_root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.strip()
        )
        pipeline_root = Path(__file__).resolve().parents[2]
        self.renderer = GlobeRenderer(
            texture_source.load(), pipeline_root / FONT_RELATIVE_PATH
        )

    def inventory(self) -> tuple[Candidate, ...]:
        return self.source.inventory()

    @staticmethod
    def inventory_report(candidates: tuple[Candidate, ...]) -> dict[str, Any]:
        split_counts = Counter(candidate.split for candidate in candidates)
        country_counts = Counter(candidate.country_code for candidate in candidates)
        cells = {candidate.spatial_cell for candidate in candidates}
        if len(candidates) != EXPECTED_CANDIDATES:
            raise ValueError("Candidate population count mismatch")
        if len({candidate.geoname_id for candidate in candidates}) != len(candidates):
            raise ValueError("Duplicate GeoNames IDs after inventory")
        if len(
            {(candidate.latitude, candidate.longitude) for candidate in candidates}
        ) != len(candidates):
            raise ValueError("Duplicate coordinate pairs after inventory")
        cell_splits: dict[str, set[str]] = {}
        for candidate in candidates:
            cell_splits.setdefault(candidate.spatial_cell, set()).add(candidate.split)
        if any(len(splits) != 1 for splits in cell_splits.values()):
            raise ValueError("A spatial grid cell crosses dataset splits")
        return {
            "schema": "task654-geonames-inventory/1",
            "candidate_count": len(candidates),
            "split_counts": dict(sorted(split_counts.items())),
            "country_count": len(country_counts),
            "spatial_cell_count": len(cells),
            "coordinate_deduplication_decimals": 6,
            "ordering": (
                "round-robin by equal-area latitude band, 30-degree longitude band, "
                "and country; ascending GeoNames ID within each stratum"
            ),
            "split_grouping": "atomic deterministic 5-degree spatial grid cells",
            "first_sample_id": candidates[0].sample_id,
            "last_sample_id": candidates[-1].sample_id,
        }

    @staticmethod
    def select(
        candidates: tuple[Candidate, ...],
        *,
        num_samples: int | None,
        sample_indices: tuple[int, ...] | None,
        geoname_ids: tuple[int, ...] | None,
    ) -> tuple[Candidate, ...]:
        choices = [
            num_samples is not None,
            sample_indices is not None,
            geoname_ids is not None,
        ]
        if sum(choices) > 1:
            raise ValueError("Selection arguments are mutually exclusive")
        if num_samples is not None:
            if not 1 <= num_samples <= len(candidates):
                raise ValueError(f"num_samples must be in [1, {len(candidates)}]")
            return candidates[:num_samples]
        if sample_indices is not None:
            requested = set(sample_indices)
            selected = tuple(
                candidate for candidate in candidates if candidate.index in requested
            )
            if len(selected) != len(requested):
                found = {candidate.index for candidate in selected}
                raise ValueError(f"Unknown sample indices: {sorted(requested - found)}")
            return selected
        if geoname_ids is not None:
            requested = set(geoname_ids)
            selected = tuple(
                candidate
                for candidate in candidates
                if candidate.geoname_id in requested
            )
            if len(selected) != len(requested):
                found = {candidate.geoname_id for candidate in selected}
                raise ValueError(f"Unknown GeoNames IDs: {sorted(requested - found)}")
            return selected
        return candidates

    def _render_audit(self, candidate: Candidate) -> dict[str, Any]:
        return _raw_marker_summary(
            marker for _, _, marker in self.renderer.frames(candidate)
        )

    def _metadata(
        self,
        candidate: Candidate,
        input_sha256: str,
        target_sha256: str,
        raw_marker_audit: dict[str, Any],
        decoded_marker_audit: dict[str, Any],
    ) -> dict[str, Any]:
        optional = {
            "geoname_id": candidate.geoname_id,
            "city_name": candidate.name,
            "country_code": candidate.country_code,
            "feature_code": candidate.feature_code,
            "population": candidate.population,
            "latitude_degrees": candidate.latitude,
            "longitude_degrees": candidate.longitude,
            "coordinate_text": candidate.coordinate_text,
            "spatial_grid_cell": candidate.spatial_cell,
            "equal_area_latitude_band": candidate.equal_area_band,
            "longitude_band": candidate.longitude_band,
            "cities_archive_sha256": CITIES_SHA256,
            "texture_archive_sha256": TEXTURE_SHA256,
            "font_sha256": FONT_SHA256,
            "texture_uri": TEXTURE_RAW_URI,
            "prompt_sha256": prompt_sha256(PROMPT),
            "input_sha256": input_sha256,
            "target_sha256": target_sha256,
            "marker_render_audit": raw_marker_audit,
            "decoded_marker_audit": decoded_marker_audit,
        }
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {
                "id": TASK_ID,
                "name": TASK_NAME,
                "modality": TASK_MODALITY,
            },
            "source": {
                "dataset": DATASET_NAME,
                "split": candidate.split,
                "sample_id": candidate.source_id,
                "uri": f"{CITIES_RAW_URI}#geonameid={candidate.geoname_id}",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "fps": FPS,
                    "num_frames": NUM_FRAMES,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "fps": FPS,
                    "num_frames": NUM_FRAMES,
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        return metadata

    @staticmethod
    def _exact_four_files(destination: Path) -> None:
        if not destination.is_dir():
            raise FileExistsError(
                f"Sample output path is not a directory: {destination}"
            )
        entries = list(destination.iterdir())
        files = {entry.name for entry in entries if entry.is_file()}
        if files != EXPECTED_SAMPLE_FILES or any(entry.is_dir() for entry in entries):
            raise FileExistsError(
                f"Sample is not an exact four-file directory: {destination}"
            )
        if any(entry.stat().st_size == 0 for entry in entries):
            raise FileExistsError(f"Sample contains an empty file: {destination}")

    def audit_candidate_output(
        self, destination: Path, candidate: Candidate
    ) -> dict[str, Any]:
        self._exact_four_files(destination)
        if (destination / "prompt.txt").read_bytes() != PROMPT.encode("utf-8"):
            raise FileExistsError(f"Prompt differs from canonical bytes: {destination}")
        input_path = destination / "input_video.mp4"
        target_path = destination / "target_video.mp4"
        input_media = probe_video(input_path)
        target_media = probe_video(target_path)
        input_sha256 = file_sha256(input_path)
        target_sha256 = file_sha256(target_path)
        render_audit = self._render_audit(candidate)
        decoded_audit = _decoded_marker_audit(input_path, target_path, candidate)
        expected = self._metadata(
            candidate,
            input_sha256,
            target_sha256,
            render_audit,
            decoded_audit,
        )
        observed = json.loads(
            (destination / "metadata.json").read_text(encoding="utf-8")
        )
        validate_metadata(
            observed,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        if observed != expected:
            raise FileExistsError(f"Existing Metadata differs: {destination}")
        return {
            "sample_id": candidate.sample_id,
            "stable_key": candidate.stable_key,
            "geoname_id": candidate.geoname_id,
            "input_sha256": input_sha256,
            "target_sha256": target_sha256,
            "input_bytes": input_path.stat().st_size,
            "target_bytes": target_path.stat().st_size,
            "input_media": input_media.as_dict(),
            "target_media": target_media.as_dict(),
            "marker_render_audit": render_audit,
            "decoded_marker_audit": decoded_audit,
        }

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        if not SAMPLE_ID.fullmatch(candidate.sample_id):
            raise ValueError(f"Invalid canonical sample ID: {candidate.sample_id}")
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            result = self.audit_candidate_output(destination, candidate)
            return {"status": "resumed", "output": str(destination), **result}

        temporary = self.config.output_root / f".{candidate.sample_id}.tmp"
        if temporary.exists():
            raise FileExistsError(f"Temporary output collision: {temporary}")
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        temporary.mkdir()
        try:
            input_path = temporary / "input_video.mp4"
            target_path = temporary / "target_video.mp4"
            markers: list[MarkerFrame] = []

            def pairs() -> Iterable[tuple[np.ndarray, np.ndarray]]:
                for input_frame, target_frame, marker in self.renderer.frames(
                    candidate
                ):
                    markers.append(marker)
                    yield input_frame, target_frame

            encode_pair(input_path, target_path, pairs())
            probe_video(input_path)
            probe_video(target_path)
            render_audit = _raw_marker_summary(markers)
            decoded_audit = _decoded_marker_audit(input_path, target_path, candidate)
            input_sha256 = file_sha256(input_path)
            target_sha256 = file_sha256(target_path)
            (temporary / "prompt.txt").write_bytes(PROMPT.encode("utf-8"))
            metadata = self._metadata(
                candidate,
                input_sha256,
                target_sha256,
                render_audit,
                decoded_audit,
            )
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            self._exact_four_files(temporary)
            temporary.rename(destination)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        result = self.audit_candidate_output(destination, candidate)
        return {"status": "generated", "output": str(destination), **result}

    def generate(self, candidates: tuple[Candidate, ...]) -> tuple[dict[str, Any], ...]:
        return tuple(self.generate_one(candidate) for candidate in candidates)

    def audit_output_root(
        self,
        candidates: tuple[Candidate, ...],
        *,
        expect_count: int | None = None,
    ) -> dict[str, Any]:
        if not self.config.output_root.is_dir():
            raise FileNotFoundError(f"Output root not found: {self.config.output_root}")
        by_id = {candidate.sample_id: candidate for candidate in candidates}
        entries = sorted(self.config.output_root.iterdir(), key=lambda path: path.name)
        if any(not entry.is_dir() for entry in entries):
            raise ValueError("Output root must contain sample directories only")
        if expect_count is not None and len(entries) != expect_count:
            raise ValueError(f"Expected {expect_count} samples, got {len(entries)}")
        unknown = [entry.name for entry in entries if entry.name not in by_id]
        if unknown:
            raise ValueError(f"Unknown sample directories: {unknown[:10]}")
        results = [
            self.audit_candidate_output(entry, by_id[entry.name]) for entry in entries
        ]
        metadata_records = [
            json.loads((entry / "metadata.json").read_text(encoding="utf-8"))
            for entry in entries
        ]
        fingerprints = {
            metadata["identity"]["sample_fingerprint"] for metadata in metadata_records
        }
        if len(fingerprints) != len(metadata_records):
            raise ValueError("Duplicate sample fingerprints in output root")
        commits = {metadata["pipeline"]["commit"] for metadata in metadata_records}
        if metadata_records and commits != {self.generation_commit}:
            raise ValueError(f"Mixed or false generation commits: {sorted(commits)}")
        payload_bytes = sum(
            (entry / name).stat().st_size
            for entry in entries
            for name in EXPECTED_SAMPLE_FILES
        )
        return {
            "schema": "task654-output-audit/1",
            "valid": True,
            "sample_count": len(results),
            "payload_object_count": len(results) * 4,
            "payload_bytes": payload_bytes,
            "generation_commit": self.generation_commit,
            "sample_ids": [result["sample_id"] for result in results],
            "max_decoded_marker_center_error_px": max(
                result["decoded_marker_audit"]["max_center_error_px"]
                for result in results
            )
            if results
            else None,
            "changed_outside_ring_pixels": 0,
        }

    @staticmethod
    def write_report(path: Path, report: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = _canonical_json(report) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        path.write_text(payload, encoding="utf-8")

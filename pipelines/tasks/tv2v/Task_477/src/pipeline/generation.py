"""Deterministic four-file Task_477 sample generation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from core import compute_sample_fingerprint, validate_metadata

from .config import (
    FPS,
    FRAME_PERIOD_SECONDS,
    FRAMES,
    GLM_FILES_PER_FRAME,
    HEIGHT,
    PIPELINE_VERSION,
    PROMPT,
    SOURCE_BUCKET,
    SOURCE_DATASET,
    STRIDE_FRAMES,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)
from .rendering import LUT_SHA256, abi_frame, encode_h264, fed_frame, tile_for_ordinal
from .selection import (
    Candidate,
    Selection,
    SourceObject,
    canonical_bytes,
    sha256_file,
)

FOUR_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def _generate_candidate_worker(
    job: tuple[
        Candidate,
        tuple[SourceObject, ...],
        str,
        str,
        str,
        str,
        str,
        str,
        str,
    ],
) -> dict[str, Any]:
    (
        candidate,
        source_objects,
        selection_path,
        selection_sha256,
        selection_scope,
        source_inventory_sha256,
        raw_root,
        output_root,
        commit,
    ) = job
    selection = Selection(
        path=Path(selection_path),
        sha256=selection_sha256,
        scope=selection_scope,
        content_qc_report_sha256=None,
        source_inventory_sha256=source_inventory_sha256,
        objects=MappingProxyType({item.key: item for item in source_objects}),
        samples=(candidate,),
        reserve_samples=(),
    )
    return GoesLightningPipeline(
        selection=selection,
        raw_root=raw_root,
        output_root=output_root,
        commit=commit,
    )._generate_candidate(candidate)


def _object_digest(candidate: Candidate, selection: Selection) -> str:
    rows = [
        {
            "key": key,
            "size": selection.objects[key].size,
            "etag": selection.objects[key].etag,
            "sha256": selection.objects[key].sha256,
        }
        for key in candidate.abi_keys + candidate.glm_keys
    ]
    return hashlib.sha256(canonical_bytes(rows)).hexdigest()


def build_metadata(
    candidate: Candidate, selection: Selection, commit: str
) -> dict[str, Any]:
    tile = tile_for_ordinal(candidate.source_candidate_ordinal)
    optional = {
        "census_ordinal": candidate.ordinal,
        "census_role": candidate.role,
        "source_candidate_id": candidate.source_candidate_id,
        "source_candidate_ordinal": candidate.source_candidate_ordinal,
        "source_candidate_initial_role": candidate.initial_role,
        "source_window_start_utc": candidate.start_utc,
        "source_window_end_utc_exclusive": candidate.end_utc_exclusive,
        "frame_slot_seconds": FRAME_PERIOD_SECONDS,
        "window_frames": FRAMES,
        "window_stride_frames": STRIDE_FRAMES,
        "abi_product": "ABI-L1b-RadC-M6C13",
        "glm_product": "GLM-L2-LCFA",
        "target_grid": "native 2 km ABI CONUS fixed-grid tile, logical 450x750 cells, displayed by exact 2x nearest-neighbor repetition",
        "spatial_tile": tile,
        "spatial_tile_rule": "tile index equals frozen source candidate ordinal modulo four; target-independent and immutable before input-only QC",
        "target_derivation": "for each 20-second LCFA product, map quality-valid events through group and flash parent IDs, reconstruct detector-pixel quadrilaterals with the pinned GOES-16 corner LUT, count unique flashes per event pixel, clip each quadrilateral to native ABI cells, weight by target-cell coverage fraction, sum fifteen products per five-minute frame, then quantize to nearest 1/16 flash",
        "glm_assignment_rule": "assign a completed flash to the 20-second LCFA product that emits it; no event-time clipping or cross-product deduplication",
        "abi_render": "Planck brightness temperature; DQF=0; native 2 km crop; 190-310 K inverted grayscale; invalid gray; exact 2x display repetition",
        "fed_render": "fixed categorical bounds 0,0.25,0.5,1,2,4,8,16,32,64,128,256 and above; zero black; highest class near-white; invalid ABI cells gray; exact 2x display repetition",
        "glm_corner_lut_sha256": LUT_SHA256,
        "glm_corner_lut_source": "glmtools G16_corner_lut_fixedgrid.pickle at d9c495e826bb56c70863990177528b1121e6bd57; converted to pickle-free NPZ",
        "abi_keys": list(candidate.abi_keys),
        "glm_keys": list(candidate.glm_keys),
        "source_object_identity_sha256": _object_digest(candidate, selection),
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": candidate.split,
            "sample_id": (
                f"G16_{candidate.start_utc.replace(':', '').replace('-', '')}_"
                f"{FRAMES}x5m"
            ),
            "uri": f"s3://{SOURCE_BUCKET}/{candidate.abi_keys[0]}",
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": WIDTH,
                "height": HEIGHT,
                "fps": FPS,
                "num_frames": FRAMES,
            },
            "target": {
                "file": "target_video.mp4",
                "width": WIDTH,
                "height": HEIGHT,
                "fps": FPS,
                "num_frames": FRAMES,
            },
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional,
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


def _probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return json.loads(result.stdout)["streams"][0]


def validate_existing_sample(path: Path, expected_metadata: dict[str, Any]) -> None:
    if not path.is_dir() or {item.name for item in path.iterdir()} != FOUR_FILES:
        raise ValueError(f"existing sample is not the exact four-file contract: {path}")
    if any((path / name).stat().st_size <= 0 for name in FOUR_FILES):
        raise ValueError(f"existing sample contains an empty file: {path}")
    if (path / "prompt.txt").read_text(encoding="utf-8") != PROMPT:
        raise ValueError(f"existing sample Prompt drift: {path}")
    observed = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if observed != expected_metadata:
        raise ValueError(f"existing sample Metadata drift: {path}")
    for role in ("input", "target"):
        probe = _probe_video(path / f"{role}_video.mp4")
        if (
            probe.get("codec_name") != "h264"
            or probe.get("pix_fmt") != "yuv420p"
            or int(probe.get("width", 0)) != WIDTH
            or int(probe.get("height", 0)) != HEIGHT
            or int(probe.get("nb_read_frames", 0)) != FRAMES
            or probe.get("avg_frame_rate") != "1/1"
        ):
            raise ValueError(f"existing {role} media contract drift: {path}")


class GoesLightningPipeline:
    def __init__(
        self,
        *,
        selection: Selection,
        raw_root: str | Path,
        output_root: str | Path,
        commit: str,
    ):
        self.selection = selection
        self.raw_root = Path(raw_root).resolve()
        self.output_root = Path(output_root)
        self.commit = commit

    def _source_path(self, key: str) -> Path:
        path = (self.raw_root / Path(key)).resolve()
        if not path.is_relative_to(self.raw_root):
            raise ValueError(f"Raw path escapes root: {key}")
        return path

    def _generate_one(
        self, candidate: Candidate
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        input_frames: list[np.ndarray] = []
        target_frames: list[np.ndarray] = []
        frame_audit: list[dict[str, Any]] = []
        start = datetime.fromisoformat(candidate.start_utc.replace("Z", "+00:00"))
        for frame_index in range(FRAMES):
            input_rgb, earth, abi_info = abi_frame(
                self._source_path(candidate.abi_keys[frame_index]),
                candidate.source_candidate_ordinal,
            )
            glm_keys = candidate.glm_keys[
                frame_index * GLM_FILES_PER_FRAME : (frame_index + 1)
                * GLM_FILES_PER_FRAME
            ]
            target_rgb, _fed, glm_info = fed_frame(
                [self._source_path(key) for key in glm_keys], abi_info["grid"], earth
            )
            input_frames.append(input_rgb)
            target_frames.append(target_rgb)
            frame_audit.append(
                {
                    "frame_index": frame_index,
                    "slot_start_utc": (start + timedelta(minutes=5 * frame_index))
                    .astimezone(timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z"),
                    "abi": abi_info["facts"],
                    "glm": glm_info,
                }
            )
        metadata = build_metadata(candidate, self.selection, self.commit)
        return metadata, {
            "frame_statistics": frame_audit,
            "input_frames": np.stack(input_frames),
            "target_frames": np.stack(target_frames),
        }

    def _generate_candidate(self, candidate: Candidate) -> dict[str, Any]:
        metadata = build_metadata(candidate, self.selection, self.commit)
        sample_dir = self.output_root / candidate.sample_id
        if sample_dir.exists():
            validate_existing_sample(sample_dir, metadata)
            status = "verified-existing"
            frame_audit: list[dict[str, Any]] | None = None
        else:
            metadata, generated = self._generate_one(candidate)
            temporary = self.output_root / f".{candidate.sample_id}.tmp-{os.getpid()}"
            if temporary.exists():
                raise FileExistsError(f"refusing to reuse temporary path: {temporary}")
            temporary.mkdir()
            try:
                encode_h264(temporary / "input_video.mp4", generated["input_frames"])
                encode_h264(temporary / "target_video.mp4", generated["target_frames"])
                (temporary / "prompt.txt").write_text(
                    PROMPT, encoding="utf-8", newline="\n"
                )
                (temporary / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                validate_existing_sample(temporary, metadata)
                temporary.rename(sample_dir)
            except Exception:
                if temporary.exists():
                    shutil.rmtree(temporary)
                raise
            status = "created"
            frame_audit = generated["frame_statistics"]
        files = {
            name: {
                "bytes": (sample_dir / name).stat().st_size,
                "sha256": sha256_file(sample_dir / name),
            }
            for name in sorted(FOUR_FILES)
        }
        return {
            "sample_id": candidate.sample_id,
            "status": status,
            "split": candidate.split,
            "strata": list(candidate.strata),
            "selection_reason": candidate.selection_reason,
            "files": files,
            "frame_statistics": frame_audit,
        }

    def generate(
        self, candidates: tuple[Candidate, ...], *, workers: int = 1
    ) -> dict[str, Any]:
        if workers <= 0:
            raise ValueError("workers must be positive")
        self.output_root.mkdir(parents=True, exist_ok=True)
        if workers == 1:
            rows = [self._generate_candidate(candidate) for candidate in candidates]
        else:
            jobs = (
                (
                    candidate,
                    tuple(
                        self.selection.objects[key]
                        for key in candidate.abi_keys + candidate.glm_keys
                    ),
                    str(self.selection.path),
                    self.selection.sha256,
                    self.selection.scope,
                    self.selection.source_inventory_sha256,
                    str(self.raw_root),
                    str(self.output_root),
                    self.commit,
                )
                for candidate in candidates
            )
            with ProcessPoolExecutor(max_workers=workers) as executor:
                rows = list(executor.map(_generate_candidate_worker, jobs))
        for row in rows:
            print(
                json.dumps({"sample_id": row["sample_id"], "status": row["status"]}),
                flush=True,
            )
        return {
            "schema": "task477-generation-audit/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "pipeline_version": PIPELINE_VERSION,
            "producing_commit": self.commit,
            "selection_sha256": self.selection.sha256,
            "source_inventory_sha256": self.selection.source_inventory_sha256,
            "sample_count": len(rows),
            "payload_object_count": 4 * len(rows),
            "payload_bytes": sum(
                file["bytes"] for row in rows for file in row["files"].values()
            ),
            "samples": rows,
        }

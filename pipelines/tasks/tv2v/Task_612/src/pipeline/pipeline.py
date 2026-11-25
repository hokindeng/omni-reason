"""Deterministic paired SynthRAD2023 MR-to-CT materialization."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from core import compute_sample_fingerprint, validate_metadata
from PIL import Image

from .config import (
    CONTRACT_VERSION,
    CT_MAX_HU,
    CT_MIN_HU,
    DATASET,
    FPS,
    HEIGHT,
    MR_LOWER_PERCENTILE,
    MR_UPPER_PERCENTILE,
    MIN_BODY_FRACTION,
    NUM_FRAMES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_S3_PREFIX,
    TASK_ID,
    TASK_NAME,
    WIDTH,
    Candidate,
    canonical_sample_id,
    safe_member,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _render_plane(
    plane: np.ndarray,
    body: np.ndarray,
    *,
    low: float,
    high: float,
) -> np.ndarray:
    if plane.shape != body.shape or plane.ndim != 2 or not np.isfinite(plane).all():
        raise ValueError("invalid aligned image plane")
    if not body.any() or not np.isfinite([low, high]).all() or high <= low:
        raise ValueError("invalid body mask or rendering window")
    clipped = np.clip(plane.astype(np.float32, copy=False), low, high)
    rendered = np.rint((clipped - low) * 255.0 / (high - low)).astype(np.uint8)
    rendered = np.where(body, rendered, 0).astype(np.uint8)
    oriented = np.rot90(rendered)
    return np.asarray(
        Image.fromarray(oriented, mode="L").resize(
            (WIDTH, HEIGHT), Image.Resampling.BILINEAR
        )
    )


def _render_window(
    volume: np.ndarray,
    mask: np.ndarray,
    *,
    window_start: int,
    low: float,
    high: float,
) -> tuple[np.ndarray, list[float]]:
    window_end = window_start + NUM_FRAMES
    if volume.ndim != 3 or mask.shape != volume.shape:
        raise ValueError("invalid aligned image volume")
    if window_start < 0 or window_end > volume.shape[2]:
        raise ValueError("16-slice window is outside the source volume")
    planes: list[np.ndarray] = []
    body_fractions: list[float] = []
    for axial_index in range(window_start, window_end):
        body = mask[:, :, axial_index]
        fraction = float(np.mean(body))
        if fraction < MIN_BODY_FRACTION:
            raise ValueError(
                f"slice {axial_index} body fraction {fraction:.6f} is below "
                f"{MIN_BODY_FRACTION:.6f}"
            )
        planes.append(
            _render_plane(volume[:, :, axial_index], body, low=low, high=high)
        )
        body_fractions.append(round(fraction, 8))
    frames = np.stack(planes, axis=0)
    if frames.shape != (NUM_FRAMES, HEIGHT, WIDTH):
        raise ValueError("renderer did not produce exactly 16 aligned frames")
    return frames, body_fractions


def encode_video(frames: np.ndarray, destination: Path) -> None:
    if frames.shape != (NUM_FRAMES, HEIGHT, WIDTH) or frames.dtype != np.uint8:
        raise ValueError("renderer must provide sixteen uint8 grayscale frames")
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-frames:v",
        str(NUM_FRAMES),
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        "-y",
        str(destination),
    ]
    subprocess.run(command, input=frames.tobytes(), check=True)


class Task612Pipeline:
    def __init__(self, *, raw_root: Path, pipeline_commit: str):
        if len(pipeline_commit) != 40 or any(
            c not in "0123456789abcdef" for c in pipeline_commit
        ):
            raise ValueError("pipeline_commit must be a full lowercase SHA")
        self.raw_root = raw_root
        self.commit = pipeline_commit
        self._cached_case: tuple[str, str] | None = None
        self._cached_volumes: (
            tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None
        ) = None

    def _load_case(
        self, candidate: Candidate
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        key = (candidate.region, candidate.case_id)
        if self._cached_case == key and self._cached_volumes is not None:
            return self._cached_volumes
        paths = [
            safe_member(self.raw_root, candidate.mr_member),
            safe_member(self.raw_root, candidate.ct_member),
            safe_member(self.raw_root, candidate.mask_member),
        ]
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError("candidate MR/CT/mask triplet is missing")
        images = [nib.load(str(path)) for path in paths]
        expected_shape = (candidate.shape_x, candidate.shape_y, candidate.shape_z)
        if any(tuple(image.shape) != expected_shape for image in images):
            raise ValueError("MR/CT/mask shape mismatch")
        if not np.allclose(images[0].affine, images[1].affine, atol=1e-5, rtol=0):
            raise ValueError("MR/CT affine mismatch")
        if not np.allclose(images[0].affine, images[2].affine, atol=1e-5, rtol=0):
            raise ValueError("MR/mask affine mismatch")
        zooms = tuple(float(value) for value in images[0].header.get_zooms()[:3])
        expected_zooms = (candidate.spacing_x, candidate.spacing_y, candidate.spacing_z)
        if not np.allclose(zooms, expected_zooms, atol=1e-5, rtol=0):
            raise ValueError("voxel spacing mismatch")
        mr = np.asarray(images[0].get_fdata(dtype=np.float32))
        ct = np.asarray(images[1].get_fdata(dtype=np.float32))
        mask = np.asarray(images[2].get_fdata(dtype=np.float32)) > 0
        if not np.isfinite(mr).all() or not np.isfinite(ct).all():
            raise ValueError("MR or CT contains non-finite values")
        body_values = mr[mask]
        if body_values.size == 0:
            raise ValueError("case body mask is empty")
        mr_low, mr_high = np.percentile(
            body_values, [MR_LOWER_PERCENTILE, MR_UPPER_PERCENTILE]
        ).astype(float)
        if mr_high <= mr_low:
            raise ValueError("MR percentile window is degenerate")
        self._cached_case = key
        self._cached_volumes = (mr, ct, mask, mr_low, mr_high)
        return self._cached_volumes

    def _metadata(
        self,
        sample_id: str,
        candidate: Candidate,
        *,
        mr_window: tuple[float, float],
        body_fractions: list[float],
        input_sha256: str,
        target_sha256: str,
    ) -> dict[str, object]:
        metadata: dict[str, object] = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": DATASET,
                "split": candidate.split,
                "sample_id": candidate.source_sample_id,
                "uri": f"{RAW_S3_PREFIX}Task1/{candidate.region}/{candidate.case_id}/",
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
                "commit": self.commit,
            },
            "optional": {
                "contract_version": CONTRACT_VERSION,
                "region": candidate.region,
                "case_id": candidate.case_id,
                "window_start": candidate.window_start,
                "window_end": candidate.window_start + NUM_FRAMES - 1,
                "axial_indices": list(
                    range(candidate.window_start, candidate.window_start + NUM_FRAMES)
                ),
                "body_fraction_per_frame": body_fractions,
                "mr_member": candidate.mr_member,
                "ct_member": candidate.ct_member,
                "mask_member": candidate.mask_member,
                "mr_window": [mr_window[0], mr_window[1]],
                "ct_window_hu": [CT_MIN_HU, CT_MAX_HU],
                "input_sha256": input_sha256,
                "target_sha256": target_sha256,
            },
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        validate_metadata(metadata, sample_id=sample_id, expected_commit=self.commit)
        return metadata

    def materialize(
        self, *, output_root: Path, index: int, candidate: Candidate
    ) -> dict[str, str]:
        sample_id = canonical_sample_id(index)
        destination = output_root / sample_id
        if destination.exists():
            required = {
                "input_video.mp4",
                "target_video.mp4",
                "prompt.txt",
                "metadata.json",
            }
            if {
                path.name for path in destination.iterdir() if path.is_file()
            } != required:
                raise ValueError("existing sample does not contain exactly four files")
            metadata = json.loads(
                (destination / "metadata.json").read_text(encoding="utf-8")
            )
            validate_metadata(
                metadata, sample_id=sample_id, expected_commit=self.commit
            )
            if metadata["source"]["sample_id"] != candidate.source_sample_id:
                raise ValueError("existing sample source identity mismatch")
            if (destination / "prompt.txt").read_bytes() != (PROMPT + "\n").encode(
                "utf-8"
            ):
                raise ValueError("existing sample Prompt bytes mismatch")
            if sha256_file(destination / "input_video.mp4") != metadata["optional"].get(
                "input_sha256"
            ):
                raise ValueError("existing Input hash mismatch")
            if sha256_file(destination / "target_video.mp4") != metadata[
                "optional"
            ].get("target_sha256"):
                raise ValueError("existing Target hash mismatch")
            return {"sample_id": sample_id, "status": "SKIPPED_VALID"}
        mr, ct, mask, mr_low, mr_high = self._load_case(candidate)
        input_frames, body_fractions = _render_window(
            mr,
            mask,
            window_start=candidate.window_start,
            low=mr_low,
            high=mr_high,
        )
        target_frames, target_body_fractions = _render_window(
            ct,
            mask,
            window_start=candidate.window_start,
            low=CT_MIN_HU,
            high=CT_MAX_HU,
        )
        if target_body_fractions != body_fractions:
            raise ValueError("Input and Target body-mask windows differ")
        output_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}-", dir=output_root))
        try:
            encode_video(input_frames, temporary / "input_video.mp4")
            encode_video(target_frames, temporary / "target_video.mp4")
            metadata = self._metadata(
                sample_id,
                candidate,
                mr_window=(mr_low, mr_high),
                body_fractions=body_fractions,
                input_sha256=sha256_file(temporary / "input_video.mp4"),
                target_sha256=sha256_file(temporary / "target_video.mp4"),
            )
            (temporary / "prompt.txt").write_text(
                PROMPT + "\n", encoding="utf-8", newline="\n"
            )
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            os.replace(temporary, destination)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return {"sample_id": sample_id, "status": "CREATED"}

"""Task_498 deterministic local materialization and exact sample audit."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    MINIMUM_FRAMES_PER_SIDE,
    MIRROR_REVISION,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    TASK_ID,
    TASK_NAME,
)
from .media import (
    MediaProbe,
    compare_source_window,
    probe_media,
    render_window,
    validate_output_probe,
)
from .source import Candidate, boundary_frame, candidates_from_manifest, select_candidates, stage_clip


CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def _rounded(value: float) -> float:
    return float(f"{value:.6f}")


def candidate_windows(candidate: Candidate, source_probe: MediaProbe) -> tuple[int, int, int]:
    boundary = boundary_frame(candidate.boundary_seconds, source_probe.fps)
    if boundary < MINIMUM_FRAMES_PER_SIDE:
        raise ValueError(f"{candidate.clip_id}: Input is empty at the official phase boundary")
    if source_probe.num_frames - boundary < MINIMUM_FRAMES_PER_SIDE:
        raise ValueError(f"{candidate.clip_id}: Target is empty at the official phase boundary")
    return 0, boundary, source_probe.num_frames


def metadata_for(
    candidate: Candidate,
    *,
    source_probe: MediaProbe,
    input_probe: MediaProbe,
    target_probe: MediaProbe,
    commit: str,
) -> dict[str, Any]:
    start, cut, stop = candidate_windows(candidate, source_probe)
    actual_boundary_seconds = cut / source_probe.fps
    source_end_seconds = stop / source_probe.fps
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "FineGym v1.1 Gym288",
            "split": "train",
            "sample_id": candidate.source_sample_id,
            "uri": candidate.source_uri,
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": input_probe.width,
                "height": input_probe.height,
                "fps": input_probe.fps,
                "num_frames": input_probe.num_frames,
            },
            "target": {
                "file": "target_video.mp4",
                "width": target_probe.width,
                "height": target_probe.height,
                "fps": target_probe.fps,
                "num_frames": target_probe.num_frames,
            },
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": {
            "source_video_id": candidate.source_video_id,
            "event_id": candidate.event_id,
            "segment_id": candidate.segment_id,
            "gym288_train_line_index": candidate.train_line_index,
            "element_class_label": candidate.class_label,
            "element_global_label": candidate.global_label,
            "element_name": candidate.element_name,
            "stage_count": candidate.stage_count,
            "boundary_after_stage": candidate.boundary_after_stage,
            "input_stage_indices": list(range(1, candidate.boundary_after_stage + 1)),
            "target_stage_indices": list(
                range(candidate.boundary_after_stage + 1, candidate.stage_count + 1)
            ),
            "official_phase_ranges_event_seconds": [
                [start_seconds, end_seconds]
                for start_seconds, end_seconds in candidate.phase_ranges_seconds
            ],
            "segment_local_phase_ranges_seconds": [
                [_rounded(start_seconds), _rounded(end_seconds)]
                for start_seconds, end_seconds in candidate.local_phase_ranges_seconds
            ],
            "official_boundary_event_seconds": candidate.boundary_event_seconds,
            "boundary_clip_seconds": _rounded(candidate.boundary_seconds),
            "input_frame_range": [start, cut],
            "target_frame_range": [cut, stop],
            "input_time_range_seconds": [0.0, _rounded(actual_boundary_seconds)],
            "target_time_range_seconds": [
                _rounded(actual_boundary_seconds),
                _rounded(source_end_seconds),
            ],
            "source_clip_num_frames": source_probe.num_frames,
            "source_clip_fps": source_probe.fps,
            "source_clip_sha256": candidate.clip_record["sha256"],
            "raw_version_id": candidate.clip_record["version_id"],
        },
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


def _write_new(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite file: {path}")
    with path.open("xb") as handle:
        handle.write(payload)


def validate_sample(
    directory: Path,
    candidate: Candidate,
    *,
    source_probe: MediaProbe,
    source_path: Path | None = None,
    commit: str,
    ffmpeg: str,
) -> dict[str, Any]:
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError(f"sample directory is invalid: {directory}")
    if directory.name != candidate.sample_id and not directory.name.startswith(
        f".{candidate.sample_id}-"
    ):
        raise ValueError("sample directory is neither canonical nor owned atomic staging")
    observed = {path.name for path in directory.iterdir()}
    if observed != CANONICAL_FILES:
        raise ValueError("sample must contain exactly the four canonical files")
    if any(not path.is_file() or path.stat().st_size <= 0 for path in directory.iterdir()):
        raise ValueError("sample contains an empty or non-regular canonical file")
    if (directory / "prompt.txt").read_bytes() != candidate.prompt.encode("utf-8"):
        raise ValueError("sample Prompt bytes drift")
    start, cut, stop = candidate_windows(candidate, source_probe)
    input_probe = probe_media(
        directory / "input_video.mp4",
        ffmpeg=ffmpeg,
        expected_fps=source_probe.fps,
    )
    target_probe = probe_media(
        directory / "target_video.mp4",
        ffmpeg=ffmpeg,
        expected_fps=source_probe.fps,
    )
    validate_output_probe(input_probe, source_probe=source_probe, expected_frames=cut - start)
    validate_output_probe(target_probe, source_probe=source_probe, expected_frames=stop - cut)
    source_psnr = None
    if source_path is not None:
        source_psnr = {
            "input": compare_source_window(
                source_path,
                directory / "input_video.mp4",
                start_frame=start,
                end_frame=cut,
                fps=source_probe.fps,
                ffmpeg=ffmpeg,
            ),
            "target": compare_source_window(
                source_path,
                directory / "target_video.mp4",
                start_frame=cut,
                end_frame=stop,
                fps=source_probe.fps,
                ffmpeg=ffmpeg,
            ),
        }
    if (directory / "input_video.mp4").read_bytes() == (directory / "target_video.mp4").read_bytes():
        raise ValueError("Input and Target are unexpectedly byte-identical")
    expected_metadata = metadata_for(
        candidate,
        source_probe=source_probe,
        input_probe=input_probe,
        target_probe=target_probe,
        commit=commit,
    )
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata != expected_metadata:
        raise ValueError("sample Metadata differs from the deterministic record")
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return {
        "sample_id": candidate.sample_id,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "input_frames": input_probe.num_frames,
        "target_frames": target_probe.num_frames,
        "width": input_probe.width,
        "height": input_probe.height,
        "fps": input_probe.fps,
        "boundary_after_stage": candidate.boundary_after_stage,
        "boundary_clip_seconds": _rounded(candidate.boundary_seconds),
        "source_window_psnr_db": source_psnr,
    }


def generate_sample(
    candidate: Candidate,
    *,
    output_root: Path,
    cache_root: Path,
    s3: Any,
    commit: str,
    ffmpeg: str,
) -> tuple[str, dict[str, Any]]:
    source = stage_clip(candidate, cache_root, s3)
    source_probe = probe_media(source, ffmpeg=ffmpeg)
    start, cut, stop = candidate_windows(candidate, source_probe)
    destination = output_root / candidate.sample_id
    if destination.exists():
        return "skipped", validate_sample(
            destination,
            candidate,
            source_probe=source_probe,
            source_path=source,
            commit=commit,
            ffmpeg=ffmpeg,
        )
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}-", dir=output_root))
    try:
        render_window(
            source,
            temporary / "input_video.mp4",
            start_frame=start,
            end_frame=cut,
            fps=source_probe.fps,
            rate_numerator=source_probe.rate_numerator,
            rate_denominator=source_probe.rate_denominator,
            ffmpeg=ffmpeg,
        )
        render_window(
            source,
            temporary / "target_video.mp4",
            start_frame=cut,
            end_frame=stop,
            fps=source_probe.fps,
            rate_numerator=source_probe.rate_numerator,
            rate_denominator=source_probe.rate_denominator,
            ffmpeg=ffmpeg,
        )
        input_probe = probe_media(
            temporary / "input_video.mp4",
            ffmpeg=ffmpeg,
            expected_fps=source_probe.fps,
        )
        target_probe = probe_media(
            temporary / "target_video.mp4",
            ffmpeg=ffmpeg,
            expected_fps=source_probe.fps,
        )
        validate_output_probe(input_probe, source_probe=source_probe, expected_frames=cut - start)
        validate_output_probe(target_probe, source_probe=source_probe, expected_frames=stop - cut)
        _write_new(temporary / "prompt.txt", candidate.prompt.encode("utf-8"))
        metadata = metadata_for(
            candidate,
            source_probe=source_probe,
            input_probe=input_probe,
            target_probe=target_probe,
            commit=commit,
        )
        _write_new(
            temporary / "metadata.json",
            json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8") + b"\n",
        )
        validate_sample(
            temporary,
            candidate,
            source_probe=source_probe,
            commit=commit,
            ffmpeg=ffmpeg,
        )
        try:
            os.rename(temporary, destination)
        except FileExistsError:
            return "skipped", validate_sample(
                destination,
                candidate,
                source_probe=source_probe,
                source_path=source,
                commit=commit,
                ffmpeg=ffmpeg,
            )
        temporary = destination
        return "generated", validate_sample(
            destination,
            candidate,
            source_probe=source_probe,
            source_path=source,
            commit=commit,
            ffmpeg=ffmpeg,
        )
    finally:
        if temporary != destination:
            shutil.rmtree(temporary, ignore_errors=True)


class Task498Pipeline:
    def __init__(
        self,
        *,
        manifest: dict[str, Any],
        s3: Any,
        output_root: Path,
        cache_root: Path,
        commit: str,
        ffmpeg: str,
        num_samples: int | None = None,
        selectors: Iterable[int] | None = None,
    ) -> None:
        self.manifest = manifest
        self.s3 = s3
        self.output_root = output_root
        self.cache_root = cache_root
        self.commit = commit
        self.ffmpeg = ffmpeg
        self.candidates = candidates_from_manifest(manifest)
        self.selected = select_candidates(
            self.candidates,
            num_samples=num_samples,
            selectors=selectors,
        )

    def run(self) -> dict[str, Any]:
        fingerprints: set[str] = set()
        results = []
        counts = {"generated": 0, "skipped": 0}
        for candidate in self.selected:
            disposition, result = generate_sample(
                candidate,
                output_root=self.output_root,
                cache_root=self.cache_root,
                s3=self.s3,
                commit=self.commit,
                ffmpeg=self.ffmpeg,
            )
            if result["fingerprint"] in fingerprints:
                raise ValueError("duplicate logical sample fingerprint")
            fingerprints.add(result["fingerprint"])
            counts[disposition] += 1
            results.append({"disposition": disposition, **result})
        return {
            "status": "PASS",
            "task": TASK_ID,
            "pipeline_version": PIPELINE_VERSION,
            "source_mirror_revision": MIRROR_REVISION,
            "candidate_count": len(self.candidates),
            "selected_count": len(self.selected),
            **counts,
            "results": results,
        }

    def audit(self) -> dict[str, Any]:
        fingerprints: set[str] = set()
        results = []
        for candidate in self.selected:
            source = stage_clip(candidate, self.cache_root, self.s3)
            source_probe = probe_media(source, ffmpeg=self.ffmpeg)
            destination = self.output_root / candidate.sample_id
            if not destination.exists():
                raise ValueError(f"selected sample is missing: {candidate.sample_id}")
            result = validate_sample(
                destination,
                candidate,
                source_probe=source_probe,
                source_path=source,
                commit=self.commit,
                ffmpeg=self.ffmpeg,
            )
            if result["fingerprint"] in fingerprints:
                raise ValueError("duplicate logical sample fingerprint")
            fingerprints.add(result["fingerprint"])
            results.append(result)
        return {
            "schema_version": "task498-local-audit/1",
            "status": "PASS",
            "task": TASK_ID,
            "pipeline_version": PIPELINE_VERSION,
            "producing_commit": self.commit,
            "candidate_count": len(self.candidates),
            "audited_sample_count": len(results),
            "coverage": {
                "source_videos": len({item.source_video_id for item in self.selected}),
                "element_labels": sorted({item.class_label for item in self.selected}),
                "stage_counts": sorted({item.stage_count for item in self.selected}),
                "boundary_after_stages": sorted(
                    {item.boundary_after_stage for item in self.selected}
                ),
                "widths": sorted({item["width"] for item in results}),
                "heights": sorted({item["height"] for item in results}),
                "fps_values": sorted({item["fps"] for item in results}),
                "minimum_input_frames": min(item["input_frames"] for item in results),
                "maximum_input_frames": max(item["input_frames"] for item in results),
                "minimum_target_frames": min(item["target_frames"] for item in results),
                "maximum_target_frames": max(item["target_frames"] for item in results),
            },
            "results": results,
        }

"""Task_501 deterministic materialization, resume behavior, and exact audit."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    BOUNDARY_LEAD_SECONDS,
    INPUT_LEAD_SECONDS,
    MINIMUM_FRAMES_PER_WINDOW,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)
from .media import MediaProbe, compare_source_window, frame_at, probe_media, render_window, validate_output_probe
from .source import Candidate, candidates_from_manifest, select_candidates, stage_video


CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def _rounded(value: float) -> float:
    return float(f"{value:.6f}")


def candidate_windows(candidate: Candidate, source: MediaProbe) -> tuple[int, int, int, float]:
    if candidate.label == "positive":
        if candidate.event_time_seconds is None:
            raise ValueError("positive source has no event time")
        reference_seconds = candidate.event_time_seconds
        stop = frame_at(
            reference_seconds,
            rate_numerator=source.rate_numerator,
            rate_denominator=source.rate_denominator,
        )
    else:
        stop = source.num_frames
        reference_seconds = stop * source.rate_denominator / source.rate_numerator
    start = frame_at(
        reference_seconds - INPUT_LEAD_SECONDS,
        rate_numerator=source.rate_numerator,
        rate_denominator=source.rate_denominator,
    )
    cut = frame_at(
        reference_seconds - BOUNDARY_LEAD_SECONDS,
        rate_numerator=source.rate_numerator,
        rate_denominator=source.rate_denominator,
    )
    if start < 0 or stop > source.num_frames:
        raise ValueError(f"{candidate.source_sample_id}: source cannot support the specified window")
    if cut - start < MINIMUM_FRAMES_PER_WINDOW or stop - cut < MINIMUM_FRAMES_PER_WINDOW:
        raise ValueError(f"{candidate.source_sample_id}: empty Input or Target window")
    return start, cut, stop, reference_seconds


def metadata_for(
    candidate: Candidate, *, source_probe: MediaProbe, input_probe: MediaProbe,
    target_probe: MediaProbe, commit: str,
) -> dict[str, Any]:
    start, cut, stop, reference = candidate_windows(candidate, source_probe)
    rate = source_probe.rate_numerator / source_probe.rate_denominator
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "Nexar Collision Prediction",
            "split": "train",
            "sample_id": candidate.source_sample_id,
            "uri": candidate.source_uri,
        },
        "media": {
            "input": {
                "file": "input_video.mp4", "width": input_probe.width, "height": input_probe.height,
                "fps": input_probe.fps, "num_frames": input_probe.num_frames,
            },
            "target": {
                "file": "target_video.mp4", "width": target_probe.width, "height": target_probe.height,
                "fps": target_probe.fps, "num_frames": target_probe.num_frames,
            },
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "source_revision": SOURCE_REVISION,
            "source_label": candidate.label,
            "source_file_name": candidate.file_name,
            "reference_kind": "time_of_event" if candidate.label == "positive" else "source_video_end",
            "official_time_of_event_seconds": candidate.event_time_seconds,
            "reference_time_seconds": _rounded(reference),
            "source_frame_rate": f"{source_probe.rate_numerator}/{source_probe.rate_denominator}",
            "source_video_num_frames": source_probe.num_frames,
            "input_frame_range": [start, cut],
            "target_frame_range": [cut, stop],
            "input_time_range_seconds": [_rounded(start / rate), _rounded(cut / rate)],
            "target_time_range_seconds": [_rounded(cut / rate), _rounded(stop / rate)],
            "raw_sha256": candidate.video_record["sha256"],
            "raw_version_id": candidate.video_record["version_id"],
            "light_conditions": candidate.annotation["light_conditions"],
            "weather": candidate.annotation["weather"],
            "scene": candidate.annotation["scene"],
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=commit, require_1_2=True)
    return metadata


def _write_new(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite file: {path}")
    with path.open("xb") as handle:
        handle.write(payload)


def validate_sample(
    directory: Path, candidate: Candidate, *, source_probe: MediaProbe,
    source_path: Path | None, commit: str, ffmpeg: str,
) -> dict[str, Any]:
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError(f"invalid sample directory: {directory}")
    if directory.name != candidate.sample_id and not directory.name.startswith(f".{candidate.sample_id}-"):
        raise ValueError("sample directory identity drift")
    if {path.name for path in directory.iterdir()} != CANONICAL_FILES:
        raise ValueError("sample must contain exactly the four canonical files")
    if any(not path.is_file() or path.stat().st_size <= 0 for path in directory.iterdir()):
        raise ValueError("sample has an empty or non-regular canonical file")
    if (directory / "prompt.txt").read_bytes() != candidate.prompt.encode("utf-8"):
        raise ValueError("Prompt bytes drift")
    start, cut, stop, reference = candidate_windows(candidate, source_probe)
    source_rate = Fraction(source_probe.rate_numerator, source_probe.rate_denominator)
    input_probe = probe_media(directory / "input_video.mp4", ffmpeg=ffmpeg, expected_rate=source_rate)
    target_probe = probe_media(directory / "target_video.mp4", ffmpeg=ffmpeg, expected_rate=source_rate)
    validate_output_probe(input_probe, source=source_probe, expected_frames=cut - start)
    validate_output_probe(target_probe, source=source_probe, expected_frames=stop - cut)
    psnr = None
    if source_path is not None:
        psnr = {
            "input": compare_source_window(
                source_path, directory / "input_video.mp4", start_frame=start, end_frame=cut,
                rate_numerator=source_probe.rate_numerator, rate_denominator=source_probe.rate_denominator, ffmpeg=ffmpeg,
            ),
            "target": compare_source_window(
                source_path, directory / "target_video.mp4", start_frame=cut, end_frame=stop,
                rate_numerator=source_probe.rate_numerator, rate_denominator=source_probe.rate_denominator, ffmpeg=ffmpeg,
            ),
        }
    if (directory / "input_video.mp4").read_bytes() == (directory / "target_video.mp4").read_bytes():
        raise ValueError("Input and Target are unexpectedly byte-identical")
    expected = metadata_for(
        candidate, source_probe=source_probe, input_probe=input_probe, target_probe=target_probe, commit=commit,
    )
    observed = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if observed != expected:
        raise ValueError("Metadata differs from the deterministic record")
    return {
        "sample_id": candidate.sample_id,
        "candidate_ordinal": candidate.ordinal,
        "source_label": candidate.label,
        "source_file_name": candidate.file_name,
        "reference_time_seconds": _rounded(reference),
        "fingerprint": observed["identity"]["sample_fingerprint"],
        "input_frames": input_probe.num_frames, "target_frames": target_probe.num_frames,
        "width": input_probe.width, "height": input_probe.height, "fps": input_probe.fps,
        "source_window_psnr_db": psnr,
    }


def generate_sample(
    candidate: Candidate, *, output_root: Path, cache_root: Path,
    s3: Any, commit: str, ffmpeg: str,
) -> tuple[str, dict[str, Any]]:
    source_path = stage_video(candidate, cache_root, s3)
    source_probe = probe_media(source_path, ffmpeg=ffmpeg)
    start, cut, stop, _ = candidate_windows(candidate, source_probe)
    destination = output_root / candidate.sample_id
    if destination.exists():
        return "skipped", validate_sample(
            destination, candidate, source_probe=source_probe, source_path=source_path, commit=commit, ffmpeg=ffmpeg,
        )
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}-", dir=output_root))
    try:
        for filename, left, right in (("input_video.mp4", start, cut), ("target_video.mp4", cut, stop)):
            render_window(
                source_path, temporary / filename, start_frame=left, end_frame=right,
                rate_numerator=source_probe.rate_numerator, rate_denominator=source_probe.rate_denominator, ffmpeg=ffmpeg,
            )
        rate = Fraction(source_probe.rate_numerator, source_probe.rate_denominator)
        input_probe = probe_media(temporary / "input_video.mp4", ffmpeg=ffmpeg, expected_rate=rate)
        target_probe = probe_media(temporary / "target_video.mp4", ffmpeg=ffmpeg, expected_rate=rate)
        validate_output_probe(input_probe, source=source_probe, expected_frames=cut - start)
        validate_output_probe(target_probe, source=source_probe, expected_frames=stop - cut)
        _write_new(temporary / "prompt.txt", candidate.prompt.encode("utf-8"))
        metadata = metadata_for(
            candidate, source_probe=source_probe, input_probe=input_probe, target_probe=target_probe, commit=commit,
        )
        _write_new(temporary / "metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
        validate_sample(temporary, candidate, source_probe=source_probe, source_path=None, commit=commit, ffmpeg=ffmpeg)
        try:
            os.rename(temporary, destination)
        except FileExistsError:
            return "skipped", validate_sample(
                destination, candidate, source_probe=source_probe, source_path=source_path, commit=commit, ffmpeg=ffmpeg,
            )
        temporary = destination
        return "generated", validate_sample(
            destination, candidate, source_probe=source_probe, source_path=source_path, commit=commit, ffmpeg=ffmpeg,
        )
    finally:
        if temporary != destination:
            shutil.rmtree(temporary, ignore_errors=True)


class Task501Pipeline:
    def __init__(
        self, *, manifest: dict[str, Any], s3: Any, output_root: Path,
        cache_root: Path, commit: str, ffmpeg: str,
        num_samples: int | None = None, selectors: Iterable[int] | None = None,
    ) -> None:
        self.manifest = manifest
        self.s3 = s3
        self.output_root = output_root
        self.cache_root = cache_root
        self.commit = commit
        self.ffmpeg = ffmpeg
        self.candidates = candidates_from_manifest(manifest)
        self.selected = select_candidates(self.candidates, num_samples=num_samples, selectors=selectors)

    def run(self) -> dict[str, Any]:
        results = []
        fingerprints: set[str] = set()
        counts = {"generated": 0, "skipped": 0}
        for candidate in self.selected:
            disposition, result = generate_sample(
                candidate, output_root=self.output_root, cache_root=self.cache_root,
                s3=self.s3, commit=self.commit, ffmpeg=self.ffmpeg,
            )
            if result["fingerprint"] in fingerprints:
                raise ValueError("duplicate logical sample fingerprint")
            fingerprints.add(result["fingerprint"])
            counts[disposition] += 1
            results.append({"disposition": disposition, **result})
        return {
            "status": "PASS", "task": TASK_ID, "pipeline_version": PIPELINE_VERSION,
            "source_revision": SOURCE_REVISION, "candidate_count": len(self.candidates),
            "selected_count": len(self.selected), **counts, "results": results,
        }

    def audit(self) -> dict[str, Any]:
        results = []
        fingerprints: set[str] = set()
        for candidate in self.selected:
            source_path = stage_video(candidate, self.cache_root, self.s3)
            source_probe = probe_media(source_path, ffmpeg=self.ffmpeg)
            destination = self.output_root / candidate.sample_id
            if not destination.exists():
                raise ValueError(f"selected sample is missing: {candidate.sample_id}")
            result = validate_sample(
                destination, candidate, source_probe=source_probe,
                source_path=source_path, commit=self.commit, ffmpeg=self.ffmpeg,
            )
            if result["fingerprint"] in fingerprints:
                raise ValueError("duplicate logical sample fingerprint")
            fingerprints.add(result["fingerprint"])
            results.append(result)
        return {
            "schema_version": "task501-local-audit/1", "status": "PASS", "task": TASK_ID,
            "pipeline_version": PIPELINE_VERSION, "producing_commit": self.commit,
            "candidate_count": len(self.candidates), "audited_sample_count": len(results),
            "coverage": {
                "labels": sorted({item["source_label"] for item in results}),
                "source_videos": len({item["source_file_name"] for item in results}),
                "candidate_ordinals": [item["candidate_ordinal"] for item in results],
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

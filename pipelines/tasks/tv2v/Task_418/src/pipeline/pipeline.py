"""Create-only Task 418 generation from immutable native-value crop archives."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable

from core import compute_sample_fingerprint, validate_metadata

from .config import (
    C02_NATIVE_SCALE,
    DATASET,
    OUTPUT_FPS,
    OUTPUT_SIZE,
    PIPELINE_VERSION,
    PROMPT,
    SOURCE_BUCKET,
    TASK_ID,
    TASK_NAME,
    TILES,
)
from .inventory import Candidate
from .media import FOUR_FILES, probe_video, validate_sample_directory, validate_video
from .render import render_archive
from .source import raw_paths, validate_raw_archive


def _metadata(
    candidate: Candidate,
    *,
    commit: str,
    raw_sha256: str,
    input_facts: Any,
    target_facts: Any,
    quality: dict[str, Any],
) -> dict[str, Any]:
    tile = TILES[candidate.tile_id]
    source_keys = [
        {"scan_start": pair.scan_start, "C02": pair.input_object.key, "C13": pair.target_object.key}
        for pair in candidate.frame_pairs
    ]
    source_etags = [
        {"scan_start": pair.scan_start, "C02": pair.input_object.etag, "C13": pair.target_object.etag}
        for pair in candidate.frame_pairs
    ]
    first = candidate.frame_pairs[0].input_object
    optional = {
        "tile_id": candidate.tile_id,
        "season": candidate.season,
        "planned_start_utc": candidate.planned_start_utc,
        "scan_starts": [pair.scan_start for pair in candidate.frame_pairs],
        "source_keys": source_keys,
        "source_etags": source_etags,
        "source_object_bytes": sum(
            pair.input_object.size + pair.target_object.size for pair in candidate.frame_pairs
        ),
        "c13_crop": {
            "row_start": tile.c13_row_start, "column_start": tile.c13_column_start,
            "height": OUTPUT_SIZE, "width": OUTPUT_SIZE,
        },
        "c02_crop": {
            "row_start": tile.c02_row_start, "column_start": tile.c02_column_start,
            "height": OUTPUT_SIZE * C02_NATIVE_SCALE, "width": OUTPUT_SIZE * C02_NATIVE_SCALE,
        },
        "raw_subset_sha256": raw_sha256,
        "quality": quality,
    }
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET,
            "split": candidate.split,
            "sample_id": candidate.source_sample_id,
            "uri": f"s3://{SOURCE_BUCKET}/{first.key}?etag={first.etag}",
        },
        "media": {
            "input": input_facts.metadata("input"),
            "target": target_facts.metadata("target"),
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata, sample_id=candidate.sample_id, expected_commit=commit, require_1_2=True
    )
    return metadata


def validate_candidate_metadata(
    metadata: dict[str, Any], candidate: Candidate, raw_sha256: str
) -> None:
    expected_keys = [
        {
            "scan_start": pair.scan_start,
            "C02": pair.input_object.key,
            "C13": pair.target_object.key,
        }
        for pair in candidate.frame_pairs
    ]
    expected_etags = [
        {
            "scan_start": pair.scan_start,
            "C02": pair.input_object.etag,
            "C13": pair.target_object.etag,
        }
        for pair in candidate.frame_pairs
    ]
    expected_bytes = sum(
        pair.input_object.size + pair.target_object.size for pair in candidate.frame_pairs
    )
    optional = metadata.get("optional", {})
    checks = {
        "source sample": metadata.get("source", {}).get("sample_id") == candidate.source_sample_id,
        "raw subset SHA-256": optional.get("raw_subset_sha256") == raw_sha256,
        "scan starts": optional.get("scan_starts")
        == [pair.scan_start for pair in candidate.frame_pairs],
        "source keys": optional.get("source_keys") == expected_keys,
        "source ETags": optional.get("source_etags") == expected_etags,
        "source bytes": optional.get("source_object_bytes") == expected_bytes,
        "tile": optional.get("tile_id") == candidate.tile_id,
        "season": optional.get("season") == candidate.season,
        "planned start": optional.get("planned_start_utc") == candidate.planned_start_utc,
    }
    failures = [name for name, valid in checks.items() if not valid]
    if failures:
        raise ValueError(
            f"metadata differs from frozen candidate {candidate.sample_id}: {', '.join(failures)}"
        )


class GoesCrossSpectralPipeline:
    def __init__(self, *, raw_root: Path, output_root: Path, commit: str) -> None:
        self.raw_root = raw_root
        self.output_root = output_root
        self.commit = commit

    def _validate_existing(self, candidate: Candidate, raw_sha256: str) -> dict[str, Any]:
        metadata, input_facts, target_facts = validate_sample_directory(
            self.output_root / candidate.sample_id, expected_commit=self.commit
        )
        try:
            validate_candidate_metadata(metadata, candidate, raw_sha256)
        except ValueError as error:
            raise FileExistsError(f"existing sample differs: {candidate.sample_id}") from error
        return {
            "sample_id": candidate.sample_id,
            "status": "skipped-valid",
            "input_bytes": input_facts.bytes,
            "target_bytes": target_facts.bytes,
            "input_sha256": input_facts.sha256,
            "target_sha256": target_facts.sha256,
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            "quality": metadata["optional"]["quality"],
        }

    def generate(self, candidates: Iterable[Candidate]) -> dict[str, Any]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        results: list[dict[str, Any]] = []
        for candidate in candidates:
            raw_record = validate_raw_archive(self.raw_root, candidate)
            raw_archive, _ = raw_paths(self.raw_root, candidate)
            destination = self.output_root / candidate.sample_id
            if destination.exists():
                results.append(self._validate_existing(candidate, raw_record["sha256"]))
                continue
            temporary = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=self.output_root))
            try:
                quality = render_archive(
                    raw_archive,
                    input_path=temporary / "input_video.mp4",
                    target_path=temporary / "target_video.mp4",
                )
                input_facts = probe_video(temporary / "input_video.mp4")
                target_facts = probe_video(temporary / "target_video.mp4")
                validate_video(input_facts)
                validate_video(target_facts)
                (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
                metadata = _metadata(
                    candidate,
                    commit=self.commit,
                    raw_sha256=raw_record["sha256"],
                    input_facts=input_facts,
                    target_facts=target_facts,
                    quality=quality,
                )
                (temporary / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                if {item.name for item in temporary.iterdir()} != set(FOUR_FILES):
                    raise ValueError("new sample does not contain exactly four files")
                if any((temporary / name).stat().st_size <= 0 for name in FOUR_FILES):
                    raise ValueError("new sample contains an empty file")
                try:
                    os.rename(temporary, destination)
                except OSError as error:
                    if destination.exists():
                        raise FileExistsError(f"refusing to overwrite: {destination}") from error
                    raise
                validate_sample_directory(destination, expected_commit=self.commit)
                results.append({
                    "sample_id": candidate.sample_id,
                    "status": "generated",
                    "input_bytes": input_facts.bytes,
                    "target_bytes": target_facts.bytes,
                    "input_sha256": input_facts.sha256,
                    "target_sha256": target_facts.sha256,
                    "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                    "quality": quality,
                })
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        fingerprints = [row["sample_fingerprint"] for row in results]
        if len(fingerprints) != len(set(fingerprints)):
            raise ValueError("generation produced a duplicate sample fingerprint")
        return {
            "schema": "task418-generation-audit/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "pipeline_commit": self.commit,
            "sample_count": len(results),
            "output_bytes": sum(row["input_bytes"] + row["target_bytes"] for row in results),
            "samples": results,
        }

"""Construct Task 251 RV2V sidecars without rewriting source media."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from reference.metadata_contract.core.base import (
    compute_sample_fingerprint,
    validate_metadata,
)
from src.config import (
    FPS,
    FRAME_COUNT,
    HEIGHT,
    INPUT_VIEW,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    REFERENCE_PATH,
    REPO,
    REVISION,
    SOURCE_INVENTORY_SHA256,
    TARGET_VIEW,
    TASK_ID,
    TASK_NAME,
    TV2V_PRODUCING_COMMIT,
    TV2V_REPOSITORY,
    TV2V_TASK_TREE,
    WIDTH,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = stream["avg_frame_rate"].split("/", 1)
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(numerator) / float(denominator),
        "num_frames": int(stream["nb_read_frames"]),
    }


def make_reference(target_source: Path, destination: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(target_source),
            "-vf",
            "select=eq(n\\,0)",
            "-frames:v",
            "1",
            "-c:v",
            "png",
            "-compression_level",
            "3",
            str(destination),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _canonical_media(value: dict[str, Any], role: str) -> dict[str, Any]:
    observed = {
        "file": value["file"],
        "width": int(value["width"]),
        "height": int(value["height"]),
        "fps": float(value["fps"]),
        "num_frames": int(value["num_frames"]),
    }
    expected = {
        "file": f"{role}_video.mp4",
        "width": WIDTH,
        "height": HEIGHT,
        "fps": float(FPS),
        "num_frames": FRAME_COUNT,
    }
    if observed != expected:
        raise ValueError(f"TV2V Final {role} media contract drift: {observed}")
    return observed


def validate_source_metadata(metadata: dict[str, Any]) -> None:
    if metadata.get("schema_version") != "1.2":
        raise ValueError("TV2V Final metadata schema must equal 1.2")
    if metadata.get("task") != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": "v2v",
    }:
        raise ValueError("TV2V Final task identity drift")
    pipeline = metadata.get("pipeline", {})
    if pipeline.get("commit") != TV2V_PRODUCING_COMMIT:
        raise ValueError("TV2V Final producing commit drift")
    if pipeline.get("name") != TASK_NAME or pipeline.get("version") != "0.1.0":
        raise ValueError("TV2V Final pipeline identity drift")
    source = metadata.get("source", {})
    if source.get("dataset") != f"{REPO}@{REVISION}":
        raise ValueError("DROID source identity drift")
    optional = metadata.get("optional", {})
    if (
        optional.get("input_view") != INPUT_VIEW
        or optional.get("target_view") != TARGET_VIEW
    ):
        raise ValueError("TV2V Final view identity drift")
    if optional.get("source_inventory_sha256") != SOURCE_INVENTORY_SHA256:
        raise ValueError("TV2V source inventory identity drift")
    _canonical_media(metadata["media"]["input"], "input")
    _canonical_media(metadata["media"]["target"], "target")


def build_sidecars(
    *,
    sample_root: Path,
    target_source: Path,
    source_metadata: dict[str, Any],
    source_final_identity: dict[str, Any],
    pipeline_commit: str,
) -> dict[str, Any]:
    validate_source_metadata(source_metadata)
    sample_id = source_metadata["sample_id"]
    if sample_root.name != sample_id:
        raise ValueError("output sample directory must equal source sample_id")

    reference_root = sample_root / "reference"
    reference_root.mkdir(parents=False, exist_ok=False)
    reference_output = sample_root / REFERENCE_PATH
    make_reference(target_source, reference_output)
    (sample_root / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")

    input_media = _canonical_media(source_metadata["media"]["input"], "input")
    target_media = _canonical_media(source_metadata["media"]["target"], "target")
    probed_target = probe_video(target_source)
    declared_target = {
        key: target_media[key]
        for key in ("width", "height", "fps", "num_frames")
    }
    if probed_target != declared_target:
        raise ValueError("downloaded target media differs from TV2V metadata")

    reference_asset = {
        "path": REFERENCE_PATH,
        "mime_type": "image/png",
        "bytes": reference_output.stat().st_size,
        "sha256": sha256_file(reference_output),
        "properties": {"width": WIDTH, "height": HEIGHT},
    }
    source_optional = source_metadata["optional"]
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": source_metadata["source"]["dataset"],
            "split": source_metadata["source"]["split"],
            "sample_id": source_metadata["source"]["sample_id"],
            "uri": source_final_identity["sample_uri"],
        },
        "media": {"input": input_media, "target": target_media},
        "reference": {"directory": "reference", "assets": [reference_asset]},
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": {
            "task_semantics": "reference_conditioned_synchronized_cross_view_translation",
            "reference_semantics": {
                REFERENCE_PATH: {
                    "role": "known_target_prefix_frame",
                    "source": "target_video.mp4",
                    "target_frame_index": 0,
                }
            },
            "conditioning": {
                "known_target_prefix_frames": 1,
                "reference_assets": [REFERENCE_PATH],
            },
            "evaluation": {
                "target_video_scored_frame_start": 1,
                "target_video_scored_frame_end_exclusive": FRAME_COUNT,
                "scored_target_frame_count": FRAME_COUNT - 1,
            },
            "temporal_mapping": {
                "input_source_frame_start": 0,
                "target_source_frame_start": 0,
                "media_frame_count": FRAME_COUNT,
                "alignment": "input_and_target_share_source_frame_indices",
            },
            "views": {"input": INPUT_VIEW, "target": TARGET_VIEW},
            "source_tv2v": {
                "repository": TV2V_REPOSITORY,
                "producing_commit": TV2V_PRODUCING_COMMIT,
                "task_tree": TV2V_TASK_TREE,
                "metadata_schema": source_metadata["schema_version"],
                "pipeline": source_metadata["pipeline"],
            },
            "source_tv2v_sample_fingerprint": source_metadata["identity"][
                "sample_fingerprint"
            ],
            "source_final_objects": source_final_identity["objects"],
            "source_raw_objects": source_optional["raw_objects"],
            "source_window": {
                key: source_optional[key]
                for key in (
                    "episode_index",
                    "source_frame_start",
                    "source_frame_end",
                    "source_common_frames",
                    "source_time_start_seconds",
                    "source_time_end_seconds",
                    "alignment",
                )
            },
            "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=pipeline_commit)
    (sample_root / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata

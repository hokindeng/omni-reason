"""Canonical four-file packaging for Task_618 analytical product scenes."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter, OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from . import config
from .models import Scene, construct_scene, validate_scene
from .render import RenderBundle, encode_frames, render_frames, verify_decoded_media


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _state_intervals(states: Sequence[str]) -> list[dict[str, object]]:
    if not states:
        return []
    rows: list[dict[str, object]] = []
    start = 0
    current = states[0]
    for index in range(1, len(states) + 1):
        if index == len(states) or states[index] != current:
            rows.append({"state": current, "start_frame": start, "end_frame": index - 1})
            if index < len(states):
                start = index
                current = states[index]
    return rows


def _render_optional(scene: Scene, rendered: RenderBundle) -> dict[str, object]:
    optional = scene.optional_json()
    optional["measurement_contract"] = {
        "state_intervals": _state_intervals(rendered.measurement_states),
        "measured_frame_count": rendered.measurement_states.count("measured"),
        "marker_invalid_frame_count": rendered.measurement_states.count("marker-invalid"),
        "severe_occlusion_frame_count": rendered.measurement_states.count(
            "product-severely-occluded"
        ),
        "minimum_marker_area_px": min(rendered.marker_area_px),
        "maximum_product_occlusion_ratio": max(rendered.product_occlusion_ratio),
        "marker_area_threshold_px": config.MIN_VALID_MARKER_AREA_PX,
        "severe_occlusion_threshold": config.SEVERE_OCCLUSION_RATIO,
    }
    optional["render_trace"] = {
        "input_raw_frames_sha256": rendered.input_frame_sha256,
        "target_raw_frames_sha256": rendered.target_frame_sha256,
        "changed_pixels_per_frame": list(rendered.changed_pixel_counts),
    }
    return optional


def build_metadata(
    scene: Scene,
    rendered: RenderBundle,
    *,
    commit: str,
) -> OrderedDict[str, object]:
    sample_id = config.sample_id(scene.candidate_index)
    metadata: OrderedDict[str, object] = OrderedDict(
        [
            ("schema_version", "1.2"),
            ("sample_id", sample_id),
            (
                "task",
                OrderedDict(
                    [
                        ("id", config.TASK_ID),
                        ("name", config.TASK_NAME),
                        ("modality", "v2v"),
                    ]
                ),
            ),
            (
                "source",
                OrderedDict(
                    [
                        ("dataset", f"{config.TASK_NAME}_procedural"),
                        ("split", "generated"),
                        ("sample_id", scene.candidate_id),
                        ("uri", f"generator://{config.TASK_ID}/{scene.candidate_id}"),
                    ]
                ),
            ),
            (
                "media",
                OrderedDict(
                    [
                        (
                            "input",
                            OrderedDict(
                                [
                                    ("file", "input_video.mp4"),
                                    ("width", config.WIDTH),
                                    ("height", config.HEIGHT),
                                    ("fps", float(config.FPS)),
                                    ("num_frames", config.NUM_FRAMES),
                                ]
                            ),
                        ),
                        (
                            "target",
                            OrderedDict(
                                [
                                    ("file", "target_video.mp4"),
                                    ("width", config.WIDTH),
                                    ("height", config.HEIGHT),
                                    ("fps", float(config.FPS)),
                                    ("num_frames", config.NUM_FRAMES),
                                ]
                            ),
                        ),
                    ]
                ),
            ),
            (
                "pipeline",
                OrderedDict(
                    [
                        ("name", config.PIPELINE_NAME),
                        ("version", config.PIPELINE_VERSION),
                        ("commit", commit),
                    ]
                ),
            ),
            ("optional", _render_optional(scene, rendered)),
            ("identity", OrderedDict([("sample_fingerprint", "")])),
        ]
    )
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)  # type: ignore[index]
    return metadata


def _expected_metadata(
    candidate_index: int,
    commit: str,
) -> tuple[Scene, RenderBundle, dict[str, object]]:
    scene = construct_scene(candidate_index)
    validate_scene(scene)
    rendered = render_frames(scene)
    metadata = build_metadata(scene, rendered, commit=commit)
    return scene, rendered, metadata


def validate_sample(
    sample_root: Path,
    *,
    candidate_index: int,
    commit: str,
    deep_media: bool = False,
) -> dict[str, object]:
    if not sample_root.is_dir():
        raise ValueError(f"{sample_root}: sample directory is missing")
    observed_names = {item.name for item in sample_root.iterdir()}
    if observed_names != config.CANONICAL_FILES:
        raise ValueError(
            f"{sample_root}: expected exactly {sorted(config.CANONICAL_FILES)}, "
            f"observed {sorted(observed_names)}"
        )
    for filename in config.CANONICAL_FILES:
        path = sample_root / filename
        if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
            raise ValueError(f"{path}: canonical file must be a non-empty regular file")
    if (sample_root / "prompt.txt").read_bytes() != (config.PROMPT + "\n").encode("utf-8"):
        raise ValueError("prompt bytes drifted from the frozen Task_618 prompt")

    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    expected_sample_id = config.sample_id(candidate_index)
    if sample_root.name != expected_sample_id:
        raise ValueError("sample directory does not match canonical candidate mapping")
    validate_metadata(
        metadata,
        sample_id=expected_sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    scene, rendered, expected_metadata = _expected_metadata(candidate_index, commit)
    if metadata != expected_metadata:
        raise ValueError("metadata does not exactly match reconstructed analytical truth")
    media_result: dict[str, object] = {"complete_decode": False}
    if deep_media:
        media_result = verify_decoded_media(sample_root, rendered)
    return {
        "sample_id": expected_sample_id,
        "candidate_index": candidate_index,
        "candidate_id": scene.candidate_id,
        "seed": scene.seed,
        "product_profile": scene.product.key,
        "camera_profile": scene.camera_profile.key,
        "scenario": scene.scenario,
        "scene_variant": scene.variant.key,
        "measured_frame_count": rendered.measurement_states.count("measured"),
        "marker_invalid_frame_count": rendered.measurement_states.count("marker-invalid"),
        "severe_occlusion_frame_count": rendered.measurement_states.count(
            "product-severely-occluded"
        ),
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "payload_bytes": sum(
            (sample_root / filename).stat().st_size for filename in config.CANONICAL_FILES
        ),
        "file_sha256": {
            filename: sha256_file(sample_root / filename)
            for filename in sorted(config.CANONICAL_FILES)
        },
        "media": media_result,
    }


def build_sample(
    output_root: Path,
    *,
    candidate_index: int,
    commit: str,
    deep_media: bool = False,
) -> dict[str, object]:
    output_root.mkdir(parents=True, exist_ok=True)
    final_root = output_root / config.sample_id(candidate_index)
    if final_root.exists():
        result = validate_sample(
            final_root,
            candidate_index=candidate_index,
            commit=commit,
            deep_media=deep_media,
        )
        result["status"] = "skipped-valid-existing"
        return result
    _scene, rendered, metadata = _expected_metadata(candidate_index, commit)
    with tempfile.TemporaryDirectory(prefix=f".{final_root.name}.", dir=output_root) as temporary_text:
        temporary = Path(temporary_text) / final_root.name
        temporary.mkdir()
        encode_frames(rendered.input_frames, temporary / "input_video.mp4")
        encode_frames(rendered.target_frames, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_bytes((config.PROMPT + "\n").encode("utf-8"))
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(
            temporary,
            candidate_index=candidate_index,
            commit=commit,
            deep_media=deep_media,
        )
        os.rename(temporary, final_root)
    result = validate_sample(
        final_root,
        candidate_index=candidate_index,
        commit=commit,
        deep_media=deep_media,
    )
    result["status"] = "generated"
    return result


def generate_dataset(
    output_root: str | Path,
    *,
    repository_root: str | Path,
    candidate_indices: Sequence[int],
    commit: str | None = None,
    deep_media: bool = False,
) -> dict[str, object]:
    if not candidate_indices:
        raise ValueError("candidate selection must be non-empty")
    if list(candidate_indices) != sorted(set(candidate_indices)):
        raise ValueError("candidate indices must be unique and in ascending order")
    for candidate_index in candidate_indices:
        config.candidate_seed(candidate_index)
    producing_commit = commit or resolve_clean_commit(repository_root)
    if len(producing_commit) != 40 or any(
        character not in "0123456789abcdef" for character in producing_commit
    ):
        raise ValueError("commit must be a full lowercase Git SHA")
    results = [
        build_sample(
            Path(output_root),
            candidate_index=candidate_index,
            commit=producing_commit,
            deep_media=deep_media,
        )
        for candidate_index in candidate_indices
    ]
    scenarios = Counter(str(result["scenario"]) for result in results)
    statuses = Counter(str(result["status"]) for result in results)
    return {
        "schema": "task618-generation-result/1",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "pipeline_version": config.PIPELINE_VERSION,
        "producing_commit": producing_commit,
        "candidate_indices": list(candidate_indices),
        "sample_count": len(results),
        "payload_object_count": len(results) * len(config.CANONICAL_FILES),
        "payload_bytes": sum(int(result["payload_bytes"]) for result in results),
        "scenarios": dict(sorted(scenarios.items())),
        "statuses": dict(sorted(statuses.items())),
        "samples": results,
    }


def write_report(path: Path, report: dict[str, object]) -> None:
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == payload:
            return
        raise ValueError(f"refusing to overwrite different report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{path.name}.",
        dir=path.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
    try:
        os.rename(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from core.sample import (
    TaskSample,
    probe_video,
    validate_existing_sample,
    verify_full_decode_and_pts,
    write_sample,
)
from core.sample import (
    sha256_file as sha256_media,
)

from .adapters import DSECAdapter, RenderedWindow
from .config import (
    DSEC_ADAPTER_VERSION,
    DSEC_SOURCE_ID,
    FPS,
    GATE_A_ROOT,
    HEIGHT,
    M3ED_ADAPTER_VERSION,
    M3ED_SOURCE_ID,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    REFERENCE_FRAME_COUNT,
    SOURCE_MANIFEST_SHA256,
    TARGET_FRAME_COUNT,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)
from .dsec import encode_frames
from .inventory import (
    Candidate,
    MultiSourceBundle,
    load_multisource_bundle,
    select_ordinals,
)
from .m3ed import M3EDAdapter

OPTIONAL_KEYS = {
    "source_dataset",
    "source_namespace",
    "sequence",
    "source_family",
    "source_local_ordinal",
    "combined_ordinal",
    "adapter_version",
    "adapter_semantic_contract_sha256",
    "camera_pair",
    "calibration_identity",
    "baseline_provenance",
    "native_fps",
    "native_resolution",
    "resampling_policy",
    "reference_range",
    "target_range",
    "event_temporal_identity",
    "reference_target_overlap_frames",
    "spatial_policy",
    "source_manifest_sha256",
    "source_inventory_sha256",
    "raw_objects",
    "media_sha256",
    "producing_commit",
}


def _validate_digest(value: Any, field: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def _validate_task_metadata_semantics(
    metadata: dict[str, Any], candidate: Candidate, commit: str
) -> None:
    sample_id = candidate.sample_id
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"}:
        raise ValueError(f"task identity mismatch: {sample_id}")
    if metadata["sample_id"] != sample_id:
        raise ValueError(f"sample ID mismatch: {sample_id}")
    if metadata["pipeline"] != {
        "name": PIPELINE_NAME,
        "version": PIPELINE_VERSION,
        "commit": commit,
    }:
        raise ValueError(f"pipeline identity mismatch: {sample_id}")
    if metadata["source"] != {
        "dataset": candidate.source_dataset,
        "split": candidate.split,
        "sample_id": candidate.source_sample_id,
        "uri": metadata["source"]["uri"],
    }:
        raise ValueError(f"source identity mismatch: {sample_id}")
    optional = metadata["optional"]
    if set(optional) != OPTIONAL_KEYS:
        raise ValueError(f"task optional schema mismatch: {sample_id}")
    if (
        optional["source_dataset"] != candidate.source_dataset
        or optional["source_namespace"] != candidate.source_id
        or optional["sequence"] != candidate.sequence
        or optional["source_family"] != candidate.source_family
        or optional["source_local_ordinal"] != candidate.source_local_ordinal
        or optional["combined_ordinal"] != candidate.ordinal
        or optional["producing_commit"] != commit
        or optional["source_manifest_sha256"] != SOURCE_MANIFEST_SHA256
        or optional["reference_target_overlap_frames"] != 0
    ):
        raise ValueError(f"multi-source identity mismatch: {sample_id}")
    expected_adapter = (
        DSEC_ADAPTER_VERSION
        if candidate.source_id == DSEC_SOURCE_ID
        else M3ED_ADAPTER_VERSION
    )
    if optional["adapter_version"] != expected_adapter:
        raise ValueError(f"adapter identity mismatch: {sample_id}")
    _validate_digest(
        optional["adapter_semantic_contract_sha256"],
        f"{sample_id}.adapter_semantic_contract_sha256",
    )
    _validate_digest(
        optional["calibration_identity"], f"{sample_id}.calibration_identity"
    )
    _validate_digest(
        optional["source_inventory_sha256"],
        f"{sample_id}.source_inventory_sha256",
    )
    spatial = optional["spatial_policy"]
    if (
        spatial.get("cross_camera_warp") is not False
        or spatial.get("parallax_expected") is not True
        or spatial.get("pixel_aligned") is not False
    ):
        raise ValueError(f"cross-camera geometry policy mismatch: {sample_id}")
    event = optional["event_temporal_identity"]
    if (
        event.get("window_us") != 50_000
        or event.get("window_count") != TARGET_FRAME_COUNT
        or event.get("coverage") != "PASS"
        or event.get("required_end_us") != event.get("last_window_start_us") + 50_000
        or event.get("first_window_start_us") >= event.get("required_end_us")
        or event.get("required_end_us") > event.get("event_last_global_us")
    ):
        raise ValueError(f"Event temporal identity mismatch: {sample_id}")
    reference = optional["reference_range"]
    target = optional["target_range"]
    if (
        reference.get("last_timestamp_us") >= target.get("first_timestamp_us")
        or optional["reference_target_overlap_frames"] != 0
    ):
        raise ValueError(f"Reference/Target temporal contract mismatch: {sample_id}")
    raw_objects = optional["raw_objects"]
    if candidate.source_id == DSEC_SOURCE_ID:
        if set(raw_objects) != {
            "calibration.zip",
            "events_left.zip",
            "images_rectified_left.zip",
            "image_timestamps.txt",
        }:
            raise ValueError(f"DSEC Raw identity is incomplete: {sample_id}")
        if (
            reference["source_frame_end_inclusive"]
            - reference["source_frame_start"]
            + 1
            != REFERENCE_FRAME_COUNT
            or target["source_frame_end_inclusive"] - target["source_frame_start"] + 1
            != TARGET_FRAME_COUNT
            or reference["source_frame_end_inclusive"] + 1
            != target["source_frame_start"]
        ):
            raise ValueError(f"DSEC frame range mismatch: {sample_id}")
        for identity in raw_objects.values():
            _validate_digest(identity.get("sha256"), f"{sample_id}.DSEC Raw SHA-256")
            if not identity.get("version_id") or identity.get("bytes", 0) <= 0:
                raise ValueError(f"DSEC VersionId/bytes missing: {sample_id}")
    else:
        if set(raw_objects) != {"data.h5"}:
            raise ValueError(f"M3ED Raw identity is incomplete: {sample_id}")
        source_indices = reference.get("source_indices", []) + target.get(
            "source_indices", []
        )
        if (
            len(reference.get("source_indices", [])) != REFERENCE_FRAME_COUNT
            or len(target.get("source_indices", [])) != TARGET_FRAME_COUNT
            or len(source_indices) != len(set(source_indices))
            or optional["resampling_policy"].get("duplicate_source_frames") != 0
            or optional["resampling_policy"].get("max_alignment_error_us", 50_001)
            > 20_000
        ):
            raise ValueError(f"M3ED resampling identity mismatch: {sample_id}")
        identity = raw_objects["data.h5"]
        _validate_digest(identity.get("sha256"), f"{sample_id}.M3ED Raw SHA-256")
        if identity.get("bytes", 0) <= 0 or not identity.get("checksum_crc64nvme"):
            raise ValueError(f"M3ED object identity is incomplete: {sample_id}")
    for role in ("input", "target"):
        _validate_digest(
            optional["media_sha256"].get(role), f"{sample_id}.{role} media SHA-256"
        )


def validate_task_sample(
    directory: Path, commit: str, candidate: Candidate
) -> dict[str, Any]:
    metadata = validate_existing_sample(
        directory, expected_commit=commit, expected_sample_id=candidate.sample_id
    )
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError(f"Prompt mismatch: {candidate.sample_id}")
    _validate_task_metadata_semantics(metadata, candidate, commit)
    expected = {
        "input": TARGET_FRAME_COUNT,
        "target": TARGET_FRAME_COUNT,
        "reference/preceding_rgb": REFERENCE_FRAME_COUNT,
    }
    paths = {
        "input": directory / "input_video.mp4",
        "target": directory / "target_video.mp4",
        "reference/preceding_rgb": directory / "reference" / "preceding_rgb.mp4",
    }
    for role, path in paths.items():
        observed = probe_video(path)
        if (
            observed["codec"] != "h264"
            or observed["pixel_format"] != "yuv420p"
            or (
                observed["width"],
                observed["height"],
                observed["fps"],
                observed["num_frames"],
            )
            != (WIDTH, HEIGHT, FPS, expected[role])
        ):
            raise ValueError(f"canonical media mismatch: {candidate.sample_id}/{role}")
        verify_full_decode_and_pts(path, expected[role])
    optional = metadata["optional"]
    for role in ("input", "target"):
        if sha256_media(paths[role]) != optional["media_sha256"][role]:
            raise ValueError(f"{role} media SHA-256 drift: {candidate.sample_id}")
    return metadata


def _sample_from_render(
    candidate: Candidate,
    rendered: RenderedWindow,
    reference_video: Path,
    input_video: Path,
    target_video: Path,
    commit: str,
) -> TaskSample:
    optional = {
        **rendered.optional,
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "media_sha256": {
            "input": sha256_media(input_video),
            "target": sha256_media(target_video),
        },
        "producing_commit": commit,
    }
    return TaskSample(
        sample_id=candidate.sample_id,
        input_video=input_video,
        target_video=target_video,
        reference_video=reference_video,
        prompt=PROMPT,
        task={"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        source=rendered.source,
        pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        optional=optional,
    )


def generate(
    raw_root: Path,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    work_root: Path | None = None,
    gate_a_root: Path = GATE_A_ROOT,
    allow_remote_m3ed: bool = False,
) -> dict[str, Any]:
    bundle: MultiSourceBundle = load_multisource_bundle(gate_a_root)
    selected = select_ordinals(len(bundle.candidates), ordinals, num_samples)
    work_root = work_root or Path(tempfile.gettempdir())
    work_root.mkdir(parents=True, exist_ok=True)
    adapters = {
        DSEC_SOURCE_ID: DSECAdapter(),
        M3ED_SOURCE_ID: M3EDAdapter(allow_remote=allow_remote_m3ed),
    }
    written = skipped = 0
    grouped: dict[tuple[str, str], list[int]] = {}
    results: dict[int, dict[str, Any]] = {}
    for ordinal in selected:
        candidate = bundle.candidates[ordinal]
        destination = output_root / candidate.sample_id
        if destination.exists():
            validate_task_sample(destination, commit, candidate)
            skipped += 1
            results[ordinal] = {
                "ordinal": ordinal,
                "sample_id": candidate.sample_id,
                "source_dataset": candidate.source_dataset,
                "sequence": candidate.sequence,
                "status": "skipped",
            }
        else:
            grouped.setdefault((candidate.source_id, candidate.sequence), []).append(
                ordinal
            )
    for (source_id, _sequence), sequence_ordinals in grouped.items():
        adapter = adapters[source_id]
        first_candidate = bundle.candidates[sequence_ordinals[0]]
        raw_records = bundle.raw_records(first_candidate)
        with (
            adapter.open_sequence(raw_records, raw_root, work_root) as opened,
            tempfile.TemporaryDirectory(
                # A short component keeps engineering runs below the legacy
                # Windows MAX_PATH boundary even in deep repository clones.
                prefix=f"t277-{source_id}-",
                dir=work_root,
            ) as media_name,
        ):
            media_root = Path(media_name)
            for ordinal in sequence_ordinals:
                candidate = bundle.candidates[ordinal]
                rendered = adapter.render(candidate, opened)
                reference_video = media_root / f"reference-{ordinal:09d}.mp4"
                input_video = media_root / f"input-{ordinal:09d}.mp4"
                target_video = media_root / f"target-{ordinal:09d}.mp4"
                encode_frames(
                    rendered.reference_frames,
                    reference_video,
                    REFERENCE_FRAME_COUNT,
                )
                encode_frames(rendered.input_frames, input_video, TARGET_FRAME_COUNT)
                encode_frames(rendered.target_frames, target_video, TARGET_FRAME_COUNT)
                sample = _sample_from_render(
                    candidate,
                    rendered,
                    reference_video,
                    input_video,
                    target_video,
                    commit,
                )
                status, destination = write_sample(sample, output_root)
                validate_task_sample(destination, commit, candidate)
                written += status == "written"
                skipped += status == "skipped"
                results[ordinal] = {
                    "ordinal": ordinal,
                    "sample_id": candidate.sample_id,
                    "source_dataset": candidate.source_dataset,
                    "sequence": candidate.sequence,
                    "status": status,
                }
    return {
        "schema": "task277-rv2v-multi-source-generation-result/1",
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "candidate_count": len(bundle.candidates),
        "source_candidate_counts": {
            "dsec": sum(
                candidate.source_id == DSEC_SOURCE_ID for candidate in bundle.candidates
            ),
            "m3ed": sum(
                candidate.source_id == M3ED_SOURCE_ID for candidate in bundle.candidates
            ),
        },
        "selected_count": len(selected),
        "written": written,
        "skipped": skipped,
        "failed": 0,
        "output_contract": {
            "reference_frames": REFERENCE_FRAME_COUNT,
            "input_frames": TARGET_FRAME_COUNT,
            "target_frames": TARGET_FRAME_COUNT,
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
        },
        "results": [results[ordinal] for ordinal in selected],
    }

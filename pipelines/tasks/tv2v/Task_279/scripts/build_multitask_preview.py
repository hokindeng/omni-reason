#!/usr/bin/env python3
"""Build the local eight-family Task 279 design preview.

This is lightweight design evidence, not commit-bound Gate B evidence.  It
reads eight exact upstream HDF5 episodes and the pinned official annotation
repository, writes no source data, and refuses output collisions.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.multitask_design import (  # noqa: E402
    ANNOTATION_REPOSITORY,
    ANNOTATION_REVISION,
    ANNOTATION_SAMPLED_FPS,
    GATE_B_TASKS,
    INPUT_SECONDS,
    SOURCE_REPOSITORY,
    SOURCE_REVISION,
    annotation_record_for_spec,
    build_prompt,
    complete_segment_raw_window,
)
from src.pipeline.video import encode_mosaic  # noqa: E402


ORDERED_VIEWS = ("camera_front", "camera_left", "camera_right")


def _git_head(repository: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite preview output: {path}")
    with path.open("xb") as stream:
        stream.write(payload)


def _annotation_mapping(record: dict[str, Any]) -> tuple[int, ...]:
    value = record.get("sampled_frame_mapping")
    if not isinstance(value, dict) or not value:
        raise ValueError("official annotation mapping is missing")
    expected = [str(index) for index in range(len(value))]
    if list(value) != expected or not all(isinstance(value[key], int) for key in expected):
        raise ValueError("official annotation mapping is not canonical")
    mapping = tuple(value[key] for key in expected)
    if tuple(sorted(mapping)) != mapping or len(set(mapping)) != len(mapping):
        raise ValueError("official annotation mapping is not strictly increasing")
    return mapping


def _source_path(data_repository: Path, record: dict[str, Any]) -> Path:
    relative = record["meta"]["relative_path"]
    if not isinstance(relative, str) or not relative.startswith("agilex_mobile/"):
        raise ValueError("selected episode is not an AgileX mobile source")
    path = data_repository / "data" / relative
    if not path.is_file() or path.is_symlink() or path.stat().st_size < 1024:
        raise ValueError(f"selected HDF5 payload is unavailable: {path}")
    return path


def _metadata_instruction(handle: h5py.File) -> str:
    raw = handle["metadata"].attrs.get("language_instruction")
    if isinstance(raw, bytes):
        value = raw.decode("utf-8")
    elif isinstance(raw, str):
        value = raw
    else:
        raise ValueError("embedded language instruction is not scalar UTF-8")
    if not value.strip() or value != value.strip():
        raise ValueError("embedded language instruction is empty or untrimmed")
    return value


def _state(handle: h5py.File, raw_index: int) -> list[float]:
    left = handle["puppet/arm_left_position_align/data"][raw_index]
    right = handle["puppet/arm_right_position_align/data"][raw_index]
    values = [float(value) for value in left] + [float(value) for value in right]
    if len(values) != 12:
        raise ValueError("boundary state is not the required 12D vector")
    return values


def _render_html(rows: list[dict[str, Any]]) -> bytes:
    cards: list[str] = []
    for row in rows:
        sample_id = html.escape(row["sample_id"])
        prompt = html.escape(row["prompt"])
        family = html.escape(row["task_family"])
        category = html.escape(row["category"])
        action = html.escape(row["source_step_description"])
        cards.append(
            f"""<section><h2>{sample_id}</h2>
<p><b>{category}</b> · <code>{family}</code></p>
<div class="pair"><div><h3>Input · {row['input_seconds']:.3f}s</h3>
<video controls preload="metadata" src="{sample_id}/input_video.mp4"></video></div>
<div><h3>Target · {row['target_seconds']:.3f}s</h3>
<video controls preload="metadata" src="{sample_id}/target_video.mp4"></video></div></div>
<p><b>Official next-step annotation:</b> {action}</p>
<p class="prompt"><b>Exact Prompt:</b> {prompt}</p>
<details><summary>Source and state metadata</summary>
<pre>{html.escape(json.dumps(row['metadata'], ensure_ascii=False, indent=2))}</pre>
</details>
</section>"""
        )
    document = """<!doctype html><html><head><meta charset="utf-8">
<title>Task 279 multi-task design preview</title><style>
body{font:15px system-ui;margin:24px;background:#09131f;color:#eaf3ff}
section{padding:18px;margin:18px 0;background:#122338;border:1px solid #315170;border-radius:12px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}video{width:100%;background:#000}
.prompt{line-height:1.5;color:#cae5ff}code,pre{white-space:pre-wrap;overflow-wrap:anywhere}
details{margin-top:12px}@media(max-width:900px){.pair{grid-template-columns:1fr}}
</style></head><body><h1>Task 279 · eight-family design preview</h1>
<p>Local design evidence only. Eight samples use eight distinct task families
and episodes. The 3 Hz annotations locate semantic boundaries; videos use
consecutive raw frames at each episode's source FPS.</p>
""" + "".join(cards) + "</body></html>"
    return document.encode("utf-8")


def build_preview(
    *,
    data_repository: Path,
    annotation_repository: Path,
    output_root: Path,
) -> dict[str, Any]:
    if _git_head(data_repository) != SOURCE_REVISION:
        raise ValueError("data repository is not at the frozen revision")
    if _git_head(annotation_repository) != ANNOTATION_REVISION:
        raise ValueError("annotation repository is not at the frozen revision")
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(f"refusing existing preview root: {output_root}")
    output_root.mkdir(parents=True)

    rows: list[dict[str, Any]] = []
    for spec in GATE_B_TASKS:
        annotation_path = (
            annotation_repository
            / "annotation"
            / "mobile_manipulation"
            / f"{spec.task_family}.json"
        )
        records = json.loads(annotation_path.read_text(encoding="utf-8"))
        record = annotation_record_for_spec(records, spec)
        meta = record["meta"]
        mapping = _annotation_mapping(record)
        segment = record["segments"][spec.segment_ordinal]
        source_fps = float(meta["fps"])
        trajectory_length = int(meta["trajectory_length"])
        segment_stop_sampled = int(segment["end_frame"]) + 1
        input_raw, target_raw, state_raw = complete_segment_raw_window(
            sampled_mapping=mapping,
            split_sampled=int(segment["start_frame"]),
            segment_stop_sampled=segment_stop_sampled,
            source_fps=source_fps,
            trajectory_length=trajectory_length,
        )
        segment_stop_raw = (
            mapping[segment_stop_sampled]
            if segment_stop_sampled < len(mapping)
            else trajectory_length
        )
        if target_raw[-1] + 1 != segment_stop_raw:
            raise ValueError("Target does not cover its complete semantic segment")

        source_path = _source_path(data_repository, record)
        sample_root = output_root / spec.sample_id
        sample_root.mkdir()
        with h5py.File(source_path, "r") as handle:
            instruction = _metadata_instruction(handle)
            if instruction != meta["instruction"].strip():
                raise ValueError("embedded and official instructions disagree")
            state = _state(handle, state_raw)
            input_probe = encode_mosaic(
                handle,
                list(input_raw),
                sample_root / "input_video.mp4",
                ordered_views=ORDERED_VIEWS,
                fps=source_fps,
            )
            target_probe = encode_mosaic(
                handle,
                list(target_raw),
                sample_root / "target_video.mp4",
                ordered_views=ORDERED_VIEWS,
                fps=source_fps,
            )
        prompt = build_prompt(spec.prompt_action)
        _write_new(sample_root / "prompt.txt", prompt.encode("utf-8"))
        metadata = {
            "design_evidence_only": True,
            "source_repository": SOURCE_REPOSITORY,
            "source_revision": SOURCE_REVISION,
            "annotation_repository": ANNOTATION_REPOSITORY,
            "annotation_revision": ANNOTATION_REVISION,
            "annotation_sampled_fps": ANNOTATION_SAMPLED_FPS,
            "relative_hdf5_path": f"data/{meta['relative_path']}",
            "hdf5_bytes": source_path.stat().st_size,
            "hdf5_sha256": _sha256(source_path),
            "episode_id": spec.episode_id,
            "task_family": spec.task_family,
            "category": spec.category,
            "source_instruction": instruction,
            "source_task_summary": record["task_summary"],
            "source_step_description": segment["step_description"],
            "segment_ordinal": spec.segment_ordinal,
            "segment_sampled_range": [segment["start_frame"], segment_stop_sampled],
            "source_fps": source_fps,
            "input_raw_range": [input_raw[0], input_raw[-1] + 1],
            "target_raw_range": [target_raw[0], target_raw[-1] + 1],
            "target_covers_complete_semantic_segment": True,
            "state_raw_index": state_raw,
            "robot_state": {
                "logical_alias": "puppet/joint_position",
                "joint_order": "left_arm_6_then_right_arm_6",
                "units": "source_native_unspecified",
                "values": state,
            },
            "ordered_views": list(ORDERED_VIEWS),
            "input_media": input_probe.media_dict("input_video.mp4"),
            "target_media": target_probe.media_dict("target_video.mp4"),
        }
        _write_new(
            sample_root / "metadata.json",
            (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        rows.append(
            {
                "sample_id": spec.sample_id,
                "task_family": spec.task_family,
                "category": spec.category,
                "prompt": prompt,
                "source_step_description": segment["step_description"],
                "input_seconds": input_probe.num_frames / input_probe.fps,
                "target_seconds": target_probe.num_frames / target_probe.fps,
                "metadata": metadata,
            }
        )

    if len({row["task_family"] for row in rows}) != 8:
        raise ValueError("preview did not preserve eight distinct task families")
    _write_new(output_root / "review.html", _render_html(rows))
    manifest: dict[str, Any] = {
        "schema_version": "task279-multitask-design-preview/1",
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": SOURCE_REVISION,
        "annotation_repository": ANNOTATION_REPOSITORY,
        "annotation_revision": ANNOTATION_REVISION,
        "input_seconds": INPUT_SECONDS,
        "target_duration": "complete-selected-semantic-segment",
        "media_timeline": "consecutive-raw-frames-at-source-fps",
        "sample_count": len(rows),
        "distinct_task_family_count": len({row["task_family"] for row in rows}),
        "samples": rows,
    }
    _write_new(
        output_root / "design-manifest.json",
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-repository", type=Path, required=True)
    parser.add_argument("--annotation-repository", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_preview(
        data_repository=args.data_repository.resolve(),
        annotation_repository=args.annotation_repository.resolve(),
        output_root=args.output_root.resolve(),
    )
    print(
        json.dumps(
            {
                "output_root": str(args.output_root.resolve()),
                "sample_count": manifest["sample_count"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

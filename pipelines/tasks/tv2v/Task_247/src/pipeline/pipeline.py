"""Generate canonical Task 247 four-file samples."""

from __future__ import annotations

import tempfile
from pathlib import Path

from core.sample import TaskSample, validate_sample, write_sample
from .config import (DATASET, FPS, HEIGHT, NUM_FRAMES, PIPELINE_NAME,
                     PIPELINE_VERSION, PROMPT, SAMPLE_KEYS, SOURCE_LICENSE, SOURCE_REPOSITORY,
                     SOURCE_REVISION, TASK, WIDTH)
from .renderer import render_pair
from .source import load_aligned_pair, sha256_file


def generate(raw_root: Path, output_root: Path, commit: str, *, sample_keys: tuple[str, ...] = SAMPLE_KEYS) -> dict[str, object]:
    processed = skipped = 0
    sample_ids: list[str] = []
    for ordinal, key in enumerate(sample_keys, start=1):
        input_source = raw_root / f"BeGAN_{key}_current_map.csv.gz"
        target_source = raw_root / f"BeGAN_{key}_voltage_map_regular.csv.gz"
        current, voltage, alignment_geometry = load_aligned_pair(input_source, target_source)
        sample_id = f"Task_247_chip_power_map_to_ir_drop_visualization_{ordinal:09d}"
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}.") as name:
            temporary = Path(name)
            stats = render_pair(current, voltage, temporary / "input_video.mp4", temporary / "target_video.mp4")
            status, destination = write_sample(TaskSample(
                sample_id=sample_id, input_video=temporary / "input_video.mp4",
                target_video=temporary / "target_video.mp4", prompt=PROMPT, task=TASK,
                source={"dataset": DATASET, "split": "validation", "sample_id": f"BeGAN_{key}",
                        "uri": f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{PIPELINE_NAME}/BeGAN-benchmarks/{SOURCE_REVISION}/sky130hd/BeGAN_{key}/"},
                pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
                optional={
                    "benchmark_id": f"BeGAN_{key}", "technology": "sky130hd", "pdn": "regular",
                    "source_repository": SOURCE_REPOSITORY, "source_revision": SOURCE_REVISION,
                    "source_license": SOURCE_LICENSE, "input_source_sha256": sha256_file(input_source),
                    "target_source_sha256": sha256_file(target_source), **alignment_geometry,
                    "alignment": "same BeGAN ID; current map center-cropped to regular voltage-map grid",
                    "input_semantics": "current-distribution magnitude",
                    "target_semantics": "regular-PDN IR-drop voltage magnitude", **stats,
                },
            ), output_root)
        metadata = validate_sample(destination, commit, sample_id)
        for role in ("input", "target"):
            media = metadata["media"][role]
            actual = (media["width"], media["height"], media["num_frames"], float(media["fps"]))
            if actual != (WIDTH, HEIGHT, NUM_FRAMES, float(FPS)):
                raise ValueError(f"wrong {role} media contract for {sample_id}: {actual}")
        processed += status == "written"
        skipped += status == "skipped"
        sample_ids.append(sample_id)
    return {"candidate_count": len(sample_keys), "processed": processed, "skipped": skipped,
            "failed": 0, "sample_ids": sample_ids}

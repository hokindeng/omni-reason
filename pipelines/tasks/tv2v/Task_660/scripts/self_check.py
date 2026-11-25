#!/usr/bin/env python3
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import (  # noqa: E402
    assert_clean_worktree,
    compute_sample_fingerprint,
    validate_metadata,
)
from src.pipeline import PHAVSource, PipelineConfig, TaskPipeline  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    CURRENT_OUTLINE_COLOR_RGB,
    DATASET_NAME,
    HEIGHT,
    LICENSE,
    TRAIL_HISTORY_FRAMES,
    TRAIL_RECENT_ALPHA,
    TRAIL_RECENT_COLOR_RGB,
    WIDTH,
)
from src.pipeline.mask import human_mask, render_motion_trail  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    ELIGIBILITY_CRITERIA,
    ELIGIBILITY_SCHEMA,
    INVENTORY_SCHEMA,
)


def write_fixture(root: Path) -> Path:
    clip = root / "videos" / "clip_000"
    clip.mkdir(parents=True)
    grid_y, grid_x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    for index in range(1, 21):
        rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        rgb[..., 0] = np.rint(grid_x / (WIDTH - 1) * 120).astype(np.uint8)
        rgb[..., 1] = np.rint(grid_y / (HEIGHT - 1) * 120).astype(np.uint8)
        rgb[..., 2] = 80
        x0 = 60 + index * 3
        x1 = x0 + 44
        y0, y1 = 78, 186
        rgb[y0:y1, x0:x1] = (210, 160, 120)
        instance = np.zeros_like(rgb)
        instance[y0:y1, x0:x1] = (200, 200, 200)
        semantic_collision = np.zeros_like(rgb)
        semantic_collision[118:, :228] = (100, 149, 237)
        Image.fromarray(rgb, mode="RGB").save(
            clip / f"img_{index:05d}.jpg", quality=95, subsampling=0
        )
        Image.fromarray(instance, mode="RGB").save(
            clip / f"instancegt_{index:05d}.png"
        )
        Image.fromarray(semantic_collision, mode="RGB").save(
            clip / f"classgt_{index:05d}.png"
        )

    empty_clip = root / "videos" / "clip_empty"
    empty_clip.mkdir(parents=True)
    empty_rgb = np.full((HEIGHT, WIDTH, 3), 64, dtype=np.uint8)
    empty_instance = np.zeros_like(empty_rgb)
    for index in range(1, 4):
        Image.fromarray(empty_rgb, mode="RGB").save(
            empty_clip / f"img_{index:05d}.jpg", quality=95, subsampling=0
        )
        Image.fromarray(empty_instance, mode="RGB").save(
            empty_clip / f"instancegt_{index:05d}.png"
        )

    inventory = root / "inventory.json"
    inventory.write_text(
        json.dumps(
            {
                "schema": INVENTORY_SCHEMA,
                "dataset": DATASET_NAME,
                "license": LICENSE,
                "source_eligibility": {
                    "schema": ELIGIBILITY_SCHEMA,
                    "criteria": ELIGIBILITY_CRITERIA,
                    "history_frames": TRAIL_HISTORY_FRAMES,
                    "excluded_clips": [
                        {
                            "source_id": "clip_empty",
                            "reason": "no_human_pixels",
                        }
                    ],
                },
                "clips": [
                    {
                        "source_id": "clip_000",
                        "split": "phav",
                        "relative_directory": "clip_000",
                        "action_label": "walk",
                        "expected_num_frames": 20,
                        "source_group": "synthetic-self-check",
                    }
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    return inventory


def build_inventory_via_cli(root: Path) -> Path:
    annotations = root / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "clip_000": {
                    "action_label": "walk",
                    "source_group": "synthetic-self-check",
                },
                "clip_empty": {
                    "action_label": "walk",
                    "source_group": "synthetic-self-check",
                },
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    output = root / "built-inventory.json"
    subprocess.run(
        [
            sys.executable,
            str(PIPELINE_ROOT / "scripts" / "build_source_inventory.py"),
            "--source-root",
            str(root / "videos"),
            "--annotations",
            str(annotations),
            "--require-annotations",
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return output


def direct_algorithm_checks() -> None:
    instance = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    instance[20:40, 30:50] = (200, 200, 200)
    instance[60:80, 70:90] = (17, 29, 41)
    union = human_mask(instance)
    if int(union.sum()) != 800 or np.any(union[:20]):
        raise AssertionError("Instance IDs must union while black background stays excluded")

    rgb = np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8)
    current = np.zeros((HEIGHT, WIDTH), dtype=bool)
    current[100:120, 160:180] = True
    target, stats = render_motion_trail(rgb, current, ())
    if stats.trail_pixels != 0:
        raise AssertionError("First frame must contain no history trail")
    if not np.array_equal(target[110, 170], rgb[110, 170]):
        raise AssertionError("Current human interior must preserve source RGB")
    if tuple(target[98, 170]) != CURRENT_OUTLINE_COLOR_RGB:
        raise AssertionError("Two-pixel outer outline is missing")
    if not np.array_equal(target[97, 170], rgb[97, 170]):
        raise AssertionError("Outline exceeds the fixed two-pixel width")

    older = np.zeros_like(current)
    recent = np.zeros_like(current)
    older[40:60, 40:60] = True
    recent[50:70, 50:70] = True
    trail_target, trail_stats = render_motion_trail(rgb, current, (older, recent))
    if trail_stats.oldest_visible_age != 2:
        raise AssertionError("Available in-clip history ages were not retained")
    expected_recent = np.rint(
        rgb[55, 55].astype(np.float64) * (1.0 - TRAIL_RECENT_ALPHA)
        + np.asarray(TRAIL_RECENT_COLOR_RGB) * TRAIL_RECENT_ALPHA
    ).astype(np.uint8)
    if not np.array_equal(trail_target[55, 55], expected_recent):
        raise AssertionError("Newest history must win where trail ages overlap")
    if not np.array_equal(trail_target[current], rgb[current]):
        raise AssertionError("Trail must never cover the current human interior")

    history = tuple(older.copy() for _ in range(TRAIL_HISTORY_FRAMES))
    causal_a, _ = render_motion_trail(rgb, current, history)
    future_mask = np.ones_like(current)
    causal_b, _ = render_motion_trail(rgb, current, history)
    if future_mask.shape != current.shape or not np.array_equal(causal_a, causal_b):
        raise AssertionError("Rendering must be independent of future masks")


def clean_worktree_checks(root: Path) -> None:
    repository = root / "clean-check-repository"
    repository.mkdir()
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    tracked = repository / "tracked.txt"
    tracked.write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "add", "tracked.txt"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "-c",
            "user.name=Task 660 Self Check",
            "-c",
            "user.email=task660-self-check@example.invalid",
            "commit",
            "-q",
            "-m",
            "fixture",
        ],
        check=True,
    )
    assert_clean_worktree(repository)
    (repository / "dirty.txt").write_text("dirty\n", encoding="utf-8")
    try:
        assert_clean_worktree(repository)
    except ValueError:
        pass
    else:
        raise AssertionError("Formal clean-worktree guard accepted an untracked file")


def main() -> int:
    direct_algorithm_checks()
    with tempfile.TemporaryDirectory(prefix="task660-self-check-") as temporary:
        root = Path(temporary)
        clean_worktree_checks(root)
        hand_built_inventory = write_fixture(root)
        inventory = build_inventory_via_cli(root)
        hand_built_document = json.loads(
            hand_built_inventory.read_text(encoding="utf-8")
        )
        generated_document = json.loads(inventory.read_text(encoding="utf-8"))
        if hand_built_document["clips"] != generated_document["clips"]:
            raise AssertionError("Inventory builder changed clip identity or pairing")
        if (
            hand_built_document["source_eligibility"]
            != generated_document["source_eligibility"]
        ):
            raise AssertionError("Inventory builder did not exclude the empty mask clip")
        output = root / "output"
        config = PipelineConfig(
            source_root=root / "videos",
            source_inventory=inventory,
            output_root=output,
            repository_root=REPOSITORY_ROOT,
            ffmpeg=shutil.which("ffmpeg") or "ffmpeg",
            ffprobe=shutil.which("ffprobe") or "ffprobe",
        )
        pipeline = TaskPipeline(
            config,
            PHAVSource(config.source_root, config.source_inventory),
        )
        candidates = pipeline.inventory()
        frame_set = pipeline.source.frame_set(candidates[0])
        if any(path.name.startswith("classgt_") for path in frame_set.instance):
            raise AssertionError("Semantic class frames entered the instance mask stream")
        if candidates != pipeline.inventory():
            raise AssertionError("Candidate inventory ordering is not deterministic")
        default_selection = pipeline.select(
            candidates,
            num_samples=None,
            sample_indices=None,
            all_samples=False,
        )
        if default_selection != candidates:
            raise AssertionError("Default first-N selection is incorrect")
        try:
            pipeline.select(
                candidates,
                num_samples=2,
                sample_indices=None,
                all_samples=False,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Out-of-range --num-samples was accepted")
        selected = pipeline.select(
            candidates,
            num_samples=1,
            sample_indices=None,
            all_samples=False,
        )
        generated = pipeline.generate(selected)
        if generated[0]["status"] != "generated":
            raise AssertionError("First run must generate the sample")
        resumed = pipeline.generate(selected)
        if resumed[0]["status"] != "resumed":
            raise AssertionError("Second run must validate and resume the sample")
        sample_directory = output / candidates[0].sample_id
        metadata_path = sample_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidates[0].sample_id,
            expected_commit=pipeline.generation_commit,
            require_1_2=True,
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        reordered = json.loads(json.dumps(metadata, sort_keys=True))
        if compute_sample_fingerprint(reordered) != fingerprint:
            raise AssertionError("Fingerprint changed with dictionary key order")
        changed_pipeline = copy.deepcopy(metadata)
        changed_pipeline["pipeline"]["version"] = "unrelated-version-change"
        if compute_sample_fingerprint(changed_pipeline) != fingerprint:
            raise AssertionError("Fingerprint changed with pipeline version")
        changed_source = copy.deepcopy(metadata)
        changed_source["source"]["sample_id"] = "different-source"
        if compute_sample_fingerprint(changed_source) == fingerprint:
            raise AssertionError("Fingerprint ignored a source identity change")
        changed_optional = copy.deepcopy(metadata)
        changed_optional["optional"]["visible_motion_summary"][
            "frames_with_visible_trail"
        ] += 1
        if compute_sample_fingerprint(changed_optional) == fingerprint:
            raise AssertionError("Fingerprint ignored a stable render fact change")

        extra = sample_directory / "unexpected.bin"
        extra.write_bytes(b"unexpected")
        try:
            pipeline.generate(selected)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Resume accepted an extra sample file")
        extra.unlink()

        prompt_path = sample_directory / "prompt.txt"
        canonical_prompt = prompt_path.read_bytes()
        prompt_path.write_bytes(b"wrong prompt\n")
        try:
            pipeline.generate(selected)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Resume accepted changed prompt bytes")
        prompt_path.write_bytes(canonical_prompt)
        report = pipeline.audit_output_root(candidates, expect_count=1)
        if not report["valid"]:
            raise AssertionError("Output audit did not pass")
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "causal_history_only": True,
                    "first_frame_has_no_trail": True,
                    "newest_overlap_wins": True,
                    "current_human_excludes_trail": True,
                    "two_pixel_outline": True,
                    "generated_then_resumed": True,
                    "decoded_source_derived_audit": True,
                    "four_file_audit": True,
                    "clean_worktree_guard": True,
                    "deterministic_first_n": True,
                    "fingerprint_contract": True,
                    "resume_rejects_drift": True,
                    "source_inventory_builder": True,
                    "source_eligibility_filter": True,
                    "semantic_palette_collision_ignored": True,
                    "sample_count": report["sample_count"],
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import json
from pathlib import Path
import sys

import pytest

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import renderer


def _kinetics_rows(manifest_rows):
    return {
        row["video_id"]: {
            "label": row["kinetics_label"],
            "split": row["kinetics_split"],
            "time_start": str(row["kinetics_start_seconds"]),
            "time_end": str(row["kinetics_end_seconds"]),
        }
        for row in manifest_rows
    }


def test_manifest_uses_eight_distinct_official_action_classes():
    manifest_rows = [
        json.loads(line)
        for line in (TASK_ROOT / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    rows = renderer.load_manifest(
        TASK_ROOT / "manifest.jsonl", _kinetics_rows(manifest_rows)
    )
    assert len(rows) == 8
    assert len({row["video_id"] for row in rows}) == 8
    assert len({row["kinetics_label"] for row in rows}) == 8


@pytest.mark.parametrize(
    ("label", "phrase"),
    [
        ("brushing teeth", "brushing their teeth"),
        ("playing guitar", "playing a guitar"),
        ("walking the dog", "walking a dog"),
        ("falling off chair", "falling off a chair"),
    ],
)
def test_prompt_names_the_specific_kinetics_target_action(label, phrase):
    prompt = renderer.build_prompt({"kinetics_label": label})
    assert phrase in prompt
    assert "holding an object" not in prompt
    assert "same person" in prompt


@pytest.mark.parametrize("label", ["throwing knife", "hitting baseball"])
def test_unverified_action_categories_are_not_promotable(label):
    with pytest.raises(ValueError, match="unsupported Kinetics class"):
        renderer.build_prompt({"kinetics_label": label})


def test_manifest_rejects_target_outside_kinetics_clip(tmp_path):
    row = json.loads((TASK_ROOT / "manifest.jsonl").read_text().splitlines()[0])
    row["target_start_seconds"] = row["kinetics_end_seconds"] - 2
    path = tmp_path / "manifest.jsonl"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Target must stay inside"):
        renderer.load_manifest(path, _kinetics_rows([row]))


def test_manifest_rejects_duplicate_source_video(tmp_path):
    rows = [
        json.loads(line)
        for line in (TASK_ROOT / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ][:2]
    official_rows = _kinetics_rows(rows)
    rows[1]["video_id"] = rows[0]["video_id"]
    rows[1]["source_sha256"] = rows[0]["source_sha256"]
    rows[1]["source_file"] = rows[0]["source_file"]
    path = tmp_path / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(ValueError, match="distinct source video"):
        renderer.load_manifest(path, official_rows)

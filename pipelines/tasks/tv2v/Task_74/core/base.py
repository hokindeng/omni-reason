"""Canonical four-file V2V sample contract."""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict


@dataclass
class TaskSample:
    task_id: str
    prompt: str
    input_video: Path
    target_video: Path
    metadata: Dict[str, Any] = field(default_factory=dict)


def write_sample(sample: TaskSample, output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for source, name in (
        (sample.input_video, "input_video.mp4"),
        (sample.target_video, "target_video.mp4"),
    ):
        source = Path(source)
        destination = output_dir / name
        if source != destination:
            shutil.copy2(source, destination)
    (output_dir / "prompt.txt").write_text(sample.prompt.strip() + "\n", encoding="utf-8")
    (output_dir / "metadata.json").write_text(
        json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output_dir


def validate_sample(task_dir: Path) -> bool:
    expected = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    task_dir = Path(task_dir)
    return task_dir.is_dir() and {path.name for path in task_dir.iterdir()} == expected

#!/usr/bin/env python3
"""Screen Ditto pairs for local-edit review without changing prompt or media."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


HUMAN_TERMS = re.compile(r"\b(person|people|woman|man|boy|girl|child|face|hair|shirt|t-shirt|clothing|finger)\b", re.I)


def facts(path: Path) -> dict[str, Any]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    decoded = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        decoded += 1
    cap.release()
    return {"frames": count, "decoded_frames": decoded, "fps": fps, "width": width, "height": height}


def compare(source: Path, target: Path) -> dict[str, Any]:
    import cv2
    import numpy as np

    left = cv2.VideoCapture(str(source))
    right = cv2.VideoCapture(str(target))
    diffs: list[float] = []
    motion: list[tuple[float, float]] = []
    previous_left = previous_right = None
    frames = 0
    while True:
        ok_left, frame_left = left.read()
        ok_right, frame_right = right.read()
        if not ok_left or not ok_right:
            break
        gray_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)
        diffs.append(float(cv2.absdiff(gray_left, gray_right).mean()))
        if previous_left is not None:
            motion.append((float(cv2.absdiff(gray_left, previous_left).mean()), float(cv2.absdiff(gray_right, previous_right).mean())))
        previous_left, previous_right = gray_left, gray_right
        frames += 1
    left.release()
    right.release()
    correlation = None
    if len(motion) >= 3:
        values = np.asarray(motion, dtype=float)
        if values[:, 0].std() and values[:, 1].std():
            correlation = float(np.corrcoef(values[:, 0], values[:, 1])[0, 1])
    return {
        "frames_compared": frames,
        "mean_gray_absdiff": round(float(np.mean(diffs)), 4) if diffs else None,
        "gray_absdiff_first_mid_last": [round(diffs[i], 4) for i in (0, len(diffs) // 2, len(diffs) - 1)] if diffs else [],
        "motion_profile_correlation": round(correlation, 4) if correlation is not None else None,
    }


def audit_pair(source: Path, target: Path, instruction: str) -> dict[str, Any]:
    source_facts = facts(source)
    target_facts = facts(target)
    compatible = (
        source_facts["decoded_frames"] == source_facts["frames"]
        and target_facts["decoded_frames"] == target_facts["frames"]
        and source_facts["frames"] == target_facts["frames"]
        and source_facts["width"] == target_facts["width"]
        and source_facts["height"] == target_facts["height"]
        and abs(source_facts["fps"] - target_facts["fps"]) < 0.01
    )
    metrics = compare(source, target)
    human_required = bool(HUMAN_TERMS.search(instruction))
    hard_gate = compatible and metrics["frames_compared"] == source_facts["frames"] and (
        metrics["motion_profile_correlation"] is None or metrics["motion_profile_correlation"] >= 0.70
    )
    return {
        "pair_exact": True,
        "media_compatible": compatible,
        "machine_hard_gate": hard_gate,
        "human_content_requires_manual_review": human_required,
        "locality_decision": "manual_required" if hard_gate and human_required else ("candidate" if hard_gate else "reject"),
        "source": source_facts,
        "target": target_facts,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_pair(args.source, args.target, args.instruction)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite {args.output}")
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()

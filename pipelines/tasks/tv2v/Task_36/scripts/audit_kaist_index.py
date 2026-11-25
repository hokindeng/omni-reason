#!/usr/bin/env python3
"""Audit the frozen KAIST tar index and derive the canonical candidate scale."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


defaults = load_module(
    "task36_config", TASK_ROOT / "src" / "pipeline" / "config.py"
)
tar_reader = load_module(
    "task36_s3_tar", TASK_ROOT / "src" / "pipeline" / "s3_tar.py"
)
load_tar_index = tar_reader.load_tar_index


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Task 36's KAIST tar index")
    parser.add_argument("--index", type=Path, default=defaults.KAIST_INDEX_PATH)
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    members = load_tar_index(args.index)
    pattern = re.compile(
        r"^kaist-cvpr15/images/(set\d{2})/(V\d{3})/"
        r"(visible|lwir)/(I(\d{5}))\.jpg$"
    )
    frames: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    geometry_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    modality_counts = Counter()
    for name in members:
        match = pattern.fullmatch(name)
        if not match:
            continue
        set_id, sequence_id, modality, _, frame_text = match.groups()
        key = (set_id, sequence_id, int(frame_text))
        frames[key].add(modality)
        modality_counts[modality] += 1
    incomplete = sorted(key for key, modalities in frames.items()
                        if modalities != {"visible", "lwir"})
    if incomplete:
        raise ValueError(f"{len(incomplete)} KAIST frames lack an exact visible/LWIR mate")
    for set_id, sequence_id, frame_number in frames:
        geometry_groups[(set_id, sequence_id)].append(frame_number)

    sequences = []
    full_windows = retained_tails = emitted_frames = excluded_frames = 0
    run_count = 0
    for (set_id, sequence_id), frame_numbers in sorted(geometry_groups.items()):
        ordered = sorted(frame_numbers)
        runs: list[list[int]] = []
        for frame_number in ordered:
            if not runs or frame_number != runs[-1][-1] + 1:
                runs.append([frame_number])
            else:
                runs[-1].append(frame_number)
        sequence_windows = sequence_tails = sequence_emitted = sequence_excluded = 0
        run_facts = []
        for run_number, run in enumerate(runs):
            run_count += 1
            windows, remainder = divmod(len(run), defaults.WINDOW_SIZE)
            retained = remainder if remainder >= defaults.MIN_FRAMES else 0
            dropped = remainder - retained
            full_windows += windows
            retained_tails += int(bool(retained))
            emitted_frames += windows * defaults.WINDOW_SIZE + retained
            excluded_frames += dropped
            sequence_windows += windows
            sequence_tails += int(bool(retained))
            sequence_emitted += windows * defaults.WINDOW_SIZE + retained
            sequence_excluded += dropped
            run_facts.append(
                {
                    "run": run_number,
                    "first_frame": run[0],
                    "last_frame": run[-1],
                    "source_frames": len(run),
                    "full_windows": windows,
                    "retained_tail_frames": retained,
                    "excluded_short_remainder_frames": dropped,
                }
            )
        set_number = int(set_id.removeprefix("set"))
        sequences.append(
            {
                "set": set_id,
                "sequence": sequence_id,
                "split": "train" if set_number <= 5 else "test",
                "source_frames": len(ordered),
                "runs": run_facts,
                "candidate_count": sequence_windows + sequence_tails,
                "emitted_frames": sequence_emitted,
                "excluded_short_remainder_frames": sequence_excluded,
            }
        )

    report = {
        "schema_version": "task36-kaist-index-audit/1.0",
        "archive": {
            "uri": defaults.KAIST_ARCHIVE_URI,
            "version_id": defaults.KAIST_ARCHIVE_VERSION_ID,
            "size": defaults.KAIST_ARCHIVE_SIZE,
            "sha256": defaults.KAIST_ARCHIVE_SHA256,
        },
        "index": {
            "path": str(args.index.relative_to(TASK_ROOT)),
            "sha256": sha256_path(args.index),
            "member_count": len(members),
            "max_data_end": max(
                member.offset_data + member.size for member in members.values()
            ),
            "type_counts": dict(sorted(Counter(
                member.type for member in members.values()
            ).items())),
        },
        "pairing": {
            "visible_frames": modality_counts["visible"],
            "lwir_frames": modality_counts["lwir"],
            "exact_pairs": len(frames),
            "incomplete_pairs": len(incomplete),
            "set_count": len({key[0] for key in geometry_groups}),
            "sequence_count": len(geometry_groups),
            "contiguous_run_count": run_count,
        },
        "canonical_scale": {
            "flir_candidates_before_kaist": 66,
            "kaist_full_windows": full_windows,
            "kaist_retained_tails": retained_tails,
            "kaist_candidates": full_windows + retained_tails,
            "kaist_emitted_frame_pairs": emitted_frames,
            "kaist_excluded_short_remainder_frame_pairs": excluded_frames,
            "combined_candidates": 66 + full_windows + retained_tails,
        },
        "sequences": sequences,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()

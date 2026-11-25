#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    DATASET_NAME,
    INSTANCE_TORRENT_INFOHASH,
    LICENSE,
    RGB_TORRENT_INFOHASH,
    TRAIL_HISTORY_FRAMES,
)
from src.pipeline.mask import motion_trail_eligibility  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    ELIGIBILITY_CRITERIA,
    ELIGIBILITY_SCHEMA,
    FRAME_PATTERNS,
    INVENTORY_SCHEMA,
    file_sha256,
    usable_frame_ids,
)

BATCH_DIRECTORY = re.compile(r"^batch_([0-9]+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a deterministic inventory from an extracted PHAV v2 tree"
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--acquisition-manifest",
        type=Path,
        help="Retained RGB/semantic/flow acquisition manifest",
    )
    parser.add_argument(
        "--instance-acquisition-manifest",
        type=Path,
        help="Instance-only acquisition extension manifest",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        help=(
            "Optional JSON object keyed by clip relative directory. Each value must "
            "contain action_label and source_group."
        ),
    )
    parser.add_argument(
        "--require-annotations",
        action="store_true",
        help=(
            "Fail instead of using unknown/extracted when neither an explicit "
            "annotation nor the canonical batch/action/clip path is available"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_root = args.source_root.resolve()
    output = args.output.resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source root not found: {source_root}")
    annotations: dict[str, dict[str, str]] = {}
    if args.annotations is not None:
        loaded = json.loads(args.annotations.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("Annotations must be a JSON object")
        annotations = loaded
    acquisitions: dict[str, dict[str, object]] | None = None
    if args.acquisition_manifest is not None:
        if args.instance_acquisition_manifest is None:
            raise ValueError(
                "--instance-acquisition-manifest is required with --acquisition-manifest"
            )
        acquisition_path = args.acquisition_manifest.resolve()
        loaded = json.loads(acquisition_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict) or loaded.get(
            "schema"
        ) != "task660-phav-selective-acquisition/1":
            raise ValueError("Unexpected selective-acquisition manifest schema")
        group_ids = loaded.get("groups")
        archives = loaded.get("archives")
        if not isinstance(group_ids, list) or not all(
            isinstance(value, str) and value for value in group_ids
        ):
            raise ValueError("Acquisition manifest groups must be strings")
        if not isinstance(archives, list) or not archives:
            raise ValueError("Acquisition manifest archives must be non-empty")
        if len(archives) != 3 * len(group_ids):
            raise ValueError("Acquisition manifest must contain three archives per group")
        retained: dict[str, object] = {
            "schema": loaded["schema"],
            "manifest_sha256": file_sha256(acquisition_path),
            "group_ids": group_ids,
            "archive_count": len(archives),
        }
        instance_path = args.instance_acquisition_manifest.resolve()
        instance_loaded = json.loads(instance_path.read_text(encoding="utf-8"))
        if not isinstance(instance_loaded, dict) or instance_loaded.get(
            "schema"
        ) != "task660-phav-selective-acquisition/2":
            raise ValueError("Unexpected instance-acquisition manifest schema")
        instance_groups = instance_loaded.get("groups")
        instance_archives = instance_loaded.get("archives")
        modalities = instance_loaded.get("modalities")
        if modalities != ["instance"]:
            raise ValueError("Instance acquisition must contain only instance archives")
        if instance_groups != group_ids:
            raise ValueError("Retained and instance acquisition groups must match")
        if not isinstance(instance_archives, list) or len(instance_archives) != len(
            group_ids
        ):
            raise ValueError("Instance acquisition must contain one archive per group")
        if any(
            not isinstance(item, dict) or item.get("modality") != "instance"
            for item in instance_archives
        ):
            raise ValueError("Invalid instance acquisition archive entry")
        extension: dict[str, object] = {
            "schema": instance_loaded["schema"],
            "manifest_sha256": file_sha256(instance_path),
            "group_ids": instance_groups,
            "modalities": modalities,
            "archive_count": len(instance_archives),
        }
        acquisitions = {
            "retained_rgb_semantic_flow": retained,
            "instance_extension": extension,
        }
    elif args.instance_acquisition_manifest is not None:
        raise ValueError(
            "--acquisition-manifest is required with --instance-acquisition-manifest"
        )

    directories = sorted(
        {path.parent for path in source_root.rglob("img_*.jpg")},
        key=lambda path: path.relative_to(source_root).as_posix(),
    )
    if not directories:
        raise ValueError("No img_*.jpg PHAV frames found")
    clips: list[dict[str, object]] = []
    excluded_clips: list[dict[str, str]] = []
    for directory in directories:
        relative = directory.relative_to(source_root).as_posix()
        role_ids: dict[str, set[str]] = {role: set() for role in FRAME_PATTERNS}
        for path in directory.iterdir():
            if not path.is_file():
                continue
            for role, pattern in FRAME_PATTERNS.items():
                match = pattern.fullmatch(path.name)
                if match is not None:
                    role_ids[role].add(match.group(1))
                    break
        usable = usable_frame_ids(role_ids, relative)
        annotation = annotations.get(relative)
        if annotation is None:
            parts = directory.relative_to(source_root).parts
            if len(parts) == 3 and BATCH_DIRECTORY.fullmatch(parts[0]):
                source_group = parts[0]
                action_label = parts[1]
            else:
                if args.require_annotations:
                    raise ValueError(f"Missing annotation for {relative}")
                action_label = "unknown"
                source_group = "extracted"
        else:
            if set(annotation) != {"action_label", "source_group"}:
                raise ValueError(
                    f"Annotation for {relative} must contain action_label/source_group"
                )
            action_label = annotation["action_label"]
            source_group = annotation["source_group"]
            if not all(isinstance(value, str) and value for value in annotation.values()):
                raise ValueError(f"Invalid annotation for {relative}")
        instance_paths = tuple(
            directory / f"instancegt_{frame_id}.png"
            for frame_id in sorted(usable, key=int)
        )
        eligibility = motion_trail_eligibility(instance_paths)
        if not eligibility.eligible:
            excluded_clips.append(
                {"source_id": relative, "reason": eligibility.reason}
            )
            continue
        clips.append(
            {
                "source_id": relative,
                "split": "phav",
                "relative_directory": relative,
                "action_label": action_label,
                "expected_num_frames": len(usable),
                "source_group": source_group,
            }
        )

    document = {
        "schema": INVENTORY_SCHEMA,
        "dataset": DATASET_NAME,
        "license": LICENSE,
        "source_torrents": {
            "rgb_infohash": RGB_TORRENT_INFOHASH,
            "instance_infohash": INSTANCE_TORRENT_INFOHASH,
        },
        "source_eligibility": {
            "schema": ELIGIBILITY_SCHEMA,
            "criteria": ELIGIBILITY_CRITERIA,
            "history_frames": TRAIL_HISTORY_FRAMES,
            "excluded_clips": sorted(
                excluded_clips, key=lambda item: item["source_id"]
            ),
        },
        "clips": clips,
    }
    if acquisitions is not None:
        observed_groups = sorted(
            {
                clip["source_group"].removeprefix("batch_")
                for clip in clips
            },
            key=lambda value: (int(value), value),
        )
        retained_groups = acquisitions["retained_rgb_semantic_flow"]["group_ids"]
        if retained_groups != observed_groups:
            raise ValueError(
                "Acquisition manifest groups do not match extracted source groups"
            )
        document["source_acquisitions"] = acquisitions
    payload = json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.read_text(encoding="utf-8") != payload:
        raise FileExistsError(f"Refusing to overwrite different inventory: {output}")
    if not output.exists():
        output.write_text(payload, encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "clip_count": len(clips),
                "excluded_clip_count": len(excluded_clips),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

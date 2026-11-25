#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    DATASET_REPOSITORIES,
    FINAL_PREFIX,
    PIPELINE_VERSION,
    PROMPT_TEXT,
    TASK_ID,
    TASK_NAME,
    VALIDATION_PREFIX_TEMPLATE,
)
from src.pipeline.sample import build_sample  # noqa: E402
from src.pipeline.selection import parse_scene_name  # noqa: E402
from src.pipeline.media import (  # noqa: E402
    media_toolchain_identity,
    require_formal_media_toolchain,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_only(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        if path.read_bytes() == payload:
            return
        raise FileExistsError(f"refusing to overwrite different file: {path}")
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)


def parse_ordinals(value: str) -> tuple[int, ...]:
    try:
        ordinals = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("ordinals must be comma-separated integers") from error
    if not ordinals or len(ordinals) != len(set(ordinals)) or min(ordinals) <= 0:
        raise argparse.ArgumentTypeError("ordinals must be unique positive integers")
    return ordinals


def discover_candidates(raw_root: Path) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen_numbers: set[int] = set()
    for repository in DATASET_REPOSITORIES:
        revision_root = raw_root / repository.revision
        if not revision_root.is_dir():
            continue
        for scene_directory in revision_root.iterdir():
            if not scene_directory.is_dir() or scene_directory.name.startswith("."):
                continue
            scene_number, stratum = parse_scene_name(scene_directory.name)
            if not repository.scene_start <= scene_number <= repository.scene_end:
                raise ValueError(
                    f"scene is under the wrong pinned revision: {scene_directory.name}"
                )
            if scene_number in seen_numbers:
                raise ValueError(f"duplicate scene number across revisions: {scene_number}")
            seen_numbers.add(scene_number)
            candidates.append(
                {
                    "ordinal": scene_number + 1,
                    "scene": scene_directory.name,
                    "stratum": stratum,
                    "revision": repository.revision,
                    "directory": scene_directory,
                }
            )
    candidates.sort(key=lambda item: (int(item["ordinal"]), str(item["scene"])))
    return candidates


def load_raw_manifest(path: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    if path is None:
        return None, None
    value = json.loads(path.read_text(encoding="utf-8"))
    scenes = value.get("scenes")
    if value.get("task_id") != TASK_ID or not isinstance(scenes, list):
        raise ValueError("raw manifest does not bind Task 335 scenes")
    return value, sha256_file(path)


def verify_raw_identity(
    record: dict[str, Any],
    raw_manifest: dict[str, Any] | None,
) -> None:
    if raw_manifest is None:
        return
    indexed = {str(item["scene"]): item for item in raw_manifest["scenes"]}
    scene = str(record["scene"])
    if scene not in indexed:
        raise ValueError(f"selected scene is absent from raw manifest: {scene}")
    manifest_scene = indexed[scene]
    if int(manifest_scene["ordinal"]) != int(record["ordinal"]):
        raise ValueError(f"raw manifest ordinal differs: {scene}")
    expected_files = {str(item["name"]): item for item in manifest_scene["files"]}
    image_root = Path(record["directory"]) / "img"
    observed_names = {path.name for path in image_root.glob("*.exr")}
    if observed_names != set(expected_files):
        raise ValueError(f"raw EXR inventory differs: {scene}")
    for name, expected in expected_files.items():
        path = image_root / name
        if path.stat().st_size != int(expected["bytes"]):
            raise ValueError(f"raw byte count differs: {scene}/{name}")
        if sha256_file(path) != expected["sha256"]:
            raise ValueError(f"raw SHA-256 differs: {scene}/{name}")


def resolve_commit(args: argparse.Namespace) -> str:
    if args.allow_dirty:
        if args.stage != "local" or not args.pipeline_commit:
            raise SystemExit("--allow-dirty is local-only and requires --pipeline-commit")
        if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
            raise SystemExit("--pipeline-commit must be a full lowercase Git SHA")
        return args.pipeline_commit
    return resolve_clean_commit(REPOSITORY_ROOT)


def validate_stage(args: argparse.Namespace, candidate_count: int) -> None:
    if args.stage == "local":
        if args.generation_run_id or args.intended_s3_prefix:
            raise SystemExit("local stage does not accept formal run/S3 identity")
        return
    if args.allow_dirty:
        raise SystemExit("formal generation requires a clean worktree")
    if not args.generation_run_id or not re.fullmatch(
        r"[0-9a-f]{64}", args.generation_run_id
    ):
        raise SystemExit("formal generation requires a lowercase 64-hex run ID")
    if args.raw_manifest is None or args.manifest is None:
        raise SystemExit("formal generation requires --raw-manifest and --manifest")
    if args.stage == "validation":
        if args.ordinals is None:
            raise SystemExit("Validation requires explicit risk-based --ordinals")
        expected = VALIDATION_PREFIX_TEMPLATE.format(
            generation_run_id=args.generation_run_id
        )
    else:
        if args.num_samples is not None or args.ordinals is not None:
            raise SystemExit("Full requires the complete deterministic inventory")
        if candidate_count != 1000:
            raise SystemExit("Full requires all 1,000 pinned S2R-HDR scenes")
        expected = FINAL_PREFIX
    if args.intended_s3_prefix != expected:
        raise SystemExit(f"{args.stage} intended S3 prefix must be {expected}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 335 tone-map to short-exposure pairs"
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(os.environ["TASK335_RAW_ROOT"])
        if "TASK335_RAW_ROOT" in os.environ
        else None,
    )
    parser.add_argument("--output-dir", type=Path, default=TASK_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--ordinals", type=parse_ordinals)
    parser.add_argument("--raw-manifest", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--stage",
        choices=("local", "validation", "full"),
        default="local",
    )
    parser.add_argument("--generation-run-id")
    parser.add_argument("--intended-s3-prefix")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.raw_root is None:
        parser.error("--raw-root or TASK335_RAW_ROOT is required")
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    candidates = discover_candidates(args.raw_root)
    if not candidates:
        raise SystemExit("no canonical S2R-HDR scenes found under --raw-root")
    validate_stage(args, len(candidates))
    toolchain = media_toolchain_identity()
    if args.stage != "local":
        require_formal_media_toolchain(toolchain)
    pipeline_commit = resolve_commit(args)
    raw_manifest, raw_manifest_sha256 = load_raw_manifest(args.raw_manifest)
    indexed = {int(item["ordinal"]): item for item in candidates}
    if args.ordinals is not None:
        missing = sorted(set(args.ordinals) - set(indexed))
        if missing:
            raise SystemExit(f"requested ordinals are absent from Raw: {missing}")
        selected = [indexed[ordinal] for ordinal in args.ordinals]
    else:
        limit = len(candidates) if args.num_samples is None else args.num_samples
        selected = candidates[:limit]
    records = []
    for index, candidate in enumerate(selected, start=1):
        verify_raw_identity(candidate, raw_manifest)
        result = build_sample(
            scene_directory=Path(candidate["directory"]),
            output_root=args.output_dir,
            ordinal=int(candidate["ordinal"]),
            stratum=str(candidate["stratum"]),
            pipeline_commit=pipeline_commit,
        )
        records.append(result)
        print(
            f"validated {index}/{len(selected)} {result['sample_id']} "
            f"({result['status']})",
            flush=True,
        )
    fingerprints = [
        record["metadata"]["identity"]["sample_fingerprint"] for record in records
    ]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("selected output contains duplicate logical fingerprints")
    result: dict[str, Any] = {
        "schema_version": "task335-generation-result/2",
        "workflow_stage": args.stage,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_commit": pipeline_commit,
        "media_toolchain": toolchain,
        "generation_run_id": args.generation_run_id,
        "intended_s3_prefix": args.intended_s3_prefix,
        "raw_manifest_sha256": raw_manifest_sha256,
        "available_candidate_count": len(candidates),
        "expected_full_candidate_count": 1000,
        "selected_count": len(selected),
        "written_count": sum(record["status"] == "written" for record in records),
        "skipped_valid_count": sum(
            record["status"] == "skipped-valid" for record in records
        ),
        "prompt_sha256": hashlib.sha256(
            (PROMPT_TEXT + "\n").encode("utf-8")
        ).hexdigest(),
        "samples": records,
        "automated_validation": "PASS",
        "human_review_decision": "PENDING",
        "full_generation_authorized": False,
    }
    payload = (json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    if args.manifest is not None:
        create_only(args.manifest, payload)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

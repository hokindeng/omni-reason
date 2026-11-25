#!/usr/bin/env python3
"""Audit the complete VidOR annotation census and optional materialized video scope."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.source import VidORSource  # noqa: E402


def hash_file(path: Path) -> dict[str, Any]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha256.update(block)
            md5.update(block)
            size += len(block)
    return {"bytes": size, "sha256": sha256.hexdigest(), "md5": md5.hexdigest()}


def indices(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not parsed or min(parsed) < 0 or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(parsed))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--video-archive-name",
        action="append",
        dest="video_archive_names",
    )
    parser.add_argument("--decode-videos", action="store_true")
    parser.add_argument("--sample-indices", type=indices)
    parser.add_argument("--include-candidates", action="store_true")
    parser.add_argument("--allow-fixture-counts", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.dataset_root.resolve()
    source = VidORSource(root, require_official_counts=not args.allow_fixture_counts)
    candidates = source.candidates()
    source_records = source.source_records()
    inventory = source.inventory_report()
    candidate_inventory_sha256 = inventory["inventory_sha256"]
    candidate_rows = inventory.pop("candidates")
    report: dict[str, Any] = {
        "schema": "task309-vidor-source-audit/4",
        "status": "PASS",
        "annotation_inventory": inventory,
        "candidate_inventory_sha256": candidate_inventory_sha256,
        "candidate_record_count": len(candidate_rows),
        "video_scope": None,
    }
    if args.include_candidates:
        report["candidates"] = candidate_rows
    if args.video_archive_names is not None:
        if len(args.video_archive_names) != len(set(args.video_archive_names)):
            raise ValueError("Video archive names must be unique")
        expected_members: set[str] = set()
        archive_by_member: dict[str, str] = {}
        archive_records: list[dict[str, Any]] = []
        for archive_name in sorted(args.video_archive_names):
            manifest_path = root / "manifests" / f"{archive_name}.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("archive_name") != archive_name:
                raise ValueError("Video archive manifest name mismatch")
            members = {
                name for name in manifest["members"] if name.endswith(".mp4")
            }
            overlap = expected_members & members
            if overlap:
                raise ValueError(f"Video archive members overlap: {sorted(overlap)[:8]}")
            expected_members.update(members)
            archive_by_member.update({member: archive_name for member in members})
            archive_records.append(
                {
                    "archive_name": archive_name,
                    "archive_bytes": manifest["archive_bytes"],
                    "archive_sha256": manifest["archive_sha256"],
                    "archive_member_count": len(members),
                    "manifest_sha256": manifest["manifest_sha256"],
                }
            )
        source_by_member = {
            candidate.video_archive_member: candidate for candidate in source_records
        }
        candidate_by_member = {
            candidate.video_archive_member: candidate for candidate in candidates
        }
        unknown = sorted(expected_members - set(source_by_member))
        if unknown:
            raise ValueError(f"Video archive has unannotated members: {unknown[:8]}")
        available = [
            candidate_by_member[name]
            for name in sorted(expected_members)
            if name in candidate_by_member
            and candidate_by_member[name].video_path.is_file()
        ]
        if args.sample_indices is None:
            materialized = available
            selection = "all currently materialized members of selected archives"
        else:
            by_ordinal = {candidate.ordinal: candidate for candidate in candidates}
            missing_ordinals = sorted(set(args.sample_indices) - set(by_ordinal))
            if missing_ordinals:
                raise ValueError(f"Unknown sample indices: {missing_ordinals}")
            materialized = [by_ordinal[index] for index in args.sample_indices]
            outside_archives = [
                candidate.source_sample_id
                for candidate in materialized
                if candidate.video_archive_member not in expected_members
            ]
            missing_media = [
                candidate.source_sample_id
                for candidate in materialized
                if not candidate.video_path.is_file()
            ]
            if outside_archives or missing_media:
                raise ValueError(
                    "Selected media is outside the audited archives or absent; "
                    f"outside={outside_archives[:8]}, missing={missing_media[:8]}"
                )
            selection = "explicit candidate ordinals"
        videos: list[dict[str, Any]] = []
        for candidate in materialized:
            facts = hash_file(candidate.video_path)
            item: dict[str, Any] = {
                "ordinal": candidate.ordinal,
                "source_ordinal": candidate.source_ordinal,
                "sample_id": candidate.sample_id,
                "source_sample_id": candidate.source_sample_id,
                "archive_name": archive_by_member[candidate.video_archive_member],
                "official_yfcc100m_video_hash": candidate.video_hash_raw,
                **facts,
            }
            if args.decode_videos:
                from src.pipeline.render import RGBFrameDecoder

                decoded = sum(
                    1
                    for _ in RGBFrameDecoder(
                        candidate.video_path,
                        width=candidate.width,
                        height=candidate.height,
                        expected_frames=candidate.frame_count,
                    )
                )
                item["decoded_frames"] = decoded
            videos.append(item)
        report["video_scope"] = {
            "archive_names": sorted(args.video_archive_names),
            "archives": archive_records,
            "selection": selection,
            "selected_candidate_ordinals": [item.ordinal for item in materialized],
            "archive_member_count": len(expected_members),
            "admitted_archive_member_count": len(
                expected_members & set(candidate_by_member)
            ),
            "excluded_archive_member_count": len(
                expected_members & (set(source_by_member) - set(candidate_by_member))
            ),
            "available_archive_member_count": len(available),
            "materialized_video_count": len(materialized),
            "all_admitted_archive_members_materialized": len(available)
            == len(expected_members & set(candidate_by_member)),
            "decoded": args.decode_videos,
            "videos": videos,
        }
    report["audit_sha256"] = hashlib.sha256(
        json.dumps(
            report,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    output = args.output.resolve()
    if output.exists() and output.read_bytes() != payload:
        raise FileExistsError(f"Refusing to overwrite a different source audit: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        output.write_bytes(payload)
    print(json.dumps({
        "status": "PASS",
        "candidate_count": len(candidates),
        "candidate_inventory_sha256": candidate_inventory_sha256,
        "audit_sha256": report["audit_sha256"],
        "materialized_video_count": (
            0 if report["video_scope"] is None else report["video_scope"]["materialized_video_count"]
        ),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

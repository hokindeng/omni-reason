#!/usr/bin/env python3
"""Seal the complete Task 313 source census into a deterministic Full inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src import config
from src.source import interleave_full_candidates


def canonical_json(record: object) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")


def load_scan_records(scan_root: Path) -> tuple[dict[str, list[dict]], list[dict]]:
    accepted: dict[str, list[dict]] = {}
    exclusions: list[dict] = []
    for spec in config.ENVIRONMENTS:
        env_root = scan_root / spec.slug
        paths = sorted(env_root.glob("episode-*.json"))
        expected_count = config.SOURCE_EPISODE_COUNTS[spec.slug]
        if len(paths) != expected_count:
            raise ValueError(
                f"{spec.slug} Full scan is incomplete: {len(paths)} != {expected_count}"
            )
        rows = []
        seen_episode_ids: set[int] = set()
        for path in paths:
            record = json.loads(path.read_text(encoding="utf-8"))
            episode_id = int(record.get("episode_id", -1))
            if (
                record.get("schema") != "tv2v-task313-full-scan-unit/1"
                or record.get("env_slug") != spec.slug
                or episode_id in seen_episode_ids
                or record.get("status") not in {"accepted", "excluded"}
            ):
                raise ValueError(f"invalid Full scan record: {path}")
            seen_episode_ids.add(episode_id)
            if record["status"] == "accepted":
                required = {
                    "source_window_id",
                    "start_step",
                    "stop_step_exclusive",
                    "source_frame_count",
                    "output_frame_count",
                    "repeated_frame_count",
                    "transitions",
                    "scan_maximum_replay_state_difference_by_component",
                    "replay_state_difference_policy",
                }
                if not required.issubset(record):
                    raise ValueError(f"accepted Full scan record is incomplete: {path}")
                rows.append(record)
            else:
                exclusions.append(
                    {
                        "env_slug": spec.slug,
                        "episode_id": episode_id,
                        "reason": str(record.get("reason", "unspecified")),
                    }
                )
        accepted[spec.slug] = rows
    return accepted, sorted(
        exclusions,
        key=lambda item: (
            tuple(spec.slug for spec in config.ENVIRONMENTS).index(item["env_slug"]),
            item["episode_id"],
        ),
    )


def build_inventory(scan_root: Path) -> dict:
    accepted, exclusions = load_scan_records(scan_root)
    samples = list(interleave_full_candidates(accepted))
    if len(samples) + len(exclusions) != config.FULL_SOURCE_UNIT_COUNT:
        raise AssertionError(
            "Full accepted/excluded census does not cover every source unit"
        )
    source_scan_sha256 = hashlib.sha256(
        canonical_json(
            {
                "samples": samples,
                "exclusions": exclusions,
            }
        )
    ).hexdigest()
    return {
        "schema_version": "tv2v-task313-full-inventory/1",
        "dataset": config.DATASET,
        "dataset_revision": config.DATASET_REVISION,
        "source_unit_count": config.FULL_SOURCE_UNIT_COUNT,
        "accepted_sample_count": len(samples),
        "excluded_source_unit_count": len(exclusions),
        "ordering": "round-robin frozen environment order, then source episode ID",
        "source_scan_sha256": source_scan_sha256,
        "samples": samples,
        "exclusions": exclusions,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = build_inventory(args.scan_root)
    payload = json.dumps(record, sort_keys=True, indent=2) + "\n"
    if args.output.exists():
        if args.output.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"completed Full inventory differs: {args.output}")
        resumed = True
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        resumed = False
    print(
        json.dumps(
            {
                "status": "PASS",
                "resumed": resumed,
                "source_unit_count": record["source_unit_count"],
                "accepted_sample_count": record["accepted_sample_count"],
                "excluded_source_unit_count": record["excluded_source_unit_count"],
                "source_scan_sha256": record["source_scan_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

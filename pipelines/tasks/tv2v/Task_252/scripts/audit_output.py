"""Audit every selected Task 252 sample and seal its exact local identity."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import validate_sample
from src.pipeline.config import EXPECTED_SOURCE_SCENES, PROMPT_BYTES, TASK
from src.pipeline.inventory import inventory_digest, load_inventory
from src.pipeline.pipeline import sample_id, source_record

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
FORBIDDEN = re.compile(
    r"(/Users/|/home/|/tmp/|access[_-]?key|secret[_-]?key|session[_-]?token)",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument(
        "--ordinals",
        help=(
            "comma-separated ordinals; default is all "
            f"{EXPECTED_SOURCE_SCENES}"
        ),
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not COMMIT_RE.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full lowercase Git SHA")

    inventory_payload = json.loads(args.source_inventory.read_text(encoding="utf-8"))
    candidates = load_inventory(args.source_inventory, require_complete_scope=True)
    ordinals = (
        [int(value) for value in args.ordinals.split(",")]
        if args.ordinals
        else list(range(len(candidates)))
    )
    if len(ordinals) != len(set(ordinals)) or any(
        value < 0 or value >= len(candidates) for value in ordinals
    ):
        raise SystemExit("audit ordinals must be unique and in range")
    expected_names = {sample_id(value) for value in ordinals}
    observed_names = {
        path.name
        for path in args.output_dir.iterdir()
        if not path.name.startswith(".")
    }
    if observed_names != expected_names:
        raise SystemExit("output directory set does not match selected canonical IDs")

    samples = []
    fingerprints: set[str] = set()
    sources: set[str] = set()
    total_bytes = 0
    total_annotations = 0
    stationary = 0
    moving = 0
    official_vehicle_projections = 0
    ignored_distant_vehicle_projections = 0
    ignored_overlapping_vehicle_projections = 0
    zero_vehicle_samples = 0
    for ordinal in ordinals:
        candidate = candidates[ordinal]
        identifier = sample_id(ordinal)
        directory = args.output_dir / identifier
        metadata = validate_sample(directory, args.expected_commit)
        if metadata["task"] != TASK or metadata["source"] != source_record(candidate):
            raise SystemExit(f"task/source mismatch: {identifier}")
        if (directory / "prompt.txt").read_bytes() != PROMPT_BYTES:
            raise SystemExit(f"frozen Prompt mismatch: {identifier}")
        serialized = json.dumps(metadata, ensure_ascii=False)
        if FORBIDDEN.search(serialized):
            raise SystemExit(f"transient or sensitive metadata content: {identifier}")
        summary = metadata["optional"].get("annotation_summary", {})
        count = int(summary.get("annotated_vehicle_frames", 0))
        if count < 0 or not summary.get("annotation_sha256"):
            raise SystemExit(f"missing annotation audit: {identifier}")
        has_rendered_vehicle_annotations = summary.get(
            "has_rendered_vehicle_annotations"
        )
        if (
            not isinstance(has_rendered_vehicle_annotations, bool)
            or has_rendered_vehicle_annotations != (count > 0)
        ):
            raise SystemExit(f"vehicle-presence flag mismatch: {identifier}")
        sample_official_vehicle_projections = summary.get(
            "official_vehicle_projections"
        )
        sample_ignored_distant_vehicle_projections = summary.get(
            "ignored_distant_vehicle_projections"
        )
        sample_ignored_overlapping_vehicle_projections = summary.get(
            "ignored_overlapping_vehicle_projections"
        )
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in (
                sample_official_vehicle_projections,
                sample_ignored_distant_vehicle_projections,
                sample_ignored_overlapping_vehicle_projections,
            )
        ):
            raise SystemExit(f"invalid vehicle projection counts: {identifier}")
        if (
            count + sample_ignored_distant_vehicle_projections
            + sample_ignored_overlapping_vehicle_projections
            != sample_official_vehicle_projections
        ):
            raise SystemExit(
                "rendered/distant/overlapping counts do not partition official "
                f"vehicles: {identifier}"
            )
        sample_stationary = int(summary.get("stationary_annotations", -1))
        sample_moving = int(summary.get("moving_annotations", -1))
        if (
            sample_stationary < 0
            or sample_moving < 0
            or sample_stationary + sample_moving != count
        ):
            raise SystemExit(f"motion-state counts do not partition annotations: {identifier}")
        speed_sources = summary.get("speed_source_counts", {})
        if not isinstance(speed_sources, dict) or set(speed_sources) - {
            "waymo-label-metadata",
            "official-box-center-finite-difference",
        }:
            raise SystemExit(f"invalid speed-source categories: {identifier}")
        if sum(int(value) for value in speed_sources.values()) != count:
            raise SystemExit(f"speed-source counts do not partition annotations: {identifier}")
        unique_vehicle_tracks = int(summary.get("unique_vehicle_tracks", -1))
        overlay_pixels = int(summary.get("overlay_pixels", -1))
        if count > 0 and unique_vehicle_tracks <= 0:
            raise SystemExit(f"missing rendered vehicle-track count: {identifier}")
        if count == 0 and unique_vehicle_tracks != 0:
            raise SystemExit(f"no-rendered-vehicle track count mismatch: {identifier}")
        if not summary.get("overlay_mask_sha256"):
            raise SystemExit(f"missing overlay-only audit: {identifier}")
        if (count > 0 and overlay_pixels <= 0) or (
            count == 0 and overlay_pixels != 0
        ):
            raise SystemExit(f"overlay presence mismatch: {identifier}")
        if summary.get("preencode_background_identity") is not True:
            raise SystemExit(f"missing pre-encode background identity proof: {identifier}")
        source_window = metadata["optional"].get("source_window", {})
        if (
            source_window.get("first_frame") != 0
            or source_window.get("last_frame")
            != metadata["media"]["input"]["num_frames"] - 1
            or int(source_window.get("last_timestamp_micros", 0))
            <= int(source_window.get("first_timestamp_micros", 0))
        ):
            raise SystemExit(f"invalid full-scene source window: {identifier}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints or source_id in sources:
            raise SystemExit(f"duplicate logical identity or source: {identifier}")
        fingerprints.add(fingerprint)
        sources.add(source_id)
        hashes = {}
        for path in sorted(directory.iterdir()):
            hashes[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            total_bytes += path.stat().st_size
        media_are_identical = (
            hashes["input_video.mp4"]["sha256"]
            == hashes["target_video.mp4"]["sha256"]
        )
        if count == 0 and not media_are_identical:
            raise SystemExit(f"no-rendered-vehicle target must equal input: {identifier}")
        if count > 0 and media_are_identical:
            raise SystemExit(f"positive target unexpectedly equals input: {identifier}")
        total_annotations += count
        stationary += sample_stationary
        moving += sample_moving
        official_vehicle_projections += sample_official_vehicle_projections
        ignored_distant_vehicle_projections += (
            sample_ignored_distant_vehicle_projections
        )
        ignored_overlapping_vehicle_projections += (
            sample_ignored_overlapping_vehicle_projections
        )
        zero_vehicle_samples += int(count == 0)
        samples.append({"sample_id": identifier, "files": hashes})

    report = {
        "schema_version": "task252-output-audit/1",
        "status": "PASS",
        "expected_commit": args.expected_commit,
        "source_inventory_sha256": inventory_digest(inventory_payload),
        "sample_count": len(samples),
        "object_count": len(samples) * 4,
        "payload_bytes": total_bytes,
        "unique_fingerprints": len(fingerprints),
        "unique_sources": len(sources),
        "annotated_vehicle_frames": total_annotations,
        "stationary_annotations": stationary,
        "moving_annotations": moving,
        "official_vehicle_projections": official_vehicle_projections,
        "ignored_distant_vehicle_projections": (
            ignored_distant_vehicle_projections
        ),
        "ignored_overlapping_vehicle_projections": (
            ignored_overlapping_vehicle_projections
        ),
        "zero_vehicle_samples": zero_vehicle_samples,
        "samples": samples,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "samples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

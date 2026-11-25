#!/usr/bin/env python3
"""Verify immutable sparse-source, census, and selection state before a resumed build."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(TASK_ROOT), str(REPOSITORY_ROOT)]

from scripts.eventkitchen import _verify_clean_exact_commit  # noqa: E402
from src.pipeline.contract import canonical_json, sha256_bytes  # noqa: E402
from src.pipeline.identity import canonical_digest, write_json_create_only  # noqa: E402
from src.pipeline.official_contract import archive_activity_for_toolkit  # noqa: E402
from src.pipeline.selection import select_validation  # noqa: E402


def load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected one JSON object: {path}")
    return value


def source_identity(receipt: dict) -> str:
    return sha256_bytes(
        canonical_json(
            {
                "archive": receipt["archive"],
                "sequence_key": receipt["sequence_key"],
                "members": [
                    {
                        key: item[key]
                        for key in (
                            "member",
                            "central_directory_crc32",
                            "compressed_size",
                            "uncompressed_size",
                            "sha256",
                        )
                    }
                    for item in receipt["members"]
                ],
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--formal-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _verify_clean_exact_commit(args.repo_root, args.expected_commit)
    roster = load(args.roster)
    rows = roster.get("sequences")
    if not isinstance(rows, list) or len(rows) != 8:
        raise ValueError("formal roster must contain exactly eight sequences")
    expected = {
        f"{row['session']}-{row['activity']}": row
        for row in rows
    }
    if len(expected) != 8:
        raise ValueError("formal roster sequences are not distinct")
    receipt_paths = sorted((args.formal_root / "source-receipts").glob("*.json"))
    census_paths = sorted((args.formal_root / "census").glob("*.json"))
    if {path.stem for path in receipt_paths} != set(expected):
        raise ValueError("sparse source receipt set differs from the formal roster")
    if {path.stem for path in census_paths} != set(expected):
        raise ValueError("census receipt set differs from the formal roster")
    receipts = {path.stem: load(path) for path in receipt_paths}
    censuses = {path.stem: load(path) for path in census_paths}
    checks = []
    for stem, row in sorted(expected.items()):
        receipt = receipts[stem]
        census = censuses[stem]
        sequence_key = f"{row['session']}/{row['activity']}"
        archive_activity = archive_activity_for_toolkit(row["session"], row["activity"])
        if row.get("archive_member_activity", row["activity"]) != archive_activity:
            raise ValueError(f"formal roster archive activity differs: {stem}")
        expected_member_prefix = f"{row['session']}/{archive_activity}/dataset/"
        if (
            receipt.get("schema") != "eventkitchen-sparse-sequence-extraction/1"
            or receipt.get("sequence_key") != sequence_key
            or receipt.get("activity") != row["activity"]
            or receipt.get("archive_member_activity") != archive_activity
            or any(
                not str(member.get("member", "")).startswith(expected_member_prefix)
                for member in receipt.get("members", [])
            )
            or receipt.get("split") != row["split"]
            or receipt.get("member_count") != 5
            or receipt.get("all_central_directory_crc_verified") is not True
            or receipt.get("sparse_member_only") is not True
            or receipt.get("source_identity_sha256") != source_identity(receipt)
        ):
            raise ValueError(f"sparse source identity differs: {stem}")
        windows_sha256 = sha256_bytes(canonical_json(census["windows"]))
        if (
            census.get("schema") != "eventkitchen-sequence-census/1"
            or census.get("sequence_key") != sequence_key
            or census.get("activity") != row["activity"]
            or census.get("archive_member_activity") != archive_activity
            or census.get("split") != row["split"]
            or census.get("source_identity_sha256") != receipt["source_identity_sha256"]
            or census.get("windows_sha256") != windows_sha256
            or census.get("valid_window_count") != len(census["windows"])
        ):
            raise ValueError(f"census identity differs: {stem}")
        checks.append(
            {
                "sequence_key": sequence_key,
                "source_identity_sha256": receipt["source_identity_sha256"],
                "windows_sha256": windows_sha256,
                "valid_window_count": census["valid_window_count"],
            }
        )
    selection = load(args.formal_root / "gate-b-selection.json")
    expected_selection = select_validation(censuses.values(), sample_count=8)
    observed_selection = dict(selection)
    observed_selection.pop("resumed_verified_existing", None)
    if observed_selection != expected_selection:
        raise ValueError("Gate B selection is not the deterministic census selection")
    report = {
        "schema": "eventkitchen-post-source-resume-verification/1",
        "status": "PASS",
        "producing_commit": args.expected_commit,
        "sequence_count": len(checks),
        "member_count": sum(receipts[stem]["member_count"] for stem in receipts),
        "selection_sha256": selection["selection_sha256"],
        "sequences": checks,
    }
    report["receipt_digest"] = canonical_digest(report)
    write_json_create_only(args.output, report)
    print(report["receipt_digest"])


if __name__ == "__main__":
    main()

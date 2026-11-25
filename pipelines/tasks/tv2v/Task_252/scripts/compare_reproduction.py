"""Require two independently generated Task 252 output trees to be byte-identical."""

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

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def visible_entries(root: Path) -> dict[str, Path]:
    return {
        path.name: path for path in root.iterdir() if not path.name.startswith(".")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-output", type=Path, required=True)
    parser.add_argument("--second-output", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not COMMIT_RE.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full lowercase Git SHA")

    first = visible_entries(args.first_output)
    second = visible_entries(args.second_output)
    if not first or set(first) != set(second):
        raise SystemExit("reproduction trees must contain the same non-empty sample set")

    samples = []
    object_count = 0
    payload_bytes = 0
    for identifier in sorted(first):
        if not first[identifier].is_dir() or not second[identifier].is_dir():
            raise SystemExit(f"reproduction root contains a non-directory: {identifier}")
        validate_sample(first[identifier], args.expected_commit)
        validate_sample(second[identifier], args.expected_commit)
        first_files = visible_entries(first[identifier])
        second_files = visible_entries(second[identifier])
        if set(first_files) != set(second_files):
            raise SystemExit(f"reproduction file-set mismatch: {identifier}")
        hashes = {}
        for name in sorted(first_files):
            left = first_files[name]
            right = second_files[name]
            if not left.is_file() or not right.is_file():
                raise SystemExit(f"sample contains a non-file entry: {identifier}/{name}")
            left_size = left.stat().st_size
            right_size = right.stat().st_size
            left_sha256 = sha256_file(left)
            right_sha256 = sha256_file(right)
            if left_size != right_size or left_sha256 != right_sha256:
                raise SystemExit(f"reproduction byte mismatch: {identifier}/{name}")
            hashes[name] = {"bytes": left_size, "sha256": left_sha256}
            object_count += 1
            payload_bytes += left_size
        samples.append({"sample_id": identifier, "files": hashes})

    report = {
        "schema_version": "task252-reproduction-audit/1",
        "status": "PASS",
        "expected_commit": args.expected_commit,
        "sample_count": len(samples),
        "object_count": object_count,
        "payload_bytes": payload_bytes,
        "samples": samples,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "samples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

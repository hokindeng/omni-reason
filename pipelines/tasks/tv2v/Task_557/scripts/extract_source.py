#!/usr/bin/env python3
"""Extract Task 557 annotations and either Gate B or complete eligible frames."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import ARCHIVE_BYTES, ARCHIVE_NAME, SEQUENCES, SOURCE_FRAME_IDS  # noqa: E402
from src.pipeline.inventory import (  # noqa: E402
    canonical_sha256,
    enumerate_candidates,
    parse_annotations,
    sha256_file,
)


def required_members() -> tuple[str, ...]:
    """Return the fixed minimal Gate B member set."""
    members = ["MoCA/Annotations/annotations.csv"]
    members.extend(
        f"MoCA/JPEGImages/{sequence}/{frame_id:05d}.jpg"
        for sequence in SEQUENCES
        for frame_id in SOURCE_FRAME_IDS
    )
    return tuple(members)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scope", choices=("gate-b", "full"), default="gate-b")
    parser.add_argument("--delete-archive-after-extract", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.archive.name != ARCHIVE_NAME or args.archive.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("archive identity differs from the locked publisher response")
    if args.output_root.exists() or args.manifest.exists():
        raise FileExistsError("refusing to overwrite extraction output or manifest")
    args.output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{args.output_root.name}.", dir=args.output_root.parent))
    try:
        with zipfile.ZipFile(args.archive) as archive:
            available = set(archive.namelist())
            members = required_members()
            if args.scope == "full":
                annotation_member = "MoCA/Annotations/annotations.csv"
                annotation_path = temporary / annotation_member
                annotation_path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(annotation_member) as source, annotation_path.open("xb") as output:
                    shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
                candidates, _ = enumerate_candidates(parse_annotations(annotation_path))
                members = tuple(
                    [annotation_member]
                    + sorted(
                        {
                            f"MoCA/JPEGImages/{row['sequence']}/{frame['frame_id']:05d}.jpg"
                            for row in candidates
                            for frame in row["frames"]
                        }
                    )
                )
            missing = sorted(set(members) - available)
            if missing:
                raise ValueError(f"locked members missing from publisher archive: {missing}")
            for member in members:
                destination = temporary / member
                if destination.exists():
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open("xb") as output:
                    shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
        os.rename(temporary, args.output_root)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    rows = []
    for member in members:
        path = args.output_root / member
        rows.append({"relative_path": member, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {
        "schema_version": "task557-extraction-manifest/1",
        "scope": args.scope,
        "member_count": len(rows),
        "total_bytes": sum(row["bytes"] for row in rows),
        "members": rows,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if args.delete_archive_after_extract:
        args.archive.unlink()
    print(json.dumps({key: manifest[key] for key in ("member_count", "total_bytes", "manifest_sha256")}))


if __name__ == "__main__":
    main()

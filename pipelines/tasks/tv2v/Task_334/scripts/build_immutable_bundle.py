#!/usr/bin/env python3
"""Build a commit- and tree-bound Task_334 archive for approved private-repo compute."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import canonical_json, resolve_clean_commit  # noqa: E402
from src.pipeline.bundle import TASK_ROOT  # noqa: E402
from src.pipeline.config import TASK_NAME  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    args.output_directory.mkdir(parents=True, exist_ok=True)
    archive = args.output_directory / f"task334-code-{commit}.tar.gz"
    manifest_path = args.output_directory / f"task334-code-{commit}.manifest.json"
    if archive.exists() or manifest_path.exists():
        raise ValueError("immutable bundle output already exists")

    tree_output = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "ls-tree",
            "-r",
            "--full-tree",
            "-z",
            commit,
            "--",
            TASK_ROOT,
        ]
    )
    tree_records = []
    files = []
    prefix = f"{TASK_ROOT}/"
    for raw in tree_output.split(b"\0"):
        if not raw:
            continue
        header, path_bytes = raw.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split()
        path = path_bytes.decode("utf-8")
        tree_records.append(
            {"mode": mode, "type": object_type, "object": object_id, "path": path}
        )
        if object_type != "blob" or not path.startswith(prefix):
            raise ValueError("Task_334 tree contains an unexpected non-blob record")
        local = REPOSITORY_ROOT / path
        files.append(
            {
                "path": path.removeprefix(prefix),
                "mode": mode,
                "bytes": local.stat().st_size,
                "sha256": sha256(local),
            }
        )
    task_tree_sha256 = hashlib.sha256(canonical_json(tree_records)).hexdigest()
    subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "archive",
            "--format=tar.gz",
            "--prefix=repo/",
            f"--output={archive}",
            commit,
            TASK_ROOT,
        ],
        check=True,
    )
    manifest = {
        "schema": "task334-immutable-code-bundle-v1",
        "task_name": TASK_NAME,
        "task_root": TASK_ROOT,
        "code_commit": commit,
        "task_tree_sha256": task_tree_sha256,
        "archive_name": archive.name,
        "archive_sha256": sha256(archive),
        "files": files,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.chmod(manifest_path, 0o644)
    print(
        f"Task_334 immutable bundle created: commit={commit} "
        f"tree={task_tree_sha256} archive_sha256={manifest['archive_sha256']}"
    )


if __name__ == "__main__":
    main()

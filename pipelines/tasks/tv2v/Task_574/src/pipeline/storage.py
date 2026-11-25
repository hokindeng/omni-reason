"""Task-local clean-run, create-only publication and complete resume receipts."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
from pathlib import Path

from core.base import resolve_clean_commit, validate_metadata


def json_bytes(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def atomic_create(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def publish_directory(staging, destination):
    # Linux renameat2(RENAME_NOREPLACE) rejects even an existing empty directory.
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(staging), -100, os.fsencode(destination), 1) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(destination))


def inventory(root):
    root = Path(root)
    result = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink in inventory")
        if path.is_file():
            result.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    return result


def tree_digest(root):
    # Explicitly ignore runtime Python caches, never task source or test files.
    entries = [
        x
        for x in inventory(root)
        if "__pycache__" not in Path(x["path"]).parts and not x["path"].endswith(".pyc")
    ]
    return hashlib.sha256(json_bytes(entries)).hexdigest()


def clean_identity(task_root):
    repo = subprocess.check_output(
        ["git", "-C", str(task_root), "rev-parse", "--show-toplevel"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", repo, "status", "--porcelain", "--untracked-files=all"], text=True
    )
    if status:
        raise ValueError("formal generation requires a completely clean exact checkout")
    commit = resolve_clean_commit(repo)
    task_path = Path(task_root).resolve().relative_to(Path(repo).resolve()).as_posix()
    # Canonical tree-record algorithm shared with trusted tv2v_stage.git_tree_digest.
    git_tree = subprocess.check_output(
        [
            "git",
            "-C",
            repo,
            "ls-tree",
            "-r",
            "--full-tree",
            "-z",
            commit,
            "--",
            task_path,
        ]
    )
    if not git_tree:
        raise ValueError("task is absent from the exact commit")
    records = []
    for raw in git_tree.split(b"\0"):
        if not raw:
            continue
        header, path = raw.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split()
        records.append(
            {
                "mode": mode,
                "type": object_type,
                "object": object_id,
                "path": path.decode("utf-8"),
            }
        )
    canonical = json.dumps(
        records, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return {
        "commit": commit,
        "task_tree_sha256": hashlib.sha256(canonical).hexdigest(),
        "clean_checkout_verified": True,
    }


def verify_resume(sample_root, receipt_path, run_identity, expected_commit):
    receipt_path = Path(receipt_path)
    if not receipt_path.is_file() or receipt_path.is_symlink():
        raise ValueError("existing sample has no complete immutable receipt")
    receipt = json.loads(receipt_path.read_text())
    if receipt["run_identity"] != run_identity:
        raise ValueError("resume run identity differs")
    validate_sample_directory(sample_root, expected_commit=expected_commit)
    if receipt["objects"] != inventory(sample_root):
        raise ValueError("existing payload byte drift; refusing overwrite")
    return receipt


def validate_sample_directory(root, expected_commit):
    root = Path(root)
    names = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    if root.is_symlink() or {p.name for p in root.iterdir()} != names:
        raise ValueError("exact four-file sample contract violated")
    if any(
        not p.is_file() or p.is_symlink() or p.stat().st_size == 0
        for p in root.iterdir()
    ):
        raise ValueError("empty or non-regular sample member")
    metadata = json.loads((root / "metadata.json").read_text())
    validate_metadata(
        metadata, sample_id=root.name, expected_commit=expected_commit, require_1_2=True
    )
    if not (root / "prompt.txt").read_text(encoding="utf-8").strip():
        raise ValueError("empty prompt")
    return {
        "four_file_contract": True,
        "metadata_1_2": True,
        "pipeline_commit": expected_commit,
    }

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline.full_design import validate_full_census  # noqa: E402


def checked_output(command: list[str], cwd: Path | None = None) -> str:
    return subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def require_clean_commit(expected: str) -> None:
    if checked_output(["git", "rev-parse", "HEAD"], REPOSITORY) != expected:
        raise ValueError("worker checkout does not match the frozen pipeline commit")
    if checked_output(["git", "status", "--porcelain"], REPOSITORY):
        raise ValueError("worker checkout is not clean")


def wait_for_download(raw_root: Path, source_lock: dict[str, object], unit: str, poll_seconds: int) -> None:
    objects = source_lock["gcs_objects"]
    assert isinstance(objects, list)
    while True:
        complete = 0
        complete_bytes = 0
        for item in objects:
            path = raw_root / item["path"]
            if path.is_file() and path.stat().st_size == item["bytes"]:
                complete += 1
                complete_bytes += item["bytes"]
        print(json.dumps({"download_objects": complete, "download_total": len(objects), "download_bytes": complete_bytes}), flush=True)
        if complete == len(objects):
            return
        status = subprocess.run(["systemctl", "is-active", unit], capture_output=True, text=True).stdout.strip()
        if status not in {"active", "activating"}:
            raise RuntimeError(f"download unit stopped before source completion: {status}")
        time.sleep(poll_seconds)


def run_create_only(output: Path, command: list[str]) -> dict[str, object]:
    if output.exists():
        print(json.dumps({"resume_artifact": str(output)}), flush=True)
    else:
        print(json.dumps({"run": command}), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        if not output.is_file():
            raise RuntimeError(f"stage did not create expected artifact: {output}")
    value = json.loads(output.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"control artifact is not an object: {output}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--clip-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--download-unit", default="task383-droid-download")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    require_clean_commit(args.pipeline_commit)
    args.control_root.mkdir(parents=True, exist_ok=True)
    source_lock_path = ROOT / "design" / "2026-09-02_full-source-lock.json"
    source_lock = json.loads(source_lock_path.read_text(encoding="utf-8"))
    wait_for_download(args.raw_root, source_lock, args.download_unit, args.poll_seconds)

    python = sys.executable
    source_verification = args.control_root / "source-verification.json"
    census = args.control_root / "full-census.json"
    clips = args.control_root / "clip-extraction.json"
    generation = args.control_root / "local-generation.json"
    audit = args.control_root / "full-audit.json"
    source_value = run_create_only(source_verification, [
        python, "scripts/verify_full_source.py", "--source-lock", str(source_lock_path),
        "--raw-root", str(args.raw_root), "--workers", "8", "--output", str(source_verification),
    ])
    if (
        source_value.get("schema_version") != "rv2v-task383-full-local-source-verification/1"
        or source_value.get("source_lock_digest") != source_lock["source_lock_digest"]
        or source_value.get("status") != "PASS"
        or source_value.get("object_count") != source_lock["gcs_object_count"]
        or source_value.get("total_bytes") != source_lock["gcs_total_bytes"]
    ):
        raise ValueError("resumed source verification identity drift")
    census_value = run_create_only(census, [
        python, "scripts/build_full_census.py", "--source-lock", str(source_lock_path),
        "--source-verification", str(source_verification), "--cache-root", str(args.cache_root),
        "--raw-root", str(args.raw_root), "--output", str(census),
    ])
    validate_full_census(census_value)
    if census_value["source_lock_digest"] != source_lock["source_lock_digest"]:
        raise ValueError("resumed census source identity drift")
    clips_value = run_create_only(clips, [
        python, "scripts/generate_full.py", "--phase", "clips", "--raw-root", str(args.raw_root),
        "--census", str(census), "--clip-root", str(args.clip_root),
        "--pipeline-commit", args.pipeline_commit, "--workers", str(args.workers), "--manifest", str(clips),
    ])
    if (
        clips_value.get("schema_version") != "rv2v-task383-full-clip-extraction/1"
        or clips_value.get("pipeline_commit") != args.pipeline_commit
        or clips_value.get("census_digest") != census_value["census_digest"]
        or clips_value.get("episode_count") != census_value["episode_count"]
    ):
        raise ValueError("resumed clip extraction identity drift")
    generation_value = run_create_only(generation, [
        python, "scripts/generate_full.py", "--phase", "samples", "--raw-root", str(args.raw_root),
        "--census", str(census), "--clip-root", str(args.clip_root), "--output-root", str(args.output_root),
        "--pipeline-commit", args.pipeline_commit, "--workers", str(args.workers), "--manifest", str(generation),
    ])
    if (
        generation_value.get("schema_version") != "rv2v-task383-full-local-generation/1"
        or generation_value.get("pipeline_commit") != args.pipeline_commit
        or generation_value.get("census_digest") != census_value["census_digest"]
        or generation_value.get("sample_count") != census_value["sample_count"]
    ):
        raise ValueError("resumed local generation identity drift")
    audit_value = run_create_only(audit, [
        python, "scripts/audit_full.py", "--full-root", str(args.output_root), "--census", str(census),
        "--pipeline-commit", args.pipeline_commit, "--workers", str(args.workers), "--output", str(audit),
    ])
    if (
        audit_value.get("schema_version") != "rv2v-task383-full-audit/1"
        or audit_value.get("pipeline_commit") != args.pipeline_commit
        or audit_value.get("census_digest") != census_value["census_digest"]
        or audit_value.get("sample_count") != census_value["sample_count"]
        or audit_value.get("status") != "PASS"
    ):
        raise ValueError("resumed Full audit identity drift")
    print(json.dumps({"status": "PASS", "full_audit": str(audit)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

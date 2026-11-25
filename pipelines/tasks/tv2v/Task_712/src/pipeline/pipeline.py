"""Deterministic local generation from completely audited retained Raw."""

import json
import hashlib
import os
import subprocess
import platform
from importlib.metadata import version
import shutil
import tempfile
from pathlib import Path
from core.base import compute_sample_fingerprint, resolve_clean_commit
from core.artifacts import validate_sample
from . import raw_census as raw
from .config import (
    TASK_ID,
    TASK_NAME,
    VERSION,
    RAW_PREFIX,
    BUCKET,
    PROMPT,
    WIDTH,
    HEIGHT,
    FPS,
    FRAMES,
    sample_id,
)
from .video import encode, verify_pixels


def ordered_candidates(candidates, num_samples=None):
    if num_samples is not None and (isinstance(num_samples, bool) or num_samples <= 0):
        raise ValueError("--num-samples must be positive")
    ordered = sorted(candidates, key=lambda c: (c["source_id"], c["segment_start"]))
    if len({sample_id(c) for c in ordered}) != len(ordered):
        raise ValueError("Duplicate candidate IDs")
    return ordered if num_samples is None else ordered[:num_samples]


def accepted_candidates(candidates, census, raw_digest, gate_b=False):
    if (
        census.get("schema_version") != "task712-source-census/1"
        or census.get("raw_inventory_sha256") != raw_digest
    ):
        raise ValueError("Source census does not bind this Raw inventory")
    if census.get("source_census_code_sha256") != raw.digest(Path(raw.__file__)):
        raise ValueError("Source census audit code differs from current producer")
    records = census.get("results", [])
    results = {r["sample_id"]: r for r in records}
    frozen_ids = {sample_id(c) for c in candidates}
    if census.get("candidate_count") != 558 or len(results) != len(records):
        raise ValueError("Census candidate count or unique identities differ")
    if gate_b:
        if (
            census.get("audited_scope") != "gate-b"
            or not set(results).issubset(frozen_ids)
            or census.get("audited_candidate_count") != len(records)
            or census.get("full_corpus_audited") is not False
            or census.get("capacity_pass") is not False
        ):
            raise ValueError("Gate B subset census scope differs")
    elif len(records) != 558 or set(results) != frozen_ids:
        raise ValueError("Census must cover every candidate")
    if any(r.get("status") not in ("accepted", "excluded") for r in records):
        raise ValueError("Unknown census result status")
    accepted = [
        c
        for c in candidates
        if sample_id(c) in results and results[sample_id(c)]["status"] == "accepted"
    ]
    valid = (
        (
            len({c["source_id"] for c in accepted}) >= 8
            and census.get("gate_b_sample_pass") is True
        )
        if gate_b
        else (len(accepted) >= 500 and census.get("capacity_pass") is True)
    )
    if (
        not valid
        or census.get("accepted_count") != len(accepted)
        or census.get("near_duplicate_signature_groups")
    ):
        raise ValueError(
            "Gate B requires eight complete distinct-source groups; Full requires >=500; duplicate flags must be resolved"
        )
    hashes = [results[sample_id(c)]["target_content_sha256"] for c in accepted]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate clean sequences in accepted census")
    for c in accepted:
        r = results[sample_id(c)]
        if (
            r["source_id"] != c["source_id"]
            or r["segment_start"] != c["segment_start"]
            or r["num_frames"] != FRAMES
        ):
            raise ValueError("Census source window mismatch")
        for role in ("input", "target"):
            members = [m for m in r["members"] if m["role"] == role]
            if [m["name"] for m in members] != c[role + "_paths"]:
                raise ValueError("Census frame order mismatch")
            if (
                hashlib.sha256(
                    "".join(m["pixel_sha256"] for m in members).encode()
                ).hexdigest()
                != r[role + "_content_sha256"]
            ):
                raise ValueError("Census whole-sequence identity mismatch")
    return accepted, results


def select_gate_b(accepted, records):
    """Eight deterministic metric extremes, each from a different source."""
    chosen = []
    used_sources = set()
    reasons = []
    for metric in ("brightness", "low_frequency_pair_mse", "motion", "detail"):
        for high in (False, True):
            ordered = sorted(
                accepted,
                key=lambda c: (
                    (-1 if high else 1) * records[sample_id(c)][metric],
                    sample_id(c),
                ),
            )
            c = next((c for c in ordered if c["source_id"] not in used_sources), None)
            if c is None:
                raise ValueError("Eight distinct-source Gate B strata unavailable")
            chosen.append(c)
            used_sources.add(c["source_id"])
            reasons.append(
                {
                    "sample_id": sample_id(c),
                    "metric": metric,
                    "extreme": "high" if high else "low",
                    "value": records[sample_id(c)][metric],
                }
            )
    return chosen, reasons


def metadata_for(c, record, commit, inventory_file="raw-inventory.json"):
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id(c),
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "PVDD",
            "split": "official_sRGB_train",
            "sample_id": f"{c['source_id']}_frame{c['segment_start']}",
            "uri": f"s3://{BUCKET}/{RAW_PREFIX}sRGB_training/",
        },
        "media": {
            role: {
                "file": f"{role}_video.mp4",
                "width": WIDTH,
                "height": HEIGHT,
                "fps": FPS,
                "num_frames": FRAMES,
            }
            for role in ("input", "target")
        },
        "pipeline": {"name": TASK_NAME, "version": VERSION, "commit": commit},
        "optional": {
            "source_video_id": c["source_id"],
            "segment_start_frame": c["segment_start"],
            "input_content_sha256": record["input_content_sha256"],
            "target_content_sha256": record["target_content_sha256"],
        },
        "identity": {},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def member_hashes(record, role):
    return [m["pixel_sha256"] for m in record["members"] if m["role"] == role]


def generate_one(
    c,
    record,
    output,
    commit,
    expected_artifacts=None,
    inventory_file="raw-inventory.json",
):
    expected = metadata_for(c, record, commit, inventory_file)
    destination = output / sample_id(c)
    if destination.exists() or destination.is_symlink():
        if expected_artifacts is None:
            raise ValueError(
                "Existing sample requires its original artifact checkpoint"
            )
        audit = validate_sample(destination, expected, PROMPT, commit)
        if audit != expected_artifacts:
            raise ValueError("Existing sample bytes differ from original checkpoint")
        for role in ("input", "target"):
            verify_pixels(
                destination / f"{role}_video.mp4", member_hashes(record, role)
            )
        return {"sample_id": sample_id(c), "status": "skipped", "files": audit}
    with tempfile.TemporaryDirectory(prefix="pvdd-", dir=output.parent) as temp:
        staging = Path(temp)
        payload = staging / "payload"
        payload.mkdir()
        for role in ("input", "target"):
            frames = staging / role
            frames.mkdir()
            members = [m for m in record["members"] if m["role"] == role]
            for i, member in enumerate(members, 1):
                png = raw.read_png(member["name"])
                if hashlib.sha256(png).hexdigest() != member["png_sha256"]:
                    raise ValueError("Retained frame bytes differ from census")
                (frames / f"{i:02d}.png").write_bytes(png)
            encode(frames, payload / f"{role}_video.mp4")
            verify_pixels(payload / f"{role}_video.mp4", member_hashes(record, role))
        (payload / "prompt.txt").write_bytes(PROMPT.encode())
        (payload / "metadata.json").write_text(
            json.dumps(expected, ensure_ascii=False, indent=2) + "\n"
        )
        # Exclusive destination creation: collisions/partial outputs never overwrite.
        destination.mkdir(exist_ok=False)
        for source in payload.iterdir():
            with source.open("rb") as src, (destination / source.name).open(
                "xb"
            ) as dst:
                shutil.copyfileobj(src, dst)
    audit = validate_sample(destination, expected, PROMPT, commit)
    return {"sample_id": sample_id(c), "status": "generated", "files": audit}


def run(
    repository,
    raw_directory,
    provenance_directory,
    census_path,
    output,
    num_samples=None,
    gate_b=False,
):
    repository = repository.resolve()
    output = output.resolve()
    if output == repository or repository in output.parents:
        raise ValueError("Generated data must be outside the producing repository")
    commit = resolve_clean_commit(repository)
    candidates, raw_digest = raw.prepare(raw_directory, provenance_directory, gate_b)
    census = json.loads(census_path.read_text())
    accepted, records = accepted_candidates(candidates, census, raw_digest, gate_b)
    if gate_b and num_samples is not None:
        raise ValueError("Gate B strata and first-N selection are mutually exclusive")
    selected, selection = (
        select_gate_b(accepted, records)
        if gate_b
        else (ordered_candidates(accepted, num_samples), [])
    )
    output.mkdir(parents=True, exist_ok=True)
    state_path = output.parent / f".{output.name}.task712-state.json"
    lock_path = output.parent / f".{output.name}.task712-lock"
    runtime = {
        "python": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in (
                "numpy",
                "Pillow",
                "boto3",
                "botocore",
                "s3transfer",
                "jmespath",
                "python-dateutil",
                "urllib3",
                "six",
            )
        },
        "ffmpeg": subprocess.check_output(
            ["ffmpeg", "-version"], text=True
        ).splitlines()[0],
        "ffmpeg_binary_sha256": raw.digest(Path(shutil.which("ffmpeg"))),
        "requirements_lock_sha256": raw.digest(
            Path(__file__).resolve().parents[2] / "requirements.lock"
        ),
        "requirements_sha256": raw.digest(
            Path(__file__).resolve().parents[2] / "requirements.txt"
        ),
    }
    expected_dependencies = dict(
        line.strip().split("==")
        for line in (Path(__file__).resolve().parents[2] / "requirements.txt")
        .read_text()
        .splitlines()
        if line.strip()
    )
    if runtime["dependencies"] != expected_dependencies:
        raise ValueError("Installed dependencies differ from the pinned runtime")
    binding = {
        "commit": commit,
        "scope": "gate-b" if gate_b else "full",
        "raw_inventory_file": raw.inventory_name(gate_b),
        "raw_sha256": raw_digest,
        "census_sha256": raw.digest(census_path),
        "selection_strata": selection,
        "runtime": runtime,
    }
    # Exclusive local lock; crash leftovers require inspection rather than overwrite.
    with lock_path.open("x") as lock:
        lock.write(str(os.getpid()))
    try:
        if state_path.is_symlink():
            raise ValueError("Resume state cannot be a symlink")
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get("binding") != binding:
                raise ValueError("Resume producing/source/runtime identity differs")
        else:
            state = {"binding": binding, "samples": {}}
        observed = {p.name for p in output.iterdir()}
        if observed != set(state["samples"]):
            raise ValueError("Outputs and original resume checkpoint differ")
        results = []
        for c in selected:
            key = sample_id(c)
            result = generate_one(
                c,
                records[key],
                output,
                commit,
                state["samples"].get(key),
                raw.inventory_name(gate_b),
            )
            results.append(result)
            if result["status"] == "generated":
                state["samples"][key] = result["files"]
                fd, name = tempfile.mkstemp(prefix="checkpoint-", dir=state_path.parent)
                temporary = Path(name)
                try:
                    with os.fdopen(fd, "w") as f:
                        json.dump(state, f, indent=2)
                        f.write("\n")
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(temporary, state_path)
                finally:
                    temporary.unlink(missing_ok=True)
    finally:
        lock_path.unlink()
    return {
        "schema_version": "task712-local-generation-audit/1",
        "producing_commit": commit,
        "selection_strata": selection,
        "runtime": runtime,
        "source_inventory_sha256": raw_digest,
        "source_census_sha256": raw.digest(census_path),
        "sample_ids": [r["sample_id"] for r in results],
        "results": results,
        "limitations": [
            "Local generation only; not a sealed Generation Run Manifest or Stage PASS",
            "Publication requires privacy disposition, reproduction, S3 exact-version readback and official human media review",
        ],
    }

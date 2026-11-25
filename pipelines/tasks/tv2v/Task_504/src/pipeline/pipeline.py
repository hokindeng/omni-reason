"""Deterministic sample generation with external, crash-recoverable journals."""
import ctypes
import errno
import fcntl
import hashlib
from importlib import metadata as distributions
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from .config import CONFIG, TASK_CONFIG
from .render import audit, encode, overlay
from .source import SourceReader, canonical, load_selection, sha256

TASK_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = TASK_ROOT.parents[2]
FORMAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
PREVIEW_FILES = {"input.mp4", "target.mp4", "prompt.txt", "development.json"}
RUNTIME_PACKAGES = ("numpy", "opencv-python-headless", "boto3", "botocore",
                    "jmespath", "s3transfer", "python-dateutil", "six", "urllib3")


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def task_digest():
    return sha256(canonical([
        [p.relative_to(TASK_ROOT).as_posix(), file_digest(p)]
        for p in sorted(TASK_ROOT.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    ]))


def runtime_identity(ffmpeg, ffprobe):
    executables = {}
    for name, command in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)):
        resolved = shutil.which(command)
        if not resolved:
            raise ValueError(f"missing executable: {name}")
        executables[name] = file_digest(Path(resolved).resolve())
    return {
        "python": platform.python_version(),
        "packages": {name: distributions.version(name) for name in RUNTIME_PACKAGES},
        "binaries_sha256": executables,
        "dependency_lock_sha256": file_digest(TASK_ROOT / "requirements.txt"),
    }


def frames(reader, candidate, target):
    for record in candidate["frames"]:
        rgb, attention = reader.frame(record, CONFIG.width, CONFIG.height)
        yield overlay(rgb, attention, CONFIG) if target else rgb


def metadata(candidate, sample_id, commit):
    n = len(candidate["frames"])
    value = {
        "schema_version": "1.2", "sample_id": sample_id,
        "task": {"id": CONFIG.task_id, "name": CONFIG.task_name, "modality": "v2v"},
        "source": {"dataset": "DADA-2000", "split": candidate["split"],
                   "sample_id": candidate["clip"], "uri": candidate["source_uri"]},
        "media": {role: {"file": f"{role}_video.mp4", "width": CONFIG.width,
                         "height": CONFIG.height, "fps": float(CONFIG.fps),
                         "num_frames": n} for role in ("input", "target")},
        "pipeline": {"name": CONFIG.task_name, "version": CONFIG.version, "commit": commit},
        "optional": {"accident_category": int(candidate["clip"].split("/")[0]),
                     "source_frame_range_inclusive": candidate["window"],
                     "abnormal_frame_range_inclusive": candidate["abnormal_window"],
                     "impact_frame": candidate["impact_frame"],
                     "source_clip_has_collision": candidate["collision"],
                     "window_contains_collision": candidate["kind"] == "hazard" and candidate["collision"],
                     "window_kind": candidate["kind"], "source_group": candidate["source_group"],
                     "source_payload_sha256": candidate["source_payload_digest"],
                     "abnormal_onset_offset_frames": candidate["abnormal_window"][0] - candidate["window"][0]},
        "identity": {"sample_fingerprint": ""}
    }
    value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
    validate_metadata(value, sample_id=sample_id, expected_commit=commit, require_1_2=True)
    return value


def publish_no_replace(source, destination):
    """Linux atomic rename, explicitly refusing even an empty existing destination."""
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise RuntimeError("safe publication requires Linux renameat2")
    rename = libc.renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise ValueError("destination exists; overwrite refused")
        raise OSError(code, os.strerror(code), str(destination))


def write_json(path, value):
    """Create-only complete JSON publication; partial writes never become journals."""
    descriptor, name = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    publish_no_replace(Path(name), path)


def inventory(directory, expected_files):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("sample must be a real directory")
    if {p.name for p in directory.iterdir()} != expected_files:
        raise ValueError("existing sample is incomplete or contains extra files")
    result = {}
    for name in sorted(expected_files):
        p = directory / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size <= 0:
            raise ValueError("sample contains an empty, linked or nonregular file")
        result[name] = {"bytes": p.stat().st_size, "sha256": file_digest(p)}
    return result


def sample_name(candidate, ordinal, preview):
    return ("development-" + hashlib.sha256(candidate["key"].encode()).hexdigest()[:16]
            if preview else f"{CONFIG.task_id}_{CONFIG.task_name}_{ordinal:09d}")


def prepare_registry(out, identity):
    registry = out.parent / (out.name + ".audit")
    if registry.is_symlink():
        raise ValueError("journal directory cannot be a symlink")
    registry.mkdir(parents=True, exist_ok=True)
    binding = {"schema": "task504-run-binding/1", "identity": identity,
               "identity_sha256": sha256(canonical(identity))}
    with (registry / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = registry / "run.json"
        if p.is_symlink():
            raise ValueError("run binding cannot be a symlink")
        if p.exists():
            if json.loads(p.read_text()) != binding:
                raise ValueError("output run identity drift")
        else:
            write_json(p, binding)
    return registry, binding["identity_sha256"]


def verify_sample(directory, journal, reader, candidate, expected_metadata,
                  prompt, identity, run_digest, args):
    preview = args.preview
    expected_files = PREVIEW_FILES if preview else FORMAL_FILES
    media_names = ("input.mp4", "target.mp4") if preview else ("input_video.mp4", "target_video.mp4")
    if (journal.get("schema") != "task504-sample-journal/1"
            or journal.get("run_identity_sha256") != run_digest
            or journal.get("candidate_key") != candidate["key"]):
        raise ValueError("sample journal identity drift")
    if inventory(directory, expected_files) != journal.get("files"):
        raise ValueError("existing file bytes/SHA-256 differ from journal")
    if (directory / "prompt.txt").read_bytes() != prompt:
        raise ValueError("existing Prompt drift")
    if preview:
        retained = json.loads((directory / "development.json").read_text())
        if retained["run_identity"] != identity or retained["candidate_key"] != candidate["key"]:
            raise ValueError("existing development identity drift")
        if set(retained["video_sha256"]) != set(media_names):
            raise ValueError("development video identity inventory mismatch")
        if any(file_digest(directory / f) != digest for f, digest in retained["video_sha256"].items()):
            raise ValueError("existing video digest mismatch")
    else:
        retained = json.loads((directory / "metadata.json").read_text())
        validate_metadata(retained, sample_id=journal["sample_id"],
                          expected_commit=identity["producing_commit"], require_1_2=True)
        if retained != expected_metadata:
            raise ValueError("existing metadata differs from expected sample")
    observed = {}
    for filename, target in zip(media_names, (False, True)):
        observed[filename] = audit(directory / filename, frames(reader, candidate, target),
                                   CONFIG, args.ffmpeg, args.ffprobe)
    if observed != journal["media_audit"]:
        raise ValueError("existing decoded media audit differs from journal")
    return observed


def validate_full_population(selection):
    """Account for every frozen hazard and every skipped ranked control."""
    plan_record = TASK_CONFIG["source_population_plan"]
    if selection.get("population_plan_sha256") != plan_record["sha256"]:
        raise ValueError("Full selection is not bound to the frozen population plan")
    plan = json.loads(SourceReader().read({**plan_record, "s3_uri": plan_record["uri"]}))
    planned = {c["clip"]: c["window"] for c in plan["hazards"]}
    ranked_controls = plan["controls_ranked"]
    hazards = {c["clip"]: c["window"] for c in selection["candidates"] if c["kind"] == "hazard"}
    controls = {c["clip"] for c in selection["candidates"] if c["kind"] == "normal"}
    excluded = {"hazard": set(), "normal": set()}
    for item in selection.get("exclusions", []):
        kind, clip = item["kind"], item["clip"]
        if kind not in excluded or not isinstance(item.get("reason"), str) or not item["reason"].strip():
            raise ValueError("Full exclusion needs a kind, source clip and concrete reason")
        if clip in excluded[kind]:
            raise ValueError("duplicate Full exclusion")
        if clip not in (planned if kind == "hazard" else ranked_controls):
            raise ValueError("Full exclusion outside planned population")
        evidence = item.get("evidence")
        if not isinstance(evidence, dict):
            raise ValueError("Full exclusion lacks immutable audit evidence")
        # Read/hash the declared Raw evidence rather than trusting its filename.
        if not evidence.get("uri", "").startswith(TASK_CONFIG["source"]["raw_prefix"]):
            raise ValueError("Full exclusion evidence outside Task Raw")
        SourceReader().read({**evidence, "s3_uri": evidence["uri"]})
        excluded[kind].add(clip)
    if set(hazards) & excluded["hazard"] or controls & excluded["normal"]:
        raise ValueError("accepted Full candidate is also excluded")
    if set(hazards) | excluded["hazard"] != set(planned):
        raise ValueError("Full hazard population is incomplete or contains extra sources")
    if any(window != planned[clip] for clip, window in hazards.items()):
        raise ValueError("Full hazard window differs from frozen plan")
    quota = (len(hazards) + 4) // 9
    eligible_controls = [clip for clip in ranked_controls if clip not in excluded["normal"]]
    if len(eligible_controls) < quota or controls != set(eligible_controls[:quota]):
        raise ValueError("Full control population differs from frozen ranked quota")


def run(args):
    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    if args.stage not in ("validation", "full"):
        raise ValueError("unknown generation stage")
    selection = load_selection(args.source_manifest, args.manifest_sha256,
                               getattr(args, "manifest_version_id", None))
    preview = args.preview
    commit = None
    if not preview:
        task_config = TASK_CONFIG
        if not task_config["formal_generation_enabled"]:
            raise ValueError("formal generation disabled: source/task contract remains incomplete")
        if (selection.get("schema") != "task504-source-selection/2"
                or selection.get("machine_source_review_complete") is not True
                or selection.get("source_group_audit_complete") is not True):
            raise ValueError("Owner Agent source/group audit incomplete")
        if any(c["kind"] == "hazard" and c["abnormal_window"][0] - c["window"][0] < CONFIG.pre_abnormal_frames for c in selection["candidates"]):
            raise ValueError("formal hazard window lacks the complete pre-abnormal context")
        if any(c["kind"] == "normal_candidate" for c in selection["candidates"]):
            raise ValueError("unconfirmed normal candidates cannot be formal samples")
        if args.stage == "full" and selection.get("scope") != "full-audited":
            raise ValueError("Full requires a complete audited source population")
        if args.stage == "full":
            hazard_count = sum(c["kind"] == "hazard" for c in selection["candidates"])
            normal_count = sum(c["kind"] == "normal" for c in selection["candidates"])
            if normal_count != (hazard_count + 4) // 9:
                raise ValueError("Full control quota differs from frozen deterministic rule")
            validate_full_population(selection)
        elif args.manifest_sha256 != TASK_CONFIG["source_selection"]["sha256"]:
            raise ValueError("Validation must use the frozen qualified source selection")
        commit = resolve_clean_commit(REPOSITORY)
    elif args.stage == "full":
        raise ValueError("a development preview cannot be Full")
    candidates = selection["candidates"][:args.num_samples]
    encoder_version = subprocess.run([args.ffmpeg, "-version"], check=True,
                                    capture_output=True, text=True).stdout.splitlines()[0]
    identity = {"task_tree_sha256": task_digest(), "config_sha256": CONFIG.digest(),
                "selection_sha256": args.manifest_sha256, "encoder": encoder_version,
                "runtime": runtime_identity(args.ffmpeg, args.ffprobe),
                "producing_commit": commit, "mode": "development" if preview else args.stage}
    if not preview:
        expected_binaries = {name: TASK_CONFIG["runtime"]["files"][name]["sha256"]
                             for name in ("ffmpeg", "ffprobe")}
        if identity["runtime"]["binaries_sha256"] != expected_binaries:
            raise ValueError("formal runtime differs from frozen binary hashes")
    out = Path(args.output).resolve()
    if out.is_relative_to(REPOSITORY):
        raise ValueError("generated data must stay outside the repository")
    all_names = {sample_name(c, n, preview) for n, c in enumerate(selection["candidates"], 1)}
    if out.exists() and (not out.is_dir() or any(
            not p.name.startswith(".") and p.name not in all_names for p in out.iterdir())):
        raise ValueError("unexpected output-root inventory")
    out.mkdir(parents=True, exist_ok=True)
    registry, run_digest = prepare_registry(out, identity)
    reader = SourceReader(args.source_root)
    prompt = (TASK_ROOT / "prompt.txt").read_bytes()
    results = []
    for ordinal, candidate in enumerate(candidates, 1):
        if task_digest() != identity["task_tree_sha256"]:
            raise ValueError("task changed during generation")
        if not preview and resolve_clean_commit(REPOSITORY) != commit:
            raise ValueError("producing commit changed during generation")
        name = sample_name(candidate, ordinal, preview)
        dest = out / name
        journal_path = registry / (name + ".json")
        with (registry / (name + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            expected_files = PREVIEW_FILES if preview else FORMAL_FILES
            media_names = ("input.mp4", "target.mp4") if preview else ("input_video.mp4", "target_video.mp4")
            expected_metadata = None if preview else metadata(candidate, name, commit)
            if journal_path.is_symlink():
                raise ValueError("sample journal cannot be a symlink")
            journal = json.loads(journal_path.read_text()) if journal_path.exists() else None
            if journal is not None and journal.get("sample_id") != name:
                raise ValueError("sample journal ID mismatch")
            if dest.exists() or dest.is_symlink():
                if journal is None:
                    raise ValueError("existing sample lacks immutable hash journal")
                verify_sample(dest, journal, reader, candidate, expected_metadata,
                              prompt, identity, run_digest, args)
                status = "SKIPPED_VERIFIED"
            elif journal is not None:
                # A journal is persisted before rename; recover only one complete matching stage.
                matching = []
                for staging in sorted(out.glob("." + name + "-*")):
                    try:
                        if inventory(staging, expected_files) == journal.get("files"):
                            matching.append(staging)
                    except ValueError:
                        continue
                if len(matching) != 1:
                    raise ValueError("prepared journal requires exactly one intact staging directory")
                verify_sample(matching[0], journal, reader, candidate, expected_metadata,
                              prompt, identity, run_digest, args)
                publish_no_replace(matching[0], dest)
                status = "RECOVERED_VERIFIED"
            else:
                temporary = Path(tempfile.mkdtemp(prefix="." + name + "-", dir=out))
                audits = {}
                for filename, target in zip(media_names, (False, True)):
                    encode(temporary / filename, frames(reader, candidate, target), CONFIG, args.ffmpeg)
                    audits[filename] = audit(temporary / filename, frames(reader, candidate, target),
                                             CONFIG, args.ffmpeg, args.ffprobe)
                with (temporary / "prompt.txt").open("xb") as stream:
                    stream.write(prompt)
                if preview:
                    document = {"status": "DEVELOPMENT_ONLY_NOT_GATE_EVIDENCE",
                                "candidate_key": candidate["key"], "source_clip": candidate["clip"],
                                "source_frame_range_inclusive": candidate["window"],
                                "source_payload_sha256": candidate["source_payload_digest"],
                                "run_identity": identity, "media_audit": audits,
                                "video_sha256": {f: file_digest(temporary / f) for f in media_names}}
                    report_name = "development.json"
                else:
                    document, report_name = expected_metadata, "metadata.json"
                write_json(temporary / report_name, document)
                contents = inventory(temporary, expected_files)
                if task_digest() != identity["task_tree_sha256"]:
                    raise ValueError("task changed during generation")
                journal = {"schema": "task504-sample-journal/1", "sample_id": name,
                           "run_identity_sha256": run_digest, "candidate_key": candidate["key"],
                           "files": contents, "media_audit": audits}
                write_json(journal_path, journal)
                publish_no_replace(temporary, dest)
                status = "GENERATED"
            results.append({"directory": name, "status": status, "audit": journal["media_audit"]})
            print(f"{status} {ordinal}/{len(candidates)} {candidate['key']}", file=sys.stderr, flush=True)
    if task_digest() != identity["task_tree_sha256"]:
        raise ValueError("task changed during generation")
    if runtime_identity(args.ffmpeg, args.ffprobe) != identity["runtime"]:
        raise ValueError("runtime changed during generation")
    return {"mode": "development" if preview else args.stage, "formal": not preview,
            "selected": len(candidates), "run_identity": identity,
            "run_identity_sha256": run_digest, "results": results}

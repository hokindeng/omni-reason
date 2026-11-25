"""Deterministic local Raw-to-four-file pipeline for Task 40."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

TASK_ID = "Task_40"
TASK_NAME = "metamorphic_timelapse_prediction"
TASK_SAMPLE_PREFIX = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = "task40_metamorphic_timelapse_prediction"
PIPELINE_VERSION = "2.0.0"
CANDIDATE_PLAN_SCHEMA = "task40-candidate-disposition-plan/1.1.0"
CANDIDATE_PLAN_VERSION = "task40-v2-81-plus-81-owner-remediated/1.0.0"
CANDIDATE_PLAN_SHA256 = "62239f716c54f1dad690a41522056fcd7ff56af429aa222cb1f852f8321f7dfc"
OWNER_REMEDIATION_SHA256 = "eac902c2da90fe5833a6414a8fc9693456f1d44d15cd7d8b03e61e4b2d17eb98"
GENERIC_PROMPT = "Continue this same time-lapse scene through the immediately following 81 frames of the transformation."
CONSTRUCTION_PROMPT = (
    "Continue this same construction time-lapse through the immediately following stage "
    "toward {end_state}."
)
WINDOW_FRAMES = 81
BLOCK_FRAMES = 162
STRIDE_FRAMES = 81
MAX_WINDOWS_PER_SOURCE = 8
VISIBLE_CHANGE_SSIM_MAX_EXCLUSIVE = 0.98
FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
TOP_LEVEL_ORDER = ("schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity")
TASK_ORDER = ("id", "name", "modality")
SOURCE_ORDER = ("dataset", "split", "sample_id", "uri")
MEDIA_ORDER = ("input", "target")
MEDIA_STREAM_ORDER = ("file", "width", "height", "fps", "num_frames")
PIPELINE_ORDER = ("name", "version", "commit")


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, check=True, text=True, capture_output=True)


def probe(path: Path) -> dict:
    return json.loads(run("ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)).stdout)


def video_stream(data: dict) -> dict:
    streams = [s for s in data["streams"] if s["codec_type"] == "video"]
    if len(streams) != 1:
        raise ValueError("expected exactly one video stream")
    return streams[0]


def fingerprint(task: dict, source: dict, optional: dict) -> str:
    value = {"task": task, "source": source, "optional": optional}
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_window(source: Path, output: Path, start_frame: int) -> None:
    command = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
               "-map", "0:v:0", "-an",
               "-vf", f"select='between(n,{start_frame},{start_frame + WINDOW_FRAMES - 1})',setpts=N/FRAME_RATE/TB",
               "-frames:v", str(WINDOW_FRAMES)]
    command += ["-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "18",
                "-preset", "medium", "-x264-params", "keyint=1", "-movflags", "+faststart",
                "-map_metadata", "-1", str(output)]
    run(*command)


def candidate_rows(ledger: Path) -> list[dict]:
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    return sorted(
        (r for r in rows if r["final_temporal_class"] == "continuous"),
        key=lambda r: r["raw_key"].encode(),
    )


def construction_policy(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "task40-construction-prompt-policy/1.0.0":
        raise ValueError("unsupported construction prompt policy")
    entries = payload.get("entries")
    if not isinstance(entries, dict):
        raise ValueError("construction prompt policy entries must be an object")
    for video_id, entry in entries.items():
        if entry.get("disposition") not in {"prompt", "exclude"}:
            raise ValueError(f"{video_id}: invalid construction disposition")
        if entry["disposition"] == "prompt" and not entry.get("end_state"):
            raise ValueError(f"{video_id}: prompt disposition requires end_state")
        if entry["disposition"] == "exclude" and not entry.get("exclusion_reason"):
            raise ValueError(f"{video_id}: exclude disposition requires exclusion_reason")
    return entries


def prompt_for_row(row: dict, policy: dict[str, dict]) -> tuple[str, dict] | None:
    entry = policy.get(row["video_id"])
    if entry is None:
        return GENERIC_PROMPT, {"kind": "generic"}
    if entry["disposition"] == "exclude":
        return None
    end_state = entry["end_state"].strip()
    return CONSTRUCTION_PROMPT.format(end_state=end_state), {
        "kind": "source_grounded_construction_next_stage",
        "authoritative_source_end_state": end_state,
        "policy_source": "2026-07-26_task40-construction-prompt-policy.json",
    }


def sample_id(index: int) -> str:
    return f"{TASK_SAMPLE_PREFIX}_{index + 1:09d}"


def uniform_capped_starts(frame_count: int) -> list[int]:
    starts = list(range(0, frame_count - BLOCK_FRAMES + 1, STRIDE_FRAMES))
    if len(starts) <= MAX_WINDOWS_PER_SOURCE:
        return starts
    return [
        starts[int((i * (len(starts) - 1) / (MAX_WINDOWS_PER_SOURCE - 1)) + 0.5)]
        for i in range(MAX_WINDOWS_PER_SOURCE)
    ]


def endpoint_ssim(input_path: Path, target_path: Path) -> float:
    result = run(
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "info",
        "-i", str(input_path), "-i", str(target_path),
        "-lavfi",
        f"[0:v]select='eq(n,{WINDOW_FRAMES - 1})'[a];"
        f"[1:v]select='eq(n,{WINDOW_FRAMES - 1})'[b];[a][b]ssim",
        "-f", "null", "-",
    )
    return float(result.stderr.rsplit("All:", 1)[1].split()[0])


def source_endpoint_ssim(source: Path, start: int) -> float:
    input_end = start + WINDOW_FRAMES - 1
    target_end = start + BLOCK_FRAMES - 1
    result = run(
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "info", "-i", str(source),
        "-lavfi",
        f"[0:v]split=2[x][y];"
        f"[x]select='eq(n,{input_end})',setpts=PTS-STARTPTS[a];"
        f"[y]select='eq(n,{target_end})',setpts=PTS-STARTPTS[b];[a][b]ssim",
        "-f", "null", "-",
    )
    return float(result.stderr.rsplit("All:", 1)[1].split()[0])


def load_candidate_plan(path: Path, ledger: Path, policy: Path) -> dict:
    payload_bytes = path.read_bytes()
    actual_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    if actual_sha256 != CANDIDATE_PLAN_SHA256:
        raise ValueError(
            f"candidate plan SHA-256 mismatch: expected {CANDIDATE_PLAN_SHA256}, got {actual_sha256}"
        )
    plan = json.loads(payload_bytes)
    if plan.get("schema_version") != CANDIDATE_PLAN_SCHEMA:
        raise ValueError("unsupported candidate plan schema")
    if plan.get("plan_version") != CANDIDATE_PLAN_VERSION:
        raise ValueError("unsupported candidate plan version")
    inputs = plan.get("inputs")
    expected_inputs = {
        "ledger_sha256": file_sha256(ledger),
        "construction_policy_sha256": file_sha256(policy),
        "window_frames": WINDOW_FRAMES,
        "block_frames": BLOCK_FRAMES,
        "stride_frames": STRIDE_FRAMES,
        "max_windows_per_source": MAX_WINDOWS_PER_SOURCE,
        "visible_change_ssim_max_exclusive": VISIBLE_CHANGE_SSIM_MAX_EXCLUSIVE,
        "owner_remediation_sha256": OWNER_REMEDIATION_SHA256,
    }
    if inputs != expected_inputs:
        raise ValueError("candidate plan input identity mismatch")
    candidates = plan.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("candidate plan candidates must be a list")
    accepted = []
    allowed = {
        "accepted",
        "rejected_encoded_ssim",
        "rejected_owner_media",
        "rejected_source_ssim",
    }
    for ordinal, entry in enumerate(candidates):
        if entry.get("candidate_ordinal") != ordinal:
            raise ValueError("candidate plan ordinal mismatch")
        if entry.get("disposition") not in allowed:
            raise ValueError("candidate plan disposition mismatch")
        if entry["disposition"] == "accepted":
            expected_id = sample_id(len(accepted))
            if entry.get("sample_id") != expected_id:
                raise ValueError("candidate plan accepted sample ID mismatch")
            if entry.get("sample_fingerprint") is not None:
                raise ValueError("accepted candidate carries a stale historical fingerprint")
            accepted.append(entry)
        elif entry.get("sample_id") is not None or entry.get("sample_fingerprint") is not None:
            raise ValueError("rejected candidate carries accepted identity")
    summary = plan.get("summary")
    dispositions = {
        disposition: sum(entry["disposition"] == disposition for entry in candidates)
        for disposition in sorted(allowed)
    }
    expected_summary = {
        "candidate_count": len(candidates),
        "accepted_count": len(accepted),
        "source_disposition_count": len(plan.get("source_dispositions", [])),
        "disposition_counts": dispositions,
    }
    if summary != expected_summary:
        raise ValueError("candidate plan summary mismatch")
    return plan


def generate(args: argparse.Namespace) -> None:
    plan = load_candidate_plan(args.candidate_plan, args.ledger, args.construction_policy)
    if args.max_output_per_source != MAX_WINDOWS_PER_SOURCE:
        raise ValueError("candidate plan is frozen to max-output-per-source=8")
    if len(args.pipeline_commit) != 40 or any(c not in "0123456789abcdef" for c in args.pipeline_commit):
        raise ValueError("pipeline commit must be a full lowercase Git SHA")
    rows = candidate_rows(args.ledger)
    rows_by_key = {row["raw_key"]: row for row in rows}
    policy = construction_policy(args.construction_policy)
    args.output.mkdir(parents=True, exist_ok=True)
    accepted = [entry for entry in plan["candidates"] if entry["disposition"] == "accepted"]
    selected_ids = set(args.sample_ids or [])
    if selected_ids:
        unknown = selected_ids - {entry["sample_id"] for entry in accepted}
        if unknown:
            raise ValueError(f"unknown sample IDs: {sorted(unknown)}")
    for index, entry in enumerate(accepted):
        if args.num_samples is not None and index >= args.num_samples:
            break
        if selected_ids and entry["sample_id"] not in selected_ids:
            continue
        row = rows_by_key.get(entry["raw_key"])
        if row is None or row["video_id"] != entry["video_id"] or row["etag"] != entry["source_etag"]:
            raise ValueError("candidate plan source identity mismatch")
        prompt_record = prompt_for_row(row, policy)
        if prompt_record is None:
            raise ValueError("accepted candidate is excluded by construction policy")
        prompt, prompt_policy = prompt_record
        source = args.raw_root / row["raw_key"].split("/video_mp4/", 1)[1]
        start = entry["start_frame"]
        identifier = entry["sample_id"]
        sample = args.output / identifier
        input_range = entry["input_frame_range"]
        target_range = entry["target_frame_range"]
        if sample.exists():
            verify_sample(
                sample,
                expected_source_id=row["video_id"],
                expected_prompt=prompt,
                expected_ranges=(input_range, target_range),
            )
            continue
        temp = args.output / f".{identifier}.tmp"
        temp.mkdir()
        encode_window(source, temp / "input_video.mp4", start)
        encode_window(source, temp / "target_video.mp4", start + WINDOW_FRAMES)
        source_change_ssim = source_endpoint_ssim(source, start)
        change_ssim = endpoint_ssim(temp / "input_video.mp4", temp / "target_video.mp4")
        if (
            abs(source_change_ssim - entry["source_endpoint_ssim"]) > 1e-6
            or abs(change_ssim - entry["encoded_endpoint_ssim"]) > 1e-6
            or source_change_ssim >= VISIBLE_CHANGE_SSIM_MAX_EXCLUSIVE
            or change_ssim >= VISIBLE_CHANGE_SSIM_MAX_EXCLUSIVE
        ):
            raise ValueError("accepted candidate no longer matches frozen disposition")
        (temp / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        task_record = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
        source_record = {
            "dataset": "ChronoMagic",
            "split": "train",
            "sample_id": row["video_id"],
            "uri": f"s3://__OMNI_TV2V_BUCKET__/{row['raw_key']}",
        }
        optional = {
            "window_contract_version": "task40-v2-81-plus-81/1.0.0",
            "start_frame": start,
            "stride_frames": STRIDE_FRAMES,
            "input_frame_range": input_range,
            "target_frame_range": target_range,
            "visible_change_endpoint_ssim": change_ssim,
            "source_visible_change_endpoint_ssim": source_change_ssim,
            "visible_change_ssim_max_exclusive": VISIBLE_CHANGE_SSIM_MAX_EXCLUSIVE,
            "source_raw_key": row["raw_key"],
            "source_etag": row["etag"],
            "prompt_policy": prompt_policy,
            "media_details": {
                "input": media_details(temp / "input_video.mp4"),
                "target": media_details(temp / "target_video.mp4"),
            },
        }
        media = {
            "input": media_record(temp / "input_video.mp4"),
            "target": media_record(temp / "target_video.mp4"),
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": identifier,
            "task": task_record,
            "source": source_record,
            "media": media,
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": args.pipeline_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": fingerprint(task_record, source_record, optional)},
        }
        (temp / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        verify_sample(
            temp,
            expected_source_id=row["video_id"],
            expected_prompt=prompt,
            expected_ranges=(input_range, target_range),
        )
        temp.rename(sample)


def media_record(path: Path) -> dict:
    data = probe(path)
    stream = video_stream(data)
    return {
        "file": path.name,
        "width": int(stream["width"]), "height": int(stream["height"]),
        "fps": float(Fraction(stream["avg_frame_rate"])),
        "num_frames": int(stream["nb_frames"]),
    }


def media_details(path: Path) -> dict:
    data = probe(path)
    stream = video_stream(data)
    return {
        "codec": stream["codec_name"],
        "pixel_format": stream["pix_fmt"],
        "duration_seconds": float(data["format"]["duration"]),
    }


def require_order(value: dict, expected: tuple[str, ...], label: str) -> None:
    if not isinstance(value, dict) or tuple(value) != expected:
        raise ValueError(f"{label}: canonical member order/shape mismatch")


def verify_sample(
    sample: Path,
    *,
    expected_source_id: str | None = None,
    expected_prompt: str | None = None,
    expected_ranges: tuple[list[int], list[int]] | None = None,
) -> None:
    if {p.name for p in sample.iterdir()} != FILES:
        raise ValueError(f"{sample}: not exact four-file layout")
    metadata = json.loads((sample / "metadata.json").read_text())
    prompt = (sample / "prompt.txt").read_text().strip()
    require_order(metadata, TOP_LEVEL_ORDER, "metadata")
    require_order(metadata["task"], TASK_ORDER, "metadata.task")
    require_order(metadata["source"], SOURCE_ORDER, "metadata.source")
    require_order(metadata["media"], MEDIA_ORDER, "metadata.media")
    require_order(metadata["media"]["input"], MEDIA_STREAM_ORDER, "metadata.media.input")
    require_order(metadata["media"]["target"], MEDIA_STREAM_ORDER, "metadata.media.target")
    require_order(metadata["pipeline"], PIPELINE_ORDER, "metadata.pipeline")
    require_order(metadata["identity"], ("sample_fingerprint",), "metadata.identity")
    if metadata["schema_version"] != "1.2":
        raise ValueError(f"{sample}: schema mismatch")
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError(f"{sample}: task mismatch")
    expected_sample_id = sample.name[1:-4] if sample.name.startswith(".") and sample.name.endswith(".tmp") else sample.name
    if metadata["sample_id"] != expected_sample_id:
        raise ValueError(f"{sample}: sample ID mismatch")
    if expected_source_id is not None and metadata["source"]["sample_id"] != expected_source_id:
        raise ValueError(f"{sample}: source ID mismatch")
    if not metadata["source"]["uri"].startswith("s3://__OMNI_TV2V_BUCKET__/raw/"):
        raise ValueError(f"{sample}: source URI is not canonical Raw S3")
    pipeline = metadata["pipeline"]
    if (
        pipeline.get("name") != PIPELINE_NAME
        or pipeline.get("version") != PIPELINE_VERSION
        or len(pipeline.get("commit", "")) != 40
        or any(c not in "0123456789abcdef" for c in pipeline.get("commit", ""))
    ):
        raise ValueError(f"{sample}: pipeline mismatch")
    prompt_policy = metadata["optional"].get("prompt_policy")
    if prompt_policy == {"kind": "generic"}:
        metadata_prompt = GENERIC_PROMPT
    elif (
        isinstance(prompt_policy, dict)
        and prompt_policy.get("kind") == "source_grounded_construction_next_stage"
        and isinstance(prompt_policy.get("authoritative_source_end_state"), str)
        and prompt_policy.get("policy_source") == "2026-07-26_task40-construction-prompt-policy.json"
    ):
        metadata_prompt = CONSTRUCTION_PROMPT.format(
            end_state=prompt_policy["authoritative_source_end_state"]
        )
    else:
        raise ValueError(f"{sample}: invalid prompt policy")
    if prompt != metadata_prompt or (expected_prompt is not None and prompt != expected_prompt):
        raise ValueError(f"{sample}: prompt mismatch")
    expected_fingerprint = fingerprint(metadata["task"], metadata["source"], metadata["optional"])
    if metadata["identity"]["sample_fingerprint"] != expected_fingerprint:
        raise ValueError(f"{sample}: fingerprint mismatch")
    inp, target = probe(sample / "input_video.mp4"), probe(sample / "target_video.mp4")
    iv, tv = video_stream(inp), video_stream(target)
    for data, stream in ((inp, iv), (target, tv)):
        if stream["codec_name"] != "h264" or stream["pix_fmt"] != "yuv420p":
            raise ValueError(f"{sample}: media contract failure")
        if any(s["codec_type"] == "audio" for s in data["streams"]):
            raise ValueError(f"{sample}: audio present")
    for role, stream in (("input", iv), ("target", tv)):
        declared = metadata["media"][role]
        measured = {
            "file": f"{role}_video.mp4",
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "fps": float(Fraction(stream["avg_frame_rate"])),
            "num_frames": int(stream["nb_frames"]),
        }
        if declared != measured:
            raise ValueError(f"{sample}: {role} media metadata mismatch")
        details = metadata["optional"].get("media_details", {}).get(role)
        measured_details = {
            "codec": stream["codec_name"],
            "pixel_format": stream["pix_fmt"],
        }
        if not isinstance(details, dict) or any(details.get(key) != value for key, value in measured_details.items()):
            raise ValueError(f"{sample}: {role} optional media details mismatch")
        actual_duration = float((inp if role == "input" else target)["format"]["duration"])
        if abs(float(details.get("duration_seconds", -1)) - actual_duration) > 0.08:
            raise ValueError(f"{sample}: {role} duration metadata mismatch")
    if int(iv["nb_frames"]) != WINDOW_FRAMES or int(tv["nb_frames"]) != WINDOW_FRAMES:
        raise ValueError(f"{sample}: both videos must contain exactly {WINDOW_FRAMES} frames")
    input_range = metadata["optional"].get("input_frame_range")
    target_range = metadata["optional"].get("target_frame_range")
    if (
        not isinstance(input_range, list)
        or not isinstance(target_range, list)
        or input_range[1] - input_range[0] != WINDOW_FRAMES
        or target_range[1] - target_range[0] != WINDOW_FRAMES
        or input_range[1] != target_range[0]
        or metadata["optional"].get("start_frame") != input_range[0]
        or metadata["optional"].get("stride_frames") != STRIDE_FRAMES
    ):
        raise ValueError(f"{sample}: invalid consecutive 81+81 frame ranges")
    if expected_ranges is not None and (input_range, target_range) != expected_ranges:
        raise ValueError(f"{sample}: window range mismatch")
    score = endpoint_ssim(sample / "input_video.mp4", sample / "target_video.mp4")
    recorded_score = float(metadata["optional"].get("visible_change_endpoint_ssim", -1))
    if abs(score - recorded_score) > 1e-6:
        raise ValueError(f"{sample}: visible-change SSIM metadata mismatch")
    if score >= VISIBLE_CHANGE_SSIM_MAX_EXCLUSIVE:
        raise ValueError(f"{sample}: visible-change endpoint SSIM {score} is not below threshold")


def verify_tree(root: Path, *, allow_subset: bool = False) -> None:
    samples = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not allow_subset and [p.name for p in samples] != [sample_id(i) for i in range(len(samples))]:
        raise ValueError("sample IDs are not contiguous")
    for sample in samples:
        verify_sample(sample)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--ledger", type=Path, required=True)
    gen.add_argument("--raw-root", type=Path, required=True)
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--pipeline-commit", required=True)
    gen.add_argument("--construction-policy", type=Path, required=True)
    gen.add_argument("--candidate-plan", type=Path, required=True)
    gen.add_argument("--num-samples", type=int)
    gen.add_argument("--sample-ids", nargs="+")
    gen.add_argument(
        "--max-output-per-source",
        type=int,
        choices=range(1, MAX_WINDOWS_PER_SOURCE + 1),
        default=MAX_WINDOWS_PER_SOURCE,
    )
    check = sub.add_parser("verify")
    check.add_argument("--output", type=Path, required=True)
    check.add_argument("--allow-subset", action="store_true")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args)
    else:
        verify_tree(args.output, allow_subset=args.allow_subset)
    return 0

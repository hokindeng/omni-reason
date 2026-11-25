#!/usr/bin/env python3
"""Generate Task_507 samples from exact reused Task_171 source objects."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT / "reference" / "metadata_contract"))

from core.base import (  # noqa: E402
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)

from pipeline import config, media, sources  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gvhmr-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--runtime-batch-size",
        type=int,
        default=8,
        help="reuse each loaded GPU model across this many samples",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gate-b", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--candidate-index", type=int, action="append")
    mode.add_argument(
        "--candidate-range",
        nargs=2,
        type=int,
        metavar=("START", "END_EXCLUSIVE"),
        help="process one deterministic half-open catalogue range",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_assets(path: Path, checkpoint: Path, gvhmr_root: Path) -> dict:
    assets = json.loads(path.read_text(encoding="utf-8"))
    if assets.get("schema") != "task507-gvhmr-assets/1":
        raise ValueError("unexpected GVHMR asset-manifest schema")
    if assets.get("repository_commit") != config.GVHMR_COMMIT:
        raise ValueError("GVHMR repository commit drift")
    if (
        subprocess.check_output(
            ["git", "-C", str(gvhmr_root), "rev-parse", "HEAD"], text=True
        ).strip()
        != config.GVHMR_COMMIT
    ):
        raise ValueError("checked-out GVHMR commit drift")
    asset_entries = assets.get("assets")
    if not isinstance(asset_entries, dict) or not asset_entries:
        raise TypeError("asset manifest has no assets")
    checkpoint_entry = asset_entries.get(config.GVHMR_CHECKPOINT_NAME)
    if not isinstance(checkpoint_entry, dict):
        raise TypeError("asset manifest lacks gvhmr_b2.ckpt")
    resolved_root = gvhmr_root.resolve()
    for name, entry in sorted(asset_entries.items()):
        if not isinstance(entry, dict):
            raise TypeError(f"invalid asset entry: {name}")
        asset_path = (gvhmr_root / entry["path"]).resolve()
        try:
            asset_path.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(f"asset path escapes GVHMR checkout: {name}") from exc
        if not asset_path.is_file():
            raise FileNotFoundError(f"missing pinned asset: {asset_path}")
        if asset_path.stat().st_size != entry.get("bytes"):
            raise ValueError(f"asset byte-count drift: {name}")
        if sha256_file(asset_path) != entry.get("sha256"):
            raise ValueError(f"asset SHA-256 drift: {name}")
    if checkpoint.resolve() != (gvhmr_root / checkpoint_entry["path"]).resolve():
        raise ValueError("--checkpoint does not name the pinned checkpoint")
    assets["_manifest_sha256"] = sha256_file(path)
    return assets


@dataclass(frozen=True)
class PendingSample:
    candidate: sources.Candidate
    work_root: Path
    generation_identity: dict
    outputs: tuple[Path, Path, Path]
    job: dict[str, str] | None


def prepare_gvhmr_job(
    *,
    gvhmr_root: Path,
    extracted_input: Path,
    work_root: Path,
    generation_identity: dict,
) -> tuple[tuple[Path, Path, Path], dict[str, str] | None]:
    model_input_dir = gvhmr_root / "inputs" / "task507"
    model_input_dir.mkdir(parents=True, exist_ok=True)
    relative_video = Path("inputs") / "task507" / extracted_input.name
    model_input = gvhmr_root / relative_video
    shutil.copy2(extracted_input, model_input)
    output_root = work_root / "gvhmr_outputs"
    model_output = output_root / relative_video
    outputs = (
        model_output / "0_input_video.mp4",
        model_output / "1_incam.mp4",
        model_output / "hmr4d_results.pt",
    )
    receipt_path = work_root / "gvhmr-cache-receipt.json"
    if receipt_path.is_file() and all(path.is_file() for path in outputs):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt == generation_identity:
            return outputs, None
    if model_output.exists():
        shutil.rmtree(model_output)
    receipt_path.unlink(missing_ok=True)
    return outputs, {
        "sample_id": generation_identity["sample_id"],
        "video_name": relative_video.as_posix(),
        "output_root": str(output_root),
    }


def run_gvhmr_batch(
    *, gvhmr_root: Path, checkpoint: Path, pending: list[PendingSample]
) -> None:
    jobs = [item.job for item in pending if item.job is not None]
    if not jobs:
        return
    first_id = jobs[0]["sample_id"]
    last_id = jobs[-1]["sample_id"]
    manifest = pending[0].work_root.parent / f"gvhmr-batch-{first_id}-{last_id}.json"
    manifest.write_text(
        json.dumps(
            {"schema": "task507-gvhmr-batch/1", "jobs": jobs}, sort_keys=True, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    command = [
        sys.executable,
        str(TASK_ROOT / "scripts" / "run_gvhmr_batch.py"),
        "--cfg-file",
        "hmr4d/configs/gvhmr_b1_demo.yaml",
        "--checkpoint",
        str(checkpoint),
        "--jobs-manifest",
        str(manifest),
    ]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(gvhmr_root)
    subprocess.run(command, cwd=gvhmr_root, env=environment, check=True)
    for item in pending:
        if not all(path.is_file() for path in item.outputs):
            raise RuntimeError(
                f"GVHMR did not emit complete outputs for {item.candidate.sample_id}"
            )
        receipt_path = item.work_root / "gvhmr-cache-receipt.json"
        receipt_path.write_text(
            json.dumps(item.generation_identity, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )


def chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def validate_existing_sample(
    destination: Path, candidate: sources.Candidate, commit: str
) -> None:
    expected_names = {
        "input_video.mp4",
        "target_video.mp4",
        "prompt.txt",
        "metadata.json",
    }
    if {path.name for path in destination.iterdir()} != expected_names:
        raise ValueError(f"non-canonical existing sample: {destination}")
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    optional = metadata.get("optional", {})
    expected_source = {
        "source_object_version_id": candidate.video_version_id,
        "source_object_sha256": candidate.video_sha256,
        "source_window_start_frame": candidate.window_start_frame,
        "source_window_end_frame_exclusive": candidate.window_end_frame_exclusive,
    }
    if any(optional.get(key) != value for key, value in expected_source.items()):
        raise ValueError(f"existing sample source identity drift: {destination}")
    if (destination / "prompt.txt").read_text(encoding="utf-8") != config.PROMPT + "\n":
        raise ValueError(f"existing sample prompt drift: {destination}")
    media.assert_pair(destination / "input_video.mp4", destination / "target_video.mp4")


def make_metadata(
    candidate: sources.Candidate, commit: str, input_info: dict, assets: dict
) -> dict:
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": config.DATASET_NAME,
            "split": candidate.split,
            "sample_id": candidate.source_sample_id,
            "uri": candidate.video_uri,
        },
        "media": {
            role: {
                "file": f"{role}_video.mp4",
                "width": input_info["width"],
                "height": input_info["height"],
                "fps": input_info["fps"],
                "num_frames": input_info["num_frames"],
            }
            for role in ("input", "target")
        },
        "pipeline": {
            "name": config.PIPELINE_NAME,
            "version": config.PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": {
            "source_object_version_id": candidate.video_version_id,
            "source_object_sha256": candidate.video_sha256,
            "source_window_start_frame": candidate.window_start_frame,
            "source_window_end_frame_exclusive": candidate.window_end_frame_exclusive,
            "source_view": candidate.view,
            "source_sequence": candidate.sequence,
            "source_fps": config.SOURCE_FPS,
            "output_fps": config.OUTPUT_FPS,
            "gvhmr_repository_commit": config.GVHMR_COMMIT,
            "gvhmr_checkpoint": config.GVHMR_CHECKPOINT_NAME,
            "gvhmr_checkpoint_sha256": assets["assets"][config.GVHMR_CHECKPOINT_NAME][
                "sha256"
            ],
            "gvhmr_asset_manifest_sha256": assets["_manifest_sha256"],
            "gvhmr_asset_sha256": {
                name: entry["sha256"]
                for name, entry in sorted(assets["assets"].items())
            },
            "static_camera": True,
            "render": "in-camera-shaded-smpl-mesh-on-black",
            "target_background": "black",
            "target_mesh_color": "light-gray",
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def main() -> int:
    args = parse_args()
    if args.runtime_batch_size < 1:
        raise ValueError("--runtime-batch-size must be positive")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    assets = load_assets(args.asset_manifest, args.checkpoint, args.gvhmr_root)
    client = sources.make_s3_client()
    audit_path = sources.resolve_pairing_audit(client, args.cache_root)
    catalogue = sources.enumerate_candidates(audit_path)
    indices = args.candidate_index
    if args.candidate_range is not None:
        start, end = args.candidate_range
        if start < 0 or end <= start or end > len(catalogue):
            raise ValueError(
                "candidate range must be a non-empty half-open catalogue range"
            )
        indices = range(start, end)
    selected = sources.select_candidates(
        catalogue,
        gate_b=args.gate_b,
        full=args.full,
        indices=indices,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    for candidate_batch in chunks(selected, args.runtime_batch_size):
        batch: list[PendingSample] = []
        for candidate in candidate_batch:
            destination = args.output_root / candidate.sample_id
            if destination.exists():
                if not args.resume:
                    raise FileExistsError(f"refusing to overwrite {destination}")
                validate_existing_sample(destination, candidate, commit)
                print(
                    json.dumps(
                        {
                            "sample_id": candidate.sample_id,
                            "status": "validated-existing",
                        }
                    )
                )
                continue
            work = args.cache_root / "work" / candidate.sample_id
            work.mkdir(parents=True, exist_ok=True)
            raw_video = sources.resolve_source_video(client, candidate, args.cache_root)
            extracted = work / f"{candidate.sample_id}.mp4"
            media.extract_input(
                raw_video, extracted, start_frame=candidate.window_start_frame
            )
            generation_identity = {
                "schema": "task507-gvhmr-cache-receipt/1",
                "pipeline_commit": commit,
                "sample_id": candidate.sample_id,
                "source_object_version_id": candidate.video_version_id,
                "source_object_sha256": candidate.video_sha256,
                "source_window_start_frame": candidate.window_start_frame,
                "source_window_end_frame_exclusive": candidate.window_end_frame_exclusive,
                "gvhmr_repository_commit": config.GVHMR_COMMIT,
                "gvhmr_asset_manifest_sha256": assets["_manifest_sha256"],
            }
            outputs, job = prepare_gvhmr_job(
                gvhmr_root=args.gvhmr_root,
                extracted_input=extracted,
                work_root=work,
                generation_identity=generation_identity,
            )
            batch.append(
                PendingSample(candidate, work, generation_identity, outputs, job)
            )
        run_gvhmr_batch(
            gvhmr_root=args.gvhmr_root, checkpoint=args.checkpoint, pending=batch
        )
        for item in batch:
            candidate = item.candidate
            model_input, model_target, model_results = item.outputs
            if not model_results.is_file():
                raise RuntimeError("GVHMR did not emit hmr4d_results.pt")
            destination = args.output_root / candidate.sample_id
            tmp = destination.with_name(f".{destination.name}.partial")
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
            shutil.copy2(model_input, tmp / "input_video.mp4")
            shutil.copy2(model_target, tmp / "target_video.mp4")
            input_info, _ = media.assert_pair(
                tmp / "input_video.mp4", tmp / "target_video.mp4"
            )
            (tmp / "prompt.txt").write_text(config.PROMPT + "\n", encoding="utf-8")
            metadata = make_metadata(candidate, commit, input_info, assets)
            (tmp / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp.replace(destination)
            print(json.dumps({"sample_id": candidate.sample_id, "status": "generated"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

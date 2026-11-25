#!/usr/bin/env python3
"""Run pinned GVHMR jobs in model-persistent, memory-bounded phases."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
from hmr4d.utils.net_utils import detach_to_cpu
from hmr4d.utils.preproc import Extractor, Tracker, VitPoseExtractor
from hmr4d.utils.pylogger import Log
from hmr4d.utils.smplx_utils import make_smplx
from hmr4d.utils.video_io_utils import get_video_lwh, get_video_reader, get_writer
from hmr4d.utils.vis.renderer import Renderer
from omegaconf import OmegaConf
from tools.demo.demo import load_data_dict
from tqdm import tqdm

CRF = 23
MESH_COLOR = [0.92, 0.92, 0.92]
MANIFEST_SCHEMA = "task507-gvhmr-batch/1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--jobs-manifest", type=Path, required=True)
    parser.add_argument("--render-job-index", type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def log_event(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}, sort_keys=True), flush=True)


def release_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def load_jobs(path: Path) -> list[dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("unexpected GVHMR batch-manifest schema")
    jobs = payload.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("GVHMR batch manifest must contain at least one job")
    required = {"sample_id", "video_name", "output_root"}
    for job in jobs:
        if not isinstance(job, dict) or set(job) != required:
            raise ValueError("invalid GVHMR batch job")
    if len({job["sample_id"] for job in jobs}) != len(jobs):
        raise ValueError("duplicate sample_id in GVHMR batch manifest")
    return jobs


def make_cfg(cfg_file: Path, checkpoint: Path, job: dict[str, str]):
    overrides = OmegaConf.from_dotlist(
        [
            f"video_name={job['video_name']}",
            f"output_root={job['output_root']}",
            "static_cam=true",
            f"ckpt_path={checkpoint}",
        ]
    )
    cfg = OmegaConf.merge(OmegaConf.load(cfg_file), overrides)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.preprocess_dir).mkdir(parents=True, exist_ok=True)
    source = Path(cfg.video_name)
    if not source.is_file():
        raise FileNotFoundError(source)
    if (
        not Path(cfg.video_path).exists()
        or get_video_lwh(source)[0] != get_video_lwh(cfg.video_path)[0]
    ):
        reader = get_video_reader(source)
        writer = get_writer(cfg.video_path, fps=30, crf=CRF)
        try:
            for frame in tqdm(reader, total=get_video_lwh(source)[0], desc="Copy"):
                writer.write_frame(frame)
        finally:
            writer.close()
            reader.close()
    return cfg


def run_phase(name: str, cfgs: list, output_attribute: str, factory, operation) -> None:
    pending = [
        cfg for cfg in cfgs if not Path(getattr(cfg.paths, output_attribute)).is_file()
    ]
    if not pending:
        return
    started = time.monotonic()
    runtime = factory()
    try:
        for cfg in pending:
            operation(runtime, cfg)
    finally:
        torch.cuda.synchronize()
        del runtime
        release_cuda()
    log_event(
        "phase_complete",
        phase=name,
        jobs=len(pending),
        seconds=round(time.monotonic() - started, 3),
    )


@torch.no_grad()
def track(runtime: Tracker, cfg) -> None:
    bbx_xyxy = runtime.get_one_track(cfg.video_path).float()
    bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
    torch.save({"bbx_xyxy": bbx_xyxy, "bbx_xys": bbx_xys}, cfg.paths.bbx)


@torch.no_grad()
def extract_pose(runtime: VitPoseExtractor, cfg) -> None:
    bbx_xys = torch.load(cfg.paths.bbx)["bbx_xys"]
    torch.save(runtime.extract(cfg.video_path, bbx_xys), cfg.paths.vitpose)


@torch.no_grad()
def extract_features(runtime: Extractor, cfg) -> None:
    bbx_xys = torch.load(cfg.paths.bbx)["bbx_xys"]
    torch.save(
        runtime.extract_video_features(cfg.video_path, bbx_xys), cfg.paths.vit_features
    )


def make_model(cfg, checkpoint: Path) -> DemoPL:
    model = DemoPL(pipeline=cfg.model.pipeline)
    model.load_pretrained_model(checkpoint)
    return model.eval().cuda()


@torch.no_grad()
def predict(model: DemoPL, cfg) -> None:
    prediction = model.predict(load_data_dict(cfg), static_cam=cfg.static_cam)
    torch.save(detach_to_cpu(prediction), cfg.paths.hmr4d_results)


def make_mesh_runtime() -> tuple[object, torch.Tensor, object]:
    return (
        make_smplx("supermotion").cpu(),
        torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cpu(),
        make_smplx("smpl").faces,
    )


@torch.no_grad()
def render_mesh(runtime: tuple[object, torch.Tensor, object], cfg) -> None:
    smplx, smplx2smpl, faces_smpl = runtime
    prediction = torch.load(cfg.paths.hmr4d_results)
    # CUDA sparse matrix multiplication uses atomic reductions and can change a
    # few edge pixels between otherwise identical runs.  Keep geometry on CPU
    # so formal reproductions decode frame-identically; rasterization remains
    # on the GPU below.
    smplx_output = smplx(**prediction["smpl_params_incam"])
    vertices = torch.stack(
        [
            torch.matmul(smplx2smpl, frame_vertices)
            for frame_vertices in smplx_output.vertices
        ]
    )
    length, width, height = get_video_lwh(cfg.video_path)
    renderer = Renderer(
        width,
        height,
        device="cuda",
        faces=faces_smpl,
        K=prediction["K_fullimg"][0],
        bin_size=0,
    )
    background = np.zeros((height, width, 3), dtype=np.uint8)
    writer = get_writer(cfg.paths.incam_video, fps=30, crf=CRF)
    try:
        for frame_index in tqdm(range(length), desc="Rendering Incam Mesh Only"):
            frame = renderer.render_mesh(
                vertices[frame_index].cuda(), background, MESH_COLOR
            )
            writer.write_frame(frame)
    finally:
        writer.close()


def render_isolated(args: argparse.Namespace, cfgs: list) -> None:
    pending_indices = [
        index
        for index, cfg in enumerate(cfgs)
        if not Path(cfg.paths.incam_video).is_file()
    ]
    if not pending_indices:
        return
    started = time.monotonic()
    for index in pending_indices:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--cfg-file",
                str(args.cfg_file),
                "--checkpoint",
                str(args.checkpoint),
                "--jobs-manifest",
                str(args.jobs_manifest),
                "--render-job-index",
                str(index),
            ],
            check=True,
        )
    log_event(
        "phase_complete",
        phase="render",
        jobs=len(pending_indices),
        seconds=round(time.monotonic() - started, 3),
        isolation="one-process-per-sample",
    )


def main() -> int:
    args = parse_args()
    jobs = load_jobs(args.jobs_manifest)
    started = time.monotonic()
    if args.render_job_index is not None:
        if args.render_job_index < 0 or args.render_job_index >= len(jobs):
            raise ValueError("--render-job-index is outside the jobs manifest")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        cfg = make_cfg(args.cfg_file, args.checkpoint, jobs[args.render_job_index])
        if not Path(cfg.paths.incam_video).is_file():
            runtime = make_mesh_runtime()
            try:
                render_mesh(runtime, cfg)
            finally:
                torch.cuda.synchronize()
                del runtime
                release_cuda()
        return 0
    cfgs = [make_cfg(args.cfg_file, args.checkpoint, job) for job in jobs]
    Log.info(f"[GPU]: {torch.cuda.get_device_name()}")
    run_phase("tracker", cfgs, "bbx", Tracker, track)
    run_phase("vitpose", cfgs, "vitpose", VitPoseExtractor, extract_pose)
    run_phase("features", cfgs, "vit_features", Extractor, extract_features)
    run_phase(
        "gvhmr",
        cfgs,
        "hmr4d_results",
        lambda: make_model(cfgs[0], args.checkpoint),
        predict,
    )
    render_isolated(args, cfgs)
    log_event(
        "batch_complete", jobs=len(jobs), seconds=round(time.monotonic() - started, 3)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

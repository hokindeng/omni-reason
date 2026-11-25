#!/usr/bin/env python3
"""Run pinned GVHMR and render only its shaded in-camera mesh on black."""

from pathlib import Path

import numpy as np
import torch
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
from hmr4d.utils.net_utils import detach_to_cpu, to_cuda
from hmr4d.utils.pylogger import Log
from hmr4d.utils.smplx_utils import make_smplx
from hmr4d.utils.video_io_utils import get_video_lwh, get_writer
from hmr4d.utils.vis.renderer import Renderer
from tools.demo.demo import (
    load_data_dict,
    parse_args_to_cfg,
    run_preprocess,
)
from tqdm import tqdm

CRF = 23
MESH_COLOR = [0.92, 0.92, 0.92]


def render_incam_mesh_only(cfg) -> None:
    """Render predicted SMPL vertices in the source camera without RGB pixels."""
    output_path = Path(cfg.paths.incam_video)
    if output_path.exists():
        Log.info(f"[Render Mesh Only] Video already exists at {output_path}")
        return

    prediction = torch.load(cfg.paths.hmr4d_results)
    smplx = make_smplx("supermotion").cuda()
    smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cuda()
    faces_smpl = make_smplx("smpl").faces
    smplx_output = smplx(**to_cuda(prediction["smpl_params_incam"]))
    vertices = torch.stack(
        [torch.matmul(smplx2smpl, frame_vertices) for frame_vertices in smplx_output.vertices]
    )

    length, width, height = get_video_lwh(cfg.video_path)
    renderer = Renderer(
        width,
        height,
        device="cuda",
        faces=faces_smpl,
        K=prediction["K_fullimg"][0],
    )
    black_background = np.zeros((height, width, 3), dtype=np.uint8)
    writer = get_writer(output_path, fps=30, crf=CRF)
    for frame_index in tqdm(range(length), desc="Rendering Incam Mesh Only"):
        frame = renderer.render_mesh(
            vertices[frame_index].cuda(),
            black_background,
            MESH_COLOR,
        )
        writer.write_frame(frame)
    writer.close()


def main() -> int:
    cfg = parse_args_to_cfg()
    paths = cfg.paths
    Log.info(f"[GPU]: {torch.cuda.get_device_name()}")
    run_preprocess(cfg)
    data = load_data_dict(cfg)
    if not Path(paths.hmr4d_results).exists():
        model = DemoPL(pipeline=cfg.model.pipeline)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        prediction = model.predict(data, static_cam=cfg.static_cam)
        torch.save(detach_to_cpu(prediction), paths.hmr4d_results)
    render_incam_mesh_only(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

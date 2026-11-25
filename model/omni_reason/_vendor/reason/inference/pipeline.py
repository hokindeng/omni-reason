"""Decode-to-pixels inference pipeline.

`inference/sample.py` stops at denoised packed TOKENS; this module finishes
the job:

    sample -> slice the target segment -> unpatchify to the latent grid
           -> VAE decode -> save to `output_dir`

The target is always the LAST segment of the packed sequence (canonical
`[refs | sources | target]` order from `data/packing.build_example`), so the
slice comes straight from `segment_boundaries`.

Writers (`save_video`): mp4 via torchvision.io (or PyAV on newer versions), PNG frame dir via PIL, or a
raw `.pt` tensor — `fmt="auto"` picks the first whose library is importable
(a Neuron container without torchvision or PIL lands on `.pt`; an environment
with torchvision writes mp4). All imports are lazy.

Run from omni-reason/ as a package root:
    python -m inference.pipeline      # hardware-free smoke (stub VAE)
"""

from __future__ import annotations

from pathlib import Path

import torch

from omni_reason._vendor.reason.model.diffusion import FlowMatchScheduler
from omni_reason._vendor.reason.model.transformer.patchify import unpatchify

from .sample import sample


def target_latent(
    tokens: torch.Tensor, segment_boundaries: list[list[tuple[int, int]]],
    f: int, h: int, w: int,
) -> torch.Tensor:
    """(B, T, C) packed tokens -> (B, C, f, h, w) target latent grid.

    Slices each example's LAST segment (the target, by canonical packing
    order) and undoes the patchify reshape. All examples in a batch share the
    target shape (equal-length collate)."""
    outs = []
    for i, bounds in enumerate(segment_boundaries):
        s, e = bounds[-1]
        if e - s != f * h * w:
            raise ValueError(
                f"example {i}: target segment has {e - s} tokens, "
                f"expected f*h*w = {f}*{h}*{w} = {f * h * w}")
        outs.append(tokens[i, s:e])
    return unpatchify(torch.stack(outs), f, h, w)


def _to_uint8_frames(pixels: torch.Tensor) -> torch.Tensor:
    """(3, F, H, W) in [-1, 1] -> (F, H, W, 3) uint8 [0, 255]."""
    x = (pixels.float().clamp(-1, 1) + 1.0) * 127.5
    return x.round().to(torch.uint8).permute(1, 2, 3, 0).contiguous()


def save_video(
    pixels: torch.Tensor, path_stem: str | Path, *,
    fps: float = 24.0, fmt: str = "auto", log=print,
) -> Path:
    """Write one clip; return the path actually written.

    pixels: (3, F, H, W) in [-1, 1] (VAE decode output for one example).
    fmt: "mp4" (torchvision.io / PyAV) | "png" (PIL frame dir) | "pt" (raw tensor,
    no deps) | "auto" = first of mp4/png whose library imports, else pt.
    An explicit mp4/png raises if its library is missing."""
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    # Move to host ONCE, up front: both the mp4 and png writers hand the tensor
    # to a numpy-based library, which raises "can't convert neuron:0 device type
    # tensor to numpy" on an on-device tensor. The .pt branch does its own
    # `.float().cpu()`, so in a container without torchvision or PIL (`auto`
    # falls through to .pt) the failure never surfaces; it appears the moment
    # either library is installed.
    pixels = pixels.detach().cpu()
    tries = ["mp4", "png", "pt"] if fmt == "auto" else [fmt]

    def _warn_overwrite(out: Path) -> None:
        # Overwriting is allowed (re-running a sample is normal) but never
        # silent: the default --name is "sample", so two runs into one dir
        # clobber sample_000.* unless the caller notices.
        if out.exists():
            log(f"pipeline: WARNING overwriting existing {out}")

    for kind in tries:
        if kind == "mp4":
            try:
                from torchvision.io import write_video  # noqa: PLC0415
            except ImportError:
                # torchvision removed write_video; PyAV is already used by
                # the media reader and avoids coupling video I/O to torch ABI.
                try:
                    import av
                    from fractions import Fraction
                except ImportError:
                    if fmt != "auto":
                        raise
                    continue
                def write_video(filename, frames, fps):
                    with av.open(filename, mode="w") as container:
                        stream = container.add_stream("libx264", rate=Fraction(str(fps)))
                        stream.width, stream.height = frames.shape[2], frames.shape[1]
                        stream.pix_fmt = "yuv420p"
                        for pixels in frames.numpy():
                            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                            for packet in stream.encode(frame):
                                container.mux(packet)
                        for packet in stream.encode():
                            container.mux(packet)
            out = path_stem.with_suffix(".mp4")
            _warn_overwrite(out)
            write_video(str(out), _to_uint8_frames(pixels), fps=fps)
        elif kind == "png":
            try:
                from PIL import Image  # noqa: PLC0415
            except ImportError:
                if fmt != "auto":
                    raise
                continue
            out = path_stem
            _warn_overwrite(out)
            out.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(_to_uint8_frames(pixels)):
                Image.fromarray(frame.numpy()).save(out / f"frame_{i:05d}.png")
        elif kind == "pt":
            out = path_stem.with_suffix(".pt")
            _warn_overwrite(out)
            torch.save({"pixels": pixels.float().cpu(), "fps": fps}, out)
        else:
            raise ValueError(f"unknown fmt {kind!r}")
        log(f"pipeline: wrote {out} ({kind})")
        return out
    raise AssertionError("unreachable")  # "pt" always succeeds


@torch.no_grad()
def generate(
    model, vae, batch, target_shape: tuple[int, int, int], *,
    steps: int = 50, cfg_scale: float = 1.0,
    scheduler: FlowMatchScheduler | None = None,
    output_dir: str | Path | None = None, name: str = "sample",
    fps: float = 24.0, fmt: str = "auto",
    generator: torch.Generator | None = None, seed: int = 42, log=print,
) -> tuple[torch.Tensor, list[Path]]:
    """Full generation: noise the target slots, run the sampling loop, slice
    the target segment, unpatchify, VAE-decode, and (optionally) save.

    batch: a ``PackedBatch`` whose target slot may hold anything target-shaped
    (it is replaced by fresh noise); conditions + text ride along as packed.
    target_shape: the target's LATENT grid (f, h, w) — known to the caller
    from the latent that built the example. vae: `model.vae.VideoVAE` (or any
    object with ``decode``); None returns latents in place of pixels.

    Returns ``(pixels (B, 3, F, H, W) fp32 CPU, written paths)`` — paths is
    empty when `output_dir` is None."""
    f, h, w = target_shape
    # NOISE MUST BE IDENTICAL ON EVERY TP/SP RANK.
    # Tensor/sequence parallelism shards COMPUTE, not data: all ranks must hold
    # bit-identical input tokens. Drawing on-device with no generator gives each
    # rank its own noise — measured on a trn2 4-rank run:
    #   rank0 [ 1.1875,  0.3574,  0.9062, ...]
    #   rank1 [ 0.7031,  0.5430,  1.2656, ...]   (all four differ)
    # so every Euler step combines four mutually inconsistent inputs. The output
    # then sits ~18.6 dB from the GT, from the source AND from a correct
    # generation of the same row — equidistant from everything, i.e. an artifact
    # rather than a degraded sample. The same weights and data scored 37.27 dB
    # seeded and 18.58 dB unseeded; three unseeded repeats gave 18.68/18.64/18.41,
    # i.e. reproducibly broken, not noisy.
    #
    # Draw on CPU (a torch.Generator cannot be created on a neuron device) from a
    # fixed seed unless the caller supplies one, then move to the device. Every
    # rank runs this identically, so every rank gets the same tensor without
    # needing a broadcast.
    if generator is None:
        generator = torch.Generator().manual_seed(int(seed))
    noise = torch.randn(batch.tokens.shape, generator=generator,
                        dtype=torch.float32, device="cpu"
                        ).to(device=batch.tokens.device, dtype=batch.tokens.dtype)
    is_target = batch.denoise_mask.unsqueeze(-1).bool()
    x_init = torch.where(is_target, noise, batch.tokens)
    structural = dict(
        roles=batch.roles, role_position_ids=batch.role_position_ids,
        alignments=batch.alignments, modality_ids=batch.modality_ids,
    )
    bounds = (None if batch.bound_min is None
              else (batch.bound_min, batch.bound_max))
    out = sample(model, x_init, batch.positions, batch.denoise_mask,
                 steps=steps, mask=batch.attention_mask, context=batch.context,
                 context_mask=batch.context_mask, structural=structural,
                 bounds=bounds, cfg_scale=cfg_scale, scheduler=scheduler)
    latent = target_latent(out, batch.segment_boundaries, f, h, w)
    pixels = vae.decode(latent) if vae is not None else latent

    # vae=None -> `pixels` is the raw LATENT (128 channels), not RGB. The mp4/png
    # writers assume (3,F,H,W) and would silently mis-encode 128 channels as an
    # image, so force the dep-free .pt writer. Only "auto" is overridden; an
    # explicit fmt is still honoured (the caller asked for it).
    out_fmt = "pt" if (vae is None and fmt == "auto") else fmt

    paths: list[Path] = []
    if output_dir is not None:
        for i in range(pixels.shape[0]):
            paths.append(save_video(pixels[i], Path(output_dir) / f"{name}_{i:03d}",
                                    fps=fps, fmt=out_fmt, log=log))
    return pixels, paths


def scheduler_from_config(cfg) -> FlowMatchScheduler:
    """The ONE place `inference.base_shift / max_shift / terminal` become a
    `FlowMatchScheduler`. `cli.py infer` and `pipeline_kwargs` both call it, so
    the yaml values cannot be dropped on one path and honoured on the other
    (they were: the CLI used to fall back to the hard-coded defaults)."""
    return FlowMatchScheduler(cfg.inference.base_shift,
                              cfg.inference.max_shift,
                              cfg.inference.terminal)


def pipeline_kwargs(cfg) -> dict:
    """Top-level `Config` -> the `generate()` kwargs it controls (InferenceConfig
    scheduler/steps/output_dir + DataConfig fps). `cli.py` applies the same
    fields with flag overrides on top; this is the flag-free form."""
    return dict(
        steps=cfg.inference.num_steps,
        scheduler=scheduler_from_config(cfg),
        output_dir=cfg.inference.output_dir,
        fps=cfg.data.fps,
    )

"""Flow-matching sampling loop.

Denoise a target from pure noise while holding condition tokens (source /
reference / first-frame) clean at every step. The scheduler produces a
descending sigma sequence; the model predicts the flow velocity (omni-reason
checkpoints are velocity-parameterised), used directly for one Euler step, then
the condition tokens are restored.

Absolute imports (run from omni-reason/ as a package root); the hardware-free
smoke that exercises this loop is ``python -m inference.pipeline``.
"""

from __future__ import annotations

import torch

from omni_reason._vendor.reason.model.diffusion import FlowMatchScheduler, euler_step


class Denoiser:
    """Thin wrapper: given the current tokens and a scalar sigma, assembles the
    per-token timesteps (sigma on target tokens, 0 on condition tokens) and
    returns the model's **flow-velocity prediction** — omni-reason weights are
    velocity-parameterised (the network outputs v; an x0 view of it is only an
    inference-time convenience). The sampler Euler-steps ``x + v*dt``.

    Text conditioning + classifier-free guidance: `context`/`context_mask` are
    the refined text embeddings (passed straight to the model). With
    ``cfg_scale != 1`` it runs a conditioned pass and an unconditioned pass
    with ``context=None`` — the text channel closed, exactly the no-text
    forward training runs under ``text_dropout_p`` — and extrapolates in
    velocity space ``v = v_uncond + cfg_scale * (v_cond - v_uncond)``."""

    def __init__(self, model, positions, denoise_mask, *, mask=None,
                 context=None, context_mask=None, structural=None,
                 bounds=None, cfg_scale: float = 1.0):
        self.model = model
        self.positions = positions
        self.denoise_mask = denoise_mask
        self.mask = mask
        self.context = context
        self.context_mask = context_mask
        # The unconditioned pass is context=None: cross-attention skipped, the
        # text channel closed. That is the one no-text condition the model was
        # trained on (`training_step` drops the whole context under
        # text_dropout_p), so the guidance direction is on-distribution. It is
        # a second graph for whole-model-compiled inference (the conditioned
        # forward has attn2, this one does not); per-block compilation shares
        # the blocks. An empty-prompt ("") embedding would keep one graph but
        # is a condition the model never saw.
        # structural: dict of the four id tensors (roles/role_position_ids/
        # alignments/modality_ids), or {} for none. Same on cond + uncond passes.
        self.structural = structural or {}
        # bounds: (bound_min, bound_max) per-query KV ranges (nki_flash's
        # native packed-mask form); threaded alongside the dense mask.
        self.bounds = bounds
        self.cfg_scale = cfg_scale

    def __call__(self, x, sigma) -> torch.Tensor:
        timesteps = (sigma * self.denoise_mask).to(x.dtype)  # (B,T) match model dtype
        if self.context is None or self.cfg_scale == 1.0:
            return self.model(x, timesteps, self.positions, mask=self.mask,
                              context=self.context, context_mask=self.context_mask,
                              bounds=self.bounds, **self.structural)
        v_cond = self.model(x, timesteps, self.positions, mask=self.mask,
                            context=self.context, context_mask=self.context_mask,
                            bounds=self.bounds, **self.structural)
        v_uncond = self.model(x, timesteps, self.positions, mask=self.mask,
                              context=None, context_mask=None,
                              bounds=self.bounds, **self.structural)
        return v_uncond + self.cfg_scale * (v_cond - v_uncond)


@torch.no_grad()
def sample(model, x_init, positions, denoise_mask, *, steps: int = 50, mask=None,
           context=None, context_mask=None, structural=None, bounds=None,
           cfg_scale: float = 1.0,
           scheduler: FlowMatchScheduler | None = None) -> torch.Tensor:
    """x_init (B,T,C): condition slots hold clean content, target slots hold
    noise. denoise_mask (B,T): 1 = target (denoise), 0 = condition (freeze).
    mask (B,1,T,T): packed-sequence self-attention mask (None = full). context
    (B,L,Dctx) Gemma text embeddings + context_mask (B,L) padding mask (None =
    unconditioned); structural: dict of the four structural id tensors (or None);
    cfg_scale > 1 enables classifier-free guidance (unconditioned pass =
    context=None, as in training's text dropout). Returns the denoised tokens
    (B,T,C)."""
    scheduler = scheduler or FlowMatchScheduler()
    # Token count for the scheduler's resolution shift = the tokens being
    # DENOISED, not the packed length (conditions are clean). Matches
    # `training_step`, which passes the same count — train and inference must
    # place the schedule identically.
    sig = scheduler.sigmas(steps, int(denoise_mask[0].sum().item()), x_init.device)
    m = denoise_mask.unsqueeze(-1).bool()
    cond = x_init                                            # clean condition content
    denoise = Denoiser(model, positions, denoise_mask, mask=mask, context=context,
                       context_mask=context_mask, structural=structural,
                       bounds=bounds, cfg_scale=cfg_scale)

    # The Euler STATE stays fp32 between steps; only the model input is cast to
    # the model dtype (bf16 under the CLI). A bf16 state rounds once per step:
    # 2.8e-2 relative error after 50 steps on an exact-velocity oracle, vs
    # 2.3e-3 with an fp32 state + bf16 velocity (model/diffusion.euler_step).
    # Cost: one (B,T,C) fp32 tensor (~14 MB at T=27k) + one cast per step; the
    # model graph (and its NEFF) stays bf16-in / bf16-out.
    x = x_init.float()
    cond = cond.float()
    for i in range(steps):
        v = denoise(x.to(x_init.dtype), sig[i])              # model predicts flow VELOCITY
        x = euler_step(x, v, sig[i], sig[i + 1])             # x + v * dt  (dt < 0), fp32
        x = torch.where(m, x, cond)                          # keep condition tokens clean
    return x.to(x_init.dtype)

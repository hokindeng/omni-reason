"""Training-time sigma sampling — the noise-corruption strength drawn per step.

Distinct from inference, where sigma is a fixed descending schedule
(`model.diffusion.FlowMatchScheduler`). Which sampler to use is a training
strategy (the v1 `sigma_sampling` switch), hence it lives here, not in
`model/diffusion.py`.

**Training and inference place the high peak identically.** Three things make
that hold:

1. The high peak's shift is **sequence-length dependent** — linearly interpolated
   from `MIN_SHIFT` at `MIN_TOKENS` to `MAX_SHIFT` at `MAX_TOKENS` — not a fixed
   constant. It is the same `0.95 / 2.05` pair our
   `InferenceConfig.base_shift/max_shift` already feeds to `FlowMatchScheduler`.
   Training and inference must agree on it or the model is trained on a different
   sigma distribution than it is sampled with.
2. The low peak uses a **narrower** std (0.5, not 1.0), so it stays concentrated
   in the sigma→0 region (90% interval ~[0.04, 0.27]) instead of bleeding into
   mid-sigma.
3. `shifted_logit_normal` — the sampler the base checkpoint's DiT weights were
   trained under — uses that same seq-dependent shift.

Why bimodal at all: on a sigma-sweep of an early checkpoint, MSE at
sigma=0.05 was **100x worse** than at sigma=0.9 — the
signature of an under-trained sigma→0 region, which is where sharp
high-spatial-frequency content lives (SAM mask edges, soccer offside lines).
The bimodal sampler reallocates budget toward sigma→0 without abandoning the
sigma→1 region the base checkpoint relies on for global structure.

`alpha_low` guidance: 0.0 for style targets (no sigma→0 emphasis needed),
0.4 for edge-precision targets (masks, field lines), 0.2 generic. The
default is **0.15**: ~5% of mass below sigma 0.10 (a 50x boost over
the 0.1% a plain logit-normal gives) for only ~6% less mid-sigma (0.3-0.7)
coverage. 0.4 was the old default and over-allocated — ~14% below 0.10, starving
mid-sigma to 24% — too aggressive for a production run.
"""

from __future__ import annotations

import torch

# Token-count shift schedule of the shifted logit-normal sampler. The SAME
# numbers as `FlowMatchScheduler`'s defaults (model/diffusion.py) and
# `InferenceConfig.base_shift / max_shift` (configs/config.py), which is the
# point — train and infer must place the high peak identically. This module is
# the named definition; the import-time check below fails loudly if the
# scheduler's defaults drift from it.
MIN_TOKENS, MAX_TOKENS = 1024, 4096
MIN_SHIFT, MAX_SHIFT = 0.95, 2.05


def _check_scheduler_agrees() -> None:
    from omni_reason._vendor.reason.model.diffusion import FlowMatchScheduler  # noqa: PLC0415
    sch = FlowMatchScheduler()
    if (sch.base_shift, sch.max_shift) != (MIN_SHIFT, MAX_SHIFT):
        raise RuntimeError(
            f"training/sigma_samplers.py (MIN_SHIFT, MAX_SHIFT)=({MIN_SHIFT}, "
            f"{MAX_SHIFT}) disagrees with FlowMatchScheduler defaults "
            f"({sch.base_shift}, {sch.max_shift}); train and infer would place "
            "the sigma peak differently — keep the two definitions equal.")


_check_scheduler_agrees()

LOW_MU, LOW_STD = -2.0, 0.5   # low peak: sigmoid(-2) = 0.119
HIGH_STD = 1.0                # high-peak std (default)


def high_shift(seq_length: int) -> float:
    """Sequence-length-dependent logit shift for the high peak.

    Linear in token count between (MIN_TOKENS, MIN_SHIFT) and
    (MAX_TOKENS, MAX_SHIFT); NOT clamped. ``seq_length`` is the number of
    tokens being DENOISED (the target count `training_step` passes), not the
    packed length: the high peak sits at ``sigmoid(high_shift(seq_length))``,
    e.g. ~0.76 for a ~1600-token target; feeding the 2576 packed length
    instead put it at 0.818 (the pre-fix behaviour). Inference uses the same
    target count (`inference/sample.py`).
    """
    m = (MAX_SHIFT - MIN_SHIFT) / (MAX_TOKENS - MIN_TOKENS)
    return m * seq_length + (MIN_SHIFT - m * MIN_TOKENS)


def sample_sigma(
    kind: str, batch: int, device=None, generator: torch.Generator | None = None,
    alpha_low: float = 0.15, seq_length: int | None = None,
) -> torch.Tensor:
    """Draw sigma in [0, 1], shape (batch,).

    - ``uniform``              U[0, 1].
    - ``shifted_logit_normal`` the base sampler:
      ``sigmoid(N(0,1) * HIGH_STD + high_shift(seq_length))``.
    - ``bimodal_logit_normal`` two logit-normal peaks — a narrow low peak for
      high-frequency detail and the base sampler's high peak for global structure;
      ``alpha_low`` is the fraction drawn from the low peak.

    ``seq_length`` (the number of tokens being denoised) sets the high peak's
    shift. It is **required** for the two shifted samplers (``ValueError`` when
    omitted — a silent default here would silently move the train/infer sigma
    peak); ``uniform`` ignores it.
    """
    def randn():
        return torch.randn(batch, device=device, generator=generator)

    if kind == "uniform":
        return torch.rand(batch, device=device, generator=generator)

    if kind in ("shifted_logit_normal", "bimodal_logit_normal"):
        if seq_length is None:
            raise ValueError(
                f"sample_sigma({kind!r}): seq_length (the denoised token count) "
                "is required — it sets the high peak's shift and must match the "
                "count inference uses.")
        high_mu = high_shift(seq_length)
        high = torch.sigmoid(randn() * HIGH_STD + high_mu)
        if kind == "shifted_logit_normal":
            return high
        low = torch.sigmoid(randn() * LOW_STD + LOW_MU)
        pick_low = torch.rand(batch, device=device, generator=generator) < alpha_low
        return torch.where(pick_low, low, high)

    raise ValueError(f"unknown sigma sampler: {kind!r}")

"""Flow-matching diffusion primitives — stateless, model-agnostic.

Rectified-flow / linear path: x_sigma = (1 - sigma) * x0 + sigma * noise, with
sigma in [0, 1]. The model is **velocity-parameterised** (its head emits
v = d x / d sigma = noise - x0), the parameterisation the DiT weights were
trained with: `training/train.py`
regresses the head against `noise - x0` and `inference/sample.py` Euler-steps
`x + v*dt`. `to_velocity` / `to_denoised` below are conversion helpers for the
scheduler and diagnostics — they are NOT a claim that the head emits x0.

Reusable by both training/ (random sigma, add noise, velocity target) and
inference/ (scheduled sigma sequence, Euler stepping). Sigma sampling itself is
a training strategy and lives in training/, not here. No parameters, no state
beyond an optional RNG in the noiser.
"""

from __future__ import annotations

import math

import torch


def _bcast(sigma: torch.Tensor | float, x: torch.Tensor) -> torch.Tensor:
    """Broadcast sigma to x's shape. Accepts scalar, (B,), or per-token (B, T);
    x is (B, T, C)."""
    if not isinstance(sigma, torch.Tensor):
        return torch.as_tensor(sigma, dtype=x.dtype, device=x.device)
    s = sigma.to(x.dtype)
    if s.ndim == 1:              # (B,) -> (B, 1, 1)
        s = s.view(-1, *([1] * (x.ndim - 1)))
    elif s.ndim == 2:           # (B, T) per-token -> (B, T, 1)
        s = s.unsqueeze(-1)
    return s


# ------------------------------------------------------- velocity <-> x0
def to_velocity(x_sigma: torch.Tensor, x0: torch.Tensor, sigma) -> torch.Tensor:
    """Flow-matching target velocity: (x_sigma - x0) / sigma = noise - x0."""
    return (x_sigma - x0) / _bcast(sigma, x_sigma).clamp_min(1e-8)


def to_denoised(x_sigma: torch.Tensor, velocity: torch.Tensor, sigma) -> torch.Tensor:
    """Denoised estimate x0 = x_sigma - velocity * sigma."""
    return x_sigma - velocity * _bcast(sigma, x_sigma)


# ------------------------------------------------------------- noising
def add_noise(x0, noise, sigma, denoise_mask=None) -> torch.Tensor:
    """Linear-path corruption. `denoise_mask` (B, T) or (B, T, 1): 1 = token is
    noised/generated, 0 = clean condition token (kept at x0). None = all noised."""
    s = _bcast(sigma, x0)
    x = (1 - s) * x0 + s * noise
    if denoise_mask is not None:
        m = denoise_mask if denoise_mask.ndim == x0.ndim else denoise_mask.unsqueeze(-1)
        x = torch.lerp(x0, x, m.to(x0.dtype))   # mask 0 -> x0, 1 -> noised
    return x


class GaussianNoiser:
    """Samples Gaussian noise and applies the linear path. Holds a torch
    Generator for reproducibility (run it on CPU under device='neuron').

    ``t_max`` -- THE T-INDEPENDENT DRAW. Draw the noise at a FIXED
    ``(B, t_max, C)`` shape and slice to the batch's actual ``T``, so the number
    of values consumed from ``generator`` does not depend on ``T``.

    Why this exists. The generator is seeded IDENTICALLY on every rank and is
    also the source of the CFG text-dropout coin, which ``training_step`` draws
    immediately AFTER the corruption noise. A plain ``randn(x0.shape)`` consumes
    ``B*T*C`` values, so two dp ranks holding rows of different length advance
    the shared generator by different amounts; the dropout coins then diverge,
    one rank runs the text graph while another runs the no-text graph, their
    collective sequences differ, and the run dies in a mismatched collective
    (gloo ``op.preamble.length <= op.nbytes``). That is why ``cli.py`` requires
    a T-independent draw count (``data.pad_to`` or ``training.noise_draw_t_max``)
    whenever ``dp > 1 and text_dropout_p > 0``. With ``t_max`` set the draw count
    is constant, the generators stay in lockstep at any ``T``, and
    variable-length (bucketed) batches become legal.

    REPRODUCIBILITY, exactly. ``randn`` fills row-major, so at ``B == 1`` the
    sliced block is **bitwise** the noise a plain ``randn(1, T, C)`` would have
    produced from the same generator state -- the fix is bit-compatible with an
    in-flight run at ``batch_size: 1``.
    At ``B > 1`` it is NOT: the big draw interleaves the batch rows, so row 1's
    values come from a different offset.

    ``t_max=None`` (the default) keeps the previous behaviour byte-identical.
    Note ``t_max`` must be >= every ``T`` the run will see, and must be the SAME
    on every rank, or the draw count is rank-dependent again and nothing is
    fixed. ``fit`` derives it from ``cfg.noise_draw_t_max``/``data.pad_to``.
    """

    def __init__(self, generator: torch.Generator | None = None,
                 t_max: int | None = None):
        self.generator = generator
        self.t_max = int(t_max) if t_max else None

    def __call__(self, x0, sigma, denoise_mask=None):
        t = x0.shape[1]
        if self.t_max is not None and x0.ndim == 3:
            if t > self.t_max:
                raise ValueError(
                    f"GaussianNoiser: T={t} exceeds t_max={self.t_max}. t_max "
                    f"is the constant draw length that keeps the per-rank "
                    f"generators in lockstep; a longer batch would silently "
                    f"reintroduce the desync. Raise t_max (data.pad_to / the "
                    f"largest bucket) to at least {t}.")
            shape = (x0.shape[0], self.t_max, x0.shape[2])
            noise = torch.randn(shape, generator=self.generator,
                                device=x0.device, dtype=x0.dtype)[:, :t]
        else:
            noise = torch.randn(
                x0.shape, generator=self.generator, device=x0.device,
                dtype=x0.dtype
            )
        return add_noise(x0, noise, sigma, denoise_mask), noise


# ------------------------------------------------------------ scheduler
class FlowMatchScheduler:
    """Inference sigma schedule with token-count-dependent shift and terminal
    stretch. Returns a descending sequence [1, ..., 0] of length
    steps + 1."""

    def __init__(self, base_shift: float = 0.95, max_shift: float = 2.05,
                 terminal: float = 0.1, stretch: bool = True):
        self.base_shift = base_shift
        self.max_shift = max_shift
        self.terminal = terminal
        self.stretch = stretch

    def sigmas(self, steps: int, num_tokens: int, device=None) -> torch.Tensor:
        x1, x2 = 1024, 4096
        mm = (self.max_shift - self.base_shift) / (x2 - x1)
        shift = num_tokens * mm + (self.base_shift - mm * x1)
        s = torch.linspace(1.0, 0.0, steps + 1, device=device)
        s = torch.where(
            s != 0, math.exp(shift) / (math.exp(shift) + (1.0 / s - 1.0)), s
        )
        if self.stretch:
            nz = s != 0
            one_minus = 1.0 - s[nz]
            s[nz] = 1.0 - one_minus * ((1.0 - self.terminal) / one_minus[-1])
        return s.to(torch.float32)


# ------------------------------------------------------------- stepping
def euler_step(x_sigma, velocity, sigma, sigma_next) -> torch.Tensor:
    """First-order flow step: x <- x + v * (sigma_next - sigma). dt < 0 as sigma
    descends toward 0.

    The arithmetic (state, velocity AND dt) is fp32; the result comes back in
    ``x_sigma``'s dtype. The sampler therefore keeps its state fp32 across steps
    and casts only the model input (a bf16 state accumulated one bf16 rounding
    per step: 2.8e-2 relative after 50 steps on an exact-velocity oracle, vs
    2.3e-3 with an fp32 state and a bf16 velocity)."""
    xf = x_sigma.float()
    dt = _bcast(sigma_next, xf) - _bcast(sigma, xf)          # fp32 dt (no bf16 sigma)
    return (xf + velocity.float() * dt).to(x_sigma.dtype)

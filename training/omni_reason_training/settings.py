"""Typed, strict training configuration. Unknown keys fail before launch.

The public recipe in configs/trainium.yaml sets the supported first-run options;
model architecture and data encoding parameters are derived during preparation.
"""

from __future__ import annotations

import dataclasses
import os
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path

ATTENTION_BACKENDS = ("sdpa",)                     # model/transformer/attention.py
TEXT_PADDING_MODES = ("mask", "register_token", "tiled_registers")   # model/text_pad.py
TEXT_REFINE_MODES = ("frozen_connector", "none")               # model/text_refine.py
SIGMA_KINDS = ("uniform", "shifted_logit_normal", "bimodal_logit_normal")  # training/sigma_samplers.py
OPTIMIZER_MODES = ("plain", "foreach", "flat")                         # training/train.py
DTYPES = ("float32", "bfloat16")                               # training.dtype / vae.dtype / text_encoder.dtype
DEVICES = ("neuron", "cpu")                                    # top-level device (cli.py)
DEVICES_AUTO = ("auto", "neuron", "cpu")                       # vae.device / text_encoder.device (resolve_device)


def _one_of(where: str, value, accepted: tuple[str, ...]) -> None:
    if value not in accepted:
        raise ValueError(f"{where}: unknown value {value!r}; accepted: "
                         + " | ".join(accepted))


def _positive_int(where: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where} must be a positive int, got {value!r}")


# --------------------------------------------------------------------- model
@dataclass
class ModelConfig:
    """The DiT (`model/model.py:VideoDiT`)."""
    dim: int = 4096
    layers: int = 48
    heads: int = 32
    head_dim: int = 128
    in_channels: int = 128         # VAE latent channels
    out_channels: int = 128
    ffn_mult: int = 4
    eps: float = 1e-6
    attention_backend: str = "sdpa"   # SDPA for the shared inference architecture
    ada_layout: str = "split"

    caption_dim: int = 4096
    text_padding: str = "tiled_registers"

    text_refine: str = "frozen_connector"
    text_refine_compile: bool = False

    def __post_init__(self):
        _one_of("model.attention_backend", self.attention_backend, ATTENTION_BACKENDS)
        _one_of("model.ada_layout", self.ada_layout, ("packed", "split"))
        _one_of("model.text_padding", self.text_padding, TEXT_PADDING_MODES)
        _one_of("model.text_refine", self.text_refine, TEXT_REFINE_MODES)
        for name in ("dim", "layers", "heads", "head_dim", "in_channels",
                     "out_channels", "ffn_mult", "caption_dim"):
            _positive_int(f"model.{name}", getattr(self, name))
        if self.dim != self.heads * self.head_dim:
            raise ValueError(
                f"model.dim ({self.dim}) must equal model.heads * model.head_dim "
                f"({self.heads} * {self.head_dim} = {self.heads * self.head_dim}): "
                f"the RoPE grid is built from dim and split per head.")
        if not self.eps > 0:
            raise ValueError(f"model.eps must be > 0, got {self.eps!r}")

    def dit_kwargs(self) -> dict:
        return {
            "dim": self.dim, "layers": self.layers, "heads": self.heads,
            "head_dim": self.head_dim, "in_channels": self.in_channels,
            "out_channels": self.out_channels, "ffn_mult": self.ffn_mult,
            "eps": self.eps, "backend": self.attention_backend,
            "caption_dim": self.caption_dim,
            "text_padding": self.text_padding,
            "ada_layout": self.ada_layout,
        }


# ----------------------------------------------------------------------- vae
@dataclass
class VAEConfig:
    """Video VAE (`model/vae/`): the frozen encoder/decoder of the omni-reason base checkpoint."""
    checkpoint_path: str = ""      # the omni-reason base checkpoint (.safetensors; see the repo README, §2 Weights)
    device: str = "auto"           # "auto" | "neuron" | "cpu"
    dtype: str = "bfloat16"        # "bfloat16" | "float32"
    compile: bool = False          # torch.compile(backend="neuron")

    def __post_init__(self):
        _one_of("vae.device", self.device, DEVICES_AUTO)
        _one_of("vae.dtype", self.dtype, DTYPES)


# ------------------------------------------------------------- text encoder
@dataclass
class TextEncoderConfig:
    """Frozen Gemma text encoder for the offline `data/encode.py` producer.

    Captions are right-padded/truncated to a FIXED ``GEMMA_PAD_LEN`` (1024,
    see `data/packing.py`) and encoded with the "-1e4 fix"
    (transformers' causal-mask builders patched to emit GEMMA_MASK_VALUE
    instead of finfo.min, which is -inf in bf16 -> NaN in softmax).
    """
    gemma_path: str = ""           # HF id or local dir of gemma-3-12b-it
    device: str = "cpu"            # "auto" | "neuron" | "cpu" — the 12B encoder
    dtype: str = "bfloat16"        # "bfloat16" | "float32"

    def __post_init__(self):
        _one_of("text_encoder.device", self.device, DEVICES_AUTO)
        _one_of("text_encoder.dtype", self.dtype, DTYPES)


# ---------------------------------------------------------------------- data
@dataclass
class DataConfig:
    """`num_frames` is shared across all spatial buckets; each media clip is
    rescaled to the `resolution_buckets` entry whose aspect ratio is closest
    (log-aspect) to the source (see `data/media.py:pick_bucket`). Fixed shapes
    let neuronx-cc compile each bucket once. Constraints: `(num_frames-1)%8==0`,
    and every bucket's H, W divisible by 32."""
    data_root: str = ""            # where pre-encoded latents/conditions live
    train_manifest: str = ""       # <data_root>/train.jsonl (encode-data output)
    raw_manifest: str = ""
    raw_root: str = ""
    num_frames: int = 25
    fps: float = 24.0
    resolution_buckets: list[tuple[int, int]] = field(
        default_factory=lambda: [
            (256, 256), (288, 384), (384, 288), (256, 448), (448, 256),
        ]
    )
    num_workers: int = 4
    null_ref: list[int] = field(default_factory=list)
    pad_to: int = 0
    pad_to_buckets: list[int] = field(default_factory=list)

    def __post_init__(self):
        _positive_int("data.num_frames", self.num_frames)
        if (self.num_frames - 1) % 8:
            raise ValueError(f"data.num_frames - 1 must be divisible by 8 "
                             f"(VAE temporal stride), got {self.num_frames}")
        if not self.fps > 0:
            raise ValueError(f"data.fps must be > 0, got {self.fps!r}")
        if not self.resolution_buckets:
            raise ValueError("data.resolution_buckets must list at least one [H, W]")
        for hw in self.resolution_buckets:
            if len(hw) != 2 or any(not isinstance(v, int) or v <= 0 or v % 32 for v in hw):
                raise ValueError(f"data.resolution_buckets entry {list(hw)!r}: "
                                 f"expected [H, W], positive ints divisible by 32")
        if self.num_workers < 0:
            raise ValueError(f"data.num_workers must be >= 0, got {self.num_workers}")
        if self.null_ref and (len(self.null_ref) != 2
                              or any(not isinstance(v, int) or v <= 0 for v in self.null_ref)):
            raise ValueError(f"data.null_ref: expected [] or [h, w] positive latent-grid "
                             f"ints, got {self.null_ref!r}")
        if self.pad_to < 0:
            raise ValueError(f"data.pad_to must be >= 0 (0 = off), got {self.pad_to}")
        for b in self.pad_to_buckets:
            _positive_int("data.pad_to_buckets entry", b)
        if self.pad_to and self.pad_to_buckets:
            raise ValueError("data.pad_to and data.pad_to_buckets are alternatives; "
                             "set one of them (0 / [] = off)")


# ------------------------------------------------------------------ position
@dataclass
class PositionConfig:
    """Packing-time RoPE offsets (`data/packing.py`)."""
    ref_offset_sec: float = 2.0    # unaligned-ref temporal offset
    offset_step: float = 1.0       # per-instance increment for multiple refs


# ------------------------------------------------------------------ parallel
@dataclass
class ParallelConfig:
    """TP × SP × FSDP2 degrees for a sharded run (see `parallel/`).

    ``world = tp * sp * fsdp`` MUST equal the torchrun ``--nproc_per_node``. All
    1 (the default) = single-device: `apply_parallel` is a no-op and the model
    stays bit-for-bit the non-parallel model. On Neuron a 48L/13B model does not
    fit one 24 GB LNC2 core, so the supported run uses ``tp=4 sp=1 fsdp=16`` (64 ranks) on a
    trn2.48xlarge."""
    tp: int = 1            # tensor parallel — shards weights within each block
    fsdp_forward_prefetch: int = 2
    fsdp_backward_prefetch: int = 2
    fsdp_aware_load: bool = True
    mesh_order: str = "dp_outer"
    sp: int = 1            # sequence parallel — shards the token axis + collectives
    fsdp: int = 1          # FSDP2 data-parallel degree — shards params/grads/opt over dp
    compile: bool = True   # torch.compile(backend="neuron") — required for 48L on-device
    reshard_after_forward: bool | int = False
    reshard_after_forward_blocks: int | None = 24
    fsdp_reduce_dtype: str = "fp32"

    neuron_cat_copy_patch: bool = False

    def __post_init__(self):
        for name in ("tp", "sp", "fsdp"):
            _positive_int(f"parallel.{name}", getattr(self, name))
        for name in ("fsdp_forward_prefetch", "fsdp_backward_prefetch"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"parallel.{name} must be an int >= 0 (0 = FSDP2 default), "
                                 f"got {v!r}")
        r = self.reshard_after_forward
        if not isinstance(r, bool) and (not isinstance(r, int) or r < 1):
            raise ValueError(f"parallel.reshard_after_forward must be a bool or an int >= 1, "
                             f"got {r!r}")


# ------------------------------------------------------------------ training
@dataclass
class TrainingConfig:
    lr: float = 1e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    max_grad_norm: float = 1.0
    struct_lr_mult: float | None = None
    struct_decay_start: int | None = None
    struct_decay_end: int | None = None
    skip_step_grad_norm: float | None = None
    skip_step_start: int | None = None
    skip_step_abort_after: int | None = 50
    optimizer_mode: str = "flat"
    text_refine_cache: int = 256
    resume_data_step: int | None = None
    lr_schedule_offset: int = 0
    resume_rewarm_steps: int = 0
    warmup_steps: int = 100
    max_steps: int = 10_000
    batch_size: int = 1
    per_task_sample_weight: dict[str, float] = field(default_factory=dict)
    grad_accum: int = 1
    gradient_checkpointing: bool = True
    sigma_kind: str = "uniform"    # "uniform" | "shifted_logit_normal" | "bimodal_logit_normal"
    sigma_bimodal_alpha_low: float = 0.15
    text_dropout_p: float = 0.1    # CFG training: P(drop the whole text context)
    dtype: str = "float32"         # "float32" | "bfloat16" — bf16 is an EXPLICIT
    fsdp_mixed_precision: bool = True
    noise_draw_t_max: int | None = None
    seed: int = 42
    log_every: int = 10            # 0 = no periodic log lines
    save_every: int = 500          # 0 = save only at the end of the run
    ckpt_dir: str = ""
    task_loss: bool = False
    task_loss_lambda_bg_zero: float = 0.5       # MSE on the background half of the target tokens (mask / matte outputs)
    task_loss_lambda_line: float = 0.5          # L1 on the top-k tokens by |target - aligned source| (thin drawn structures)
    task_loss_lambda_temporal: float = 0.3      # temporal smoothness of x0_hat (NOT of v_pred)
    task_loss_line_top_k_frac: float = 0.05
    task_loss_temporal_mode: str = "x0_hat"     # x0_hat (Super-Omni-2) | residual ((d x0_hat - d x0)^2: zero gradient at a perfect prediction)
    task_loss_none_tasks: list[str] = field(default_factory=list)      # class `none` = NO extra loss; tried first, so it carves exceptions out of "*"
    task_loss_bg_zero_tasks: list[str] = field(default_factory=list)
    task_loss_line_tasks: list[str] = field(default_factory=list)
    task_loss_temporal_tasks: list[str] = field(default_factory=lambda: ["*"])
    task_loss_map: str = ""

    def __post_init__(self):
        _one_of("training.task_loss_temporal_mode", self.task_loss_temporal_mode, ("x0_hat", "residual"))
        for name in ("task_loss_lambda_bg_zero", "task_loss_lambda_line", "task_loss_lambda_temporal"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"training.{name} must be >= 0, got {getattr(self, name)!r}")
        if not 0.0 < self.task_loss_line_top_k_frac <= 1.0:
            raise ValueError(f"training.task_loss_line_top_k_frac must be in (0, 1], got {self.task_loss_line_top_k_frac!r}")
        for name in ("task_loss_none_tasks", "task_loss_bg_zero_tasks", "task_loss_line_tasks", "task_loss_temporal_tasks"):
            v = getattr(self, name)
            if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
                raise ValueError(f"training.{name} must be a list of non-empty strings, got {v!r}")
        _one_of("training.sigma_kind", self.sigma_kind, SIGMA_KINDS)
        _one_of("training.dtype", self.dtype, DTYPES)
        _one_of("training.optimizer_mode", self.optimizer_mode, OPTIMIZER_MODES)
        if not self.lr > 0:
            raise ValueError(f"training.lr must be > 0, got {self.lr!r}")
        if len(self.betas) != 2 or not all(0.0 <= b < 1.0 for b in self.betas):
            raise ValueError(f"training.betas must be [beta1, beta2] in [0, 1), got {self.betas!r}")
        if not 0.0 <= self.text_dropout_p <= 1.0:
            raise ValueError(f"training.text_dropout_p must be in [0, 1], got {self.text_dropout_p!r}")
        for name in ("max_steps", "batch_size", "grad_accum"):
            _positive_int(f"training.{name}", getattr(self, name))
        if self.batch_size > 1 and os.environ.get("OMNI_REASON_ALLOW_BATCH_GT_1") != "1":
            raise ValueError(
                f"training.batch_size={self.batch_size}: batch_size > 1 has two known unfixed hazards (sigma shift "
                "from row 0 / bf16 mask sum in training_step; text_refine_cache HBM = B x 8 MiB x entries). Fix them "
                "first. The supported recipe uses batch_size=1 and gradient accumulation.")
        for name in ("warmup_steps", "lr_schedule_offset", "resume_rewarm_steps",
                     "log_every", "save_every"):      # 0 = off for the last two
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"training.{name} must be an int >= 0, got {v!r}")
        for name in ("struct_decay_start", "struct_decay_end", "skip_step_start", "skip_step_abort_after",
                     "resume_data_step", "noise_draw_t_max"):
            v = getattr(self, name)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
                raise ValueError(f"training.{name} must be null or an int >= 0, got {v!r}")
        if self.max_grad_norm is not None and not self.max_grad_norm > 0:
            raise ValueError(f"training.max_grad_norm must be > 0, got {self.max_grad_norm!r}")


# ----------------------------------------------------------------- inference
@dataclass
class InferenceConfig:
    num_steps: int = 50
    cfg_scale: float = 1.0
    base_shift: float = 0.95
    max_shift: float = 2.05
    terminal: float = 0.1
    output_dir: str = "outputs/"

    def __post_init__(self):
        _positive_int("inference.num_steps", self.num_steps)
        if self.cfg_scale < 0:
            raise ValueError(f"inference.cfg_scale must be >= 0, got {self.cfg_scale!r}")


# ------------------------------------------------------------------- top-level
@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    vae: VAEConfig = field(default_factory=VAEConfig)
    text_encoder: TextEncoderConfig = field(default_factory=TextEncoderConfig)
    data: DataConfig = field(default_factory=DataConfig)
    position: PositionConfig = field(default_factory=PositionConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    experiment_name: str = "native_v1"
    device: str = "neuron"         # process-wide default ("neuron" | "cpu")

    def __post_init__(self):
        _one_of("device", self.device, DEVICES)
        if not self.experiment_name:
            raise ValueError("experiment_name must be a non-empty string")

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load one experiment yaml. Unknown keys, mistyped scalars and
        out-of-set enum values raise `ValueError` that names the offending
        `section.key`; a missing file raises `FileNotFoundError`."""
        import yaml  # noqa: PLC0415

        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"config file not found: {path}")
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: top level must be a mapping of sections, "
                             f"got {type(raw).__name__}")
        try:
            return _from_dict(cls, raw, where="config")
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None


# ---------------------------------------------------- yaml <-> dataclass helpers
_NONE_TYPE = type(None)


def _coerce_scalar(hint, val, where: str):
    """Fit one yaml scalar to the declared field type.

    YAML 1.1 reads `1e-4` as a string and `1` as an int, so numeric fields
    accept numeric strings and int->float widening; bool fields accept only
    bools (`yes`/`no`/`on`/`off` are already bools after safe_load, and an int
    where a bool is expected is almost always a mistake). Unions (`X | None`,
    `bool | int`) try each member in order."""
    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is types.UnionType:
        members = typing.get_args(hint)
        if val is None and _NONE_TYPE in members:
            return None
        for m in members:
            if m is _NONE_TYPE:
                continue
            try:
                return _coerce_scalar(m, val, where)
            except ValueError:
                continue
        names = " | ".join("null" if m is _NONE_TYPE else m.__name__ for m in members)
        raise ValueError(f"{where}: expected {names}, got {val!r}")
    if hint is bool:
        if isinstance(val, bool):
            return val
        raise ValueError(f"{where}: expected true/false, got {val!r}")
    if hint is int:
        if isinstance(val, bool):
            raise ValueError(f"{where}: expected an int, got {val!r}")
        if isinstance(val, int):
            return val
        if isinstance(val, float) and val.is_integer():
            return int(val)
        if isinstance(val, str):
            try:
                return int(val.strip(), 0)
            except ValueError:
                pass
        raise ValueError(f"{where}: expected an int, got {val!r}")
    if hint is float:
        if isinstance(val, bool):
            raise ValueError(f"{where}: expected a number, got {val!r}")
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            try:
                return float(val.strip())
            except ValueError:
                pass
        raise ValueError(f"{where}: expected a number, got {val!r}")
    if hint is str:
        if isinstance(val, str):
            return val
        if val is None:
            raise ValueError(f"{where}: expected a string, got null")
        raise ValueError(f"{where}: expected a string, got {val!r}")
    return val


def _from_dict(cls: type, d, where: str = "config"):
    """Recursively map a yaml mapping onto dataclass `cls`.

    Strict by design: an unknown key raises `ValueError` naming the key and
    its section (the old behaviour silently ignored it, so a typo such as
    `parallel.neuron_cat_patch` left the real field at its default with no
    message); a scalar where a section is expected raises; scalars are coerced
    to the declared type (see `_coerce_scalar`); nested dataclasses,
    `list[Dataclass]`, `list[tuple]` (buckets) and list->tuple (betas) are
    mapped as before. Dataclass `__post_init__` checks then run on every
    section, so the returned object is fully validated."""
    if not isinstance(d, dict):
        raise ValueError(f"{where}: expected a mapping of keys, got {d!r}")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = [k for k in d if k not in fields]
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {', '.join(repr(k) for k in unknown)}; "
            f"accepted keys: {', '.join(sorted(fields))}")
    kwargs = {}
    for name, f in fields.items():
        if name not in d:
            continue
        val, hint = d[name], hints.get(name)
        here = f"{where}.{name}"
        origin = typing.get_origin(hint)
        args = typing.get_args(hint)
        if dataclasses.is_dataclass(hint):
            kwargs[name] = _from_dict(hint, val, here)
        elif origin is list and args and dataclasses.is_dataclass(args[0]):
            if not isinstance(val, list):
                raise ValueError(f"{here}: expected a list, got {val!r}")
            kwargs[name] = [_from_dict(args[0], v, f"{here}[{i}]") for i, v in enumerate(val)]
        elif origin is list and args and typing.get_origin(args[0]) is tuple:
            if not isinstance(val, list):
                raise ValueError(f"{here}: expected a list of [..] entries, got {val!r}")
            inner = typing.get_args(args[0])
            kwargs[name] = [
                tuple(_coerce_scalar(inner[j] if j < len(inner) else inner[-1], x,
                                     f"{here}[{i}][{j}]") for j, x in enumerate(v))
                if isinstance(v, (list, tuple)) else
                _raise(f"{here}[{i}]: expected [..], got {v!r}")
                for i, v in enumerate(val)
            ]
        elif origin is tuple:
            if not isinstance(val, (list, tuple)):
                raise ValueError(f"{here}: expected a list, got {val!r}")
            kwargs[name] = tuple(
                _coerce_scalar(args[j] if j < len(args) else args[-1], x, f"{here}[{j}]")
                for j, x in enumerate(val)) if args else tuple(val)
        elif origin is list:
            if val is None:
                val = []
            if not isinstance(val, list):
                raise ValueError(f"{here}: expected a list, got {val!r}")
            kwargs[name] = ([_coerce_scalar(args[0], x, f"{here}[{i}]") for i, x in enumerate(val)]
                            if args else list(val))
        elif origin is dict:
            if val is None:
                val = {}
            if not isinstance(val, dict):
                raise ValueError(f"{here}: expected a mapping, got {val!r}")
            if len(args) == 2:
                val = {_coerce_scalar(args[0], k, f"{here} key"): _coerce_scalar(args[1], v, f"{here}[{k!r}]")
                       for k, v in val.items()}
            kwargs[name] = val
        else:
            kwargs[name] = _coerce_scalar(hint, val, here)
    return cls(**kwargs)


def _raise(msg: str):
    raise ValueError(msg)


def load_config(path: str | Path) -> Config:
    """Convenience alias for Config.from_yaml."""
    return Config.from_yaml(path)

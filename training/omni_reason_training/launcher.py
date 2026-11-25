"""Original model construction and training launch; inference lives in model/."""
from __future__ import annotations
import argparse
import os
from pathlib import Path

_WARM_START_INIT_PREFIXES = ('structural.',)

def _rank() -> int:
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))

def _world() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))

def _apply_common_overrides(cfg, args) -> None:
    """Flags that override config fields, shared across subcommands."""
    if getattr(args, "device", None):
        cfg.device = args.device
    if getattr(args, "experiment_name", None):
        cfg.experiment_name = args.experiment_name
    if getattr(args, "vae_checkpoint", None):
        cfg.vae.checkpoint_path = args.vae_checkpoint
    if getattr(args, "gemma", None):
        cfg.text_encoder.gemma_path = args.gemma

def _resolve_parallel(cfg, args=None) -> tuple[int, int, int, bool]:
    """(tp, sp, fsdp, compile) — from `cfg.parallel` ONLY (config is the
    single source of truth; --tp/--sp/--fsdp are gone).
    `--compile/--no-compile` survives as a debug override."""
    do_compile = cfg.parallel.compile
    if args is not None and getattr(args, "compile", None) is not None:
        do_compile = args.compile
    return cfg.parallel.tp, cfg.parallel.sp, cfg.parallel.fsdp, do_compile

def _setup_mesh(cfg, tp: int, sp: int, dp: int):
    """init_dist (torchrun) + build the (dp, sp, tp) DeviceMesh.

    Returns the mesh, or None when world == 1 (single-device: parallelism is a
    no-op and the model stays bit-for-bit the non-parallel model)."""
    from omni_reason.parallel import build_mesh, init_dist, world_size

    world = tp * sp * dp
    backend = "neuron" if cfg.device == "neuron" else "gloo"
    dist_up = init_dist(backend=backend)
    if world > 1 and not dist_up:
        raise SystemExit(
            f"tp*sp*fsdp = {tp}*{sp}*{dp} = {world} > 1 but not under torchrun — "
            f"was --no-relaunch passed? Drop it, or launch manually:\n"
            f"  torchrun --nproc_per_node={world} cli.py <command> config.yaml ...")
    if dist_up and world_size() != world:
        raise SystemExit(
            f"world_size {world_size()} != tp*sp*fsdp = {world} "
            f"(tp={tp} sp={sp} fsdp={dp}); set --nproc_per_node={world}")
    return (build_mesh(dp=dp, sp=sp, tp=tp, device_type=cfg.device,
                       mesh_order=getattr(cfg.parallel, "mesh_order", "dp_outer"))
            if world > 1 else None)

def _mesh_axis(mesh, name: str) -> int:
    return mesh[name].size() if name in (mesh.mesh_dim_names or ()) else 1

def _build_model(cfg, args, mesh, dtype, do_compile: bool):
    """Construct VideoDiT, sharded per the mesh, on-device, ready for `fit`.

    Three paths:
      * mesh is None            → plain single-device model (current behavior);
      * mesh + ``--init-weights`` → META-init → TP/SP shard → `load_weights_sharded`
        (each rank reads only its shard from the safetensors; the proven 48L
        warm-start path) → FSDP2 wrap last (params materialized first);
      * mesh, from scratch      → construct on-device then `apply_parallel` in
        place (only fits when the un-sharded model fits one core — small configs).

    Compiles with ``backend="neuron"`` when sharded on Neuron (eager 48L hits the
    lazy-materialization "prologue generation" error)."""
    import torch

    from omni_reason._vendor.reason.model.model import VideoDiT

    kw = cfg.model.dit_kwargs()
    # Bit-exact `cat`->`copy_` patches inside torch_neuronx's collective-bucketing
    # and mixed-precision-copy paths: measured -132.2 ms (-7.57%) for +0.000 GB,
    # losses AND grad norms bit-identical (8L, tp2 x sp1 x fsdp2, T=2576).
    # Opt-in and version-guarded -- `strict=True` RAISES rather than
    # silently no-opping if the shipped backend changed. Applied BEFORE the model is
    # built so the very first collective takes the patched path.
    # See configs.ParallelConfig.neuron_cat_copy_patch and
    # parallel/neuron_cat_patch.py.
    if getattr(cfg.parallel, "neuron_cat_copy_patch", False) \
            and cfg.device == "neuron":
        from omni_reason.parallel.neuron_cat_patch import apply_cat_copy_patches
        _n = apply_cat_copy_patches(strict=True)
        if _rank() == 0:
            print(f"omni-reason train: [neuron_cat_copy_patch: {_n} bit-exact "
                  f"cat->copy patches applied to torch_neuronx]", flush=True)

    # FSDP2 post-forward resharding policy, resolved ONCE so both the warm-start
    # (`apply_fsdp2`) and from-scratch (`apply_parallel`) branches cannot drift.
    # `True` = unchanged behaviour. `False` trades HBM for time: measured
    # -320.7 ms (-15.56%) for +0.809 GB/rank with losses BIT-IDENTICAL at the
    # exact IEEE-754 level (8L, tp2 x sp1 x fsdp2, T=2576).
    # See configs.ParallelConfig.reshard_after_forward for the caveats -- in
    # particular the cost is dp-INDEPENDENT and it competes with ckpt-OFF and
    # with a second live pad_to_buckets shape.
    _raf = getattr(cfg.parallel, "reshard_after_forward", True)
    _raf_blocks = getattr(cfg.parallel, "reshard_after_forward_blocks", None)
    _reduce_dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[getattr(cfg.parallel, "fsdp_reduce_dtype", "fp32")]
    if _raf is not True and _rank() == 0:
        print(f"omni-reason train: [fsdp2 reshard_after_forward={_raf!r} "
              f"(blocks={'all' if _raf_blocks is None else f'first {_raf_blocks}'}) -- "
              f"trades HBM for step time; numerically a no-op]", flush=True)
    if mesh is None:
        model = VideoDiT(**kw).to(torch.device(cfg.device)).to(dtype)
        if args.init_weights:
            # Same warm start as the sharded branch, single-device form: a
            # missing file is an error; missing keys (e.g. structural.*) stay at
            # init and are LOGGED with counts, like `load_weights_sharded`'s
            # zero_init count. (This flag used to be silently ignored here.)
            stats = _load_state_any(model, args.init_weights, strict_missing=False,
                                    tag="omni-reason train")
            print(f"omni-reason train: warm start {args.init_weights} "
                  f"(single-device) -> {stats}", flush=True)
    elif args.init_weights:
        from omni_reason.parallel import apply_fsdp2
        from omni_reason.parallel.fsdp import fsdp2_mp_policy
        from omni_reason.parallel.sp import install_sp_self_attention
        from omni_reason.parallel.tp import load_weights_sharded, parallelize_videodit

        tp, sp, dp = (_mesh_axis(mesh, "tp"), _mesh_axis(mesh, "sp"),
                      _mesh_axis(mesh, "dp"))
        # FSDP2 mixed precision: the SHARDED params are fp32 masters (so AdamW
        # state is fp32 — pure-bf16 optimizer state is a confirmed divergence
        # cause) and FSDP2 all-gathers bf16 working copies for fwd/bwd, reduces
        # grads in fp32.
        fsdp_mp = (dp > 1 and dtype is torch.bfloat16
                   and getattr(cfg.training, "fsdp_mixed_precision", True))
        with torch.device("meta"):
            model = VideoDiT(**kw)
        if tp > 1:
            parallelize_videodit(model, mesh["tp"])
        if sp > 1:
            install_sp_self_attention(model, mesh)
        _mp_note = (" [fsdp-mp: fp32 master/moments, bf16 compute, fp32 reduce]"
                    if fsdp_mp else "")
        _fsdp_kw = dict(mp_policy=fsdp2_mp_policy(reduce_dtype=_reduce_dt) if fsdp_mp else None,
                        reshard_after_forward=_raf,
                        reshard_after_forward_blocks=_raf_blocks,
                        forward_prefetch=getattr(cfg.parallel, "fsdp_forward_prefetch", 0),
                        backward_prefetch=getattr(cfg.parallel, "fsdp_backward_prefetch", 0))
        _fsdp_aware = (dp > 1 and (fsdp_mp or dtype is torch.float32)
                       and getattr(cfg.parallel, "fsdp_aware_load", True))
        if _fsdp_aware:
            # FSDP-aware loading: shard on meta FIRST, then materialize and fill
            # only this rank's (dp, tp) slice — peak HBM = sharded size, so TP2 x FSDP32 (and
            # any tp whose TP slice alone exceeds a core) can warm-start. Same tensors, same
            # placements as the legacy order -> numerically identical
            # (`parallel.fsdp.load_weights_fsdp_sharded`; `parallel.fsdp_aware_load: false` reverts).
            from omni_reason.parallel.fsdp import load_weights_fsdp_sharded
            apply_fsdp2(model, mesh["dp"], **_fsdp_kw)              # on meta
            model.to_empty(device=torch.device(cfg.device))
            stats = load_weights_fsdp_sharded(model, args.init_weights,
                                              mesh["tp"] if tp > 1 else None,
                                              dtype=torch.float32 if fsdp_mp else dtype)
            model.requires_grad_(True)
            if _rank() == 0:
                print(f"omni-reason train: warm start {args.init_weights} -> {stats}{_mp_note} "
                      f"[fsdp-aware load: shard-then-fill]", flush=True)
        else:
            stats = load_weights_sharded(model, args.init_weights, mesh["tp"],
                                         device=cfg.device,
                                         dtype=torch.float32 if fsdp_mp else dtype)
            # load_weights_sharded materializes params with requires_grad=False (its
            # inference default). This is a FULL-parameter fine-tune -> re-enable grad
            # on every param before FSDP wraps them.
            model.requires_grad_(True)
            if _rank() == 0:
                print(f"omni-reason train: warm start {args.init_weights} -> {stats}{_mp_note}",
                      flush=True)
            if dp > 1:                               # FSDP2 wraps materialized params
                apply_fsdp2(model, mesh["dp"], **_fsdp_kw)
    else:
        from omni_reason.parallel import apply_parallel
        from omni_reason.parallel.fsdp import fsdp2_mp_policy

        fsdp_mp = (_mesh_axis(mesh, "dp") > 1 and dtype is torch.bfloat16
                   and getattr(cfg.training, "fsdp_mixed_precision", True))
        # Under fsdp_mp the model must stay fp32 (master dtype); FSDP2 makes the
        # bf16 working copies itself.
        model = VideoDiT(**kw).to(torch.device(cfg.device))
        if not fsdp_mp:
            model = model.to(dtype)
        elif _rank() == 0:
            print("omni-reason train: [fsdp-mp: fp32 master/moments, bf16 "
                  "compute, fp32 reduce]", flush=True)
        apply_parallel(model, mesh,
                       mp_policy=fsdp2_mp_policy(reduce_dtype=_reduce_dt) if fsdp_mp else None,
                       reshard_after_forward=_raf,
                       reshard_after_forward_blocks=_raf_blocks,
                       forward_prefetch=getattr(cfg.parallel, "fsdp_forward_prefetch", 0),
                       backward_prefetch=getattr(cfg.parallel, "fsdp_backward_prefetch", 0))

    if do_compile and cfg.device == "neuron":
        # Under FSDP2, WHOLE-forward torch.compile graph-breaks / SIGSEGVs on the
        # 2nd NEFF execution on Neuron (see parallel/fsdp.py) — compile each
        # fully_shard'd block in place instead; the top-level forward stays eager.
        # TP-only (no FSDP) can safely whole-model compile.
        # Whole-model compile corrupts the backward on re-execution (grad norms
        # grow ~100x/step from step 1; CPU baseline is clean) — per-block compile
        # for ALL parallel layouts, incl. TP-only and single-device.
        from omni_reason.parallel.fsdp import compile_blocks
        compile_blocks(model)
    return model

def _replay_generator(cfg, generator) -> int:
    """Mid-stream data resume: fast-forward the sigma/noise/CFG generator by
    replaying the parent's exact draw sequence for ``training.resume_data_step``
    optimizer steps. Returns the number of micro-steps replayed.

    It must consume EXACTLY what the live loop consumes or the resume silently
    lands on a different generator state. So it calls the SAME
    `training.sigma_samplers.sample_sigma` the live `training_step` calls (a
    hand-copied `randn` stood in for `uniform`'s `rand` here once and diverged
    at batch_size < 16), then the corruption noise at the constant draw length
    (`GaussianNoiser` with `noise_draw_t_max`, else `pad_to` — T-independent by
    construction, which is what makes the replay expressible at all), then the
    CFG-dropout coin. One optimizer step = `grad_accum` micro-steps, each
    drawing once (`fit` calls `training_step` per micro-batch)."""
    import torch

    from omni_reason_training.core.sigma_samplers import sample_sigma

    tr = cfg.training
    b, c = tr.batch_size, cfg.model.in_channels
    t = tr.noise_draw_t_max or cfg.data.pad_to or 0
    if t <= 0:
        raise SystemExit(
            "training.resume_data_step needs a CONSTANT noise-draw length to "
            "replay: set training.noise_draw_t_max (any T, bucketing allowed) or "
            "data.pad_to (constant shapes).")
    micro = int(tr.resume_data_step) * int(tr.grad_accum)
    for _ in range(micro):
        # Same call as training_step (device None = CPU generator draw; the
        # count consumed does not depend on seq_length, which only shifts the
        # peak — the constant draw length stands in for the target count).
        sample_sigma(tr.sigma_kind, b, None, generator,
                     alpha_low=tr.sigma_bimodal_alpha_low, seq_length=t)
        torch.randn(b, t, c, generator=generator)             # GaussianNoiser draw
        if tr.text_dropout_p > 0.0:
            torch.rand((), generator=generator)               # CFG-dropout coin
    print(f"omni-reason train: generator fast-forwarded {tr.resume_data_step} "
          f"steps x grad_accum {tr.grad_accum} = {micro} draws "
          f"(sigma_kind {tr.sigma_kind}, B={b} T={t} C={c}; T from "
          f"{'noise_draw_t_max' if tr.noise_draw_t_max else 'pad_to'})", flush=True)
    return micro

def _make_loader(cfg, dataset, mesh, collate):
    """DataLoader that data-shards over the FSDP (dp) axis only: ranks in the
    same dp group (differing only in tp/sp) see the SAME data (correct — they
    shard compute, not data); different dp ranks see disjoint shards."""
    from torch.utils.data import DataLoader, DistributedSampler

    workers = 0 if cfg.device == "neuron" else cfg.data.num_workers  # Neuron: fork-unsafe
    dp = _mesh_axis(mesh, "dp") if mesh is not None else 1
    dp_rank = mesh["dp"].get_local_rank() if dp > 1 else 0

    # Opt-in even task-family sampling (data/even_sampling.py). The ONLY core
    # reference to that module; empty weights = stock path below, unchanged.
    weight_dict = dict(getattr(cfg.training, "per_task_sample_weight", {}) or {})
    if weight_dict:
        from omni_reason_training.data.even_sampling import (  # noqa: PLC0415
            WeightedResumableSampler,
            family_counts,
            sample_weights,
        )
        weights = sample_weights(dataset.rows, weight_dict)
        # Mid-stream data resume. CONTRACT with data/even_sampling.py: `cursor`
        # counts SAMPLES consumed globally (all dp ranks, every micro-batch) and
        # the sampler wraps it across epochs itself — so it is
        # step x dp x batch_size x grad_accum, not step x dp.
        _rds = getattr(cfg.training, "resume_data_step", None)
        _cursor = (int(_rds) * dp * cfg.training.batch_size * cfg.training.grad_accum
                   if _rds else 0)
        sampler = WeightedResumableSampler(
            weights, seed=cfg.training.seed, world_size=dp, rank=dp_rank,
            cursor=_cursor,
        )
        if _cursor:
            print(f"[even_sampling] data resume: cursor {_cursor} samples "
                  f"(= step {_rds} x dp {dp} x batch {cfg.training.batch_size} "
                  f"x grad_accum {cfg.training.grad_accum})", flush=True)
        print(f"[even_sampling] ON — {len(dataset.rows)} rows, "
              f"family counts {family_counts(dataset.rows)}, weights {weight_dict}",
              flush=True)
        return DataLoader(dataset, batch_size=cfg.training.batch_size,
                          sampler=sampler, num_workers=workers, collate_fn=collate)

    if dp > 1:
        sampler = DistributedSampler(dataset, num_replicas=dp, rank=dp_rank,
                                     shuffle=True, seed=cfg.training.seed)
        return DataLoader(dataset, batch_size=cfg.training.batch_size,
                          sampler=sampler, num_workers=workers, collate_fn=collate)
    return DataLoader(dataset, batch_size=cfg.training.batch_size, shuffle=True,
                      num_workers=workers, collate_fn=collate)

def _consolidate_sharded(model, out_path: str, metadata: dict) -> None:
    """Gather a TP/SP/FSDP-sharded model into ONE bf16 .safetensors under the
    canonical VideoDiT names (what `load_weights_sharded` re-shards). Every rank
    must call this (``full_tensor()`` is a collective); only rank 0 materializes
    and writes. Run before ``destroy_dist()`` (needs the process group alive).

    One implementation: `training.checkpoint._save_consolidated` (atomic
    tmp + os.replace, provenance metadata, rank-0-only host copy) — the same
    function `fit` uses for its periodic consolidated checkpoints. This used to
    be a hand copy that wrote non-atomically, stamped no metadata and built the
    full bf16 state on EVERY rank."""
    from omni_reason.parallel import is_main_process
    from omni_reason_training.core.checkpoint import _save_consolidated

    _save_consolidated(model, Path(out_path), metadata)
    if is_main_process():
        raw = getattr(model, "_orig_mod", model)
        n = sum(1 for _ in raw.named_parameters())
        print(f"omni-reason train: consolidated {n} tensors -> {out_path}", flush=True)

def _load_state_any(model, ckpt, *, strict_missing: bool, tag: str) -> dict:
    """Single-device load of a .pt (raw or {'model':...}) or a .safetensors.

    Never silent: missing and unexpected keys are counted and named (first 10).
    Size mismatches raise inside ``load_state_dict`` as before.

      * ``strict_missing=True`` (infer): any missing key outside
        ``structural.*`` is a SystemExit — a checkpoint from another
        ``text_padding`` mode or a truncated file must not run with random
        tensors in the gaps. ``structural.*`` missing = a base DiT file (those
        tables are zero-init, i.e. no-effect) and is only reported.
      * ``strict_missing=False`` (train warm start): missing keys stay at init
        and are reported, mirroring `load_weights_sharded`'s zero_init count.

    Unexpected keys (in the file, not in the model) only warn: they are never
    read, so the model is still fully defined. Returns the stats dict."""
    import torch

    if not Path(ckpt).exists():
        raise SystemExit(f"{tag}: checkpoint {str(ckpt)!r} does not exist")
    if str(ckpt).endswith((".safetensors", ".index.json")):
        from omni_reason.weights import safe_open
        with safe_open(ckpt) as source:
            state = {name: source.get_tensor(name) for name in source.keys()}
    else:
        s = torch.load(ckpt, map_location="cpu", weights_only=True)
        state = s["model"] if isinstance(s, dict) and "model" in s else s
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing, unexpected = sorted(missing), sorted(unexpected)
    stats = {"loaded": len(state) - len(unexpected), "missing": len(missing),
             "unexpected": len(unexpected)}
    if unexpected:
        print(f"{tag}: WARNING {len(unexpected)} unexpected key(s) in {ckpt} "
              f"(ignored), e.g. {unexpected[:10]}", flush=True)
    if missing:
        print(f"{tag}: {len(missing)} model key(s) NOT in {ckpt} (kept at init), "
              f"e.g. {missing[:10]}", flush=True)
        hard = [k for k in missing if not k.startswith(_WARM_START_INIT_PREFIXES)]
        if strict_missing and hard:
            raise SystemExit(
                f"{tag}: refusing to run with {len(hard)} model tensor(s) missing "
                f"from {ckpt} (e.g. {hard[:10]}). Only structural.* may be absent "
                f"(zero-init tables). Check that this yaml's model.* (incl. "
                f"text_padding) matches the training yaml, and that the file "
                f"is complete.")
    return stats

def _handle_train(args) -> None:
    import torch

    from omni_reason_training.settings import Config
    from omni_reason_training.data.dataset import V1Dataset
    from omni_reason._vendor.reason.data.packing import collate
    from omni_reason_training.core.train import fit

    cfg = Config.from_yaml(args.config)
    if args.ckpt_dir:
        cfg.training.ckpt_dir = args.ckpt_dir
    if args.max_steps is not None:
        cfg.training.max_steps = args.max_steps
    tp, sp, dp, do_compile = _resolve_parallel(cfg, args)

    # ---- phase 1: auto-preprocess (rank-0-only; skips if the cache is warm) ----
    # Runs BEFORE init_dist so the VAE/Gemma subprocess doesn't contend with a
    # live process group on the same core (other ranks wait on the fs marker).
    latents_dir, train_manifest = Path(cfg.data.data_root), Path(cfg.data.train_manifest)
    cfg.data.data_root = str(latents_dir)
    cfg.data.train_manifest = str(train_manifest)

    # ---- phase 2: init dist + build the (dp,sp,tp) mesh (None if world==1) ----
    mesh = _setup_mesh(cfg, tp, sp, dp)
    from omni_reason.parallel import destroy_dist, is_main_process

    # Per-rank checkpoint dir under a sharded run: each rank writes/reads only its
    # own shard (DTensor local state) — no multi-rank write race, and same-topology
    # resume is correct. Cross-topology resume / a single consolidated checkpoint
    # (torch.distributed.checkpoint) is a follow-up. The consolidated
    # .safetensors always lands in the USER's --ckpt-dir (`consolidated_dir`),
    # single-device and sharded alike — never in its parent.
    consolidated_dir = Path(cfg.training.ckpt_dir) if cfg.training.ckpt_dir else None
    if mesh is not None and cfg.training.ckpt_dir:
        cfg.training.ckpt_dir = str(Path(cfg.training.ckpt_dir) / f"rank{_rank():02d}")

    # ---- constant-length noise draw / RNG lockstep ----------------------------
    # dp>1 + text dropout requires the per-step RNG to advance by the SAME amount
    # on every rank. The per-step generator is seeded identically everywhere and
    # feeds sigma, the corruption noise, and the CFG-dropout coin in that order;
    # `randn(B, T, C)` consumes a T-DEPENDENT count, so variable T across dp
    # shards desyncs the generators, the dropout decisions diverge per rank (text
    # graph vs no-text graph), and the run dies in a cryptic gloo/NRT abort
    # ("op.preamble.length <= op.nbytes").
    #
    # The guard was later RELAXED; note this is a SCOPING, not a deletion.
    # The requirement was never "constant shapes" -- it was "a T-independent draw
    # count". `data.pad_to` satisfies it only incidentally, by making T constant,
    # and it costs 49% of every FLOP in padding to do so.
    # `training.noise_draw_t_max` satisfies it DIRECTLY: `GaussianNoiser` draws at
    # a fixed (B, t_max, C) and slices to T, so the draw count is constant at any
    # T. So the guard now demands "pad_to OR noise_draw_t_max", and when the
    # config asks for buckets we DERIVE t_max from them rather than making the
    # user state it twice. The failure it protects against is unchanged: the
    # dp=2 case fails on the pre-relaxation code.
    _buckets = sorted(getattr(cfg.data, "pad_to_buckets", []) or [])
    if getattr(cfg.training, "noise_draw_t_max", None) is None:
        _derived = max(_buckets) if _buckets else (cfg.data.pad_to or 0)
        cfg.training.noise_draw_t_max = _derived or None
        if _derived:
            print(f"train: noise_draw_t_max derived = {_derived} "
                  f"({'max(pad_to_buckets)' if _buckets else 'data.pad_to'}) — "
                  f"constant noise-draw count keeps the per-rank generators in "
                  f"lockstep", flush=True)
    _t_max = cfg.training.noise_draw_t_max
    if _buckets and _t_max and _t_max < max(_buckets):
        raise SystemExit(
            f"train: training.noise_draw_t_max ({_t_max}) is smaller than the "
            f"largest data.pad_to_buckets entry ({max(_buckets)}). The noise "
            f"draw must cover every T the run can see, or GaussianNoiser raises "
            f"mid-run.")
    if (mesh is not None and _mesh_axis(mesh, "dp") > 1
            and cfg.training.text_dropout_p > 0.0
            and not cfg.data.pad_to and not _t_max):
        raise SystemExit(
            "train: fsdp dp>1 with training.text_dropout_p > 0 requires a "
            "T-INDEPENDENT per-step noise draw, so that the per-rank RNG "
            "generators stay in lockstep; without it the CFG-dropout decisions "
            "desync across ranks and the run dies in a mismatched collective. "
            "Set training.noise_draw_t_max (preferred — allows variable-length "
            "/ bucketed batches), or data.pad_to (constant shapes, but pads "
            "every row to one length — and then ALSO set data.null_ref [h, w], "
            "because pad_to on a row with no refs/sources and no null_ref has "
            "no token to pad from and crashes in packing), or "
            "training.text_dropout_p: 0.0.")
    dtype = getattr(torch, cfg.training.dtype)
    torch.manual_seed(cfg.training.seed)
    generator = torch.Generator().manual_seed(cfg.training.seed)
    if getattr(cfg.training, "resume_data_step", None):
        _replay_generator(cfg, generator)

    dataset = V1Dataset.from_config(cfg)
    if getattr(cfg.training, "task_loss", False) and is_main_process():
        print(f"fit: {dataset.task_loss_summary()}", flush=True)   # every A/B arm records its own row/task assignment
    loader = _make_loader(cfg, dataset, mesh, collate)
    model = _build_model(cfg, args, mesh, dtype, do_compile)

    if is_main_process():
        raw = getattr(model, "_orig_mod", model)
        n_params = sum(p.numel() for p in raw.parameters())
        def _local_numel(p):
            return p.to_local().numel() if hasattr(p, "to_local") else p.numel()
        n_local = sum(_local_numel(p) for p in raw.parameters())
        deg = f"tp{tp}×sp{sp}×fsdp{dp}" if mesh is not None else "single-device"
        print(f"omni-reason train: {cfg.experiment_name}: {n_params / 1e9:.2f}B "
              f"params (global) / {n_local / 1e9:.3f}B LOCAL-shard/rank on {cfg.device} "
              f"[{deg}], {len(dataset)} examples, dtype {cfg.training.dtype}, "
              f"compile={do_compile}", flush=True)

    # Build the frozen text connector once, applied per step inside fit().
    # "none" -> None -> legacy.
    from omni_reason_training.refiner import build_text_refiner  # noqa: PLC0415
    _refiner = build_text_refiner(getattr(cfg.model, "text_refine", "none"),
                                  cfg.vae.checkpoint_path, cfg.device,
                                  None, compile=getattr(cfg.model, "text_refine_compile", False))
    if _refiner is not None:
        print(f"fit: text_refine=frozen_connector — 8-layer text connector on "
              f"{cfg.device} (frozen, ~1.3%/step)", flush=True)
    fit_kw = dict(generator=generator, text_refiner=_refiner,
                  resume=not args.no_resume, consolidate_only=args.consolidated_only)
    # `consolidated_dir` is being added to `fit` in the same round (training/
    # train.py); until that lands, `fit` derives the dir itself.
    import inspect  # noqa: PLC0415
    if "consolidated_dir" in inspect.signature(fit).parameters:
        fit_kw["consolidated_dir"] = consolidated_dir
    elif consolidated_dir is not None and is_main_process():
        print("omni-reason train: NOTE this training.train.fit has no "
              "consolidated_dir yet — consolidated files follow fit's own layout",
              flush=True)
    _step = None
    try:
        for _step, _loss in fit(model, loader, cfg.training, **fit_kw):
            pass
        if args.consolidate:
            _off = int(getattr(cfg.training, "lr_schedule_offset", 0) or 0)
            _consolidate_sharded(model, args.consolidate, {
                # steps COMPLETED, global (audit A3): the loop yields the 0-indexed step, so +1
                "step": (None if _step is None else _step + 1 + _off), "lr_schedule_offset": _off,
                "consolidate_only": True, "source": "--consolidate",
                "max_steps": cfg.training.max_steps, "lr": cfg.training.lr,
                "sigma_kind": cfg.training.sigma_kind,
                "struct_lr_mult": cfg.training.struct_lr_mult})
    finally:
        destroy_dist()

def build_parser():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['train'])
    parser.add_argument('config')
    parser.add_argument('--ckpt-dir')
    parser.add_argument('--init-weights')
    parser.add_argument('--no-resume',action='store_true')
    parser.set_defaults(max_steps=None,compile=None,consolidated_only=False,consolidate=None)
    return parser

"""Ascend NPU two-card runner for Omni-Reason-1.

Tested on an A3 host with two Ascend 910B3 (64 GiB) cards. The Gemma3
text encoder runs on ``--text-device``, the VideoDiT on ``--dit-device``,
and the connectors plus the original fp32 VAE stay on CPU. Keeping the VAE
on CPU is a workaround for the 3D-convolution issue described in npu.md.

The runner uses the released model components and ``examples.json`` from
the Omni-Reason-1 model directory. It is an initial NPU bring-up, not a
complete optimized backend.
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401  (loads the NPU backend)


def sync():
    torch.npu.synchronize()


def timed(fn):
    sync()
    t0 = time.perf_counter()
    value = fn()
    sync()
    return time.perf_counter() - t0, value


def mem_gib(dev):
    try:
        return round(torch.npu.max_memory_allocated(dev) / 1024**3, 2)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=os.environ.get("OMNI_MODEL", "Omni-Reason-1"),
                        help="directory containing the released components and examples.json")
    parser.add_argument("--out-root", default="npu_runs")
    parser.add_argument("--tag", default="npu")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--guidance", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--optimization", default="reuse")
    parser.add_argument("--example", default="robot")
    parser.add_argument("--text-device", default="npu:0")
    parser.add_argument("--dit-device", default="npu:1")
    parser.add_argument("--warm", action="store_true")
    parser.add_argument("--text-timing", action="store_true")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        parser.error(f"--model-dir does not exist: {model_dir}")
    if not (model_dir / "examples.json").is_file():
        parser.error(f"examples.json not found under {model_dir}")
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    results = {
        "tag": args.tag,
        "steps": args.steps,
        "frames": args.frames,
        "height": args.height,
        "width": args.width,
        "guidance": args.guidance,
        "seed": args.seed,
        "optimization": args.optimization,
        "text_device": args.text_device,
        "dit_device": args.dit_device,
        "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    }
    print("visible devices", os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
          "count", torch.npu.device_count(), flush=True)

    from omni_reason.pipeline import OmniReasonPipeline

    print("loading pipeline from", model_dir, flush=True)
    load_s, pipe = timed(
        lambda: OmniReasonPipeline.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, local_files_only=True
        )
    )
    results["load_s"] = round(load_s, 3)
    print("loaded in %.1fs" % load_s, flush=True)

    # The tested NPU SDPA no-mask/boolean-mask paths fail; Gemma3 therefore
    # uses eager attention. The DiT uses the additive-mask path in attention.py.
    if hasattr(pipe.text_encoder, "set_attn_implementation"):
        pipe.text_encoder.set_attn_implementation("eager")
    results["text_encoder_attn"] = getattr(pipe.text_encoder.config, "_attn_implementation", None)
    print("text encoder attention", results["text_encoder_attn"], flush=True)

    text_device = torch.device(args.text_device)
    main_device = torch.device(args.dit_device)

    def move():
        pipe.text_encoder.to(text_device).eval().requires_grad_(False)
        pipe.transformer.to(main_device).eval().requires_grad_(False)
        # Workaround for the tested Ascend stack: the native-shape 3D-conv VAE
        # returns zeros on NPU. The CPU fp32 VAE is correct, so keep it on CPU.
        pipe.vae.float().to("cpu").eval().requires_grad_(False)
        pipe.connectors.to("cpu").eval().requires_grad_(False)
        pipe._run_device = main_device
        pipe._offload = False
        gc.collect()
        sync()

    move_s, _ = timed(move)
    results["move_s"] = round(move_s, 3)
    print("moved components in %.1fs; mem npu0=%.2f GiB npu1=%.2f GiB" % (
        move_s, mem_gib(0) or 0, mem_gib(1) or 0), flush=True)

    examples = json.loads((model_dir / "examples.json").read_text())
    example = examples[args.example]
    prompt = example["prompt"]
    sources = []
    references = []
    for item in example["files"]:
        path = str(model_dir / item["path"])
        if item["role"] == "input":
            sources.append(path)
        elif item["role"] == "reference":
            references.append(path)
    print("sources", sources, "references", references, flush=True)

    connector_refine_times = []
    vae_encode_times = []
    vae_decode_times = []
    orig_refine = pipe.connectors.refine
    orig_vae_encode = pipe.vae.encode
    orig_vae_decode = pipe.vae.decode

    def timed_refine(*a, **kw):
        t0 = time.perf_counter()
        out = orig_refine(*a, **kw)
        connector_refine_times.append(time.perf_counter() - t0)
        return out

    def timed_vae_encode(*a, **kw):
        t0 = time.perf_counter()
        out = orig_vae_encode(*a, **kw)
        sync()
        vae_encode_times.append(time.perf_counter() - t0)
        return out

    def timed_vae_decode(*a, **kw):
        t0 = time.perf_counter()
        out = orig_vae_decode(*a, **kw)
        sync()
        vae_decode_times.append(time.perf_counter() - t0)
        return out

    pipe.connectors.refine = timed_refine
    pipe.vae.encode = timed_vae_encode
    pipe.vae.decode = timed_vae_decode

    def out_dir(suffix):
        p = out_root / f"{args.tag}-{suffix}"
        if p.exists():
            raise FileExistsError(p)
        return p

    for dev in (0, 1):
        try:
            torch.npu.reset_peak_memory_stats(dev)
        except Exception:
            pass
    prepare_cold_s, prepared = timed(lambda: pipe.prepare(
        prompt, sources, references, num_frames=args.frames,
        height=args.height, width=args.width))
    results["prepare_cold_s"] = round(prepare_cold_s, 3)
    shape = getattr(prepared[0], "tokens", None)
    if shape is not None:
        results["tokens"] = list(shape.shape)
    context = getattr(prepared[0], "context", None)
    results["context_len"] = list(context.shape) if context is not None else None
    print("prepare cold %.2fs tokens=%s context=%s" % (
        prepare_cold_s, results.get("tokens"), results.get("context_len")), flush=True)

    cold_dir = out_dir("cold")
    gen_cold_s, cold_out = timed(lambda: pipe.generate_prepared(
        prepared, num_inference_steps=args.steps, guidance_scale=args.guidance,
        seed=args.seed, output_dir=str(cold_dir), optimization=args.optimization))
    results["generate_cold_s"] = round(gen_cold_s, 3)
    results["cold_total_s"] = round(prepare_cold_s + gen_cold_s, 3)
    results["cold_paths"] = [str(p) for p in cold_out.paths]
    results["peak_npu0_gib"] = mem_gib(0)
    results["peak_npu1_gib"] = mem_gib(1)
    print("generate cold %.2fs total %.2fs paths=%s peak npu0=%s npu1=%s" % (
        gen_cold_s, results["cold_total_s"], results["cold_paths"],
        results["peak_npu0_gib"], results["peak_npu1_gib"]), flush=True)

    if args.warm:
        prepare_warm_s, prepared2 = timed(lambda: pipe.prepare(
            prompt, sources, references, num_frames=args.frames,
            height=args.height, width=args.width))
        results["prepare_warm_s"] = round(prepare_warm_s, 3)
        warm_dir = out_dir("warm")
        gen_warm_s, warm_out = timed(lambda: pipe.generate_prepared(
            prepared2, num_inference_steps=args.steps, guidance_scale=args.guidance,
            seed=args.seed, output_dir=str(warm_dir), optimization=args.optimization))
        results["generate_warm_s"] = round(gen_warm_s, 3)
        results["warm_total_s"] = round(prepare_warm_s + gen_warm_s, 3)
        results["warm_paths"] = [str(p) for p in warm_out.paths]
        results["peak_npu0_gib_after_warm"] = mem_gib(0)
        results["peak_npu1_gib_after_warm"] = mem_gib(1)
        print("prepare warm %.2fs generate warm %.2fs total %.2fs paths=%s" % (
            prepare_warm_s, gen_warm_s, results["warm_total_s"], results["warm_paths"]), flush=True)

    if args.text_timing:
        from omni_reason._vendor.reason.data.encode import GemmaTextEncoder
        encoder = GemmaTextEncoder.__new__(GemmaTextEncoder)
        encoder.model = pipe.text_encoder
        encoder.tokenizer = pipe.tokenizer
        encoder.connector = pipe.connectors
        encoder.device = pipe.text_encoder.device
        encoder.pad_id = pipe.tokenizer.pad_token_id or 0
        text_s, encoded = timed(lambda: encoder.encode(prompt))
        results["text_encode_s"] = round(text_s, 3)
        results["text_encode_no_nan"] = bool(torch.isfinite(encoded["video_prompt_embeds"]).all().item())
        print("text encode %.2fs nan=%s" % (text_s, results["text_encode_no_nan"]), flush=True)

    results["vae_encode_times"] = [round(x, 3) for x in vae_encode_times]
    results["vae_decode_times"] = [round(x, 3) for x in vae_decode_times]
    results["connector_refine_times"] = [round(x, 3) for x in connector_refine_times]
    results["npu0_peak_gib"] = mem_gib(0)
    results["npu1_peak_gib"] = mem_gib(1)
    result_path = out_root / f"{args.tag}-timings.json"
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    print("TIMINGS " + json.dumps(results, indent=2), flush=True)
    print("RESULT_FILE", result_path, flush=True)


if __name__ == "__main__":
    main()
